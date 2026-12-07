"""Apply a saved 2D registration to every plane of a 3D LSFM Zarr volume, on a GPU. The third dimension is unchanged.

The registration of a tissue section (an affine plus a VoxelMorph deformation field) was computed in 2D. This applies the
same 2D transform to each plane of that section's 3D volume, along the stacking axis, and writes the result as a new
Zarr. Plane i of the output comes only from plane i of the input; the stack is not resampled. PS-OCT is not needed.

    python apply_registration.py /path/to/MN31_S103_251012_visor_488.zarr --dry-run
    python apply_registration.py /path/to/MN31_S103_251012_visor_488.zarr --orientation 1,0,1

Run ``inspect_zarr.py`` and ``check_orientation.py`` first. Start with ``--z-stop 8`` to try a few planes.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

from zreg import frame as framefit
from zreg import orientation, transform, warp, zarr_io


def parse_args(argv):
    """Command-line options (see the module docstring)."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("zarr", help="input Zarr store (folder) of the 3D LSFM volume")
    p.add_argument("--slice", help="slice (section) number; default: from the name, e.g. _S103_")
    p.add_argument("--transforms", default=str(Path(__file__).parent / "transforms"), help="folder of registrations")
    p.add_argument("--output", help="output Zarr (default: <input name>_registered.zarr in the current folder)")
    p.add_argument("--array", help="array path inside the store (default: the largest)")
    p.add_argument("--select", help="fix extra axes, e.g. 0=0,1=0 (axes of length 1 are fixed automatically)")
    p.add_argument("--stack-axis", help="stacking axis, which stays unchanged: array axis number or axis name "
                                        "(default: z or depth, else the shortest axis)")
    p.add_argument("--orientation", default="auto", help="'auto', or 'transpose,flip_rows,flip_cols' as three 0/1 values "
                                                         "(from check_orientation.py), e.g. 1,0,1")
    p.add_argument("--out-scale", type=float, default=0.5, help="output plane size relative to the full-resolution frame "
                                                                "of the registration (1.0 = e.g. 12700 x 8200)")
    p.add_argument("--out-shape", type=int, nargs=2, metavar=("ROWS", "COLS"), help="output plane size (overrides --out-scale)")
    p.add_argument("--layout", choices=["frontal-left", "psoct"], default="frontal-left",
                   help="frontal-left (default): planes shown with the frontal lobe on the left and the top of the brain "
                        "up (the two plane axes of the PS-OCT frame swapped, as 3D Slicer shows the PS-OCT); psoct: "
                        "the PS-OCT frame's own axes (frontal lobe at the top)")
    p.add_argument("--prefilter", choices=["auto", "off"], default="auto",
                   help="auto: average input pixels when the planes are much larger than the output, to avoid aliasing; "
                        "off: sample the planes as they are")
    p.add_argument("--level", type=int, default=2, help="pyramid level of a strip store (0 = full size, each level "
                                                         "halves every axis)")
    p.add_argument("--strip-step", type=float, help="strip spacing in level-0 columns (default: measured from the data)")
    p.add_argument("--all-depth", action="store_true", help="strip store: write every depth row, not only the rows "
                                                            "with tissue")
    p.add_argument("--no-frame-fit", action="store_true", help="do not fit the small affine that relates the Zarr "
                                                                "plane to the 2D LSFM image (see zreg/frame.py)")
    p.add_argument("--unregistered", action="store_true", help="write the volume only turned and resized into the "
                                                                "output frame, without the registration (to compare)")
    p.add_argument("--z-start", type=int, help="first plane of the stacking axis (default: 0, or the first row with "
                                               "tissue in a strip store)")
    p.add_argument("--z-stop", type=int, help="stop before this plane (default: all, or after the last row with tissue)")
    p.add_argument("--z-step", type=int, default=1, help="every n-th plane (the output then has fewer planes)")
    p.add_argument("--z-batch", type=int, default=4, help="planes on the GPU at once (lower it if memory runs out)")
    p.add_argument("--band-rows", type=int, default=1024, help="output rows sampled at once")
    p.add_argument("--device", default="auto", help="auto, cpu, cuda or cuda:N")
    p.add_argument("--overwrite", action="store_true", help="replace an existing output")
    p.add_argument("--dry-run", action="store_true", help="show the plan and the output size, then stop")
    return p.parse_args(argv)


def resolve_orientation(args, volume, tr, look):
    """The orientation of the Zarr planes: given with ``--orientation``, or found by comparing a quick look with the
    reference thumbnail of the 2D image.

    Parameters
    ----------
    args : argparse.Namespace
        Options (``orientation``: ``"auto"`` or ``"transpose,flip_rows,flip_cols"``).
    volume : zarr_io.Volume or strips.StripVolume
        The input volume (for its pixel aspect ratio).
    tr : dict
        The loaded transform (``transform.load``); ``reference`` is the 2D image thumbnail.
    look : numpy.ndarray
        Quick look of the volume (mean over the depth rows).

    Returns
    -------
    op : tuple of bool
        (transpose, flip rows, flip cols).
    results : list of dict or None
        Score of every orientation when found automatically, else None.

    Raises
    ------
    SystemExit
        If ``auto`` is asked but the transform has no reference thumbnail.
    """
    if args.orientation != "auto":
        return orientation.parse_op(args.orientation), None
    if tr["reference"] is None:
        raise SystemExit("No reference thumbnail for this slice, so --orientation auto is not possible; use "
                         "--orientation transpose,flip_rows,flip_cols")
    look = np.log1p(look)
    ratio = orientation.pixel_ratio(volume)
    results = orientation.score_orientations(look, tr["reference"], ratio)
    best, second = results[0], results[1]
    print(f"Orientation (auto): {orientation.format_op(best['op'])}, score {best['score']:+.3f}, margin "
          f"{best['score'] - second['score']:.3f}, aspect {best['aspect']:.2f}")
    if best["score"] - second["score"] < 0.05 or abs(best["aspect"] - 1) > 0.08:
        print("  WARNING: low confidence. Run check_orientation.py, look at the picture, and pass --orientation.")
    orientation.save_comparison(look, tr["reference"], results, "orientation_check.png", ratio)
    return best["op"], best["score"]


def main(argv=None):
    """Register the volume and write the result; returns the exit code (0 = success)."""
    args = parse_args(argv)
    slice_id = args.slice or zarr_io.infer_slice(args.zarr)
    if slice_id is None:
        raise SystemExit("Cannot tell the slice from the name; pass --slice")
    tr = transform.load_transform(slice_id, args.transforms)
    array_path, volume = zarr_io.open_volume(args.zarr, args.array, args.select, args.stack_axis, args.level,
                                             args.strip_step)
    out_shape = tuple(args.out_shape) if args.out_shape else transform.default_out_shape(tr["meta"], args.out_scale)
    swap = args.layout == "frontal-left"
    plane_shape = out_shape[::-1] if swap else out_shape   # shape of the planes written
    tissue = getattr(volume, "tissue", None)
    first, stop = tissue if tissue and not args.all_depth else (0, volume.depth)
    first = args.z_start if args.z_start is not None else first
    stop = args.z_stop if args.z_stop is not None else stop
    indices = list(range(first, stop, args.z_step))
    if not indices or indices[-1] >= volume.depth:
        raise SystemExit(f"Plane range is empty or outside the stack (length {volume.depth})")
    look = orientation.quick_look(volume, log=False) if tr["reference"] is not None else None
    op, auto_score = resolve_orientation(args, volume, tr, look)
    frame = None
    if args.unregistered:
        tr["theta"], tr["flow"] = framefit.IDENTITY.copy(), np.zeros((2, 2, 2), np.float32)
        tr["meta"]["experiment"] = "none (unregistered)"
    elif look is not None and not args.no_frame_fit:
        fitted, before, after = framefit.fit_frame(orientation.apply_orientation(look, op), tr["reference"])
        used = after > before + 0.01 and framefit.is_plausible(fitted)
        print(f"Frame of the Zarr vs the 2D LSFM image: {framefit.describe(fitted)}; match {before:.3f} -> {after:.3f}"
              f" ({'used' if used else 'not used: no clear gain or too large'}); picture frame_check.png")
        framefit.save_check(orientation.apply_orientation(look, op), tr["reference"], fitted, "frame_check.png")
        frame = fitted if used else None
    device = warp.choose_device(args.device)
    suffix = "_unregistered.zarr" if args.unregistered else "_registered.zarr"
    out_path = Path(args.output or Path(args.zarr).name.replace(".zarr", "") + suffix)

    turned_shape = volume.plane_shape[::-1] if op[0] else volume.plane_shape
    pool = warp.prefilter_factor(turned_shape, out_shape) if args.prefilter == "auto" else 1
    out_gb = len(indices) * plane_shape[0] * plane_shape[1] * volume.array.dtype.itemsize / 1e9
    print(f"\nSlice {slice_id}: registration '{tr['meta'].get('experiment')}' "
          f"(fixed frame {tuple(tr['meta']['fixed_shape'])}, working grid {tr['flow'].shape[1:]})")
    print(f"Input:  array '{array_path}', {volume.describe()}, dtype {volume.array.dtype}")
    print(f"Orientation (transpose, flip rows, flip cols): {orientation.format_op(op)}")
    print(f"Planes after orientation {tuple(turned_shape)}; averaging {pool} x {pool} input pixels before sampling")
    print(f"Output: {out_path}, {len(indices)} planes of {plane_shape} ({out_gb:.1f} GB uncompressed), layout "
          f"{args.layout}, device {device}")
    if args.dry_run:
        return 0

    t0 = time.time()
    grid = transform.build_sampling_grid(tr["theta"], tr["flow"], out_shape, device, args.band_rows, frame)
    if swap:   # output pixel (r, c) reads where PS-OCT-frame pixel (c, r) does
        grid = grid.permute(0, 2, 1, 3).contiguous()
    group, out = zarr_io.create_output(out_path, volume, plane_shape, len(indices), args.z_batch, args.overwrite)
    for b0 in range(0, len(indices), args.z_batch):
        batch = indices[b0:b0 + args.z_batch]
        planes = torch.from_numpy(volume.read(batch).astype(np.float32)).to(device)
        planes = warp.prefilter(warp.orient_planes(planes, *op), pool)
        zarr_io.write_planes(out, volume, b0, warp.to_array(warp.warp_planes(planes, grid, args.band_rows), out.dtype))
        done = b0 + len(batch)
        rate = done / (time.time() - t0)
        print(f"  {done}/{len(indices)} planes, {rate:.2f} planes/s, about {(len(indices) - done) / rate / 60:.1f} min left",
              flush=True)

    if tissue:
        group.attrs.update({"level": volume.level, "strip_step0": volume.step0, "strips": volume.group_names,
                            "tissue_rows": list(volume.tissue), "pixel_um": volume.pixel_um})
        if volume.pixel_um:
            # Approximate voxel size of the output for viewers: the section's extent over the output plane in the
            # plane, and the spacing of the depth rows (camera rows; the light sheet is tilted, so not exact depth).
            extent = [s * u for s, u in zip(volume.plane_shape, volume.pixel_um)]
            extent = extent[::-1] if op[0] else extent
            in_plane = [extent[0] / out_shape[0], extent[1] / out_shape[1]]
            group.attrs["voxel_um"] = [volume.pixel_um[1] * args.z_step] + (in_plane[::-1] if swap else in_plane)
    group.attrs.update({
        "source": str(args.zarr), "source_array": array_path, "slice": slice_id,
        "registration": tr["meta"].get("experiment"), "orientation": list(map(bool, op)),
        "stacking_axis_of_source": volume.stack_axis, "stack_position": volume.stack, "source_plane_indices": indices,
        "output_plane_shape": list(plane_shape), "layout": args.layout, "fixed_frame_shape": tr["meta"]["fixed_shape"], "prefilter_factor": pool,
        "frame_affine": None if frame is None else frame.tolist(),
        "note": "2D registration applied to each plane; the stacking axis is unchanged (plane i comes from input plane "
                "source_plane_indices[i] only).",
    })
    print(f"Done in {(time.time() - t0) / 60:.1f} min: {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
