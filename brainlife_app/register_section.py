"""Register one brain section's LSFM to its PS-OCT with VoxelMorph, anatomix or SynthMorph, and optionally apply that
registration to the section's 3D LSFM Zarr.

    python register_section.py --psoct PSOCT.nrrd --lsfm LSFM.nrrd --out out/
    python register_section.py --psoct PSOCT.nrrd --lsfm LSFM.nrrd --zarr MN31_S077_..._visor_488.zarr --out out/
    python register_section.py --method anatomix --psoct PSOCT.nrrd --lsfm LSFM.nrrd --out out_anatomix/
    python register_section.py --method synthmorph --psoct PSOCT.nrrd --lsfm LSFM.nrrd --out out_synthmorph/

Steps (the method of the study; settings of step 1 and VoxelMorph in model/voxelmorph/, anatomix in model/anatomix/,
SynthMorph in model/synthmorph/):

1. Tissue masks, LSFM orientation (4 rotations x mirrored), affine, cerebellum detection (left out of the fit).
2. The deformable step, with ``--method``:
   - ``synthmorph`` (default, the study's chosen model): the pretrained 2D SynthMorph network, one prediction (no
     training; official demo settings in model/synthmorph/). It runs in its own TensorFlow environment
     (``--synthmorph-python``; built into the Docker image).
   - ``voxelmorph``: "All steps" preprocessing, then a VoxelMorph network trained on this pair (a few minutes on a
     GPU).
   - ``anatomix``: a field fitted to the features of the pretrained anatomix network (no training; settings in
     model/anatomix/).
3. The LSFM resampled onto the PS-OCT grid (``registered_lsfm.nrrd``) and the transform saved (``transforms/``).
4. With ``--zarr``: the same 2D transform applied to every plane of the 3D volume (depth unchanged), via
   zarr_3d_registration/apply_registration.py.

Landmarks are optional: given a PS-OCT and an LSFM landmark list (Slicer .mrk.json), the landmark error is reported.

The PS-OCT and LSFM slices can be NRRD files or images (TIFF, JPEG or PNG). Images are converted to NRRD first
(``inputs/`` in the output folder), the way the study's NRRDs were made from them: one pixel = one unit of space
(``--psoct-spacing``/``--lsfm-spacing`` to change it), so both models see the same data either way.
"""
import argparse
import json
import os
import re
import sys
import time
from dataclasses import asdict
from pathlib import Path

import nrrd
import numpy as np
import torch
from scipy.ndimage import zoom

HERE = Path(__file__).resolve().parent
for _p in (HERE.parent / "src", HERE.parent / "zarr_3d_registration"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from bcm_registration import ExperimentConfig  # noqa: E402
from bcm_registration import anatomix as ax  # noqa: E402
from bcm_registration import synthmorph as sm  # noqa: E402
from bcm_registration.cerebellum import CerebellumDetector  # noqa: E402
from bcm_registration.data_io import SliceData, read_image, read_landmarks  # noqa: E402
from bcm_registration.evaluation import evaluate_pair  # noqa: E402
from bcm_registration.pipeline import _write_slice_outputs  # noqa: E402
from bcm_registration.registration import prepare_pair, train_voxelmorph  # noqa: E402
from zreg import transform, warp  # noqa: E402

MODEL_DIR = HERE / "model" / "voxelmorph"      # shared steps (orientation, affine, cerebellum) and VoxelMorph
ANATOMIX_DIR = HERE / "model" / "anatomix"     # pretrained anatomix weights and settings
SYNTHMORPH_DIR = HERE / "model" / "synthmorph" # pretrained SynthMorph weights and settings
METHODS = ("voxelmorph", "anatomix", "synthmorph")
IMAGE_SUFFIXES = (".tif", ".tiff", ".jpg", ".jpeg", ".png")   # converted to NRRD before registering
THUMB = 1024   # longest side of the reference thumbnails saved with the transform (as tools/export_transforms.py)


class NoCerebellum:
    """Stand-in detector for sections without a cerebellum: nothing is left out."""

    def detect(self, fixed_image, fixed_mask, moving_aligned_mask):
        """No region to leave out.

        Parameters
        ----------
        fixed_image, fixed_mask, moving_aligned_mask : numpy.ndarray
            As for ``CerebellumDetector.detect``; only the shape of ``fixed_image`` is used.

        Returns
        -------
        numpy.ndarray of bool
            All False, the shape of ``fixed_image``.
        """
        return np.zeros(fixed_image.shape, bool)


def load_model(model_dir=MODEL_DIR, cerebellum=True):
    """The saved settings and the cerebellum detector.

    Parameters
    ----------
    model_dir : str or pathlib.Path
        Folder written by make_bundle.py.
    cerebellum : bool
        False: do not look for a cerebellum.

    Returns
    -------
    config : ExperimentConfig
    detector : CerebellumDetector or NoCerebellum
    """
    model_dir = Path(model_dir)
    config = ExperimentConfig.from_json(model_dir / "config.json")
    if not cerebellum:
        return config, NoCerebellum()
    with np.load(model_dir / "cerebellum_template.npz") as t:
        template = {k: t[k] for k in ("image", "mask", "region")}
    return config, CerebellumDetector(template, config.cerebellum, config.affine)


def section_id(args):
    """Section number: --slice, else from the Zarr name (``_S077_``), else the first number in the LSFM file name."""
    if args.slice:
        return f"{int(args.slice):03d}"
    match = re.search(r"_S(\d+)_", str(args.zarr or "")) or re.search(r"(\d+)", Path(args.lsfm).name)
    return f"{int(match.group(1)):03d}" if match else "000"


def read_picture(path):
    """A 2D grayscale image from a TIFF, JPEG or PNG file, as stored (rows from the top, columns from the left).

    Colour images whose channels are equal (grayscale saved as RGB) keep one channel; other colour images are turned
    into luminance. Whole-number types (8- and 16-bit) are kept.

    Parameters
    ----------
    path : str or pathlib.Path

    Returns
    -------
    numpy.ndarray
        2D array.
    """
    path = Path(path)
    if path.suffix.lower() in (".tif", ".tiff"):
        import tifffile
        image = np.squeeze(tifffile.imread(str(path)))
    else:
        from PIL import Image
        Image.MAX_IMAGE_PIXELS = None   # the PS-OCT slices are larger than Pillow's default safety limit
        with Image.open(path) as picture:
            image = np.asarray(picture)
    if image.ndim == 3 and image.shape[-1] in (3, 4):   # colour (alpha ignored)
        rgb = image[..., :3]
        if np.array_equal(rgb[..., 0], rgb[..., 1]) and np.array_equal(rgb[..., 0], rgb[..., 2]):
            image = rgb[..., 0]
        else:
            luminance = rgb.astype(np.float32) @ np.array([0.299, 0.587, 0.114], np.float32)
            image = np.round(luminance).astype(rgb.dtype) if rgb.dtype.kind in "ui" else luminance
    if image.ndim != 2:
        raise ValueError(f"{path} is not a single 2D image (shape {image.shape}); give one slice per file")
    return image


def image_to_nrrd(path, dest, spacing=1.0):
    """Convert a TIFF, JPEG or PNG slice to NRRD as the study's NRRDs are stored.

    The study's NRRDs hold the picture transposed (NRRD's first axis runs along the picture's columns), with a
    singleton third axis, the left-posterior-superior space, ``spacing`` per pixel and origin 0. Slicer then shows the
    NRRD like the picture, and landmarks placed on it are read correctly.

    Parameters
    ----------
    path : str or pathlib.Path
        The image.
    dest : pathlib.Path
        Folder for the NRRD (named like the image).
    spacing : float
        Pixel size, in the units of the landmarks (1: pixels, as the study's NRRDs).

    Returns
    -------
    pathlib.Path
        The NRRD file.
    """
    image = read_picture(path)
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    out = dest / (Path(path).stem + ".nrrd")
    header = {"space": "left-posterior-superior", "space origin": np.zeros(3),
              "space directions": np.diag([float(spacing), float(spacing), 1.0]), "kinds": ["domain"] * 3,
              "encoding": "gzip"}
    nrrd.write(str(out), np.ascontiguousarray(image.T)[:, :, None], header, compression_level=1)
    return out


def convert_inputs(args, out):
    """Replace ``args.psoct``/``args.lsfm`` given as images by NRRD conversions in ``out/inputs``.

    Returns
    -------
    dict
        ``{"psoct": original path, ...}`` for the converted inputs.
    """
    converted = {}
    for key in ("psoct", "lsfm"):
        path = Path(getattr(args, key))
        if path.suffix.lower() in IMAGE_SUFFIXES:
            new = image_to_nrrd(path, out / "inputs", getattr(args, f"{key}_spacing"))
            print(f"{key.upper().replace('PSOCT', 'PS-OCT')} image {path.name} converted to {new}", flush=True)
            converted[key] = str(path)
            setattr(args, key, str(new))
        elif path.suffix.lower() != ".nrrd" and not path.name.lower().endswith(".nrrd"):
            raise SystemExit(f"--{key}: expected a NRRD, TIFF, JPEG or PNG file, got {path.name}")
    return converted


def parse_orientation(text):
    """``auto`` -> None; ``"180,1"`` -> [180, True] (degrees counterclockwise, mirrored)."""
    if text in (None, "auto"):
        return None
    degrees, mirrored = text.split(",")
    return [int(degrees), bool(int(mirrored))]


def register(psoct_path, lsfm_path, config, detector, device, orientation=None, landmarks=None, slice_id="000",
             method="voxelmorph", anatomix_config=None, anatomix_dir=ANATOMIX_DIR, synthmorph_config=None,
             synthmorph_dir=SYNTHMORPH_DIR, synthmorph_python=None):
    """Register the LSFM image to the PS-OCT image.

    Parameters
    ----------
    psoct_path, lsfm_path : str or pathlib.Path
        2D slices as NRRD files (fixed and moving image).
    config : ExperimentConfig
    detector : CerebellumDetector or NoCerebellum
    device : torch.device
    orientation : list or None
        Force the LSFM orientation ``[degrees, mirrored]``; None searches all 8.
    landmarks : tuple or None
        (PS-OCT .mrk.json, LSFM .mrk.json), only for scoring.
    slice_id : str
    method : str
        ``"voxelmorph"``, ``"anatomix"`` or ``"synthmorph"``: how the deformable field is found.
    anatomix_config : AnatomixConfig or None
        Settings for ``method="anatomix"`` (defaults if None).
    anatomix_dir : str or pathlib.Path
        Where the anatomix weights are (``model/anatomix``).
    synthmorph_config : SynthMorphConfig or None
        Settings for ``method="synthmorph"`` (the official demo's if None).
    synthmorph_dir : str or pathlib.Path
        Where the SynthMorph weights are (``model/synthmorph``).
    synthmorph_python : str or None
        Python of the SynthMorph TensorFlow environment (None: ``$SYNTHMORPH_PYTHON`` or ``.venv-synthmorph``).

    Returns
    -------
    data : SliceData
    pair : dict
        From ``prepare_pair``.
    flow : numpy.ndarray
        (2, rows, cols) displacement, working-grid pixels (the same convention for every method).
    extra : torch.nn.Module or dict
        VoxelMorph: the trained network. anatomix, SynthMorph: ``register_pair``'s info.
    """
    fixed, fixed_geom = read_image(str(psoct_path))
    moving, moving_geom = read_image(str(lsfm_path))
    data = SliceData(slice_id, fixed, moving, fixed_geom, moving_geom)
    if landmarks:
        data.fixed_landmarks = read_landmarks(landmarks[0], fixed_geom)
        data.moving_landmarks = read_landmarks(landmarks[1], moving_geom)
    print(f"PS-OCT {fixed.shape}, LSFM {moving.shape}, {len(data.fixed_landmarks)} landmarks", flush=True)

    t0 = time.time()
    pair = prepare_pair(fixed, moving, config, detector, orientation)
    rotation, flip = pair["orientation"]
    print(f"Affine done in {time.time() - t0:.0f}s: LSFM rotated {rotation}{', mirrored' if flip else ''} (margin "
          f"{pair['orientation_margin']:.4f}), cerebellum {pair['exclude'].mean():.1%} of the image, mask Dice "
          f"{pair['affine_overlap']:.3f}", flush=True)
    if pair["orientation_margin"] < config.affine.orientation_warn_margin:
        print("  WARNING: the orientation choice is close; check registration/fig_overlay.png and pass "
              "--lsfm-orientation if it is wrong")

    t0 = time.time()
    if method == "anatomix":
        acfg = anatomix_config or ax.AnatomixConfig()
        flow, info = ax.register_pair(pair, acfg, device, model_dir=anatomix_dir,
                                      use_masks=config.preprocessing.tissue_segmentation)
        print(f"anatomix field fitted in {time.time() - t0:.0f}s on {device}", flush=True)
        return data, pair, flow, info
    if method == "synthmorph":
        scfg = synthmorph_config or sm.SynthMorphConfig()
        flow, info = sm.register_pair(pair, scfg, synthmorph_dir, python=synthmorph_python)
        print(f"SynthMorph field predicted in {time.time() - t0:.0f}s ({info['gpus']} GPU(s) in TensorFlow)",
              flush=True)
        return data, pair, flow, info
    if method != "voxelmorph":
        raise ValueError(f"Unknown method {method!r}; choose from {METHODS}")
    use_masks = config.preprocessing.tissue_segmentation and config.training.mask_weight > 0
    flow, model = train_voxelmorph(pair, config.training, use_masks, device)
    print(f"VoxelMorph trained in {time.time() - t0:.0f}s on {device}", flush=True)
    return data, pair, flow, model


def write_transform(folder, data, pair, flow, slice_id, source):
    """Save the registration in the format apply_registration.py reads (``transforms/<slice>/``).

    Parameters
    ----------
    folder : pathlib.Path
        The ``transforms`` folder.
    data : SliceData
    pair : dict
    flow : numpy.ndarray
    slice_id : str
    source : str
        Recorded as the registration's name.

    Returns
    -------
    pathlib.Path
        The slice's folder.
    """
    dest = folder / slice_id
    dest.mkdir(parents=True, exist_ok=True)
    np.save(dest / "affine.npy", pair["theta"])
    np.save(dest / "flow.npy", flow)

    def thumb(image):
        small = zoom(image, THUMB / max(image.shape), order=1)
        return np.clip(np.round(small), 0, 65535).astype(np.uint16)

    reference = thumb(data.moving)
    np.save(dest / "reference.npy", reference)
    np.save(dest / "psoct_reference.npy", thumb(data.fixed))
    meta = {"slice": slice_id, "experiment": source, "fixed_shape": list(data.fixed.shape),
            "moving_shape": list(data.moving.shape), "work_shape": list(flow.shape[1:]),
            "reference_shape": list(reference.shape),
            "note": "affine.npy and flow.npy map the fixed (PS-OCT) frame to the moving (2D LSFM) frame; see "
                    "zarr_3d_registration/zreg/transform.py"}
    with open(dest / "meta.json", "w") as f:
        json.dump(meta, f, indent=1)
    return dest


def registered_image(moving, pair, flow, out_shape, device):
    """The LSFM (original intensities) resampled onto the PS-OCT frame, with the same code that warps the Zarr.

    Parameters
    ----------
    moving : numpy.ndarray
        Full-resolution 2D LSFM.
    pair : dict
    flow : numpy.ndarray
    out_shape : tuple
        (rows, cols) of the output, e.g. half the PS-OCT size.
    device : torch.device

    Returns
    -------
    numpy.ndarray
        float32 image of ``out_shape``; 0 outside the LSFM.
    """
    grid = transform.build_sampling_grid(pair["theta"], flow, out_shape, device)
    pool = warp.prefilter_factor(moving.shape, out_shape)
    planes = warp.prefilter(torch.from_numpy(np.ascontiguousarray(moving, np.float32))[None].to(device), pool)
    return warp.warp_planes(planes, grid)[0].cpu().numpy()


def write_nrrd_like(path, image, reference_path):
    """Save a 2D image as NRRD on the grid of a reference NRRD, scaled to the image's size (same physical extent).

    Pixel centres at the corners stay in place (as in the resampling), so the spacing grows by (n - 1) / (m - 1).

    Parameters
    ----------
    path : pathlib.Path
    image : numpy.ndarray
        2D image.
    reference_path : str or pathlib.Path
        The PS-OCT NRRD whose space, origin and directions are used.
    """
    header = nrrd.read_header(str(reference_path))
    sizes = list(header["sizes"])
    keep = [i for i, s in enumerate(sizes) if s > 1]
    dirs = np.array(header["space directions"], float)
    for axis, new in zip(keep, image.shape):
        dirs[axis] *= (sizes[axis] - 1) / max(1, new - 1)
        sizes[axis] = new
    out = {k: v for k, v in header.items() if k in ("space", "space origin", "kinds", "space units")}
    out["space directions"] = dirs
    out["encoding"] = "gzip"
    nrrd.write(str(path), image.reshape(sizes), out)


def intensity_dtype(image):
    """uint16 if the LSFM holds whole numbers in the uint16 range (as camera images do), else float32."""
    if image.min() >= 0 and image.max() <= 65535 and np.all(np.mod(image[::17, ::17], 1) == 0):
        return np.uint16
    return np.float32


def apply_to_zarr(args, transforms_dir, slice_id, out_dir):
    """Apply the new 2D transform to every plane of the section's 3D LSFM Zarr, with apply_registration.py.

    Parameters
    ----------
    args : argparse.Namespace
        The app's options (``zarr``, ``zarr_level``, ``out_scale``, ``zarr_orientation``, ``device``, ``z_batch``,
        ``all_depth``, ``overwrite``, ``zarr_unregistered``).
    transforms_dir : pathlib.Path
        Folder holding the ``<slice>/`` transform written by ``write_transform``.
    slice_id : str
        Section number, e.g. ``"077"``.
    out_dir : str or pathlib.Path
        Where the registered Zarr and the check pictures go.

    Returns
    -------
    list of pathlib.Path
        The registered Zarr store, and the unregistered one with ``--zarr-unregistered``.

    Raises
    ------
    SystemExit
        If apply_registration.py fails.
    """
    import apply_registration

    zarr_path = Path(args.zarr).resolve()
    out_dir = Path(out_dir).resolve()   # before the chdir below, so relative paths stay right
    name = zarr_path.name.replace(".zarr", "")
    common = [str(zarr_path), "--slice", slice_id, "--transforms", str(transforms_dir.resolve()), "--level",
              str(args.zarr_level), "--out-scale", str(args.out_scale), "--orientation", args.zarr_orientation,
              "--device", args.device, "--z-batch", str(args.z_batch)]
    if args.all_depth:
        common.append("--all-depth")
    if args.overwrite:
        common.append("--overwrite")
    outputs = [out_dir / f"{name}_registered.zarr"]
    cwd = os.getcwd()
    os.chdir(out_dir)   # orientation_check.png and frame_check.png are written to the current folder
    try:
        code = apply_registration.main(common + ["--output", str(outputs[0])])
        if code == 0 and args.zarr_unregistered:
            outputs.append(out_dir / f"{name}_unregistered.zarr")
            code = apply_registration.main(common + ["--unregistered", "--output", str(outputs[1])])
    finally:
        os.chdir(cwd)
    if code:
        raise SystemExit(f"Applying the registration to {zarr_path} failed (exit code {code})")
    return outputs


def args_from_brainlife(path):
    """Command-line arguments from a BrainLife ``config.json`` (keys named like the options, e.g. ``psoct``,
    ``lsfm``, ``zarr``, ``psoct_landmarks``, ``zarr_level``; empty or missing keys are skipped)."""
    with open(path) as f:
        config = json.load(f)
    argv = []
    for key, value in config.items():
        if key.startswith("_") or value in (None, "", False):
            continue
        option = "--" + key.replace("_", "-")
        argv += [option] if value is True else [option, str(value)]
    return argv


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--brainlife-config", help="read the options below from a BrainLife config.json")
    p.add_argument("--psoct", help="PS-OCT slice (NRRD, TIFF, JPEG or PNG): the fixed image, whose frame the output is in")
    p.add_argument("--lsfm", help="2D LSFM slice (NRRD, TIFF, JPEG or PNG) of the same section: the moving image")
    p.add_argument("--psoct-spacing", type=float, default=1.0,
                   help="pixel size given to a PS-OCT image when it is converted to NRRD (default 1, as the study's)")
    p.add_argument("--lsfm-spacing", type=float, default=1.0,
                   help="pixel size given to an LSFM image when it is converted to NRRD (default 1)")
    p.add_argument("--zarr", help="the section's 3D LSFM Zarr: apply the registration to every plane (optional)")
    p.add_argument("--out", default="output", help="output folder")
    p.add_argument("--slice", help="section number (default: from the Zarr or LSFM file name)")
    p.add_argument("--psoct-landmarks", help="PS-OCT landmarks (.mrk.json), with --lsfm-landmarks: report the error")
    p.add_argument("--lsfm-landmarks", help="LSFM landmarks (.mrk.json) with the same labels")
    p.add_argument("--method", default="synthmorph", choices=METHODS,
                   help="deformable step: the pretrained SynthMorph network (default, the study's chosen model), "
                        "VoxelMorph trained on the pair, or pretrained anatomix features")
    p.add_argument("--model", default=str(MODEL_DIR),
                   help="VoxelMorph model folder from make_bundle.py (also the settings of orientation, affine, cerebellum)")
    p.add_argument("--anatomix-model", default=str(ANATOMIX_DIR), help="anatomix folder (weights and settings)")
    p.add_argument("--anatomix-config", help="anatomix settings (default: anatomix.json in --anatomix-model)")
    p.add_argument("--synthmorph-model", default=str(SYNTHMORPH_DIR), help="SynthMorph folder (weights and settings)")
    p.add_argument("--synthmorph-config", help="SynthMorph settings (default: synthmorph.json in --synthmorph-model)")
    p.add_argument("--synthmorph-python",
                   help="python of the SynthMorph TensorFlow environment (default: $SYNTHMORPH_PYTHON, then "
                        ".venv-synthmorph in the repository)")
    p.add_argument("--lsfm-orientation", default="auto",
                   help="'auto', or 'degrees,mirrored' to force how the LSFM is turned, e.g. 180,1")
    p.add_argument("--no-cerebellum", action="store_true", help="the section has no cerebellum to leave out")
    p.add_argument("--out-scale", type=float, default=0.5,
                   help="output size relative to the full PS-OCT frame, for the 2D image and the Zarr (default 0.5)")
    p.add_argument("--zarr-level", type=int, default=2, help="pyramid level of the Zarr to read (0 = full size)")
    p.add_argument("--zarr-orientation", default="auto",
                   help="how the Zarr planes are turned: 'auto' or 'transpose,flip_rows,flip_cols' (e.g. 0,1,0)")
    p.add_argument("--zarr-unregistered", action="store_true",
                   help="also write the Zarr only turned and resized, to compare with the registered one")
    p.add_argument("--all-depth", action="store_true", help="write every depth row of the Zarr, not only the tissue")
    p.add_argument("--z-batch", type=int, default=4, help="Zarr planes on the GPU at once (lower if memory runs out)")
    p.add_argument("--device", default="auto", help="auto, cpu, cuda or cuda:N")
    p.add_argument("--overwrite", action="store_true", help="replace existing Zarr outputs")
    args = p.parse_args(argv)
    if args.brainlife_config:
        given = [a for a in (argv if argv is not None else sys.argv[1:])]
        args = p.parse_args(args_from_brainlife(args.brainlife_config) + given)
    if not args.psoct or not args.lsfm:
        p.error("--psoct and --lsfm are required")
    if bool(args.psoct_landmarks) != bool(args.lsfm_landmarks):
        p.error("give both --psoct-landmarks and --lsfm-landmarks, or neither")
    return args


def main(argv=None):
    """Register the section and write the outputs; returns the exit code (0 = success)."""
    args = parse_args(argv)
    t_start = time.time()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    config, detector = load_model(args.model, cerebellum=not args.no_cerebellum)
    torch.set_num_threads(config.training.num_threads)
    device = warp.choose_device(args.device)
    slice_id = section_id(args)
    converted = convert_inputs(args, out)
    acfg = scfg = None
    if args.method == "synthmorph":
        path = Path(args.synthmorph_config) if args.synthmorph_config else Path(args.synthmorph_model) / "synthmorph.json"
        scfg = sm.SynthMorphConfig.from_json(path) if path.exists() else sm.SynthMorphConfig()
        sm.find_python(args.synthmorph_python)   # fail now, not after the affine, if the environment is missing
        description = (f"SynthMorph ({scfg.weights}, {scfg.long_side} px, {scfg.passes} pass) after the affine of "
                       f"{config.name}")
    elif args.method == "anatomix":
        path = Path(args.anatomix_config) if args.anatomix_config else Path(args.anatomix_model) / "anatomix.json"
        acfg = ax.AnatomixConfig.from_json(path) if path.exists() else ax.AnatomixConfig()
        description = f"anatomix ({acfg.variant}, {acfg.features}) after the affine of {config.name}"
    else:
        description = config.description
    print(f"Section {slice_id}, method {args.method}, settings from {args.model} ({description})", flush=True)

    landmarks = (args.psoct_landmarks, args.lsfm_landmarks) if args.psoct_landmarks else None
    data, pair, flow, extra = register(args.psoct, args.lsfm, config, detector, device,
                                       parse_orientation(args.lsfm_orientation), landmarks, slice_id,
                                       method=args.method, anatomix_config=acfg, anatomix_dir=args.anatomix_model,
                                       synthmorph_config=scfg, synthmorph_dir=args.synthmorph_model,
                                       synthmorph_python=args.synthmorph_python)

    qc_dir = out / "registration"
    qc_dir.mkdir(exist_ok=True)
    rows, details = evaluate_pair(data, pair, flow)
    _write_slice_outputs(qc_dir, data, pair, flow, rows, details)
    if args.method == "anatomix":
        ax.plot_features(extra, pair, qc_dir / "fig_anatomix_features.png")
    elif args.method == "voxelmorph":
        torch.save(extra.state_dict(), qc_dir / "voxelmorph.pt")
    transforms_dir = out / "transforms"
    write_transform(transforms_dir, data, pair, flow, slice_id, f"brainlife_app {args.method} ({description})")

    out_shape = transform.default_out_shape({"fixed_shape": data.fixed.shape}, args.out_scale)
    image = registered_image(data.moving, pair, flow, out_shape, device)
    dtype = intensity_dtype(data.moving)
    image = np.clip(np.round(image), 0, 65535).astype(dtype) if dtype == np.uint16 else image.astype(dtype)
    write_nrrd_like(out / "registered_lsfm.nrrd", image, args.psoct)
    print(f"Registered LSFM on the PS-OCT grid: {out / 'registered_lsfm.nrrd'} {image.shape}", flush=True)

    zarr_outputs = apply_to_zarr(args, transforms_dir, slice_id, out) if args.zarr else []

    after = next(r for r in rows if r["stage"] == "After")
    settings = {"preprocessing": asdict(config.preprocessing)}
    if acfg:
        settings["anatomix"] = acfg.to_dict()
    elif scfg:
        settings["synthmorph"] = scfg.to_dict()
    else:
        settings["training"] = asdict(config.training)
    summary = {"section": slice_id, "method": args.method, "inputs": {k: getattr(args, k) for k in ("psoct", "lsfm", "zarr", "psoct_landmarks",
                                                                             "lsfm_landmarks")},
               "converted_from": converted,
               "orientation": {"rotation_deg": pair["orientation"][0], "mirrored": bool(pair["orientation"][1]),
                               "margin": pair["orientation_margin"]},
               "cerebellum_excluded_fraction": float(pair["exclude"].mean()),
               "metrics": rows, "device": str(device), "minutes": (time.time() - t_start) / 60,
               "outputs": {"registered_lsfm": "registered_lsfm.nrrd", "transform": f"transforms/{slice_id}",
                           "figures": "registration", "zarr": [p.name for p in zarr_outputs]},
               "settings": settings}
    with open(out / "summary.json", "w") as f:
        json.dump(summary, f, indent=1, default=float)
    tre = f", landmark error {after['tre_mean']:.1f} px" if "tre_mean" in after else ""
    affine_nmi = next(r["nmi"] for r in rows if r["stage"] == "Affine")
    print(f"\nDone ({args.method}) in {summary['minutes']:.1f} min: mask Dice {after['mask_dice']:.3f}, NMI "
          f"{affine_nmi:.3f} -> {after['nmi']:.3f}, folding {after['folding_pct']:.3f}%{tre}. Results in {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
