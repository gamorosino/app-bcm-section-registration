"""Running experiments end to end.

``run_experiment`` registers every slice of an experiment and writes, per slice, ``results/<name>/<slice>/``
(``metrics.json``, ``tre.csv``, ``affine.npy``, ``flow.npy``, ``excluded_region.npy``, figures) plus
``results/<name>/summary.csv``. Trained weights go to ``models/<name>/<slice>.pt``; when that file already exists it
is loaded instead of training, so results can be reproduced in seconds.
"""
import csv
import json
import os
import time
import traceback
from dataclasses import asdict

import numpy as np
import torch
from scipy.ndimage import zoom

from . import visualization as viz
from .cerebellum import CerebellumDetector
from .config import REPO_ROOT
from .data_io import list_scenes, load_slice, read_tear_mask
from .evaluation import evaluate_pair, warp_field
from .affine import affine_warp
from .masks import adaptive_tissue_mask
from .preprocessing import normalize_tissue
from .registration import prepare_pair, train_voxelmorph

SUMMARY_COLUMNS = ["slice", "stage", "tre_mean", "tre_median", "tre_rms", "tre_max", "tre_mean_without_excluded",
                   "n_landmarks", "n_landmarks_excluded", "seg_dice", "seg_dice_without_excluded", "hd95_seg",
                   "hd95_seg_without_excluded", "seg_source", "mask_dice", "correlation", "nmi", "folding_pct"]


def register_slice(slice_id, scene_path, config, detector, device, use_saved_weights=True):
    """Register one slice pair and write its results.

    Parameters
    ----------
    slice_id : str
        Three-digit slice number.
    scene_path : str
        The slice's scene (.mrb).
    config : ExperimentConfig
    detector : CerebellumDetector
    device : torch.device
    use_saved_weights : bool
        Load ``models/<name>/<slice>.pt`` if it exists instead of training.

    Returns
    -------
    list of dict
        Metrics rows (Before, Affine, After), also saved as ``metrics.json``.
    """
    out_dir = config.paths.resolve("results_dir") / config.name / slice_id
    out_dir.mkdir(parents=True, exist_ok=True)
    ev = config.evaluation
    data = load_slice(slice_id, scene_path, config.paths.resolve("seg_dir"), ev.seg_files, ev.use_manual_segmentations)
    if data.seg_source == "not used" and ev.auto_segmentation_for_dice:
        ws = tuple(int(round(s * min(1.0, config.training.max_dim / max(data.fixed.shape)))) for s in data.fixed.shape)
        tile = config.preprocessing.adaptive_tile
        data.segmentations = {key: adaptive_tissue_mask(zoom(image, np.divide(ws, image.shape), order=1), tile)
                              for key, image in (("fixed", data.fixed), ("moving", data.moving))}
        data.seg_source = "automated"
    print(f"  PS-OCT {data.fixed.shape}, LSFM {data.moving.shape}, {len(data.fixed_landmarks)} landmarks, "
          f"segmentation: {data.seg_source}")

    pair = prepare_pair(data.fixed, data.moving, config, detector, config.affine.lsfm_orientation.get(slice_id))
    rotation, flip = pair["orientation"]
    print(f"  LSFM orientation: rotated {rotation}{', mirrored' if flip else ''} | cerebellum excluded: "
          f"{pair['exclude'].mean():.1%} of the image | affine mask Dice {pair['affine_overlap']:.3f}")
    if pair["orientation_margin"] < config.affine.orientation_warn_margin:
        print(f"  WARNING: orientation choice is close (margin {pair['orientation_margin']:.4f}); check "
              f"fig_overlay.png and set affine.lsfm_orientation if it is wrong")

    if slice_id in config.tear_masks:   # torn or missing tissue, left out of the VoxelMorph loss
        tear = read_tear_mask(REPO_ROOT / config.tear_masks[slice_id], data.fixed.shape)
        pair["tear"] = zoom(tear.astype(np.float32), np.divide(pair["work_shape"], tear.shape), order=1) > 0.5
        print(f"  tear mask: {pair['tear'].mean():.1%} of the image left out of the VoxelMorph loss")

    pre = config.preprocessing
    use_masks = pre.tissue_segmentation and config.training.mask_weight > 0
    weights_path = config.paths.resolve("models_dir") / config.name / f"{slice_id}.pt"
    flow, model = train_voxelmorph(pair, config.training, use_masks, device,
                                   weights_path if use_saved_weights else None)
    weights_path.parent.mkdir(parents=True, exist_ok=True)
    if not weights_path.exists() or not use_saved_weights:
        torch.save(model.state_dict(), weights_path)

    rows, details = evaluate_pair(data, pair, flow)
    _write_slice_outputs(out_dir, data, pair, flow, rows, details)
    if ev.save_full_res:
        save_full_res(out_dir / "moved.nii.gz", data, pair, flow)
    return rows


def _write_slice_outputs(out_dir, data, pair, flow, rows, details):
    """Save the arrays, metrics, per-landmark errors and figures of one slice.

    Parameters
    ----------
    out_dir : pathlib.Path
        The slice's results folder (exists).
    data : SliceData
        The loaded slice (images, landmarks, segmentations).
    pair : dict
        From ``prepare_pair`` (affine ``theta``, excluded region, masks).
    flow : numpy.ndarray
        (2, rows, cols) deformation field, working-grid pixels.
    rows : list of dict
        Metrics per stage, from ``evaluate_pair``.
    details : dict
        Images, masks, segmentations and landmark errors per stage, from ``evaluate_pair``.

    Returns
    -------
    None
        Writes ``affine.npy``, ``flow.npy``, ``excluded_region.npy``, ``metrics.json``, ``fig_exclusion.png`` and
        ``fig_overlay.png``; with landmarks also ``tre.csv`` and ``fig_tre.png``; with segmentations ``fig_dice.png``.
    """
    np.save(out_dir / "affine.npy", pair["theta"])            # fixed -> moving, normalized coordinates
    np.save(out_dir / "flow.npy", flow)                       # (2, rows, cols), working voxels
    np.save(out_dir / "excluded_region.npy", pair["exclude"])
    with open(out_dir / "metrics.json", "w") as f:
        json.dump(rows, f, indent=1, default=float)
    viz.plot_exclusion(pair, out_dir / "fig_exclusion.png")
    viz.plot_stage_overlays(pair, details, out_dir / "fig_overlay.png")
    lm = details["landmarks"]
    if lm is not None:
        with open(out_dir / "tre.csv", "w") as f:
            f.write("landmark,in_excluded_region,tre_before,tre_affine,tre_after\n")
            for i, (k, e) in enumerate(zip(lm["labels"], lm["in_excluded"])):
                f.write(f"{k},{int(e)},{lm['errors']['Before'][i]:.3f},{lm['errors']['Affine'][i]:.3f},"
                        f"{lm['errors']['After'][i]:.3f}\n")
        viz.plot_landmarks(data, details, out_dir / "fig_tre.png")
    if details["segmentations"] is not None:
        viz.plot_segmentations(pair, details, rows, out_dir / "fig_dice.png")


def save_full_res(path, data, pair, flow):
    """Save the full-resolution moved LSFM on the PS-OCT grid as NIfTI (for Slicer). Needs several GB of memory.

    Parameters
    ----------
    path : str or pathlib.Path
        Output .nii.gz file.
    data : SliceData
    pair : dict
    flow : numpy.ndarray
    """
    import nibabel as nib
    moving_m = zoom(pair["moving_m"].astype(np.float32), np.divide(data.moving.shape, pair["moving_m"].shape),
                    order=1) > 0.5
    moving = normalize_tissue(np.log1p(np.maximum(data.moving, 0)), moving_m)
    moving = affine_warp(zoom(moving, np.divide(data.fixed.shape, moving.shape), order=1), pair["theta"])
    f = (np.array(data.fixed.shape, float) - 1) / (np.array(pair["work_shape"], float) - 1)
    flow_full = np.stack([zoom(flow[d], [t / s for t, s in zip(data.fixed.shape, flow.shape[1:])], order=1) * f[d]
                          for d in range(2)])
    moved = warp_field(moving, flow_full.astype(np.float32))
    geom = data.fixed_geom
    affine = np.eye(4)
    affine[:3, :3] = geom["dirs"].T
    affine[:3, 3] = geom["origin"]
    affine = np.diag([-1, -1, 1, 1]) @ np.diag(list(geom["sign"]) + [1]) @ affine   # LPS -> RAS for NIfTI
    nib.save(nib.Nifti1Image(moved.reshape(geom["shape3d"]).astype(np.float32), affine), str(path))


def run_experiment(config, slices=None, use_saved_weights=True):
    """Register every slice of an experiment and write the summary.

    Parameters
    ----------
    config : ExperimentConfig
    slices : list of str or None
        Override ``config.slices``; None uses the config (and None there means every scene).
    use_saved_weights : bool
        Load saved weights where they exist instead of training.

    Returns
    -------
    rows : list of dict
        Metrics rows of every slice and stage.
    failed : dict
        ``{slice id: error}`` for slices that failed (the others still run).
    """
    torch.set_num_threads(config.training.num_threads)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    scenes = list_scenes(config.paths.resolve("scene_dir"))
    wanted = slices or config.slices or list(scenes)
    missing = [s for s in wanted if s not in scenes]
    if missing:
        raise FileNotFoundError(f"No scene for slices {missing} in {config.paths.resolve('scene_dir')}")
    out_dir = config.paths.resolve("results_dir") / config.name
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "config.json", "w") as f:
        json.dump(asdict(config), f, indent=1)   # every setting, including defaults, for the record

    detector = CerebellumDetector.from_scenes(scenes, config.cerebellum, config.affine, config.training.max_dim)
    rows, failed = [], {}
    for slice_id in wanted:
        print(f"\n===== {config.name}: slice {slice_id} =====", flush=True)
        t0 = time.time()
        try:
            rows += register_slice(slice_id, scenes[slice_id], config, detector, device, use_saved_weights)
            print(f"  done in {time.time() - t0:.0f}s", flush=True)
        except Exception as e:   # one failing slice should not stop the others
            failed[slice_id] = repr(e)
            traceback.print_exc()
    write_summary(out_dir)
    print(f"\nFailed: {failed or 'none'} | results in {out_dir}")
    return rows, failed


def write_summary(out_dir):
    """Write ``summary.csv`` (one row per slice and stage) and ``fig_summary_tre.png`` for an experiment.

    The summary covers every slice with results in the folder, not only the slices of the latest run, so running a
    single slice again does not drop the others.

    Parameters
    ----------
    out_dir : pathlib.Path
        Experiment results folder (``results/<name>/``), with one ``<slice>/metrics.json`` per slice.

    Returns
    -------
    list of dict
        All rows written.
    """
    rows = []
    for metrics in sorted(out_dir.glob("*/metrics.json")):
        with open(metrics) as f:
            rows += json.load(f)
    with open(out_dir / "summary.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(SUMMARY_COLUMNS)
        for r in rows:
            writer.writerow([_format(r.get(c)) for c in SUMMARY_COLUMNS])
    if rows:
        viz.plot_tre_by_slice(rows, out_dir / "fig_summary_tre.png")
    return rows


def _format(value):
    """CSV cell text: blank for missing/NaN, 4 decimals for floats, str otherwise."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return ""
    return f"{value:.4f}" if isinstance(value, (float, np.floating)) else str(value)


def read_summary(path):
    """Read a ``summary.csv`` back as a list of dicts (numbers as floats, blanks as NaN).

    Parameters
    ----------
    path : str or pathlib.Path

    Returns
    -------
    list of dict
    """
    rows = []
    with open(path) as f:
        for r in csv.DictReader(f):
            rows.append({k: (float(v) if v and k not in ("slice", "stage", "seg_source") else
                             (v if k in ("slice", "stage", "seg_source") else np.nan)) for k, v in r.items()})
    return rows


def compare_experiments(experiments, results_root, slices=None):
    """One row per experiment: means over its slices after VoxelMorph (and the shared affine stage for reference).

    Parameters
    ----------
    experiments : dict
        ``{display name: experiment name}``.
    results_root : str or pathlib.Path
    slices : list of str or None
        Average over these slices only (e.g. to compare experiments run on different sets of slices); None uses all.

    Returns
    -------
    list of dict
        ``experiment``, ``slices``, ``tre_mean_affine``, ``tre_mean_after``, ``tre_median_after``, ``seg_dice_after``,
        ``hd95_seg_affine``, ``hd95_seg_after``, ``hd95_seg_without_excluded_after`` (NaN for results made before HD95
        was added), ``seg_source``,
        ``mask_dice_after``, ``folding_pct_after``; experiments without results are skipped.
    """
    table = []
    for title, name in experiments.items():
        path = os.path.join(str(results_root), name, "summary.csv")
        if not os.path.exists(path):
            continue
        rows = [r for r in read_summary(path) if slices is None or r["slice"] in slices]
        after = [r for r in rows if r["stage"] == "After"]
        affine = [r for r in rows if r["stage"] == "Affine"]
        table.append({"experiment": title, "slices": " ".join(sorted(r["slice"] for r in after)),
                      "tre_mean_affine": np.nanmean([r["tre_mean"] for r in affine]),
                      "tre_mean_after": np.nanmean([r["tre_mean"] for r in after]),
                      "tre_median_after": np.nanmean([r["tre_median"] for r in after]),
                      "seg_dice_after": np.nanmean([r["seg_dice"] for r in after]),
                      "hd95_seg_affine": np.nanmean([r.get("hd95_seg", np.nan) for r in affine]),
                      "hd95_seg_after": np.nanmean([r.get("hd95_seg", np.nan) for r in after]),
                      "hd95_seg_without_excluded_after": np.nanmean([r.get("hd95_seg_without_excluded", np.nan)
                                                                     for r in after]),
                      "seg_source": ",".join(sorted({r["seg_source"] for r in after})),
                      "mask_dice_after": np.nanmean([r["mask_dice"] for r in after]),
                      "folding_pct_after": np.nanmean([r["folding_pct"] for r in after])})
    return table


def per_slice_table(experiments, results_root, stage="After", rows=None):
    """One row per slice and experiment at one stage, for comparing experiments slice by slice.

    Parameters
    ----------
    experiments : dict
        ``{display name: experiment name}``.
    results_root : str or pathlib.Path
    stage : str
        ``"Before"``, ``"Affine"`` or ``"After"``.
    rows : list of tuple or None
        ``(row label, slice id, {display name: experiment name})`` per row (e.g. ``config.TEAR_ROWS``), to compare
        the same slice across experiment variants; the row label then goes in the ``slice`` column. None: every
        slice of every experiment in ``experiments``.

    Returns
    -------
    list of dict
        ``slice``, ``experiment``, ``tre_mean``, ``tre_median``, ``seg_dice``, ``hd95_seg``,
        ``hd95_seg_without_excluded``, ``seg_source``, ``mask_dice``, ``folding_pct``; sorted by slice, experiments in the given order. Experiments without results
        are skipped.
    """
    columns = ["tre_mean", "tre_median", "seg_dice", "hd95_seg", "hd95_seg_without_excluded", "seg_source",
               "mask_dice", "folding_pct"]
    if rows is None:
        rows = [(None, None, experiments)]   # every slice
    table = []
    for label, slice_id, row_experiments in rows:
        for title, name in row_experiments.items():
            path = os.path.join(str(results_root), name, "summary.csv")
            if not os.path.exists(path):
                continue
            for r in read_summary(path):
                if r["stage"] == stage and slice_id in (None, r["slice"]):
                    table.append({"slice": label or r["slice"], "experiment": title,
                                  **{c: r.get(c, np.nan) for c in columns}})
    return sorted(table, key=lambda r: r["slice"])   # sort is stable, so experiments keep their order


def write_table(table, path):
    """Write a list of dicts as CSV (numbers with 4 decimals).

    Parameters
    ----------
    table : list of dict
    path : str or pathlib.Path
    """
    if not table:
        return
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(list(table[0]))
        for r in table:
            writer.writerow([_format(v) for v in r.values()])
