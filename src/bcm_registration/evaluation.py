"""Evaluation of a registered pair at three stages: before (LSFM only stretched onto the PS-OCT frame), after the
affine, and after VoxelMorph.

Metrics: landmark TRE (target registration error, the main measure; landmarks are never used for fitting), Dice and
95% Hausdorff distance of manual (or automated) segmentations, Dice of the automatic tissue masks (also in the training
loss, so optimistic), image correlation, normalized mutual information (NMI: how consistently one modality's intensity
predicts the other's inside the PS-OCT tissue; no overlap and not optimized by any method) and the share of folding.
"""
import numpy as np
import torch
from scipy.ndimage import binary_erosion, distance_transform_edt, map_coordinates, zoom

from ._vxm import vxm
from .affine import affine_points, affine_warp

STAGES = ("Before", "Affine", "After")


def warp_field(image, flow):
    """Warp an image with a displacement field (VoxelMorph's spatial transformer, bilinear).

    Parameters
    ----------
    image : numpy.ndarray
        2D array (bool masks are converted to float).
    flow : numpy.ndarray
        (2, rows, cols) displacement in pixels of the same grid.

    Returns
    -------
    numpy.ndarray
        Warped float32 image.
    """
    transformer = vxm.layers.SpatialTransformer(image.shape)
    with torch.no_grad():
        return transformer(torch.from_numpy(np.ascontiguousarray(image, dtype=np.float32))[None, None],
                           torch.from_numpy(np.asarray(flow, dtype=np.float32))[None]).numpy()[0, 0]


def jacobian_determinant(flow):
    """Jacobian determinant of x + flow(x) by central differences.

    Parameters
    ----------
    flow : numpy.ndarray
        (2, rows, cols) displacement.

    Returns
    -------
    numpy.ndarray
        (rows, cols); values <= 0 mean folding.
    """
    grads = [np.gradient(flow[i]) for i in range(2)]
    return (1 + grads[0][0]) * (1 + grads[1][1]) - grads[0][1] * grads[1][0]


def hausdorff_95(a, b, spacing=(1.0, 1.0)):
    """95% Hausdorff distance between the outlines of two masks (symmetric).

    For each outline pixel of one mask, the distance to the nearest outline pixel of the other is taken; the result is
    the larger of the two directions' 95th percentiles. Unlike the maximum (the plain Hausdorff distance), it is not
    set by a few stray pixels.

    Parameters
    ----------
    a, b : numpy.ndarray
        Boolean masks on the same grid.
    spacing : sequence of float
        Pixel size per axis, in the unit the distance is reported in.

    Returns
    -------
    float
        Distance in the units of ``spacing``; NaN if either mask is empty.
    """
    if not a.any() or not b.any():
        return np.nan
    edge_a, edge_b = a & ~binary_erosion(a), b & ~binary_erosion(b)
    to_b = distance_transform_edt(~edge_b, sampling=spacing)[edge_a]
    to_a = distance_transform_edt(~edge_a, sampling=spacing)[edge_b]
    return float(max(np.percentile(to_b, 95), np.percentile(to_a, 95)))


def normalized_mutual_information(fixed, moving, mask, fixed_range, moving_range, bins=64):
    """Normalized mutual information (Studholme et al., 1999) of two images inside a mask.

    NMI = (H(fixed) + H(moving)) / H(fixed, moving), from a joint intensity histogram. It measures how well one image's
    intensity predicts the other's at the same place, so it suits two modalities with different contrasts: 1 means no
    relationship, 2 means one image determines the other. Higher is better. It uses no tissue overlap and none of the
    three registration methods optimizes it.

    Parameters
    ----------
    fixed, moving : numpy.ndarray
        Images on the same grid.
    mask : numpy.ndarray of bool
        Pixels to use (the fixed tissue, without the excluded region, so that the background does not dominate).
    fixed_range, moving_range : tuple of float
        Intensity range of the bins, the same at every stage so that stages can be compared (values outside are
        clipped).
    bins : int

    Returns
    -------
    float
        NaN if the mask is empty.
    """
    if not mask.any():
        return float("nan")
    a = np.clip(fixed[mask], *fixed_range)
    b = np.clip(moving[mask], *moving_range)
    joint, _, _ = np.histogram2d(a, b, bins=bins, range=(fixed_range, moving_range))
    p = joint / joint.sum()

    def entropy(q):
        q = q[q > 0]
        return float(-np.sum(q * np.log(q)))

    return (entropy(p.sum(1)) + entropy(p.sum(0))) / entropy(p)


def intensity_range(image, low=0.5, high=99.5):
    """Percentile range of an image, for the NMI bins (robust to a few very bright or dark pixels).

    Parameters
    ----------
    image : numpy.ndarray
    low, high : float
        Lower and upper percentiles.

    Returns
    -------
    tuple of float
        (low value, high value); the high value is nudged above the low one if the image is flat.
    """
    lo, hi = np.percentile(image, [low, high])
    return float(lo), float(hi if hi > lo else lo + 1e-6)


def stages(moving_array, pair, flow, is_mask=False):
    """A moving-image array at the three stages, on the fixed working grid.

    Parameters
    ----------
    moving_array : numpy.ndarray
        Array on the moving image's grid (any resolution if ``is_mask``, else the working grid).
    pair : dict
        From ``registration.prepare_pair``.
    flow : numpy.ndarray
        VoxelMorph displacement.
    is_mask : bool
        Resample as a boolean mask.

    Returns
    -------
    dict
        ``{"Before": ..., "Affine": ..., "After": ...}``.
    """
    if is_mask:
        before = zoom(moving_array.astype(np.float32), np.divide(pair["work_shape"], moving_array.shape), order=1) > 0.5
        affine = affine_warp(before, pair["theta"]) > 0.5
        after = warp_field(affine, flow) > 0.5
    else:
        before = moving_array
        affine = affine_warp(before, pair["theta"])
        after = warp_field(affine, flow)
    return {"Before": before, "Affine": affine, "After": after}


def landmark_errors(slice_data, pair, flow):
    """TRE: each PS-OCT landmark mapped into the LSFM, compared with its matching LSFM landmark.

    Parameters
    ----------
    slice_data : SliceData
    pair : dict
    flow : numpy.ndarray

    Returns
    -------
    dict or None
        ``labels``; ``fixed_points`` (working voxels) and ``moving_points`` (full-resolution LSFM voxels);
        ``mapped`` and ``errors`` per stage (errors in full-resolution LSFM pixels); ``in_excluded`` (landmarks
        inside the cerebellum region). None if the slice has no landmark pairs.
    """
    fixed_lm, moving_lm = slice_data.fixed_landmarks, slice_data.moving_landmarks
    labels = sorted(set(fixed_lm) & set(moving_lm), key=lambda k: (not k.isdigit(), int(k) if k.isdigit() else k))
    if not labels:
        return None
    ws, theta = pair["work_shape"], pair["theta"]
    # voxel scale factors between grids (corner-aligned, as scipy.ndimage.zoom resamples)
    to_work = (np.array(ws, float) - 1) / (np.array(slice_data.fixed.shape, float) - 1)
    to_moving = (np.array(slice_data.moving.shape, float) - 1) / (np.array(ws, float) - 1)
    fixed_pts = np.array([fixed_lm[k] for k in labels]) * to_work
    moving_pts = np.array([moving_lm[k] for k in labels])
    disp = np.stack([map_coordinates(flow[d], fixed_pts.T, order=1) for d in range(2)], axis=1)
    mapped = {"Before": fixed_pts * to_moving,
              "Affine": affine_points(fixed_pts, theta, ws) * to_moving,
              "After": affine_points(fixed_pts + disp, theta, ws) * to_moving}
    rc = np.clip(np.round(fixed_pts).astype(int), 0, np.array(ws) - 1)
    return {"labels": labels, "fixed_points": fixed_pts, "moving_points": moving_pts, "mapped": mapped,
            "errors": {s: np.linalg.norm(mapped[s] - moving_pts, axis=1) for s in STAGES},
            "in_excluded": pair["exclude"][rc[:, 0], rc[:, 1]]}


def evaluate_pair(slice_data, pair, flow):
    """All metrics for one registered slice.

    Parameters
    ----------
    slice_data : SliceData
    pair : dict
        From ``registration.prepare_pair``.
    flow : numpy.ndarray
        VoxelMorph displacement.

    Returns
    -------
    rows : list of dict
        One row per stage with ``slice``, ``stage``, ``correlation``, ``nmi``, ``mask_dice``; ``tre_*`` and
        ``n_landmarks*`` if there are landmarks; ``seg_dice*``, ``hd95_seg*`` (full-resolution PS-OCT pixels) and
        ``seg_source`` if there are segmentations; ``folding_pct`` (After).
    details : dict
        ``images``, ``masks`` and ``segmentations`` per stage, ``fixed_segmentation`` and ``landmarks`` (from
        ``landmark_errors``), for figures and per-landmark files.
    """
    ws = pair["work_shape"]
    rows = {s: {"slice": slice_data.slice_id, "stage": s, "seg_source": slice_data.seg_source} for s in STAGES}

    images = stages(pair["moving_w"], pair, flow)
    masks = stages(pair["moving_m"], pair, flow, is_mask=True)
    fit_mask = pair["fixed_m"] & ~pair["exclude"]
    fixed_range, moving_range = intensity_range(pair["fixed_w"]), intensity_range(pair["moving_w"])
    for s in STAGES:
        rows[s]["correlation"] = float(np.corrcoef(pair["fixed_w"].ravel(), images[s].ravel())[0, 1])   # Pearson
        rows[s]["nmi"] = normalized_mutual_information(pair["fixed_w"], images[s], fit_mask,
                                                       fixed_range, moving_range)
        rows[s]["mask_dice"] = float(2 * np.logical_and(fit_mask, masks[s]).sum()
                                     / (fit_mask.sum() + masks[s].sum() + 1e-8))
    rows["After"]["folding_pct"] = 100 * float(np.mean(jacobian_determinant(flow) <= 0))

    seg_stages, fixed_seg = None, None
    segs = slice_data.segmentations
    if "fixed" in segs and "moving" in segs:
        fixed_seg = zoom(segs["fixed"].astype(np.float32), np.divide(ws, segs["fixed"].shape), order=1) > 0.5
        seg_stages = stages(segs["moving"], pair, flow, is_mask=True)
        keep = ~pair["exclude"]
        # HD95 is measured on the working grid and reported in full-resolution PS-OCT pixels
        spacing = (np.array(slice_data.fixed.shape, float) - 1) / (np.array(ws, float) - 1)
        for s in STAGES:
            for suffix, a, b in (("", fixed_seg, seg_stages[s]),
                                 ("_without_excluded", fixed_seg & keep, seg_stages[s] & keep)):
                rows[s]["seg_dice" + suffix] = float(2 * np.logical_and(a, b).sum() / (a.sum() + b.sum() + 1e-8))
                rows[s]["hd95_seg" + suffix] = hausdorff_95(a, b, spacing)

    landmarks = landmark_errors(slice_data, pair, flow)
    if landmarks is not None:
        keep = ~landmarks["in_excluded"]
        for s in STAGES:
            t = landmarks["errors"][s]
            rows[s].update(tre_mean=t.mean(), tre_median=np.median(t), tre_rms=np.sqrt((t ** 2).mean()),
                           tre_max=t.max(), tre_min=t.min(),
                           tre_mean_without_excluded=t[keep].mean() if keep.any() else np.nan,
                           n_landmarks=len(t), n_landmarks_excluded=int((~keep).sum()))
    details = {"images": images, "masks": masks, "segmentations": seg_stages, "fixed_segmentation": fixed_seg,
               "landmarks": landmarks}
    return list(rows.values()), details
