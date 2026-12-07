"""Intensity preprocessing.

``prepare_for_voxelmorph`` applies the preprocessing under test (clipping, log transform, adaptive thresholding,
normalization, tissue segmentation) as set in a ``PreprocessingConfig``. ``normalize_tissue`` makes the shared
reference images used for the affine, the cerebellum, the evaluation and the figures in every experiment.
"""
import numpy as np

from .masks import adaptive_tissue_mask, tissue_mask


def normalize_tissue(image, mask):
    """Scale to [0, 1] using the 0.5th-99.5th percentiles of the tissue, and set the background to 0.

    Parameters
    ----------
    image : numpy.ndarray
    mask : numpy.ndarray
        Boolean tissue mask.

    Returns
    -------
    numpy.ndarray
        float32 image in [0, 1].
    """
    lo, hi = np.percentile(image[mask], [0.5, 99.5])
    return (np.clip((image - lo) / (hi - lo + 1e-8), 0, 1) * mask).astype(np.float32)


def clip_intensity(image, enabled=True, percentile_range=(1, 99)):
    """Percentile intensity clipping (Sophia's ``clip_intensity``).

    Ported from ``voxelmorph_preprocessing_experiments/intensity_clipping/``. Percentiles are computed over the positive
    pixels only (these scans use 0 as background); the image is clipped to that range and rescaled to [0, 1].

    Parameters
    ----------
    image : numpy.ndarray
    enabled : bool
        If False, the image is returned unchanged (as float32).
    percentile_range : tuple
        (low, high) percentiles, with 0 <= low < high <= 100.

    Returns
    -------
    numpy.ndarray
        float32 image in [0, 1].
    """
    image = np.asarray(image, dtype=np.float32)
    if not enabled:
        return image
    lo_pct, hi_pct = percentile_range
    if not (0 <= lo_pct < hi_pct <= 100):
        raise ValueError(f"percentile_range must satisfy 0 <= lo < hi <= 100, got {percentile_range}")
    positive = image[image > 0]
    if positive.size == 0:
        return np.zeros_like(image)
    lo, hi = np.percentile(positive, [lo_pct, hi_pct])
    if hi <= lo:
        return np.zeros_like(image)
    return np.clip((image - lo) / (hi - lo), 0, 1)


def normalize_with_roi(data):
    """Z-score normalization from a central region (Raisha's ``normalize_with_roi``).

    Ported from ``voxelmorph_preprocessing_experiments/normalization/``. The mean and standard deviation of the central
    third of the image (rows and columns from 1/3 to 2/3) are used to standardize the whole image, since the LSFM
    background is not zero.

    Parameters
    ----------
    data : numpy.ndarray
        2D image.

    Returns
    -------
    normalized : numpy.ndarray
        ``(data - mean) / std``.
    mean, std : float
        Statistics of the central region.
    box : tuple
        (r0, r1, c0, c1) of the central region.
    """
    h, w = data.shape
    r0, r1 = h // 3, 2 * h // 3
    c0, c1 = w // 3, 2 * w // 3
    roi = data[r0:r1, c0:c1]
    values = roi[np.isfinite(roi)]
    mean = values.mean(dtype=np.float64)
    std = values.std(dtype=np.float64)
    if std <= 0 or not np.isfinite(std):
        raise ValueError("Invalid ROI standard deviation")
    normalized = (data - mean) / std
    return normalized, mean, std, (r0, r1, c0, c1)


def adaptive_threshold(img, enabled=True, block_size=51, C=2, method="gaussian", output="masked"):
    """Local adaptive thresholding with OpenCV (Aryun's ``adaptive_threshold``).

    Ported from ``voxelmorph_preprocessing_experiments/adaptive_thresholding/``. The positive pixels are scaled to 8
    bits (1st-99th percentile), ``cv2.adaptiveThreshold`` marks pixels above their local (Gaussian- or mean-weighted)
    threshold minus ``C``, and zero-valued background is never marked as tissue.

    Parameters
    ----------
    img : numpy.ndarray
        2D image.
    enabled : bool
        If False, the image is returned unchanged (as float32).
    block_size : int
        Odd local neighborhood size (pixels), > 1.
    C : float
        Constant subtracted from the local threshold.
    method : str
        ``"gaussian"`` or ``"mean"``.
    output : str
        ``"mask"`` for a 0/1 mask, ``"masked"`` for the original intensities inside the mask and 0 elsewhere.

    Returns
    -------
    numpy.ndarray
        float32 array of the same shape.
    """
    import cv2   # only needed for this method

    arr = np.asarray(img, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"adaptive_threshold expects a 2D image, got shape {arr.shape}")
    if not enabled:
        return arr.copy()
    if not isinstance(block_size, (int, np.integer)) or block_size <= 1 or block_size % 2 == 0:
        raise ValueError(f"block_size must be an odd integer > 1, got {block_size}")
    if method not in {"mean", "gaussian"}:
        raise ValueError("method must be 'mean' or 'gaussian'")
    if output not in {"mask", "masked"}:
        raise ValueError("output must be 'mask' or 'masked'")
    if not np.isfinite(arr).all():
        raise ValueError("img contains NaN or infinite values")
    positive = arr[arr > 0]
    if positive.size == 0:
        return np.zeros_like(arr, dtype=np.float32)
    lo, hi = np.percentile(positive, [1, 99])
    if hi <= lo:
        return np.zeros_like(arr, dtype=np.float32)
    img8 = np.round(np.clip((arr - lo) / (hi - lo), 0, 1) * 255).astype(np.uint8)
    adaptive_method = cv2.ADAPTIVE_THRESH_MEAN_C if method == "mean" else cv2.ADAPTIVE_THRESH_GAUSSIAN_C
    binary = cv2.adaptiveThreshold(img8, maxValue=1, adaptiveMethod=adaptive_method, thresholdType=cv2.THRESH_BINARY,
                                   blockSize=int(block_size), C=float(C))
    mask = (binary > 0) & (arr > 0)
    if output == "mask":
        return mask.astype(np.float32)
    return np.where(mask, arr, 0).astype(np.float32)


def prepare_for_voxelmorph(image, is_moving, config):
    """Apply the preprocessing under test to one image.

    Steps, in order: tissue mask (if tissue segmentation or adaptive thresholding is on; Aryun's method also sets the
    background to 0 right away), intensity clipping, log transform (LSFM only), then normalization (or min-max scaling
    to [0, 1]) with the background set to 0 (or to the darkest tissue value after a z-score) where there is a mask.
    Masks are made from the original intensities, since after a log transform the dim background is too close to
    tissue to threshold.

    Parameters
    ----------
    image : numpy.ndarray
        2D image at working resolution, original intensities.
    is_moving : bool
        True for the LSFM (the log transform only applies to it).
    config : PreprocessingConfig

    Returns
    -------
    image : numpy.ndarray
        Preprocessed float32 image.
    mask : numpy.ndarray or None
        Tissue mask, or None if no step makes one.
    """
    a = image
    mask = None
    if config.adaptive_threshold and config.adaptive_method == "opencv_local":
        mask = adaptive_threshold(a, block_size=config.adaptive_block_size, C=config.adaptive_c,
                                  method=config.adaptive_local_method, output="mask") > 0
        a = np.where(mask, a, 0).astype(np.float32)   # his "masked" output: intensities inside the mask, 0 outside
    elif config.tissue_segmentation or config.adaptive_threshold:
        mask = adaptive_tissue_mask(a, config.adaptive_tile) if config.adaptive_threshold else tissue_mask(a)
    if config.intensity_clipping and config.clip_method == "nonbackground":
        a = clip_intensity(a, percentile_range=tuple(config.clip_percentiles))   # clips and rescales to [0, 1]
    elif config.intensity_clipping:
        lo, hi = np.percentile(a[mask] if mask is not None else a, config.clip_percentiles)
        a = np.clip(a, lo, hi)
    if is_moving and config.log_moving:
        a = np.log1p(np.maximum(a, 0))
    if config.normalization and config.norm_method == "center_roi":
        a = normalize_with_roi(a)[0]
        if mask is not None:
            a = np.where(mask, a, a[mask].min())
    elif config.normalization:
        # z-score over the tissue (whole image without a mask); background set to the darkest tissue value
        ref = a[mask] if mask is not None else a
        a = (a - ref.mean()) / (ref.std() + 1e-8)
        if mask is not None:
            a = np.where(mask, a, a[mask].min())
    else:
        a = np.clip((a - a.min()) / (a.max() - a.min() + 1e-8), 0, 1)   # min-max to [0, 1]
        if mask is not None:
            a = a * mask
    return a.astype(np.float32), mask



