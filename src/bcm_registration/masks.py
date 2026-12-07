"""Automated, threshold-based tissue segmentation.

``tissue_mask`` uses one global Otsu threshold; ``adaptive_tissue_mask`` adapts the threshold along the tissue edge.
Both return a single cleaned-up piece of tissue (holes filled, specks removed).
"""
import numpy as np
from scipy.ndimage import binary_closing, binary_fill_holes, binary_opening, gaussian_filter, label


def smooth_unit(image, sigma=2):
    """Smooth an image and scale it to [0, 1] between its 1st and 99.5th percentiles.

    Parameters
    ----------
    image : numpy.ndarray
        2D image.
    sigma : float
        Gaussian smoothing (pixels).

    Returns
    -------
    numpy.ndarray
        Smoothed image in [0, 1].
    """
    s = gaussian_filter(image, sigma)
    lo, hi = np.percentile(s, [1, 99.5])
    return np.clip((s - lo) / (hi - lo + 1e-8), 0, 1)


def otsu_threshold(values):
    """Otsu threshold of values in [0, 1].

    Parameters
    ----------
    values : numpy.ndarray
        Values in [0, 1] (any shape).

    Returns
    -------
    float
        Threshold that best separates the two classes (maximum between-class variance).
    """
    hist, edges = np.histogram(values, bins=256, range=(0, 1))
    p = hist / hist.sum()
    centers = (edges[:-1] + edges[1:]) / 2
    w0, mu = np.cumsum(p), np.cumsum(p * centers)
    return centers[np.argmax((mu[-1] * w0 - mu) ** 2 / (w0 * (1 - w0) + 1e-12))]


def clean_mask(mask, iters=3):
    """Close gaps, fill holes, remove specks and keep the largest connected piece.

    Parameters
    ----------
    mask : numpy.ndarray
        Boolean 2D mask.
    iters : int
        Closing / opening iterations (pixels).

    Returns
    -------
    numpy.ndarray
        Cleaned boolean mask.
    """
    mask = binary_closing(mask, iterations=iters)
    mask = binary_opening(binary_fill_holes(mask), iterations=iters)
    labels, n = label(mask)
    if n > 1:
        mask = labels == (np.argmax(np.bincount(labels.ravel())[1:]) + 1)
    return binary_fill_holes(mask)


def tissue_mask(image):
    """Tissue mask from one global Otsu threshold.

    Parameters
    ----------
    image : numpy.ndarray
        2D image with original (not log-transformed) intensities.

    Returns
    -------
    numpy.ndarray
        Boolean tissue mask.
    """
    s = smooth_unit(image)
    return clean_mask(s > otsu_threshold(s))


def adaptive_tissue_mask(image, tile=64):
    """Tissue mask from adaptive thresholding.

    An Otsu threshold is computed in each tile that straddles the tissue edge (according to the global mask), and
    the tile thresholds are blended into a smooth map, so the boundary follows local contrast. Elsewhere the global
    Otsu threshold is used, so the tissue interior is not carved up.

    Parameters
    ----------
    image : numpy.ndarray
        2D image with original (not log-transformed) intensities.
    tile : int
        Tile size in pixels (tiles overlap by half).

    Returns
    -------
    numpy.ndarray
        Boolean tissue mask.
    """
    s = smooth_unit(image)
    t_global = otsu_threshold(s)
    base = s > t_global
    total, count = np.zeros_like(s), np.zeros_like(s)
    step = tile // 2
    for r in range(0, max(1, s.shape[0] - step), step):
        for c in range(0, max(1, s.shape[1] - step), step):
            win = (slice(r, r + tile), slice(c, c + tile))
            if 0.15 < base[win].mean() < 0.85:
                total[win] += np.clip(otsu_threshold(s[win]), 0.5 * t_global, 1.5 * t_global)
                count[win] += 1
    t_map = np.where(count > 0, total / np.maximum(count, 1), t_global)
    return clean_mask(s > gaussian_filter(t_map, tile / 4))
