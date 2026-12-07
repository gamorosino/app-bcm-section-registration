"""Checking a registered volume by eye and with a few simple numbers.

The PS-OCT is not used to register the volume, but a thumbnail of it is bundled with each slice's registration so the
result can be compared with it. If the registration worked, the registered LSFM lines up with the PS-OCT: the tissue
outlines coincide and the overlay looks gray rather than green and magenta. The same comparison without the registration
(the volume only turned into the frame) shows how much it changed.
"""
import numpy as np
import zarr
from scipy.ndimage import gaussian_filter, zoom

from . import orientation


def read_output(path):
    """Open a registered Zarr written by ``apply_registration.py``.

    Parameters
    ----------
    path : str or pathlib.Path

    Returns
    -------
    array : zarr.Array
        The ``registered`` array.
    stack : int
        Position of the stacking axis (the third dimension) in that array.
    attrs : dict
        The group's attributes (source, slice, orientation, ...).
    """
    group = zarr.open(str(path), mode="r")
    array = group["registered"]
    attrs = group.attrs.asdict()
    return array, int(attrs.get("stack_position", int(np.argmin(array.shape)))), attrs


def read_planes(array, stack, indices, stride=1):
    """Read some planes of a registered volume, strided.

    Parameters
    ----------
    array : zarr.Array
    stack : int
        Position of the stacking axis.
    indices : sequence of int
    stride : int
        Read every ``stride``-th row and column.

    Returns
    -------
    numpy.ndarray
        (len(indices), rows, cols) float32.
    """
    planes = []
    for i in indices:
        sel = [slice(None, None, stride)] * 3
        sel[stack] = i
        planes.append(np.asarray(array[tuple(sel)], dtype=np.float32))
    return np.stack(planes)


def mean_plane(planes):
    """Mean of the planes (linear intensities): a single picture of a stack."""
    return np.maximum(planes, 0).mean(axis=0)


def to_frame(image, shape):
    """Resample an image to a given shape, corner-aligned (the same field of view is assumed)."""
    return zoom(image, (shape[0] / image.shape[0], shape[1] / image.shape[1]), order=1)


def scale01(image):
    """Scale to 0-1 between the 1st and 99.5th percentiles of the nonzero pixels."""
    values = image[image > 0]
    if values.size == 0:
        return np.zeros_like(image, dtype=np.float32)
    lo, hi = np.percentile(values, [1, 99.5])
    return np.clip((image - lo) / (hi - lo + 1e-9), 0, 1).astype(np.float32)


def otsu_mask(image):
    """Tissue mask from an Otsu threshold of the smoothed image (boolean).

    Exact zeros (outside the field of view of a registered image) are not part of the image: smoothing and the threshold
    use the other pixels only, since the zeros would otherwise form a third level below the background.
    """
    valid = image > 0
    weight = gaussian_filter(valid.astype(np.float32), 2)
    smooth = gaussian_filter(np.where(valid, image, 0).astype(np.float32), 2) / np.maximum(weight, 1e-3)
    counts, edges = np.histogram(smooth[valid], bins=256)
    centers = (edges[:-1] + edges[1:]) / 2
    w0 = np.cumsum(counts)
    w1 = w0[-1] - w0
    m0 = np.cumsum(counts * centers) / np.maximum(w0, 1)
    m1 = (np.sum(counts * centers) - np.cumsum(counts * centers)) / np.maximum(w1, 1)
    return (smooth > centers[np.argmax(w0 * w1 * (m0 - m1) ** 2)]) & valid


def compare(lsfm, psoct):
    """How well two images of the same frame agree.

    Parameters
    ----------
    lsfm, psoct : numpy.ndarray
        2D images of the same shape, linear intensities.

    Returns
    -------
    dict
        ``dice``: overlap of the tissue masks (the LSFM has no cerebellum, so it stays below 1); ``edges``: correlation
        of the log-scaled images and their edges (as used to pick the orientation; higher is better).
    """
    a, b = otsu_mask(scale01(lsfm)), otsu_mask(scale01(psoct))
    return {"dice": float(2 * (a & b).sum() / (a.sum() + b.sum() + 1e-9)),
            "edges": orientation._similarity(np.log1p(np.maximum(lsfm, 0)), np.log1p(np.maximum(psoct, 0)))}


def overlay(lsfm, psoct):
    """PS-OCT in green and LSFM (log-scaled) in magenta; well-aligned tissue looks gray."""
    m, p = scale01(np.log1p(lsfm)), scale01(psoct)
    return np.clip(np.stack([m, p, m], -1), 0, 1)


def checkerboard(lsfm, psoct, tiles=10):
    """Checkerboard of LSFM (log-scaled) and PS-OCT blocks: in a good registration, structures continue across the
    block borders.

    Parameters
    ----------
    lsfm, psoct : numpy.ndarray
        Images on the same grid.
    tiles : int
        Number of blocks along each side.

    Returns
    -------
    numpy.ndarray
        The checkerboard image, both parts scaled to [0, 1].
    """
    m, p = scale01(np.log1p(lsfm)), scale01(psoct)
    rows = (np.arange(m.shape[0]) * tiles // m.shape[0])[:, None]
    cols = (np.arange(m.shape[1]) * tiles // m.shape[1])[None, :]
    return np.where((rows + cols) % 2 == 0, m, p)


def check_figure(path, psoct, after, before=None, planes=None, plane_labels=None, title=""):
    """Save the check picture.

    Parameters
    ----------
    path : str or pathlib.Path
        PNG file to write.
    psoct : numpy.ndarray
        PS-OCT thumbnail (or None to show only the planes).
    after : numpy.ndarray
        Mean of the registered volume (linear), any size (resampled to the PS-OCT shape).
    before : numpy.ndarray or None
        The same for the unregistered volume (turned into the frame, not registered).
    planes : numpy.ndarray or None
        (n, rows, cols) planes of the registered volume at different depths, for the depth montage.
    plane_labels : list of str or None
    title : str

    Returns
    -------
    dict
        Metrics of ``before`` and ``after`` against the PS-OCT (``{}`` without a PS-OCT).
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    metrics, panels = {}, []
    if psoct is not None:
        after = to_frame(after, psoct.shape)
        metrics["after"] = compare(after, psoct)
        if before is not None:
            before = to_frame(before, psoct.shape)
            metrics["before"] = compare(before, psoct)
            panels.append((overlay(before, psoct), "Before: LSFM only turned into the frame\n"
                           f"mask Dice {metrics['before']['dice']:.3f}, edge match {metrics['before']['edges']:+.3f}"))
        panels.append((overlay(after, psoct), "After: registered LSFM + PS-OCT\n"
                       f"mask Dice {metrics['after']['dice']:.3f}, edge match {metrics['after']['edges']:+.3f}"))
        panels.append((checkerboard(after, psoct), "After: checkerboard\n(structures should continue across blocks)"))
    n_planes = 0 if planes is None else len(planes)
    ncols = max(len(panels), n_planes, 1)
    nrows = (1 if panels else 0) + (1 if n_planes else 0)
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.6 * ncols, 6.6 * nrows), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    row = 0
    if panels:
        for ax, (img, label) in zip(axes[0], panels):
            ax.imshow(img, cmap="gray", vmin=0, vmax=1)
            ax.set_title(label, fontsize=10)
        row = 1
    for ax, plane, label in zip(axes[row] if n_planes else [], planes if n_planes else [], plane_labels or []):
        ax.imshow(np.log1p(np.maximum(plane, 0)), cmap="gray")
        ax.set_title(label, fontsize=10)
    fig.suptitle(title, fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=80)
    plt.close(fig)
    return metrics
