"""How the Zarr planes are turned relative to the 2D LSFM image the registration was computed on.

The registration is defined in the frame of that 2D image. The planes of the Zarr may be stored transposed or flipped
relative to it, which is one of 8 possibilities (transpose or not, flip rows or not, flip columns or not). The right one
is found by comparing a quick look at the Zarr with the thumbnail saved next to each registration; the comparison is
always saved as a picture as well, to be checked by eye.
"""
import numpy as np
from scipy.ndimage import gaussian_filter, sobel, zoom

ORIENTATIONS = [(t, fr, fc) for t in (False, True) for fr in (False, True) for fc in (False, True)]


def apply_orientation(image, op):
    """Turn a 2D array: transpose, then flip rows, then flip columns.

    Parameters
    ----------
    image : numpy.ndarray
    op : tuple
        (transpose, flip_rows, flip_cols).

    Returns
    -------
    numpy.ndarray
    """
    transpose, flip_rows, flip_cols = op
    if transpose:
        image = image.T
    if flip_rows:
        image = image[::-1]
    if flip_cols:
        image = image[:, ::-1]
    return image


def format_op(op):
    """The ``--orientation`` text for an operation, e.g. ``"1,0,1"``."""
    return ",".join(str(int(v)) for v in op)


def parse_op(text):
    """Parse ``"1,0,1"`` into (True, False, True).

    Parameters
    ----------
    text : str

    Returns
    -------
    tuple

    Raises
    ------
    ValueError
        If the text is not three 0/1 values.
    """
    parts = text.split(",")
    if len(parts) != 3 or any(p not in ("0", "1") for p in parts):
        raise ValueError(f"Orientation must be 'auto' or three 0/1 values 'transpose,flip_rows,flip_cols', got {text!r}")
    return tuple(p == "1" for p in parts)


def quick_look(volume, n_planes=8, long_side=768, log=True):
    """A coarse mean image of the stack: a few evenly spaced planes, strided and averaged.

    Parameters
    ----------
    volume : zarr_io.Volume
    n_planes : int
        Planes to average.
    long_side : int
        Approximate size of the longest side of the result.
    log : bool
        Average the log-scaled planes (for comparing orientations) rather than the raw intensities.

    Returns
    -------
    numpy.ndarray
        2D float32 image (plane axes in stored order).
    """
    stride = max(1, int(np.ceil(max(volume.plane_shape) / long_side)))
    lo, hi = getattr(volume, "look_range", (0, volume.depth))     # a strip volume: only the rows with tissue
    indices = sorted(set(np.linspace(lo, hi - 1, min(n_planes, hi - lo)).round().astype(int).tolist()))
    planes = volume.read(indices, stride=stride).astype(np.float32)
    planes = np.maximum(planes, 0)
    return (np.log1p(planes) if log else planes).mean(axis=0)


def pixel_ratio(volume):
    """Height over width of a plane pixel of a volume (1.0 unless a strip volume knows its pixel size)."""
    size = getattr(volume, "pixel_um", None)
    return size[0] / size[1] if size else 1.0


def _standardize(image):
    image = gaussian_filter(image.astype(np.float32), 2)
    return (image - image.mean()) / (image.std() + 1e-6)


def _similarity(a, b):
    """Correlation of the images plus correlation of their edges (edges line up only in the right orientation)."""
    sa, sb = _standardize(a), _standardize(b)
    ea = np.hypot(sobel(sa, 0), sobel(sa, 1))
    eb = np.hypot(sobel(sb, 0), sobel(sb, 1))
    ea, eb = (ea - ea.mean()) / (ea.std() + 1e-6), (eb - eb.mean()) / (eb.std() + 1e-6)
    return float(0.5 * ((sa * sb).mean() + (ea * eb).mean()))


def score_orientations(look, reference, pixel_ratio=1.0):
    """Compare a quick look at the Zarr with the reference thumbnail in each of the 8 orientations.

    Each turned look is resampled to the reference's shape first, so the two are assumed to show the same field of
    view; ``aspect`` reports how far that is from true (1.0 = same shape).

    Parameters
    ----------
    look : numpy.ndarray
        From ``quick_look``.
    reference : numpy.ndarray
        The saved 2D LSFM thumbnail, in the frame of the registration.
    pixel_ratio : float
        Height over width of a pixel of the look (not 1 when the rows and columns have different spacing), so that
        ``aspect`` compares physical shapes.

    Returns
    -------
    list of dict
        ``op``, ``score`` and ``aspect`` per orientation, best first.
    """
    ref = np.log1p(np.maximum(reference.astype(np.float32), 0))
    results = []
    for op in ORIENTATIONS:
        turned = apply_orientation(look, op)
        scaled = zoom(turned, (ref.shape[0] / turned.shape[0], ref.shape[1] / turned.shape[1]), order=1)
        ratio = 1 / pixel_ratio if op[0] else pixel_ratio
        aspect = (turned.shape[0] * ratio / turned.shape[1]) / (ref.shape[0] / ref.shape[1])
        results.append({"op": op, "score": _similarity(scaled, ref), "aspect": float(aspect)})
    return sorted(results, key=lambda r: -r["score"])


def save_comparison(look, reference, results, path, pixel_ratio=1.0):
    """Save a picture of the reference and the best orientations for checking by eye.

    Parameters
    ----------
    look, reference : numpy.ndarray
    results : list of dict
        From ``score_orientations``.
    path : str or pathlib.Path
        PNG file to write. Does nothing if matplotlib is not installed.
    pixel_ratio : float
        Height over width of a pixel of the look, so it is drawn with its true proportions.
    """
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    ref = np.log1p(np.maximum(reference.astype(np.float32), 0))
    shown = results[:3]
    fig, axes = plt.subplots(1, 1 + len(shown), figsize=(4.5 * (1 + len(shown)), 6))
    axes[0].imshow(ref, cmap="gray")
    axes[0].set_title("reference (2D LSFM\nused in the registration)", fontsize=10)
    for ax, r in zip(axes[1:], shown):
        ax.imshow(apply_orientation(look, r["op"]), cmap="gray", aspect=1 / pixel_ratio if r["op"][0] else pixel_ratio)
        ax.set_title(f"--orientation {format_op(r['op'])}\nscore {r['score']:.3f}, aspect {r['aspect']:.2f}", fontsize=10)
    for ax in axes:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)
