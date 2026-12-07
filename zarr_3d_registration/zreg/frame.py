"""Matching the frame of the Zarr to the frame of the 2D LSFM image the registration was computed on.

The 2D LSFM images were made from the same scan, but not necessarily on the same grid: the flattened TIF of slice 77,
for example, is turned by a small angle (its corners are padded with black). The registration is defined on the 2D
image, so the Zarr planes are first related to it by an affine, fitted here by matching a quick look at the Zarr with
the saved thumbnail (``reference.npy``). Both are LSFM of the same section, so a plain correlation fit works.

The affine ``frame`` (2, 3) maps normalized coordinates of the 2D image to normalized coordinates of the (turned) Zarr
plane, the same convention as ``torch.nn.functional.affine_grid`` with ``align_corners=True``.
"""
import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import binary_erosion, gaussian_filter, zoom

IDENTITY = np.array([[1, 0, 0], [0, 1, 0]], np.float32)


def _prepare(image, shape, valid=None):
    """Log-scaled image resized to ``shape``, standardized over the valid pixels."""
    image = zoom(np.log1p(np.maximum(image.astype(np.float32), 0)), (shape[0] / image.shape[0],
                                                                      shape[1] / image.shape[1]), order=1)
    v = image[valid] if valid is not None else image
    return (image - v.mean()) / (v.std() + 1e-6)


def _ncc(a, b, mask):
    """Normalized cross-correlation of two images inside a mask.

    Parameters
    ----------
    a, b : torch.Tensor
        Images of the same shape.
    mask : torch.Tensor of bool
        Pixels used.

    Returns
    -------
    torch.Tensor
        Scalar in [-1, 1]; 1 means identical up to brightness and contrast.
    """
    a, b = a[mask], b[mask]
    a, b = a - a.mean(), b - b.mean()
    return (a * b).sum() / torch.sqrt((a * a).sum() * (b * b).sum() + 1e-12)


def fit_frame(look, reference, long_side=384, iters=150):
    """Fit the affine from the 2D image's frame to the Zarr's frame.

    Parameters
    ----------
    look : numpy.ndarray
        Quick look at the Zarr (linear intensities), already turned with the orientation.
    reference : numpy.ndarray
        The saved 2D LSFM thumbnail; exact zeros are padding and are ignored.
    long_side : int
        Size of the working images.
    iters : int
        Optimizer steps per blur level.

    Returns
    -------
    frame : numpy.ndarray
        (2, 3) affine, normalized coordinates.
    before, after : float
        Correlation of the two images without and with the affine (1 = identical).
    """
    scale = long_side / max(reference.shape)
    shape = (max(8, round(reference.shape[0] * scale)), max(8, round(reference.shape[1] * scale)))
    valid = zoom((reference > 0).astype(np.float32), (shape[0] / reference.shape[0], shape[1] / reference.shape[1]),
                 order=0) > 0.5
    valid = binary_erosion(valid, iterations=2)
    ref = _prepare(reference, shape)
    ref = (ref - ref[valid].mean()) / (ref[valid].std() + 1e-6)
    mov = _prepare(look, shape)
    mask = torch.from_numpy(valid)
    delta = torch.zeros(6, requires_grad=True)
    ident = torch.from_numpy(IDENTITY)

    def score(sigma, theta):
        r = torch.from_numpy(gaussian_filter(ref, sigma))
        m = torch.from_numpy(gaussian_filter(mov, sigma))[None, None]
        grid = F.affine_grid(theta[None], (1, 1) + shape, align_corners=True)
        warped = F.grid_sample(m, grid, mode="bilinear", padding_mode="border", align_corners=True)[0, 0]
        inside = (grid.abs() <= 1).all(-1)[0]
        return _ncc(warped, r, mask & inside)

    with torch.no_grad():
        before = float(score(1, ident))
    for sigma in (4, 2, 1):
        opt = torch.optim.Adam([delta], lr=0.003)
        for _ in range(iters):
            opt.zero_grad()
            loss = -score(sigma, ident + delta.view(2, 3))
            loss.backward()
            opt.step()
    frame = (ident + delta.view(2, 3)).detach()
    with torch.no_grad():
        after = float(score(1, frame))
    return frame.numpy().astype(np.float32), before, after


def describe(frame):
    """Rotation (degrees), scales and shift (fraction of the half-size) of an affine, for the log."""
    a = frame[:, :2].astype(np.float64)
    angle = np.degrees(np.arctan2(a[1, 0] - a[0, 1], a[0, 0] + a[1, 1]))
    sx, sy = np.linalg.norm(a[:, 0]), np.linalg.norm(a[:, 1])
    return f"rotation {angle:+.2f} deg, scale {sx:.3f} x {sy:.3f}, shift ({frame[0, 2]:+.3f}, {frame[1, 2]:+.3f})"


def is_plausible(frame, max_angle=10.0, max_scale=0.2, max_shift=0.2):
    """Whether the frame affine is a small correction (the Zarr and the 2D image show the same section).

    Parameters
    ----------
    frame : numpy.ndarray
        (2, 3) affine in normalized coordinates.
    max_angle : float
        Largest rotation allowed (degrees).
    max_scale : float
        Largest change of scale allowed (fraction).
    max_shift : float
        Largest shift allowed (fraction of the half-image, normalized coordinates).

    Returns
    -------
    bool
    """
    a = frame[:, :2].astype(np.float64)
    angle = abs(np.degrees(np.arctan2(a[1, 0] - a[0, 1], a[0, 0] + a[1, 1])))
    scales = np.linalg.svd(a, compute_uv=False)
    return angle <= max_angle and np.all(np.abs(scales - 1) <= max_scale) and np.all(np.abs(frame[:, 2]) <= max_shift)


def save_check(look, reference, frame, path):
    """Save a picture of the 2D image with the Zarr look on top, before and after the frame fit.

    Parameters
    ----------
    look : numpy.ndarray
        Quick look of the Zarr (en-face mean), any size.
    reference : numpy.ndarray
        Thumbnail of the 2D LSFM image the registration was computed on.
    frame : numpy.ndarray
        (2, 3) fitted affine (normalized coordinates).
    path : str or pathlib.Path
        Where to save the PNG (green = 2D image, magenta = Zarr).

    Returns
    -------
    None
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from . import qc

    shape = reference.shape
    mov = zoom(look.astype(np.float32), (shape[0] / look.shape[0], shape[1] / look.shape[1]), order=1)
    grid = F.affine_grid(torch.from_numpy(frame)[None], (1, 1) + shape, align_corners=True)
    fitted = F.grid_sample(torch.from_numpy(mov)[None, None], grid, align_corners=True)[0, 0].numpy()
    ref = reference.astype(np.float32)
    fig, axes = plt.subplots(1, 2, figsize=(9, 7))
    for ax, img, title in ((axes[0], mov, "Zarr look, only turned"), (axes[1], fitted, "Zarr look, frame fitted")):
        ax.imshow(qc.overlay(img, ref))
        ax.set_title(f"{title}\n(green: 2D LSFM of the registration, magenta: Zarr)", fontsize=9)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=90)
    plt.close(fig)
