"""Affine pre-alignment from tissue masks (no landmarks).

An affine ``theta`` (2 x 3) maps fixed-grid coordinates to moving-grid coordinates, both normalized to [-1, 1], as in
``torch.nn.functional.affine_grid``. Both images live on the same working grid, so the same ``theta`` applies at any
resolution.
"""
import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import gaussian_filter, sobel

from .losses import ncc_loss


def affine_warp(image, theta, mode="bilinear"):
    """Resample an image with an affine transform.

    Parameters
    ----------
    image : numpy.ndarray
        2D moving-grid array (bool masks are converted to float).
    theta : numpy.ndarray
        (2, 3) affine, fixed-grid to moving-grid normalized coordinates.
    mode : str
        ``"bilinear"`` or ``"nearest"``.

    Returns
    -------
    numpy.ndarray
        float32 array on the fixed grid; 0 outside the moving image.
    """
    t = torch.from_numpy(np.ascontiguousarray(image, dtype=np.float32))[None, None]
    grid = F.affine_grid(torch.as_tensor(theta, dtype=torch.float32)[None], t.shape, align_corners=True)
    return F.grid_sample(t, grid, mode=mode, padding_mode="zeros", align_corners=True)[0, 0].numpy()


def affine_points(points, theta, shape):
    """Map (row, col) points from the fixed grid to the moving grid.

    Parameters
    ----------
    points : numpy.ndarray
        (n, 2) voxel positions on the fixed grid.
    theta : numpy.ndarray
        (2, 3) affine.
    shape : tuple
        Shape of the (shared) grid.

    Returns
    -------
    numpy.ndarray
        (n, 2) voxel positions on the moving grid.
    """
    n = np.array(shape, float) - 1
    xy = np.c_[points[:, 1] / n[1], points[:, 0] / n[0]] * 2 - 1
    m = xy @ np.asarray(theta)[:, :2].T + np.asarray(theta)[:, 2]
    return np.c_[(m[:, 1] + 1) / 2 * n[0], (m[:, 0] + 1) / 2 * n[1]]


def init_theta(fixed_mask, moving_mask, rotation=0, flip=False):
    """Starting affine that matches the centroids and areas of two masks.

    Parameters
    ----------
    fixed_mask, moving_mask : numpy.ndarray
        Boolean masks on the same grid.
    rotation : int
        Number of 90-degree turns of the moving image.
    flip : bool
        Also mirror the moving image (slices are not always mounted the same way).

    Returns
    -------
    numpy.ndarray
        (2, 3) affine.
    """
    def centroid_area(m):
        """Centroid in normalized (x, y) coordinates and area (pixels) of a mask."""
        rr, cc = np.nonzero(m)
        n = np.array(m.shape) - 1
        return np.array([cc.mean() / n[1], rr.mean() / n[0]]) * 2 - 1, len(rr)

    (c_fix, a_fix), (c_mov, a_mov) = centroid_area(fixed_mask), centroid_area(moving_mask)
    rot = np.linalg.matrix_power(np.array([[0, -1], [1, 0]]), rotation) @ (np.diag([-1, 1]) if flip else np.eye(2))
    half = (np.array(fixed_mask.shape[::-1], float) - 1) / 2            # pixel (x, y) <-> normalized coordinates
    lin = np.sqrt(a_mov / a_fix) * (rot / half[:, None] * half[None, :])   # diag(1/half) @ s R @ diag(half)
    return np.c_[lin, c_mov - lin @ c_fix]


def fit_affine(fixed_mask, moving_mask, theta0, fn_weight=1.0, sigmas=(8, 4, 2), iters=300, learning_rate=2e-3):
    """Fit an affine by maximizing the overlap of blurred masks, coarse to fine.

    The overlap is a Tversky index: ``fn_weight = 1`` is Dice; lower values penalize fixed tissue left uncovered
    less, which suits an LSFM that lacks parts of the PS-OCT tissue.

    Parameters
    ----------
    fixed_mask, moving_mask : numpy.ndarray
        Boolean masks on the same grid.
    theta0 : numpy.ndarray
        (2, 3) starting affine.
    fn_weight : float
    sigmas : sequence of float
        Blur per level (pixels).
    iters : int
        Optimizer steps per level.
    learning_rate : float

    Returns
    -------
    theta : numpy.ndarray
        (2, 3) fitted affine.
    overlap : float
        Final overlap (Tversky index).
    """
    theta_t = torch.tensor(theta0, dtype=torch.float32, requires_grad=True)
    opt = torch.optim.Adam([theta_t], lr=learning_rate)
    for sigma in sigmas:
        f_t = torch.from_numpy(gaussian_filter(fixed_mask.astype(np.float32), sigma))[None, None]
        m_t = torch.from_numpy(gaussian_filter(moving_mask.astype(np.float32), sigma))[None, None]
        for _ in range(iters):
            opt.zero_grad()
            w = F.grid_sample(m_t, F.affine_grid(theta_t[None], f_t.shape, align_corners=True), align_corners=True)
            tp = (w * f_t).sum()
            loss = 1 - tp / (tp + (w * (1 - f_t)).sum() + fn_weight * (f_t * (1 - w)).sum())
            loss.backward()
            opt.step()
    return theta_t.detach().numpy(), 1 - loss.item()


def edge_similarity(fixed_image, moving_image, mask, win=15):
    """Local correlation of gradient magnitudes inside a mask (edges only line up in the right orientation).

    Parameters
    ----------
    fixed_image, moving_image : numpy.ndarray
        2D images on the same grid.
    mask : numpy.ndarray
        Region to score.
    win : int
        Correlation window (pixels).

    Returns
    -------
    float
        Higher is more similar.
    """
    def edges(a):
        """Gradient magnitude of a lightly smoothed image (float32)."""
        a = gaussian_filter(a, 1)
        return np.hypot(sobel(a, 0), sobel(a, 1)).astype(np.float32)

    fixed_t, moving_t, mask_t = (torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32))[None, None]
                                 for a in (edges(fixed_image), edges(moving_image), mask))
    with torch.no_grad():
        return -ncc_loss(fixed_t, moving_t, mask_t, win).item()


def fit_orientation(fixed_image, moving_image, fixed_mask, moving_mask, config, orientation=None):
    """Find how the LSFM is turned relative to the PS-OCT, with a first affine fit.

    A coverage fit is run from each of the 8 orientations (4 rotations, with and without mirroring), or only the
    given one, and the result whose edges best match the PS-OCT is kept.

    Parameters
    ----------
    fixed_image, moving_image : numpy.ndarray
        Reference images on the working grid.
    fixed_mask, moving_mask : numpy.ndarray
        Their tissue masks.
    config : AffineConfig
    orientation : sequence or None
        Force (degrees, mirrored), e.g. (180, True).

    Returns
    -------
    theta : numpy.ndarray
        (2, 3) affine from the best orientation.
    rotation : int
        Number of 90-degree turns.
    flip : bool
        Whether the LSFM is mirrored.
    margin : float
        How much the best orientation won by (small values mean a close call).
    """
    if orientation is None:
        options = [(r, f) for f in (False, True) for r in range(4)]
    else:
        options = [(int(orientation[0]) // 90, bool(orientation[1]))]
    results = []
    for rotation, flip in options:
        theta, _ = fit_affine(fixed_mask, moving_mask, init_theta(fixed_mask, moving_mask, rotation, flip),
                              config.orient_fn_weight, config.sigmas, config.orientation_iters, config.learning_rate)
        score = edge_similarity(fixed_image, affine_warp(moving_image, theta),
                                fixed_mask & (affine_warp(moving_mask, theta) > 0.5))
        results.append((score, rotation, flip, theta))
    results.sort(key=lambda r: -r[0])
    margin = results[0][0] - results[1][0] if len(results) > 1 else np.inf
    return results[0][3], results[0][1], results[0][2], margin
