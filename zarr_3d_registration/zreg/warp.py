"""Resampling a stack of planes with the 2D registration (PyTorch, GPU or CPU)."""
import numpy as np
import torch
import torch.nn.functional as F


def choose_device(name="auto"):
    """Pick the compute device.

    Parameters
    ----------
    name : str
        ``"auto"`` (CUDA if available, else CPU), ``"cpu"``, ``"cuda"`` or ``"cuda:1"``.

    Returns
    -------
    torch.device
    """
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def orient_planes(planes, transpose=False, flip_rows=False, flip_cols=False):
    """Turn a stack of planes into the frame of the 2D LSFM image: transpose, then flip rows, then flip columns.

    Parameters
    ----------
    planes : torch.Tensor
        (n, rows, cols).
    transpose, flip_rows, flip_cols : bool

    Returns
    -------
    torch.Tensor
        (n, rows, cols) of the turned planes (rows and columns swap if ``transpose``).
    """
    if transpose:
        planes = planes.transpose(1, 2)
    if flip_rows:
        planes = planes.flip(1)
    if flip_cols:
        planes = planes.flip(2)
    return planes.contiguous()


def warp_planes(planes, grid, band_rows=1024):
    """Sample every plane of a stack with the same grid (bilinear, 0 outside the plane).

    The planes are the channels of one image, so a plane is only ever sampled from itself: the stacking axis is not
    resampled or mixed.

    Parameters
    ----------
    planes : torch.Tensor
        (n, rows, cols), float32, already in the frame of the 2D LSFM image.
    grid : torch.Tensor
        From ``transform.build_sampling_grid``.
    band_rows : int
        Output rows computed at a time.

    Returns
    -------
    torch.Tensor
        (n, out_rows, out_cols) float32.
    """
    n, (ho, wo) = planes.shape[0], grid.shape[1:3]
    out = torch.empty((n, ho, wo), dtype=torch.float32, device=planes.device)
    src = planes[None]
    for r0 in range(0, ho, band_rows):
        r1 = min(ho, r0 + band_rows)
        out[:, r0:r1] = F.grid_sample(src, grid[:, r0:r1], mode="bilinear", padding_mode="zeros",
                                      align_corners=True)[0]
    return out


def prefilter_factor(plane_shape, out_shape):
    """How many input pixels to average per side before sampling, so a much larger plane is not aliased.

    Parameters
    ----------
    plane_shape : tuple
        (rows, cols) of the planes after orientation.
    out_shape : tuple
        (rows, cols) of the output planes.

    Returns
    -------
    int
        1 (no averaging) unless the plane is at least twice as large as the output along both sides.
    """
    return max(1, int(min(plane_shape[0] / out_shape[0], plane_shape[1] / out_shape[1])))


def prefilter(planes, factor):
    """Average blocks of ``factor`` x ``factor`` pixels (bilinear sampling alone skips pixels when shrinking a lot).

    The averaged planes cover the same field of view, so the sampling grid still applies; the sampling positions move
    by less than half an output pixel.

    Parameters
    ----------
    planes : torch.Tensor
        (n, rows, cols) float32.
    factor : int
        From ``prefilter_factor``.

    Returns
    -------
    torch.Tensor
        (n, ceil(rows / factor), ceil(cols / factor)).
    """
    if factor <= 1:
        return planes
    return F.avg_pool2d(planes[None], kernel_size=factor, stride=factor, ceil_mode=True, count_include_pad=False)[0]


def to_array(planes, dtype):
    """Bring warped planes back to the CPU in the volume's data type (rounded and clipped for integers).

    Parameters
    ----------
    planes : torch.Tensor
        (n, rows, cols) float32.
    dtype : numpy.dtype

    Returns
    -------
    numpy.ndarray
    """
    dtype = np.dtype(dtype)
    if np.issubdtype(dtype, np.integer):
        info = np.iinfo(dtype)
        planes = planes.round().clamp(info.min, info.max)
    return planes.cpu().numpy().astype(dtype)
