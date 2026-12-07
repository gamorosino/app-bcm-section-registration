"""Loading a saved 2D registration and turning it into a sampling grid.

A registration is stored in ``transforms/<slice>/``:

- ``affine.npy``: (2, 3) affine ``theta`` from the fixed (output) frame to the moving (LSFM) frame, in normalized
  coordinates (-1 to 1, first and last pixel centers at -1 and 1, as in ``torch.nn.functional.affine_grid``).
- ``flow.npy``: (2, rows, cols) VoxelMorph displacement, in pixels of the working grid (channel 0 = rows, 1 = columns),
  defined on the fixed frame.
- ``meta.json``: shapes of the fixed frame, the 2D LSFM image and the working grid, and where it came from.
- ``reference.npy``: a thumbnail of the 2D LSFM image the registration was computed on (used to tell how the Zarr
  planes are turned).

An output pixel ``p`` of the fixed frame takes its value from the LSFM at ``theta @ (p + flow(p))``. Because every
quantity is in normalized coordinates, the result does not depend on the resolution of the LSFM plane or of the output.
"""
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

OUTSIDE = -10.0   # a sampling position far outside the plane: grid_sample then returns 0


def load_transform(slice_id, transforms_dir):
    """Load the saved registration of one slice.

    Parameters
    ----------
    slice_id : str or int
        Slice (section) number, e.g. ``"097"`` or ``97``.
    transforms_dir : str or pathlib.Path
        Folder with one sub-folder per slice.

    Returns
    -------
    dict
        ``slice``, ``theta`` (2, 3), ``flow`` (2, rows, cols), ``meta`` (dict) and ``reference`` (2D array or None).

    Raises
    ------
    FileNotFoundError
        If there is no registration for this slice.
    """
    folder = Path(transforms_dir) / f"{int(slice_id):03d}"
    if not (folder / "affine.npy").exists():
        available = sorted(p.name for p in Path(transforms_dir).glob("*") if (p / "affine.npy").exists())
        raise FileNotFoundError(f"No saved registration for slice {slice_id} in {transforms_dir} (have: {available})")
    with open(folder / "meta.json") as f:
        meta = json.load(f)
    reference = np.load(folder / "reference.npy") if (folder / "reference.npy").exists() else None
    return {"slice": f"{int(slice_id):03d}", "theta": np.load(folder / "affine.npy").astype(np.float32),
            "flow": np.load(folder / "flow.npy").astype(np.float32), "meta": meta, "reference": reference}


def default_out_shape(meta, scale):
    """Output frame size: the fixed frame of the registration, scaled.

    Parameters
    ----------
    meta : dict
        ``meta`` of a loaded transform.
    scale : float
        1.0 is the full-resolution fixed frame (e.g. 12700 x 8200); 0.5 halves each side.

    Returns
    -------
    tuple
        (rows, cols) of the output planes.
    """
    return tuple(max(2, int(round(s * scale))) for s in meta["fixed_shape"])


def build_sampling_grid(theta, flow, out_shape, device, band_rows=1024, frame=None):
    """Where each output pixel reads from in the moving plane, for ``torch.nn.functional.grid_sample``.

    The grid is the same for every plane of the stack, so it is built once. Output pixels whose displaced position
    leaves the fixed frame are given a position outside the plane, so they come out as 0 (as in the 2D registration).
    With ``frame``, the position in the 2D LSFM image is then carried into the Zarr plane (see ``zreg.frame``).

    Parameters
    ----------
    theta : numpy.ndarray
        (2, 3) affine, fixed frame to moving frame, normalized coordinates.
    flow : numpy.ndarray
        (2, rows, cols) displacement in working-grid pixels.
    out_shape : tuple
        (rows, cols) of the output planes.
    device : torch.device
    band_rows : int
        Output rows computed at a time (limits temporary memory).
    frame : numpy.ndarray or None
        (2, 3) affine from the 2D LSFM image to the Zarr plane, normalized coordinates (None: the same frame).

    Returns
    -------
    torch.Tensor
        (1, rows, cols, 2) sampling positions (x, y) in the moving plane, normalized to -1..1.
    """
    ho, wo = out_shape
    th = torch.as_tensor(theta, dtype=torch.float32, device=device)
    disp = torch.as_tensor(flow, dtype=torch.float32, device=device).clone()
    disp[0] *= 2.0 / (disp.shape[1] - 1)   # rows: pixels -> normalized y
    disp[1] *= 2.0 / (disp.shape[2] - 1)   # columns: pixels -> normalized x
    disp = disp[None]
    ys = torch.linspace(-1, 1, ho, device=device)
    xs = torch.linspace(-1, 1, wo, device=device)
    grid = torch.empty((1, ho, wo, 2), dtype=torch.float32, device=device)
    for r0 in range(0, ho, band_rows):
        r1 = min(ho, r0 + band_rows)
        yy, xx = torch.meshgrid(ys[r0:r1], xs, indexing="ij")
        d = F.grid_sample(disp, torch.stack([xx, yy], -1)[None], mode="bilinear", align_corners=True)[0]
        qx, qy = xx + d[1], yy + d[0]                                   # displaced position in the fixed frame
        mx = th[0, 0] * qx + th[0, 1] * qy + th[0, 2]                   # then into the moving frame
        my = th[1, 0] * qx + th[1, 1] * qy + th[1, 2]
        if frame is not None:                                           # then into the Zarr plane
            fr = torch.as_tensor(frame, dtype=torch.float32, device=device)
            mx, my = fr[0, 0] * mx + fr[0, 1] * my + fr[0, 2], fr[1, 0] * mx + fr[1, 1] * my + fr[1, 2]
        outside = (qx.abs() > 1) | (qy.abs() > 1)
        grid[0, r0:r1, :, 0] = torch.where(outside, torch.full_like(mx, OUTSIDE), mx)
        grid[0, r0:r1, :, 1] = torch.where(outside, torch.full_like(my, OUTSIDE), my)
    return grid
