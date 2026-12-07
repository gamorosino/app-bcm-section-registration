"""NIfTI input/output utilities for central-ROI intensity normalization.

The 2D normalization formula is maintained in
``bcm_registration.preprocessing.normalize_with_roi``. This module applies
that same formula to full-resolution intensity images saved as NIfTI files.
"""

from pathlib import Path

import nibabel as nib
import numpy as np

from .preprocessing import normalize_with_roi


def normalize_nifti(input_path, output_path):
    """Normalize an intensity NIfTI image using central-ROI z-scores.

    The central third of the 2D image supplies the mean and standard
    deviation. The same statistics are applied to every pixel, including
    background. This is not a tissue segmentation or a spatial registration.
    Do not use this function on label masks.

    Parameters
    ----------
    input_path : str or pathlib.Path
        Path to a continuous-intensity, single-slice NIfTI image.
    output_path : str or pathlib.Path
        Destination for a float32 NIfTI image. Existing files are replaced.

    Returns
    -------
    dict
        Input/output paths, image shape, ROI bounds, original ROI mean and
        standard deviation, and normalized ROI mean and standard deviation.

    Raises
    ------
    ValueError
        If the image is not a 2D/single-slice image, the ROI is invalid,
        or the pixel data include NaN or infinity.
    """
    input_path = Path(input_path)
    output_path = Path(output_path)
    image = nib.load(str(input_path))
    shape = image.shape

    if len(shape) == 2:
        is_singleton_volume = False
    elif len(shape) == 3 and shape[2] == 1:
        is_singleton_volume = True
    else:
        raise ValueError(f"Expected a 2D or one-slice NIfTI image; got {shape}")

    # Full resolution is required for export. The shared 2D formula is used.
    values = image.get_fdata(dtype=np.float32)
    if not np.isfinite(values).all():
        raise ValueError("Image contains non-finite pixels")

    frame = values[:, :, 0] if is_singleton_volume else values
    rows, cols = frame.shape
    if rows < 3 or cols < 3:
        raise ValueError("Image must be at least 3 by 3 pixels")

    normalized, mean, std, (r0, r1, c0, c1) = normalize_with_roi(frame)
    normalized = np.asarray(normalized, dtype=np.float32)
    if is_singleton_volume:
        normalized = normalized[:, :, None]

    header = image.header.copy()
    header.set_data_dtype(np.float32)
    header.set_slope_inter(1.0, 0.0)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    nib.save(nib.Nifti1Image(normalized, image.affine, header), str(output_path))

    normalized_region = normalized[r0:r1, c0:c1, 0] if is_singleton_volume else normalized[r0:r1, c0:c1]

    return {
        "input_path": str(input_path),
        "output_path": str(output_path),
        "shape": tuple(shape),
        "roi": (r0, r1, c0, c1),
        "mean": mean,
        "std": std,
        "normalized_mean": float(normalized_region.mean(dtype=np.float64)),
        "normalized_std": float(normalized_region.std(dtype=np.float64)),
    }
