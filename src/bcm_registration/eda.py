# BCM Section 097 — Exploratory Data Analysis and Preprocessing Utilities

"""
Exploratory Data Analysis and Preprocessing Utilities
BCM Multimodal Image Registration — LSFM and PS-OCT

Provides reusable functions for:
- Analyzing image intensity distributions and contrast.
- Resizing images while preserving anatomical aspect ratios.
- Preparing and evaluating anatomical landmark coordinates.
- Correcting image and landmark orientation.
- Preparing anatomical inclusion and exclusion masks.

Functions operate on supplied image-specific inputs without
hardcoded file paths, landmark coordinates, or anatomical
region boundaries.

Image preprocessing and visualization operations are kept
explicit to support reproducible registration experiments.
"""

import numpy as np
from skimage.draw import polygon2mask
from skimage.transform import resize
from scipy.ndimage import binary_closing, binary_fill_holes


def compute_image_appearance_contrast(lsfm, psoct_ref):
    """Compute raw and percentile-based intensity ranges for LSFM and PS-OCT.

    Calculate the minimum, maximum, 1st percentile, and 99th percentile
    independently for each imaging modality. These statistics support
    comparison of raw and percentile-based image contrast.

    The original image arrays are not modified.

    Parameters
    ----------
    lsfm : numpy.ndarray
        Two-dimensional LSFM image.
    psoct_ref : numpy.ndarray
        Two-dimensional PS-OCT reflectivity image.

    Returns
    -------
    dict
        Dictionary containing raw and percentile-based display limits
        for each modality.
    """
    results = {}

    for name, image in [
        ("LSFM", lsfm),
        ("PS-OCT Reflectivity", psoct_ref),
    ]:
        image = np.squeeze(np.asarray(image))

        raw_min = np.nanmin(image)
        raw_max = np.nanmax(image)
        p1, p99 = np.nanpercentile(image, [1, 99])

        results[name] = {
            "raw_min": float(raw_min),
            "raw_max": float(raw_max),
            "p1": float(p1),
            "p99": float(p99),
        }

    return results


def resize_landmarks(
    points,
    original_shape,
    resized_shape,
    padding_offset=(0, 0)
):
    """
    Transform landmarks from original image coordinates
    to resized and padded image coordinates.

    Parameters
    ----------
    points : np.ndarray
        Landmark coordinates in (row, column) format.
    original_shape : tuple
        Original image shape (height, width).
    resized_shape : tuple
        Resized image shape before padding.
    padding_offset : tuple
        Padding offsets (pad_top, pad_left).

    Returns
    -------
    np.ndarray
        Transformed landmarks in (row, column) format.
    """

    points = np.asarray(points, dtype=np.float32).copy()

    original_height, original_width = original_shape
    resized_height, resized_width = resized_shape

    pad_top, pad_left = padding_offset

    scale_row = resized_height / original_height
    scale_col = resized_width / original_width

    points[:, 0] = points[:, 0] * scale_row + pad_top
    points[:, 1] = points[:, 1] * scale_col + pad_left

    return points


def resize_preserve_aspect(image, max_dim=512, multiple=16):
    """
    Resize a 2D image while preserving its aspect ratio.

    The largest dimension is resized to max_dim, and the resulting
    dimensions are padded to multiples of `multiple` for VoxelMorph.
    """

    import numpy as np
    from skimage.transform import resize

    image = np.asarray(image, dtype=np.float32)

    if image.ndim != 2:
        raise ValueError(
            f"Expected a 2D image, but received shape {image.shape}."
        )

    original_height, original_width = image.shape

    scale = max_dim / max(original_height, original_width)

    new_height = int(round(original_height * scale))
    new_width = int(round(original_width * scale))

    resized = resize(
        image,
        (new_height, new_width),
        order=1,
        preserve_range=True,
        anti_aliasing=True
    ).astype(np.float32)

    # Pad dimensions to multiples of 16
    padded_height = int(np.ceil(new_height / multiple) * multiple)
    padded_width = int(np.ceil(new_width / multiple) * multiple)

    pad_bottom = padded_height - new_height
    pad_right = padded_width - new_width

    padded = np.pad(
        resized,
        ((0, pad_bottom), (0, pad_right)),
        mode="constant",
        constant_values=0
    )

    return padded.astype(np.float32), scale, (new_height, new_width)

def pad_to_shape(image, target_shape):
    """
    Center-pad a 2D image with zeros to the requested target shape.
    """

    image = np.asarray(image, dtype=np.float32)

    target_height, target_width = target_shape
    height, width = image.shape

    if height > target_height or width > target_width:
        raise ValueError(
            "Target shape must be greater than or equal to image shape."
        )

    pad_height = target_height - height
    pad_width = target_width - width

    pad_top = pad_height // 2
    pad_bottom = pad_height - pad_top

    pad_left = pad_width // 2
    pad_right = pad_width - pad_left

    padded = np.pad(
        image,
        ((pad_top, pad_bottom), (pad_left, pad_right)),
        mode="constant",
        constant_values=0
    )

    return padded.astype(np.float32), (pad_top, pad_left)


def resize_image_for_eda(image, target_shape=(512, 352)):
    """
    Resize a 2D image while preserving aspect ratio,
    then center-pad to the target shape.

    Parameters
    ----------
    image : np.ndarray
        Original 2D image.
    target_shape : tuple
        Target (height, width).

    Returns
    -------
    np.ndarray
        Resized and padded image, float32.
    """
    import cv2

    image = np.asarray(image, dtype=np.float32)

    if image.ndim != 2:
        raise ValueError("Expected a 2D image.")

    target_h, target_w = target_shape
    h, w = image.shape

    scale = min(target_h / h, target_w / w)

    new_h = max(1, round(h * scale))
    new_w = max(1, round(w * scale))

    resized = cv2.resize(
        image,
        (new_w, new_h),
        interpolation=cv2.INTER_AREA
    )

    output = np.zeros(
        (target_h, target_w),
        dtype=np.float32
    )

    top = (target_h - new_h) // 2
    left = (target_w - new_w) // 2

    output[
        top:top + new_h,
        left:left + new_w
    ] = resized

    return output



def percentile_normalize(
    image,
    lower_percentile=1.0,
    upper_percentile=99.0,
):
    """Normalize image intensities using positive-pixel percentiles.

    Compute percentile bounds from positive image intensities,
    clip values to those bounds, and scale the result to [0, 1].
    Background values at or below zero are mapped to zero.

    Parameters
    ----------
    image : array-like of shape (H, W)
        Input two-dimensional image.

    lower_percentile : float, default=1.0
        Lower percentile of positive image intensities.

    upper_percentile : float, default=99.0
        Upper percentile of positive image intensities.

    Returns
    -------
    normalized : numpy.ndarray
        Percentile-normalized float32 image in [0, 1].

    Raises
    ------
    ValueError
        If the image is invalid, percentile bounds are invalid,
        or positive intensities have insufficient variation.
    """
    image = np.asarray(image, dtype=np.float32)

    if image.ndim != 2 or image.size == 0:
        raise ValueError("Expected a nonempty 2D image.")

    if not np.isfinite(image).all():
        raise ValueError("Image contains nonfinite values.")

    if not (0 <= lower_percentile < upper_percentile <= 100):
        raise ValueError("Invalid percentile range.")

    positive = image[image > 0]

    if positive.size == 0:
        raise ValueError("Image contains no positive intensities.")

    lower, upper = np.percentile(
        positive,
        [lower_percentile, upper_percentile],
    )

    if upper <= lower:
        raise ValueError(
            "Insufficient intensity variation for normalization."
        )

    normalized = np.clip(
        (image - lower) / (upper - lower),
        0.0,
        1.0,
    )

    return normalized.astype(np.float32)


def tissue_percentile_normalize(
    image,
    tissue_mask,
    lower_percentile=0.5,
    upper_percentile=99.5,
    mask_background=True,
):
    """Normalize image intensities using tissue-only percentiles.

    Calculate percentile bounds from pixels inside a binary
    tissue mask. Clip and normalize the image to [0, 1],
    optionally setting background pixels to zero.

    Parameters
    ----------
    image : array-like of shape (H, W)
        Input two-dimensional image.

    tissue_mask : array-like of shape (H, W)
        Binary tissue mask. Nonzero values indicate tissue.

    lower_percentile : float, default=0.5
        Lower percentile of tissue intensities.

    upper_percentile : float, default=99.5
        Upper percentile of tissue intensities.

    mask_background : bool, default=True
        If True, set pixels outside the tissue mask to zero.

    Returns
    -------
    normalized : numpy.ndarray
        Tissue-normalized float32 image in [0, 1].

    Raises
    ------
    ValueError
        If image or mask dimensions are invalid, shapes differ,
        percentile bounds are invalid, or tissue intensities
        have insufficient variation.
    """
    image = np.asarray(image, dtype=np.float32)
    tissue_mask = np.asarray(tissue_mask)

    if image.ndim != 2 or image.size == 0:
        raise ValueError("Expected a nonempty 2D image.")

    if tissue_mask.ndim != 2:
        raise ValueError("Expected a 2D tissue mask.")

    if image.shape != tissue_mask.shape:
        raise ValueError("Image and tissue mask shapes must match.")

    if not np.isfinite(image).all():
        raise ValueError("Image contains nonfinite values.")

    if not np.isfinite(tissue_mask).all():
        raise ValueError("Tissue mask contains nonfinite values.")

    if not (0 <= lower_percentile < upper_percentile <= 100):
        raise ValueError("Invalid percentile range.")

    tissue_mask = tissue_mask.astype(bool)

    tissue_pixels = image[tissue_mask]

    if tissue_pixels.size == 0:
        raise ValueError("Tissue mask contains no foreground pixels.")

    lower, upper = np.percentile(
        tissue_pixels,
        [lower_percentile, upper_percentile],
    )

    if upper <= lower:
        raise ValueError(
            "Insufficient tissue intensity variation."
        )

    normalized = np.clip(
        (image - lower) / (upper - lower),
        0.0,
        1.0,
    )

    if mask_background:
        normalized[~tissue_mask] = 0.0

    return normalized.astype(np.float32)


def threshold_lsfm_tissue_adaptive(
    image,
    tissue_mask,
    lower_percentile=5
):
    """Set the darkest tissue pixels of an LSFM image to 0 ("Adaptive P5" in the EDA).

    The threshold is a percentile of the intensities inside the tissue mask, so it adapts to each image instead of
    being a fixed global cutoff. Pixels outside the mask are left unchanged.

    Parameters
    ----------
    image : numpy.ndarray
        2D LSFM image (normalized, e.g. by ``tissue_percentile_normalize``).
    tissue_mask : numpy.ndarray of bool
        Tissue pixels, same shape as ``image``.
    lower_percentile : float
        Percentile of the tissue intensities below which tissue pixels are set to 0.

    Returns
    -------
    thresholded : numpy.ndarray
        float32 copy of the image with the dark tissue pixels set to 0.
    adaptive_threshold : float
        The intensity threshold used.

    Raises
    ------
    ValueError
        If the shapes differ or the mask is empty.
    """
    image = np.asarray(image, dtype=np.float32)
    mask = np.asarray(tissue_mask, dtype=bool)

    if image.shape != mask.shape:
        raise ValueError("Image and tissue mask shapes must match.")

    tissue_values = image[mask]

    if tissue_values.size == 0:
        raise ValueError("Tissue mask contains no foreground pixels.")

    adaptive_threshold = np.percentile(
        tissue_values,
        lower_percentile
    )

    thresholded = image.copy()
    thresholded[mask & (image < adaptive_threshold)] = 0.0

    return thresholded, adaptive_threshold


def create_robust_tissue_mask(
    image,
    sigma=2.0,
    lower_percentile=1.0,
    upper_percentile=99.5,
    morphology_radius=3,
    otsu_factor=0.65,
    min_component_fraction=0.005,
):
    """Generate a robust tissue mask from a 2D image.

    Apply Gaussian smoothing, positive-pixel percentile scaling,
    adjusted Otsu thresholding, morphological cleanup, and
    connected-component filtering.

    Parameters
    ----------
    image : array-like of shape (H, W)
        Input two-dimensional image.

    sigma : float, default=2.0
        Gaussian smoothing standard deviation.

    lower_percentile : float, default=1.0
        Lower percentile used for intensity scaling.

    upper_percentile : float, default=99.5
        Upper percentile used for intensity scaling.

    morphology_radius : int, default=3
        Disk radius for morphological opening and closing.

    otsu_factor : float, default=0.65
        Multiplier applied to the Otsu threshold.
        Values below 1.0 allow more inclusive tissue detection.

    min_component_fraction : float, default=0.005
        Minimum connected-component area relative to the
        largest detected component.

    Returns
    -------
    mask : numpy.ndarray
        Binary tissue mask as float32, with 1 indicating tissue
        and 0 indicating background.

    Raises
    ------
    ValueError
        If the input or parameters are invalid, intensity
        variation is insufficient, or no tissue is detected.
    """
    from scipy.ndimage import gaussian_filter, binary_fill_holes
    from skimage.filters import threshold_otsu
    from skimage.morphology import (
        closing,
        opening,
        disk,
    )
    from skimage.measure import label

    image = np.asarray(image, dtype=np.float32)

    # Step 1 — Validate image and parameters.
    if image.ndim != 2 or image.size == 0:
        raise ValueError("Expected a nonempty 2D image.")

    if not np.isfinite(image).all():
        raise ValueError("Image contains nonfinite values.")

    if not np.isfinite(sigma) or sigma < 0:
        raise ValueError("sigma must be finite and nonnegative.")

    if not (0 <= lower_percentile < upper_percentile <= 100):
        raise ValueError("Invalid percentile range.")

    if (
        not isinstance(morphology_radius, (int, np.integer))
        or morphology_radius < 0
    ):
        raise ValueError(
            "morphology_radius must be a nonnegative integer."
        )

    if not (0 < otsu_factor <= 1):
        raise ValueError("otsu_factor must be in (0, 1].")

    if not (0 <= min_component_fraction <= 1):
        raise ValueError(
            "min_component_fraction must be between 0 and 1."
        )

    # Step 2 — Gaussian smoothing.
    smoothed = gaussian_filter(image, sigma=sigma)

    # Step 3 — Robust percentile scaling.
    positive = smoothed[smoothed > 0]

    if positive.size == 0:
        raise ValueError("No positive image pixels found.")

    lower, upper = np.percentile(
        positive,
        [lower_percentile, upper_percentile],
    )

    if upper <= lower:
        raise ValueError("Insufficient intensity variation.")

    normalized = np.clip(
        (smoothed - lower) / (upper - lower),
        0.0,
        1.0,
    )

    # Step 4 — Adjusted Otsu thresholding.
    otsu_threshold = threshold_otsu(normalized)
    mask = normalized > (otsu_factor * otsu_threshold)

    # Step 5 — Morphological cleanup.
    footprint = disk(morphology_radius)

    mask = closing(mask, footprint=footprint)
    mask = opening(mask, footprint=footprint)
    mask = binary_fill_holes(mask)

    # Step 6 — Connected-component filtering.
    labeled = label(mask, connectivity=2)
    component_sizes = np.bincount(labeled.ravel())

    component_sizes[0] = 0
    largest_size = component_sizes.max()

    if largest_size == 0:
        raise ValueError("No tissue component detected.")

    minimum_size = max(
        1,
        int(largest_size * min_component_fraction),
    )

    keep_labels = np.flatnonzero(
        component_sizes >= minimum_size
    )
    keep_labels = keep_labels[keep_labels != 0]

    mask = np.isin(labeled, keep_labels)

    return mask.astype(np.float32)




def plot_image_appearance_contrast(lsfm, psoct_ref, save_path=None):
    """Reproduce EDA Figure 1: LSFM and PS-OCT appearance under full-range and 1st-99th percentile display limits.

    The images must already be prepared for display: this function does not normalize, resize or reorient them.

    Parameters
    ----------
    lsfm : numpy.ndarray
        2D LSFM image.
    psoct_ref : numpy.ndarray
        2D PS-OCT reflectivity image.
    save_path : str or pathlib.Path, optional
        Where to save the figure (300 dpi); not saved if None.

    Returns
    -------
    fig : matplotlib.figure.Figure
    axes : numpy.ndarray of matplotlib.axes.Axes
        2 x 2: LSFM full range, LSFM percentile, PS-OCT full range, PS-OCT percentile.
    """
    import numpy as np
    import matplotlib.pyplot as plt

    lsfm = np.asarray(lsfm)
    psoct_ref = np.asarray(psoct_ref)

    fig, axes = plt.subplots(
        2, 2, figsize=(13, 11), constrained_layout=True
    )

    panels = [
        (axes[0, 0], lsfm, "full", "(a)"),
        (axes[0, 1], lsfm, "percentile", "(b)"),
        (axes[1, 0], psoct_ref, "full", "(c)"),
        (axes[1, 1], psoct_ref, "percentile", "(d)"),
    ]

    for ax, image, mode, label in panels:
        if mode == "full":
            vmin, vmax = np.min(image), np.max(image)
        else:
            vmin, vmax = np.percentile(image, [1, 99])

        ax.imshow(
            image.T,
            cmap="gray",
            origin="upper",
            vmin=vmin,
            vmax=vmax,
        )

        ax.set_xlabel("Left (L) Coordinate")
        ax.set_ylabel("Posterior (P) Coordinate")

        ax.text(
            0.02, 0.97, label,
            transform=ax.transAxes,
            fontsize=12,
            fontweight="bold",
            color="white",
            ha="left",
            va="top",
        )

    if save_path is not None:
        fig.savefig(
            save_path,
            dpi=300,
            bbox_inches="tight",
            facecolor="white",
        )

    return fig, axes




def get_landmark_distribution(lsfm_points, psoct_points):
    """Extract and validate corresponding anatomical landmark coordinates.

    Prepare two-dimensional LSFM and PS-OCT landmark coordinates
    for exploratory visualization and correspondence inspection.
    Preserve the original landmark ordering and coordinate values.

    No image resizing, normalization, coordinate scaling, or
    geometric transformation is performed.

    Parameters
    ----------
    lsfm_points : array-like of shape (N, 2) or (N, 3)
        Anatomical landmark coordinates in the LSFM image.
        Each row represents one landmark.

    psoct_points : array-like of shape (N, 2) or (N, 3)
        Corresponding anatomical landmark coordinates in the
        PS-OCT image, in the same landmark order as LSFM.

    Returns
    -------
    lsfm_xy : numpy.ndarray of shape (N, 2)
        Validated LSFM landmark coordinates as float64.

    psoct_xy : numpy.ndarray of shape (N, 2)
        Validated PS-OCT landmark coordinates as float64.

    Raises
    ------
    ValueError
        If the arrays have invalid dimensions, incompatible
        shapes, no landmarks, or nonfinite coordinate values.

    Notes
    -----
    For BCM Section 097, the expected input consists of
    20 corresponding anatomical landmark pairs.

    This function extracts the first two coordinates from
    each landmark without changing their coordinate system.
    Coordinate compatibility with the displayed image must
    be verified separately.
    """
    import numpy as np

    lsfm = np.asarray(lsfm_points, dtype=np.float64)
    psoct = np.asarray(psoct_points, dtype=np.float64)

    if lsfm.ndim != 2 or psoct.ndim != 2:
        raise ValueError("Landmark arrays must be two-dimensional.")

    if lsfm.shape[1] not in (2, 3):
        raise ValueError("LSFM landmarks must have 2 or 3 coordinates.")

    if psoct.shape[1] not in (2, 3):
        raise ValueError("PS-OCT landmarks must have 2 or 3 coordinates.")

    if lsfm.shape[0] == 0 or psoct.shape[0] == 0:
        raise ValueError("Landmark arrays must not be empty.")

    if lsfm.shape[0] != psoct.shape[0]:
        raise ValueError(
            "LSFM and PS-OCT landmark counts must match."
        )

    lsfm_xy = lsfm[:, :2].copy()
    psoct_xy = psoct[:, :2].copy()

    if not np.isfinite(lsfm_xy).all():
        raise ValueError("LSFM landmarks contain nonfinite coordinates.")

    if not np.isfinite(psoct_xy).all():
        raise ValueError("PS-OCT landmarks contain nonfinite coordinates.")

    return lsfm_xy, psoct_xy


def load_markup_points(path):
    """Load anatomical landmarks from a 3D Slicer markup JSON file.

    Some exported files repeat every control point (the section 097 PS-OCT file lists its 20 landmarks four times);
    exact repeats (same label and position) are kept once, in order of first appearance.

    Parameters
    ----------
    path : str or pathlib.Path
        Path to the landmark markup JSON file.

    Returns
    -------
    numpy.ndarray
        Landmark coordinates with shape (20, 3), in the
        original LPS coordinate system.

    Raises
    ------
    ValueError
        If the markup structure, coordinate system, or
        landmark coordinates do not meet expectations.
    """
    import json
    import numpy as np

    with open(path, "r") as file:
        data = json.load(file)

    markups = data["markups"]

    if len(markups) != 1:
        raise ValueError("Expected exactly one markup group.")

    if markups[0].get("coordinateSystem") != "LPS":
        raise ValueError("Expected LPS landmark coordinates.")

    # Keep the first occurrence of each label; a repeated label must repeat the same position.
    first = {}
    for point in markups[0]["controlPoints"]:
        label, position = point["label"], np.asarray(point["position"], dtype=np.float64)
        if label not in first:
            first[label] = position
        elif not np.allclose(first[label], position):
            raise ValueError(f"Landmark {label!r} appears twice with different positions.")
    points = np.asarray(list(first.values()), dtype=np.float64)

    if points.shape != (20, 3) or not np.isfinite(points).all():
        raise ValueError("Expected 20 finite 3D landmark coordinates.")

    return points


def plot_landmark_distribution(
    lsfm,
    psoct_ref,
    lsfm_points,
    psoct_points,
    save_path=None,
):
    """Plot anatomical landmark distributions for BCM Section 097.

    Display the LSFM and PS-OCT reflectivity images with their
    20 corresponding anatomical landmarks in a two-panel figure.

    The images are transposed for display, and grayscale contrast
    is determined using the 1st and 99th intensity percentiles.
    No image resizing, normalization, or landmark transformation
    is performed.

    Parameters
    ----------
    lsfm : array-like of shape (H, W)
        Original full-resolution LSFM image.

    psoct_ref : array-like of shape (H, W)
        Original full-resolution PS-OCT reflectivity image.

    lsfm_points : array-like of shape (20, 2)
        LSFM landmark coordinates in displayed image axes.

    psoct_points : array-like of shape (20, 2)
        Corresponding PS-OCT landmark coordinates in displayed axes.

    save_path : str or pathlib.Path, optional
        Output path for the figure. If None, the figure is not saved.

    Returns
    -------
    fig : matplotlib.figure.Figure
        Generated two-panel figure.

    axes : numpy.ndarray
        Array containing the two Matplotlib axes.

    Raises
    ------
    ValueError
        If image dimensions, landmark shapes, coordinate values,
        or landmark bounds are invalid.
    """
    import numpy as np
    import matplotlib.pyplot as plt

    datasets = [
        (np.asarray(lsfm).squeeze(),
         np.asarray(lsfm_points, dtype=float),
         "LSFM", "(a)"),
        (np.asarray(psoct_ref).squeeze(),
         np.asarray(psoct_points, dtype=float),
         "PS-OCT Reflectivity", "(b)"),
    ]

    for image, points, name, _ in datasets:
        if image.ndim != 2 or image.size == 0:
            raise ValueError(f"{name}: expected a nonempty 2D image.")

        if not np.isfinite(image).all():
            raise ValueError(f"{name}: image contains nonfinite values.")

        if points.shape != (20, 2) or not np.isfinite(points).all():
            raise ValueError(f"{name}: expected 20 finite 2D landmarks.")

        height, width = image.T.shape

        if not np.all(
            (points[:, 0] >= 0)
            & (points[:, 0] < width)
            & (points[:, 1] >= 0)
            & (points[:, 1] < height)
        ):
            raise ValueError(f"{name}: landmarks outside image bounds.")

    fig, axes = plt.subplots(1, 2, figsize=(15, 6.5))

    for ax, (image, points, name, panel) in zip(axes, datasets):
        low, high = np.percentile(image, [1, 99])
        height, width = image.T.shape

        ax.imshow(
            image.T,
            cmap="gray",
            origin="upper",
            vmin=low,
            vmax=high,
            interpolation="nearest",
        )

        ax.scatter(
            points[:, 0],
            points[:, 1],
            s=75,
            c="cyan",
            edgecolors="black",
            linewidths=0.8,
            zorder=3,
        )

        for i, (x, y) in enumerate(points):
            ax.annotate(
                str(i + 1),
                xy=(x, y),
                xytext=(6, 6),
                textcoords="offset points",
                color="yellow",
                fontsize=12,
                fontweight="bold",
                annotation_clip=False,
                zorder=4,
            )

        ax.set_xlabel(
            "Image Axis 0 (pixels)",
            fontsize=14,
            fontweight="bold",
            labelpad=8,
        )
        ax.set_ylabel(
            "Image Axis 1 (pixels)",
            fontsize=14,
            fontweight="bold",
            labelpad=8,
        )
        ax.tick_params(
            axis="both",
            which="major",
            labelsize=13,
            width=1.0,
            length=4,
        )

        ax.text(
            0.02, 0.98,
            panel,
            transform=ax.transAxes,
            color="white",
            fontsize=16,
            fontweight="bold",
            va="top",
            ha="left",
            bbox=dict(
                facecolor="black",
                edgecolor="none",
                alpha=0.65,
                pad=2,
            ),
        )

        ax.text(
            0.5, -0.17,
            f"{name} — {image.shape[0]} × {image.shape[1]} pixels",
            transform=ax.transAxes,
            ha="center",
            va="top",
            fontsize=12,
            fontweight="bold",
            color="black",
            clip_on=False,
        )

        ax.set_xlim(0, width - 1)
        ax.set_ylim(height - 1, 0)

    fig.subplots_adjust(
        left=0.06,
        right=0.99,
        top=0.97,
        bottom=0.12,
        wspace=0.18,
    )

    if save_path is not None:
        fig.savefig(
            save_path,
            dpi=300,
            bbox_inches="tight",
            pad_inches=0.08,
            facecolor="white",
        )

    return fig, axes




def prepare_landmark_eda_grid(
    image,
    landmarks,
    target_shape=(512, 352),
):
    """Prepare an image and corresponding landmarks for anatomical EDA.

    Resize the image while preserving its aspect ratio, pad dimensions
    to multiples of 16, and center-pad to the requested target shape.
    Transform landmarks using the same resizing and padding geometry.

    Landmarks follow the (x, y) display convention for image.T:
    x corresponds to the original image row dimension, and y
    corresponds to the original image column dimension.

    No intensity normalization, tissue masking, or orientation
    correction is performed.

    Parameters
    ----------
    image : array-like of shape (H, W)
        Original two-dimensional anatomical image.

    landmarks : array-like of shape (N, 2)
        Anatomical landmark coordinates in image.T display convention.

    target_shape : tuple of int, default=(512, 352)
        Final image dimensions before display transposition.

    Returns
    -------
    prepared_image : numpy.ndarray
        Resized and padded image of shape target_shape.

    prepared_landmarks : numpy.ndarray of shape (N, 2)
        Corresponding transformed landmark coordinates.

    Raises
    ------
    ValueError
        If image dimensions, landmark coordinates, or target shape
        are invalid, or transformed landmarks fall outside the image.
    """
    image = np.asarray(image)
    landmarks = np.asarray(landmarks, dtype=np.float64)

    # Step 1 — Validate image.
    if image.ndim != 2 or image.size == 0:
        raise ValueError("Expected a nonempty 2D image.")

    if not np.isfinite(image).all():
        raise ValueError("Image contains nonfinite values.")

    # Step 2 — Validate landmarks.
    if (
        landmarks.ndim != 2
        or landmarks.shape[1] != 2
        or landmarks.shape[0] == 0
    ):
        raise ValueError("Expected landmarks of shape (N, 2).")

    if not np.isfinite(landmarks).all():
        raise ValueError("Landmarks contain nonfinite coordinates.")

    # Step 3 — Validate target dimensions.
    if (
        len(target_shape) != 2
        or any(
            not isinstance(dim, (int, np.integer)) or dim <= 0
            for dim in target_shape
        )
    ):
        raise ValueError("Invalid target image shape.")

    # Step 4 — Resize while preserving aspect ratio.
    resized, _, resized_shape = resize_preserve_aspect(
        image,
        max_dim=max(target_shape),
        multiple=16,
    )

    # Step 5 — Center-pad to the final EDA dimensions.
    prepared_image, padding_offset = pad_to_shape(
        resized,
        target_shape,
    )

    # Step 6 — Apply the same geometry to landmarks.
    prepared_landmarks = resize_landmarks(
        landmarks,
        original_shape=image.shape,
        resized_shape=resized_shape,
        padding_offset=padding_offset,
    )

    # Step 7 — Verify landmarks remain within the image.
    height, width = prepared_image.shape

    within_bounds = (
        (prepared_landmarks[:, 0] >= 0)
        & (prepared_landmarks[:, 0] < height)
        & (prepared_landmarks[:, 1] >= 0)
        & (prepared_landmarks[:, 1] < width)
    )

    if not np.all(within_bounds):
        raise ValueError(
            "Transformed landmarks fall outside the prepared image."
        )

    return prepared_image, prepared_landmarks




def flip_image_and_landmarks_vertical(image, landmarks):
    """Vertically flip a 2D image and its corresponding landmarks.

    Landmark coordinates must be in (row, column) format.
    The row coordinates are transformed consistently with
    the vertical image flip.

    Parameters
    ----------
    image : numpy.ndarray
        Input two-dimensional image.
    landmarks : numpy.ndarray
        Landmark coordinates of shape (N, 2), in (row, column) order.

    Returns
    -------
    flipped_image : numpy.ndarray
        Vertically flipped image.
    flipped_landmarks : numpy.ndarray
        Corresponding transformed landmark coordinates.
    """
    image = np.asarray(image)
    landmarks = np.asarray(landmarks, dtype=np.float64).copy()

    if image.ndim != 2:
        raise ValueError("Expected a 2D image.")

    if landmarks.ndim != 2 or landmarks.shape[1] != 2:
        raise ValueError("Expected landmarks of shape (N, 2).")

    flipped_image = np.flipud(image).copy()

    landmarks[:, 0] = image.shape[0] - 1 - landmarks[:, 0]

    return flipped_image, landmarks



def plot_orientation_landmark_comparison(
    lsfm_oriented,
    psoct_image,
    moving_points_before,
    moving_points_after,
    fixed_points,
    save_path=None,
):
    """
    Visualize LSFM orientation correction and landmark correspondences.

    Generate a three-panel comparison showing the orientation-corrected
    LSFM image, landmark correspondences before orientation correction,
    and landmark correspondences after orientation correction.

    Mean pre-registration target registration error (TRE) is calculated
    directly from the supplied landmark coordinates.

    Parameters
    ----------
    lsfm_oriented : numpy.ndarray
        Preprocessed, orientation-corrected LSFM image of shape (H, W).
    psoct_image : numpy.ndarray
        Preprocessed PS-OCT reference image of shape (H, W).
    moving_points_before : numpy.ndarray
        LSFM landmarks before orientation correction, with shape
        (N, 2), in (row, column) coordinate order.
    moving_points_after : numpy.ndarray
        LSFM landmarks after orientation correction, with shape
        (N, 2), in (row, column) coordinate order.
    fixed_points : numpy.ndarray
        Corresponding PS-OCT landmarks, with shape (N, 2),
        in (row, column) coordinate order.
    save_path : str or pathlib.Path, optional
        Output path for the figure. If None, the figure is not saved.

    Returns
    -------
    fig : matplotlib.figure.Figure
        Three-panel orientation and landmark comparison figure.
    metrics : dict
        Dictionary containing mean TRE before orientation correction,
        mean TRE after orientation correction, and percentage reduction.

    Raises
    ------
    ValueError
        If image dimensions or landmark array shapes are invalid.
    """
    import numpy as np
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    # --------------------------------------------------------
    # 1. Validate images and landmarks
    # --------------------------------------------------------

    moving_image = np.asarray(lsfm_oriented)
    fixed_image = np.asarray(psoct_image)

    before = np.asarray(moving_points_before, dtype=np.float64)
    after = np.asarray(moving_points_after, dtype=np.float64)
    fixed = np.asarray(fixed_points, dtype=np.float64)

    if moving_image.ndim != 2 or fixed_image.ndim != 2:
        raise ValueError("LSFM and PS-OCT images must be 2D.")

    if moving_image.shape != fixed_image.shape:
        raise ValueError(
            "LSFM and PS-OCT images must have matching dimensions."
        )

    if (
        before.ndim != 2
        or before.shape[1] != 2
        or before.shape != after.shape
        or before.shape != fixed.shape
        or before.shape[0] == 0
    ):
        raise ValueError(
            "Landmark arrays must have matching nonempty shapes (N, 2)."
        )

    if not all(np.isfinite(p).all() for p in (before, after, fixed)):
        raise ValueError("Landmark coordinates must be finite.")

    height, width = moving_image.shape

    # --------------------------------------------------------
    # 2. Calculate landmark TRE
    # --------------------------------------------------------

    distances_before = np.linalg.norm(
        before - fixed,
        axis=1,
    )

    distances_after = np.linalg.norm(
        after - fixed,
        axis=1,
    )

    mean_before = float(np.mean(distances_before))
    mean_after = float(np.mean(distances_after))

    reduction = (
        100.0 * (mean_before - mean_after) / mean_before
        if mean_before > 0
        else 0.0
    )

    # --------------------------------------------------------
    # 3. Create figure layout
    # --------------------------------------------------------

    fig = plt.figure(
        figsize=(10.5, 5.6),
        facecolor="white",
    )

    gs = fig.add_gridspec(
        nrows=3,
        ncols=3,
        height_ratios=[20, 0.95, 0.75],
        left=0.01,
        right=0.99,
        top=0.995,
        bottom=0.015,
        wspace=0.025,
        hspace=0.04,
    )

    axes = [
        fig.add_subplot(gs[0, i])
        for i in range(3)
    ]

    tre_ax = fig.add_subplot(gs[1, :])
    legend_ax = fig.add_subplot(gs[2, :])

    tre_ax.axis("off")
    legend_ax.axis("off")

    # --------------------------------------------------------
    # 4. Panel (a): Orientation-corrected LSFM
    # --------------------------------------------------------

    axes[0].imshow(
        moving_image,
        cmap="gray",
        vmin=0,
        vmax=1,
        origin="upper",
        interpolation="nearest",
    )

    axes[0].scatter(
        after[:, 1],
        after[:, 0],
        c="red",
        s=25,
        edgecolors="white",
        linewidths=0.5,
        zorder=3,
    )

    for index, point in enumerate(after, start=1):
        axes[0].annotate(
            str(index),
            (point[1], point[0]),
            xytext=(3, 3),
            textcoords="offset points",
            color="yellow",
            fontsize=7,
            zorder=4,
        )

    # --------------------------------------------------------
    # 5. Panels (b) and (c): Landmark correspondences
    # --------------------------------------------------------

    for ax, moving_points in zip(
        axes[1:],
        [before, after],
    ):
        ax.imshow(
            fixed_image,
            cmap="gray",
            vmin=0,
            vmax=1,
            origin="upper",
            interpolation="nearest",
        )

        for index, (moving_pt, fixed_pt) in enumerate(
            zip(moving_points, fixed),
            start=1,
        ):
            # Landmark correspondence line
            ax.plot(
                [moving_pt[1], fixed_pt[1]],
                [moving_pt[0], fixed_pt[0]],
                color="yellow",
                linewidth=0.7,
                alpha=0.9,
                zorder=2,
            )

            # Numbered PS-OCT landmark
            ax.annotate(
                str(index),
                (fixed_pt[1], fixed_pt[0]),
                xytext=(3, 3),
                textcoords="offset points",
                color="yellow",
                fontsize=7,
                zorder=5,
            )

        # LSFM landmarks
        ax.scatter(
            moving_points[:, 1],
            moving_points[:, 0],
            c="cyan",
            s=20,
            marker="o",
            zorder=3,
        )

        # PS-OCT landmarks
        ax.scatter(
            fixed[:, 1],
            fixed[:, 0],
            c="red",
            s=25,
            marker="x",
            zorder=4,
        )

    # --------------------------------------------------------
    # 6. Panel labels and display formatting
    # --------------------------------------------------------

    panel_titles = ["(a)", "(b)", "(c)"]

    for ax, panel_title in zip(axes, panel_titles):
        ax.text(
            0.02,
            0.98,
            panel_title,
            transform=ax.transAxes,
            va="top",
            ha="left",
            color="white",
            fontsize=9,
            fontweight="bold",
            bbox=dict(
                facecolor="black",
                alpha=0.55,
                edgecolor="none",
                pad=2,
            ),
            zorder=10,
        )

        ax.set_xlim(-0.5, width - 0.5)
        ax.set_ylim(height - 0.5, -0.5)
        ax.axis("off")

    # --------------------------------------------------------
    # 7. TRE summary
    # --------------------------------------------------------

    tre_ax.text(
        0.5,
        0.5,
        (
            f"Mean pre-registration TRE ({len(fixed)} landmarks): "
            f"Before: {mean_before:.2f} px  |  "
            f"After: {mean_after:.2f} px  |  "
            f"Reduction: {reduction:.1f}%"
        ),
        ha="center",
        va="center",
        fontsize=9,
        fontweight="bold",
    )

    # --------------------------------------------------------
    # 8. Landmark legend
    # --------------------------------------------------------

    legend_handles = [
        Line2D(
            [0], [0],
            marker="o",
            linestyle="None",
            color="cyan",
            label="LSFM landmarks",
            markersize=5,
        ),
        Line2D(
            [0], [0],
            marker="x",
            linestyle="None",
            color="red",
            label="PS-OCT landmarks",
            markersize=6,
        ),
        Line2D(
            [0], [0],
            color="yellow",
            linewidth=1,
            label="Landmark correspondence",
        ),
    ]

    legend_ax.legend(
        handles=legend_handles,
        loc="center",
        ncol=3,
        frameon=False,
        fontsize=8,
    )

    # --------------------------------------------------------
    # 9. Save figure
    # --------------------------------------------------------

    if save_path is not None:
        fig.savefig(
            save_path,
            dpi=400,
            bbox_inches="tight",
            pad_inches=0.015,
            facecolor="white",
        )

    # --------------------------------------------------------
    # 10. Return quantitative results
    # --------------------------------------------------------

    metrics = {
        "mean_tre_before": mean_before,
        "mean_tre_after": mean_after,
        "reduction_percent": reduction,
    }

    return fig, metrics



def prepare_cerebellum_comparison_masks(tissue_mask, exclusion_mask):
    """Prepare tissue masks with and without an excluded anatomical region.

    Generate two binary tissue masks for comparative registration
    experiments. The included mask retains the complete tissue region,
    while the excluded mask removes tissue pixels within the specified
    anatomical exclusion region.

    The original input arrays are not modified.

    Parameters
    ----------
    tissue_mask : array-like, shape (H, W)
        Binary tissue mask where True indicates tissue.
    exclusion_mask : array-like, shape (H, W)
        Binary anatomical exclusion mask where True indicates
        the region to exclude.

    Returns
    -------
    included_mask : numpy.ndarray
        Boolean tissue mask retaining the complete tissue region.
    excluded_mask : numpy.ndarray
        Boolean tissue mask excluding the specified anatomical region.
    """
    tissue = np.asarray(tissue_mask)
    exclusion = np.asarray(exclusion_mask)

    if tissue.ndim != 2 or exclusion.ndim != 2:
        raise ValueError("Both masks must be 2D arrays.")

    if tissue.shape != exclusion.shape:
        raise ValueError("Tissue and exclusion masks must have matching shapes.")

    included_mask = tissue.astype(bool, copy=True)
    excluded_mask = included_mask & ~exclusion.astype(bool)

    return included_mask, excluded_mask




def create_polygon_exclusion_mask(image_shape, polygon_rc):
    """Create a binary anatomical exclusion mask from polygon vertices.

    Generate a two-dimensional boolean mask identifying an anatomical
    region to exclude during comparative image registration experiments.

    Polygon vertices must be provided in (row, column) coordinates.
    The polygon coordinates are supplied for each imaging section,
    without hardcoded anatomical boundaries.

    Parameters
    ----------
    image_shape : tuple of int
        Image dimensions (height, width).
    polygon_rc : array-like, shape (N, 2)
        Polygon vertices in (row, column) coordinates.
        At least three finite vertices are required.

    Returns
    -------
    exclusion_mask : numpy.ndarray
        Two-dimensional boolean mask where True indicates the
        excluded anatomical region and False indicates the
        retained region.

    Raises
    ------
    ValueError
        If image dimensions are invalid, polygon vertices are
        malformed, or polygon coordinates fall outside the image.
    """
    if len(image_shape) != 2:
        raise ValueError("image_shape must be (height, width).")

    height, width = map(int, image_shape)

    if height <= 0 or width <= 0:
        raise ValueError("Image dimensions must be positive.")

    points = np.asarray(polygon_rc, dtype=np.float64)

    if points.ndim != 2 or points.shape[1] != 2:
        raise ValueError("polygon_rc must have shape (N, 2).")

    if len(points) < 3 or not np.isfinite(points).all():
        raise ValueError("Provide at least 3 finite polygon vertices.")

    if (
        (points[:, 0] < 0).any()
        or (points[:, 0] >= height).any()
        or (points[:, 1] < 0).any()
        or (points[:, 1] >= width).any()
    ):
        raise ValueError("Polygon vertices fall outside the image.")

    exclusion_mask = polygon2mask(
        (height, width),
        points
    )

    return exclusion_mask.astype(bool)


def create_tissue_mask(
    image,
    threshold=0.05,
    min_size=100,
    closing_radius=3
):
    """
    Create an automatic binary foreground/tissue mask from a
    normalized 2D image.

    Parameters
    ----------
    image : np.ndarray
        Normalized 2D image in approximately [0, 1].

    threshold : float
        Initial intensity threshold separating foreground from
        low-intensity background.

    min_size : int
        Remove small isolated foreground components.

    closing_radius : int
        Radius used for morphological closing to fill small gaps.

    Returns
    -------
    mask : np.ndarray
        Binary float32 tissue mask.
    """

    import numpy as np
    from skimage.morphology import (
        remove_small_objects,
        binary_closing,
        disk
    )
    from scipy.ndimage import binary_fill_holes

    image = np.asarray(image, dtype=np.float32)

    if image.ndim != 2:
        raise ValueError(
            f"Expected a 2D image, received shape {image.shape}."
        )

    # Initial foreground detection
    mask = image > threshold

    # Remove small isolated bright artifacts
    mask = remove_small_objects(
        mask,
        min_size=min_size
    )

    # Close small gaps within tissue
    mask = binary_closing(
        mask,
        footprint=disk(closing_radius)
    )

    # Fill enclosed holes
    mask = binary_fill_holes(mask)

    return mask.astype(np.float32)


def resize_mask_preserve_aspect(
    mask,
    target_shape=(512, 352),
    max_dim=512,
    multiple=16
):
    """Resize a mask so its long side is ``max_dim`` (aspect kept), then pad it, centred, to ``target_shape``.

    Nearest-neighbour resizing keeps the mask binary. The resized mask is first padded to a multiple of
    ``multiple`` (the registration grid), then to ``target_shape``.

    Parameters
    ----------
    mask : numpy.ndarray
        2D mask (any type; non-zero is tissue).
    target_shape : tuple of int
        Final (rows, cols).
    max_dim : int
        Length of the long side after resizing.
    multiple : int
        Each side is padded to a multiple of this.

    Returns
    -------
    numpy.ndarray
        float32 mask of shape ``target_shape`` (values 0 and 1).
    """
    from skimage.transform import resize

    mask = np.asarray(mask, dtype=bool)
    h, w = mask.shape

    scale = max_dim / max(h, w)

    new_h = int(round(h * scale))
    new_w = int(round(w * scale))

    resized = resize(
        mask.astype(np.float32),
        (new_h, new_w),
        order=0,
        preserve_range=True,
        anti_aliasing=False
    )

    pad_h = int(np.ceil(new_h / multiple) * multiple)
    pad_w = int(np.ceil(new_w / multiple) * multiple)

    padded = np.pad(
        resized,
        ((0, pad_h - new_h), (0, pad_w - new_w)),
        mode="constant"
    )

    if padded.shape[0] > target_shape[0] or padded.shape[1] > target_shape[1]:
        raise ValueError("Mask exceeds target dimensions.")

    remaining_h = target_shape[0] - padded.shape[0]
    remaining_w = target_shape[1] - padded.shape[1]

    top = remaining_h // 2
    left = remaining_w // 2

    final_mask = np.pad(
        padded,
        (
            (top, remaining_h - top),
            (left, remaining_w - left)
        ),
        mode="constant"
    )

    return final_mask.astype(np.float32)


def refine_whole_tissue_mask(mask, kernel_size=5):
    """
    Refine an existing robust Otsu-based tissue mask.

    Steps:
        1. Binary morphological closing (5x5)
        2. Binary hole filling

    This function does not alter the input mask.
    """

    mask = np.asarray(mask, dtype=bool)

    structure = np.ones(
        (kernel_size, kernel_size),
        dtype=bool
    )

    # Close small gaps and discontinuities
    closed_mask = binary_closing(
        mask,
        structure=structure,
        border_value=0
    )

    # Fill enclosed background holes
    filled_mask = binary_fill_holes(
        closed_mask
    )

    return np.asarray(
        filled_mask,
        dtype=bool
    )

