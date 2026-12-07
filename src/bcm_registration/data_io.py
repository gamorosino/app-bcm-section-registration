"""Reading the data: Slicer scenes (.mrb), landmarks and segmentations.

Each slice is one Slicer scene ``V_<slice>.mrb`` (a zip) holding the PS-OCT image (fixed), the LSFM image (moving),
their landmark lists and, for some slices, a segmentation. Files are found by name pattern wherever they sit inside
the scene, since the internal folder names differ between scenes. Segmentations can also come from NIfTI files
exported from Slicer.
"""
import glob
import json
import os
import re
import tempfile
import zipfile
from dataclasses import dataclass, field

import nibabel as nib
import nrrd
import numpy as np

# File name patterns inside a scene (both naming styles used in the scenes)
SCENE_FILES = {
    "fixed": r"^(Slice_\d+|\d+_PSOCT)_Ref\.nrrd$",
    "moving": r"^\d+_(488_small|LSFM)\.nrrd$",
    "fixed_landmarks": r"^PSOCT\.mrk\.json$",
    "moving_landmarks": r"^LSFM\.mrk\.json$",
    "segmentation": r"\.seg\.nrrd$",
}


@dataclass
class SliceData:
    """Everything read for one slice.

    Attributes
    ----------
    slice_id : str
        Three-digit slice number, e.g. ``"077"``.
    fixed, moving : numpy.ndarray
        PS-OCT and LSFM images (2D float32), each at its own full resolution.
    fixed_geom, moving_geom : dict
        Image geometry from the NRRD header (see ``read_image``).
    fixed_landmarks, moving_landmarks : dict
        ``{label number: (row, col)}`` voxel positions; empty if the scene has no landmarks.
    segmentations : dict
        ``{"fixed": mask, "moving": mask}`` on each image's grid; empty if none were found or allowed.
    seg_source : str
        Where the segmentations came from: ``"scene"``, ``"nifti"``, ``"automated"``, ``"not used"`` or ``"none"``.
    """
    slice_id: str
    fixed: np.ndarray
    moving: np.ndarray
    fixed_geom: dict
    moving_geom: dict
    fixed_landmarks: dict = field(default_factory=dict)
    moving_landmarks: dict = field(default_factory=dict)
    segmentations: dict = field(default_factory=dict)
    seg_source: str = "none"


def list_scenes(scene_dir):
    """Find the slice scenes in a folder.

    Parameters
    ----------
    scene_dir : str or pathlib.Path
        Folder with ``V_<number>.mrb`` files.

    Returns
    -------
    dict
        ``{three-digit slice id: path}``, sorted by slice.
    """
    scenes = {}
    for path in glob.glob(os.path.join(str(scene_dir), "V_*.mrb")):
        match = re.search(r"V_(\d+)\.mrb$", os.path.basename(path))
        if match:
            scenes[f"{int(match.group(1)):03d}"] = path
    return dict(sorted(scenes.items()))


def extract_scene(path, out_dir):
    """Extract the images, landmarks and segmentation of one scene.

    Parameters
    ----------
    path : str
        Scene file (.mrb).
    out_dir : str
        Folder to extract into (usually a temporary directory).

    Returns
    -------
    dict
        Extracted file path per key of ``SCENE_FILES``, or None where the scene has no such file.

    Raises
    ------
    FileNotFoundError
        If the scene lacks the PS-OCT or the LSFM image.
    """
    with zipfile.ZipFile(path) as zf:
        names = [n for n in zf.namelist() if not n.endswith("/")]
        files = {}
        for key, pattern in SCENE_FILES.items():
            hits = [n for n in names if re.search(pattern, os.path.basename(n))]
            files[key] = zf.extract(hits[0], out_dir) if hits else None
    for key in ("fixed", "moving"):
        if not files[key]:
            raise FileNotFoundError(f"No {key} image ({SCENE_FILES[key]}) in {path}")
    return files


def read_tear_mask(scene_path, shape):
    """Read a tear mask: the segmentation in a Slicer scene drawn on the full-resolution PS-OCT grid.

    Every segment counts (e.g. one per tear). The scenes made for this (``results/slice<id>_affine_only/``) hold the
    affine-aligned LSFM and the PS-OCT on the PS-OCT grid, so the mask lines up with the fixed image pixel for pixel.

    Parameters
    ----------
    scene_path : str or pathlib.Path
        Scene (.mrb) with one segmentation (.seg.nrrd).
    shape : tuple
        Full-resolution PS-OCT shape the mask must match.

    Returns
    -------
    numpy.ndarray
        Boolean mask of ``shape``; True in torn or missing tissue.

    Raises
    ------
    ValueError
        If the scene has no segmentation or it is not on a grid of ``shape``.
    """
    with zipfile.ZipFile(scene_path) as zf, tempfile.TemporaryDirectory() as tmp:
        names = [n for n in zf.namelist() if n.endswith(".seg.nrrd")]
        if not names:
            raise ValueError(f"No segmentation (.seg.nrrd) in {scene_path}")
        data, header = nrrd.read(zf.extract(names[0], tmp))
    offset = [int(v) for v in str(header.get("Segmentation_ReferenceImageExtentOffset", "0 0 0")).split()]
    mask = data > 0
    if mask.ndim == 4:   # several layers (overlapping segments): tissue in any of them
        mask = mask.any(axis=0)
    mask = np.squeeze(mask)
    if any(offset) or mask.shape != tuple(shape):
        raise ValueError(f"Tear mask in {scene_path} has shape {mask.shape} (offset {offset}); expected the full "
                         f"PS-OCT grid {tuple(shape)}")
    return mask


def read_image(path):
    """Read a 2D slice stored as a NRRD volume.

    Parameters
    ----------
    path : str
        NRRD file.

    Returns
    -------
    image : numpy.ndarray
        2D float32 image (singleton axes removed).
    geom : dict
        ``origin`` and ``dirs`` (space directions), ``keep`` (non-singleton axes), ``sign`` (flips to LPS) and
        ``shape3d`` (original shape), used to place landmarks and to write NIfTI files.
    """
    data, header = nrrd.read(path)
    # sign flips that turn the volume's space into LPS (Slicer markups are always LPS)
    sign = np.array([-1, -1, 1.0]) if "right" in header.get("space", "left") else np.ones(3)
    geom = {"origin": np.asarray(header["space origin"], float), "dirs": np.asarray(header["space directions"], float),
            "keep": [i for i, s in enumerate(data.shape) if s > 1], "sign": sign, "shape3d": data.shape}
    image = np.squeeze(data).astype(np.float32)
    if image.ndim != 2:
        raise ValueError(f"Expected a 2D slice in {path}, got shape {data.shape}")
    return image, geom


def physical_to_index(points, geom):
    """Convert LPS positions to voxel indices.

    Parameters
    ----------
    points : numpy.ndarray
        (n, 3) positions in LPS millimetres.
    geom : dict
        Geometry from ``read_image``.

    Returns
    -------
    numpy.ndarray
        (n, 2) voxel indices along the image's non-singleton axes.
    """
    p = points * geom["sign"]
    idx = np.linalg.solve(geom["dirs"].T, (p - geom["origin"]).T).T
    return idx[:, geom["keep"]]


def read_landmarks(path, geom):
    """Read a Slicer landmark list (.mrk.json).

    Parameters
    ----------
    path : str
        Markups file with LPS coordinates; labels end in a number (``PSOCT-7``, ``LSFM-7``) that pairs the lists.
    geom : dict
        Geometry of the image the landmarks were placed on.

    Returns
    -------
    dict
        ``{label number (str): (row, col) voxel position}``; the first occurrence of each label is kept.
    """
    with open(path) as f:
        markups = json.load(f)["markups"][0]
    if markups.get("coordinateSystem", "LPS") != "LPS":
        raise ValueError(f"Expected LPS coordinates in {path}")
    points = {}
    for cp in markups["controlPoints"]:
        points.setdefault(cp["label"].rsplit("-", 1)[-1], np.array(cp["position"], float))
    return dict(zip(points, physical_to_index(np.array(list(points.values())), geom)))


def read_scene_segmentation(path, fixed_geom, fixed_shape, moving_geom, moving_shape):
    """Read a Slicer segmentation (.seg.nrrd) with segments named like ``PS-OCT`` and ``LSFM``.

    Overlapping segments sit in separate layers of the file, so each segment is complete.

    Parameters
    ----------
    path : str
        Segmentation file.
    fixed_geom, moving_geom : dict
        Geometries of the PS-OCT and LSFM images.
    fixed_shape, moving_shape : tuple
        Shapes of the PS-OCT and LSFM images.

    Returns
    -------
    dict
        ``{"fixed": mask, "moving": mask}`` (boolean, each on its own image's grid) for the segments found.
    """
    data, header = nrrd.read(path)
    if data.ndim == 3:
        data = data[None]
    sign = np.array([-1, -1, 1.0]) if "right" in header.get("space", "left") else np.ones(3)   # to LPS
    seg_origin = np.asarray(header["space origin"], float) * sign
    out, i = {}, 0
    while f"Segment{i}_Name" in header:
        name = header[f"Segment{i}_Name"].upper().replace("-", "").replace(" ", "")
        key = "fixed" if "PSOCT" in name else "moving" if "LSFM" in name else None
        if key:
            mask = np.squeeze(data[int(header.get(f"Segment{i}_Layer", 0))] == int(header[f"Segment{i}_LabelValue"]))
            geom, shape = (fixed_geom, fixed_shape) if key == "fixed" else (moving_geom, moving_shape)
            offset = np.round(physical_to_index(seg_origin[None], geom)[0]).astype(int)
            src = tuple(slice(max(0, -o), min(m, s - o)) for o, m, s in zip(offset, mask.shape, shape))
            dst = tuple(slice(max(0, o), max(0, o) + (sl.stop - sl.start)) for o, sl in zip(offset, src))
            out[key] = np.zeros(shape, bool)
            out[key][dst] = mask[src]
        i += 1
    return out


def read_segmentation_files(slice_id, seg_dir, seg_files, fixed_shape, moving_shape):
    """Read segmentations exported from Slicer as NIfTI, one file per image.

    Parameters
    ----------
    slice_id : str
        Three-digit slice number, filled into the file name patterns.
    seg_dir : str or pathlib.Path
        Folder with the files.
    seg_files : dict
        ``{"fixed": pattern, "moving": pattern}``, e.g. ``"PS-OCT-Segment-{slice}.nii"``.
    fixed_shape, moving_shape : tuple
        Expected shapes (each file must match its image).

    Returns
    -------
    dict
        ``{"fixed": mask, "moving": mask}`` for whichever files exist.
    """
    out = {}
    for key, shape in (("fixed", fixed_shape), ("moving", moving_shape)):
        path = os.path.join(str(seg_dir), seg_files[key].format(slice=slice_id))
        if not os.path.exists(path):
            continue
        seg = np.squeeze(np.asarray(nib.load(path).dataobj))
        if seg.shape != shape:
            raise ValueError(f"{path} is {seg.shape}, but the image is {shape}")
        labels = sorted(set(np.unique(seg).tolist()) - {0})
        if len(labels) > 1:
            print(f"  WARNING: {os.path.basename(path)} holds labels {labels}, so segments were exported together and "
                  f"may overwrite each other where they overlap; using label {labels[0]}. Export each segment on its own.")
        out[key] = seg == labels[0] if labels else np.zeros(shape, bool)
    return out


def load_slice(slice_id, scene_path, seg_dir, seg_files, use_manual_segmentations=True):
    """Read one slice: images, landmarks and (optionally) manual segmentations.

    The scene's own segmentation is preferred (its layers keep overlapping segments intact); otherwise NIfTI files
    in ``seg_dir`` are used.

    Parameters
    ----------
    slice_id : str
        Three-digit slice number.
    scene_path : str
        Scene file (.mrb).
    seg_dir : str or pathlib.Path
        Folder with NIfTI segmentations.
    seg_files : dict
        File name patterns, see ``read_segmentation_files``.
    use_manual_segmentations : bool
        If False, no segmentation is read (``seg_source`` is ``"not used"``).

    Returns
    -------
    SliceData
    """
    with tempfile.TemporaryDirectory() as tmp:
        files = extract_scene(scene_path, tmp)
        fixed, fixed_geom = read_image(files["fixed"])
        moving, moving_geom = read_image(files["moving"])
        data = SliceData(slice_id, fixed, moving, fixed_geom, moving_geom)
        if files["fixed_landmarks"] and files["moving_landmarks"]:
            data.fixed_landmarks = read_landmarks(files["fixed_landmarks"], fixed_geom)
            data.moving_landmarks = read_landmarks(files["moving_landmarks"], moving_geom)
        if not use_manual_segmentations:
            data.seg_source = "not used"
            return data
        if files["segmentation"]:
            data.segmentations = read_scene_segmentation(files["segmentation"], fixed_geom, fixed.shape,
                                                         moving_geom, moving.shape)
    if len(data.segmentations) == 2:
        data.seg_source = "scene"
    else:
        data.segmentations = read_segmentation_files(slice_id, seg_dir, seg_files, fixed.shape, moving.shape)
        data.seg_source = "nifti" if len(data.segmentations) == 2 else "none"
    return data
