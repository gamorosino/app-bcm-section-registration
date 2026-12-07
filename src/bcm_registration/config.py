"""Experiment configuration.

Every setting the pipeline uses lives in one ``ExperimentConfig``, grouped by stage. Experiments are stored as small
JSON files in ``configs/`` that only list what differs from the defaults below, and are loaded with
``ExperimentConfig.from_json``.
"""
import json
from dataclasses import dataclass, field, fields, is_dataclass
from pathlib import Path

# Repository root (this file is src/bcm_registration/config.py). Relative paths in a config are resolved against it,
# so results do not depend on the folder a script or notebook is started from.
REPO_ROOT = Path(__file__).resolve().parents[2]

# Cerebellum outline on PS-OCT slice 77, as (column, row) in full-resolution PS-OCT pixels. It is drawn once and carried
# to every other slice automatically (see cerebellum.py).
CEREBELLUM_POLYGON_077 = [
    (5150, 8700), (5350, 8350), (5800, 8000), (6250, 7680), (6600, 7580), (7000, 7550), (7350, 7800), (7600, 8400),
    (7750, 9100), (7750, 9950), (7500, 10350), (7350, 10950), (6950, 11450), (6450, 11650), (5750, 11700),
    (5450, 11500), (5250, 11250), (5080, 11050), (5000, 10200), (4880, 9800), (4860, 9300), (4960, 9000)]

# The preprocessing comparison: column title -> experiment (configs/<name>.json, results/<name>/)
PREPROCESSING_EXPERIMENTS = {
    "No preprocessing": "pre_none",
    "Clipping only (Sophia)": "pre_clip_percentile",
    "Log only": "pre_log",
    "Adaptive threshold only (Aryun)": "pre_adaptive_threshold",
    "Normalization only (Raisha)": "pre_norm_roi",
    "Tissue segmentation only": "pre_tissue_seg",
    "All steps": "pre_all",
}
COMPARISON_SLICES = ["077", "097", "099", "103"]

# The tear-mask comparison: column title -> (experiment without, experiment with the tear masks), on slices 97 and 99.
# Rows are (row label, slice, {column title: experiment}): each slice without, then with, the tear masks.
TEAR_EXPERIMENTS = {
    "Threshold clipping (Sophia)": ("pre_clip_percentile", "pre_clip_percentile_tear"),
    "Tissue segmentation": ("pre_tissue_seg", "pre_tissue_seg_tear"),
    "Clipping + tissue segmentation": ("pre_clip_tissue_seg", "pre_clip_tissue_seg_tear"),
    "All steps": ("pre_all", "pre_all_tear"),
}
TEAR_TABLE_EXPERIMENTS = {title + suffix: names[masked] for title, names in TEAR_EXPERIMENTS.items()
                          for masked, suffix in ((0, ""), (1, " + tear mask"))}
TEAR_ROWS = [(s + suffix, s, {title: names[masked] for title, names in TEAR_EXPERIMENTS.items()})
             for s in ("097", "099") for masked, suffix in ((0, ""), (1, " tear-masked"))]

# The Hausdorff (HD95) comparison: clipping, tissue segmentation, both, and all steps
HAUSDORFF_EXPERIMENTS = {
    "Threshold clipping (Sophia)": "pre_clip_percentile",
    "Tissue segmentation": "pre_tissue_seg",
    "Clipping + tissue segmentation": "pre_clip_tissue_seg",
    "All steps": "pre_all",
}


@dataclass
class PathsConfig:
    """Where the data is read from and results are written to (relative to the repository root)."""
    scene_dir: str = "data/derivatives/Vlad/tract-tracing/ControlPoints"   # Slicer scenes, one V_<slice>.mrb per slice
    seg_dir: str = "data/nifti"                                            # manual segmentations exported from Slicer
    results_dir: str = "results"                                           # each experiment writes to results/<name>/
    models_dir: str = "models"                                             # trained VoxelMorph weights, models/<name>/

    def resolve(self, attr):
        """Absolute path of one of the folders above.

        Parameters
        ----------
        attr : str
            Field name, e.g. ``"scene_dir"``.

        Returns
        -------
        pathlib.Path
        """
        path = Path(getattr(self, attr))
        return path if path.is_absolute() else REPO_ROOT / path


@dataclass
class PreprocessingConfig:
    """The preprocessing under test: what VoxelMorph is trained on. All steps are off by default.

    Masks are always made from the original intensities. Without ``normalization`` images are min-max scaled to
    [0, 1], the minimum a network input needs.
    """
    intensity_clipping: bool = False
    clip_method: str = "percentile"         # "percentile" (of the tissue) or "nonbackground" (clip_intensity, rescaled)
    clip_percentiles: tuple = (0.5, 99.5)
    log_moving: bool = False                # log-transform the LSFM so a few very bright spots do not dominate
    adaptive_threshold: bool = False        # tissue mask from a local (adaptive) threshold; background set to 0
    adaptive_method: str = "otsu_tiles"     # "otsu_tiles" (Otsu per edge tile) or "opencv_local" (adaptive_threshold)
    adaptive_tile: int = 64                 # otsu_tiles: tile size (working pixels)
    adaptive_block_size: int = 51           # opencv_local: odd local neighborhood (working pixels)
    adaptive_c: float = 2.0                 # opencv_local: constant subtracted from the local threshold (8-bit scale)
    adaptive_local_method: str = "gaussian"  # opencv_local: "gaussian" or "mean" local threshold
    normalization: bool = False
    norm_method: str = "zscore"             # "zscore" (over the tissue) or "center_roi" (normalize_with_roi)
    tissue_segmentation: bool = False       # background set to 0 and the mask overlap loss used in training


@dataclass
class AffineConfig:
    """Orientation search and mask-based affine pre-alignment (no landmarks are used)."""
    sigmas: tuple = (8, 4, 2)               # mask blur at working resolution, coarse to fine
    iters: int = 300                        # optimizer steps per blur level
    orientation_iters: int = 150            # steps per blur level for each orientation candidate
    learning_rate: float = 2e-3
    orient_fn_weight: float = 0.3           # penalty on PS-OCT tissue left uncovered, when choosing the orientation
    cover_fn_weight: float = 0.1            # same penalty in the first affine pass (LSFM may lack parts)
    orientation_warn_margin: float = 0.002  # warn when the best orientation wins by less than this
    lsfm_orientation: dict = field(default_factory=dict)   # force {slice: [degrees, mirrored]}, e.g. {"096": [180, true]}


@dataclass
class CerebellumConfig:
    """Cerebellum detection: the template outline carried to each slice, plus nearby uncovered tissue."""
    template_slice: str = "077"
    template_polygon: list = field(default_factory=lambda: [list(p) for p in CEREBELLUM_POLYGON_077])
    grow: int = 15                          # how far (working pixels) beyond the outline uncovered tissue is added
    exclude_open: int = 3                   # opening radius that removes thin uncovered slivers along edges
    exclude_margin: int = 2                 # margin added around the added pieces


@dataclass
class TrainingConfig:
    """VoxelMorph network and training (one network is trained per slice pair)."""
    max_dim: int = 512                      # longest side of the working (training) resolution
    n_iters: int = 1500
    learning_rate: float = 1e-3
    lr_decay: bool = True                   # cosine decay to 5% over training
    ncc_window: int = 9                     # local NCC window (working pixels)
    smoothness_weight: float = 1.0
    mask_weight: float = 1.0                # tissue-mask overlap loss (only with tissue_segmentation)
    fold_weight: float = 1.0                # penalty on folding (negative Jacobian)
    int_downsize: int = 2                   # velocity field predicted at half resolution
    int_steps: int = 7
    enc_features: tuple = (16, 32, 32, 32)
    dec_features: tuple = (32, 32, 32, 32, 32, 16, 16)
    seed: int = 0
    num_threads: int = 4                    # CPU threads; fixed so results are reproducible
    log_every: int = 500


@dataclass
class EvaluationConfig:
    """Which segmentations score Dice, and optional extra outputs."""
    use_manual_segmentations: bool = True   # Slicer segmentations (evaluation only, never used for fitting)
    auto_segmentation_for_dice: bool = False   # without manual ones, score Dice against an adaptive-threshold mask
    seg_files: dict = field(default_factory=lambda: {"fixed": "PS-OCT-Segment-{slice}.nii",
                                                     "moving": "LSFM-Segment-{slice}.nii"})
    save_full_res: bool = False             # also save the full-resolution moved LSFM (slow, several GB of memory)


@dataclass
class ExperimentConfig:
    """One experiment: a name, the slices to run, and the settings of every stage."""
    name: str = "experiment"
    description: str = ""
    slices: list = None                     # e.g. ["077", "099"]; None runs every scene in paths.scene_dir
    preprocessing: PreprocessingConfig = field(default_factory=PreprocessingConfig)
    affine: AffineConfig = field(default_factory=AffineConfig)
    cerebellum: CerebellumConfig = field(default_factory=CerebellumConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)
    paths: PathsConfig = field(default_factory=PathsConfig)
    # {slice: scene (.mrb, relative to the repository root)} with a segmentation drawn on the PS-OCT grid (e.g. over
    # the affine-aligned LSFM) marking torn or missing tissue; that region is left out of the VoxelMorph loss
    tear_masks: dict = field(default_factory=dict)

    @classmethod
    def from_json(cls, path):
        """Load a config file from ``configs/``; settings it does not list keep their defaults.

        Parameters
        ----------
        path : str or pathlib.Path
            JSON file, e.g. ``{"name": "pre_log", "preprocessing": {"log_moving": true}}``; relative paths are
            resolved against the repository root if not found as given.

        Returns
        -------
        ExperimentConfig
        """
        path = Path(path)
        if not path.exists() and not path.is_absolute():
            path = REPO_ROOT / path
        with open(path) as f:
            return _from_dict(cls, json.load(f))


def _from_dict(cls, data):
    """Recursively fill a dataclass from a dict, rejecting unknown keys so typos in config files are caught."""
    known = {f.name: f for f in fields(cls)}
    unknown = set(data) - set(known)
    if unknown:
        raise KeyError(f"Unknown {cls.__name__} settings: {sorted(unknown)}")
    kwargs = {}
    for key, value in data.items():
        default = known[key].default_factory() if callable(known[key].default_factory) else known[key].default
        kwargs[key] = _from_dict(type(default), value) if is_dataclass(default) and isinstance(value, dict) else value
    return cls(**kwargs)
