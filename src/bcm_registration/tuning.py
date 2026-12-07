"""Bayesian optimization of the VoxelMorph training hyperparameters, and bootstrap confidence intervals.

Only the training settings are tuned; the preprocessing ("All steps"), the affine and the cerebellum detection stay as
in ``pre_all``. Everything before VoxelMorph is therefore the same in every trial, so it is computed once per slice and
cached (``prepare_cache``); a trial only trains VoxelMorph on each tuning slice and scores it.

The objective is the mean landmark TRE after VoxelMorph over the tuning slices (each slice's mean, then the mean of
those), in full-resolution LSFM pixels. Slice 77 is never used for tuning, so its final score is an honest estimate.
"""
import pickle
import time
from dataclasses import asdict, replace
from types import SimpleNamespace

import numpy as np
import torch
from scipy.ndimage import zoom

from .cerebellum import CerebellumDetector
from .data_io import list_scenes, load_slice
from .evaluation import evaluate_pair
from .registration import prepare_pair, train_voxelmorph

TUNING_SLICES = ["078", "079", "096", "097", "098", "099", "100", "101", "102", "103"]
TEST_SLICE = "077"

# name: ("float", low, high, log) | ("int", low, high, step) | ("choice", options)
SEARCH_SPACE = {
    "learning_rate": ("float", 1e-4, 3e-3, True),
    "n_iters": ("int", 500, 3000, 250),
    "ncc_window": ("choice", [5, 7, 9, 11, 15]),
    "smoothness_weight": ("float", 0.1, 10.0, True),
    "mask_weight": ("float", 0.01, 10.0, True),
    "fold_weight": ("float", 0.1, 10.0, True),
    "int_steps": ("choice", [5, 7, 9]),
    "int_downsize": ("choice", [1, 2]),
}


def suggest(trial):
    """Draw one set of training hyperparameters from ``SEARCH_SPACE``.

    Parameters
    ----------
    trial : optuna.Trial

    Returns
    -------
    dict
        ``{TrainingConfig field: value}``.
    """
    params = {}
    for name, spec in SEARCH_SPACE.items():
        if spec[0] == "float":
            params[name] = trial.suggest_float(name, spec[1], spec[2], log=spec[3])
        elif spec[0] == "int":
            params[name] = trial.suggest_int(name, spec[1], spec[2], step=spec[3])
        else:
            params[name] = trial.suggest_categorical(name, spec[1])
    return params


def defaults(training):
    """The current settings (``TrainingConfig``) for the tuned hyperparameters: the baseline trial."""
    return {name: getattr(training, name) for name in SEARCH_SPACE}


def _light(data, work_shape):
    """A stand-in for ``SliceData`` with what scoring needs, small enough to cache.

    The full-resolution images are replaced by their shapes (scoring only uses ``fixed.shape`` and ``moving.shape``),
    and the segmentations are resampled to the working grid, as ``evaluate_pair`` would do itself.
    """
    segs = {k: zoom(m.astype(np.float32), np.divide(work_shape, m.shape), order=1) > 0.5
            for k, m in data.segmentations.items()}
    return SimpleNamespace(slice_id=data.slice_id, seg_source=data.seg_source, segmentations=segs,
                           fixed=SimpleNamespace(shape=data.fixed.shape), moving=SimpleNamespace(shape=data.moving.shape),
                           fixed_landmarks=data.fixed_landmarks, moving_landmarks=data.moving_landmarks)


def prepare_cache(config, slices, cache_dir):
    """Run everything before VoxelMorph once per slice and save it.

    Parameters
    ----------
    config : ExperimentConfig
        The base experiment (``pre_all``).
    slices : list of str
    cache_dir : pathlib.Path
        One ``<slice>.pkl`` per slice; existing files are kept.

    Returns
    -------
    dict
        ``{slice: (pair, light slice data)}``.
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    scenes = list_scenes(config.paths.resolve("scene_dir"))
    detector = None
    cache = {}
    for slice_id in slices:
        path = cache_dir / f"{slice_id}.pkl"
        if not path.exists():
            if detector is None:
                detector = CerebellumDetector.from_scenes(scenes, config.cerebellum, config.affine,
                                                          config.training.max_dim)
            t0 = time.time()
            ev = config.evaluation
            data = load_slice(slice_id, scenes[slice_id], config.paths.resolve("seg_dir"), ev.seg_files,
                              ev.use_manual_segmentations)
            pair = prepare_pair(data.fixed, data.moving, config, detector,
                                config.affine.lsfm_orientation.get(slice_id))
            with open(path, "wb") as f:
                pickle.dump((pair, _light(data, pair["work_shape"])), f)
            print(f"  prepared slice {slice_id} in {time.time() - t0:.0f}s ({len(data.fixed_landmarks)} landmarks, "
                  f"segmentation: {data.seg_source})", flush=True)
        with open(path, "rb") as f:
            cache[slice_id] = pickle.load(f)
    return cache


def score_slice(pair, light, training, device):
    """Train VoxelMorph on one prepared slice and score it.

    Parameters
    ----------
    pair : dict
        From ``prepare_pair`` (cached).
    light : SimpleNamespace
        From ``_light`` (cached).
    training : TrainingConfig
    device : torch.device

    Returns
    -------
    dict
        The "After" metrics row (``tre_mean``, ``seg_dice``, ``folding_pct``, ...).
    """
    flow, _ = train_voxelmorph(pair, training, use_masks=True, device=device)
    rows, _ = evaluate_pair(light, pair, flow)
    return next(r for r in rows if r["stage"] == "After")


def objective_factory(cache, base_training, device, slices):
    """The Optuna objective: mean TRE over the tuning slices, reported slice by slice so bad trials can be pruned.

    Parameters
    ----------
    cache : dict
        From ``prepare_cache``.
    base_training : TrainingConfig
        Settings that are not tuned.
    device : torch.device
    slices : list of str
        Tuning slices, always scored in this order (so the pruner compares like with like).

    Returns
    -------
    callable
    """
    import optuna

    def objective(trial):
        training = replace(base_training, **suggest(trial), log_every=0)
        tre, dice, folding = [], [], []
        t0 = time.time()
        for step, slice_id in enumerate(slices):
            row = score_slice(*cache[slice_id], training, device)
            tre.append(row["tre_mean"])
            dice.append(row.get("seg_dice", np.nan))
            folding.append(row["folding_pct"])
            trial.report(float(np.mean(tre)), step)
            if trial.should_prune():
                trial.set_user_attr("slices_scored", step + 1)
                raise optuna.TrialPruned()
        for key, values in (("tre", tre), ("seg_dice", dice), ("folding_pct", folding)):
            trial.set_user_attr(key, [float(v) for v in values])
        trial.set_user_attr("seconds", time.time() - t0)
        return float(np.mean(tre))

    return objective


def best_trial(study, max_folding_pct=1.0):
    """The completed trial with the lowest mean TRE among those whose mean folding stays below a limit.

    Parameters
    ----------
    study : optuna.Study
    max_folding_pct : float
        Largest acceptable mean share of folded pixels (%).

    Returns
    -------
    optuna.trial.FrozenTrial
    """
    import optuna

    done = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    ok = [t for t in done if np.mean(t.user_attrs.get("folding_pct", [0])) <= max_folding_pct] or done
    return min(ok, key=lambda t: t.value)


def bootstrap_ci(values, n_boot=100, level=0.95, seed=0, statistic=np.mean):
    """Percentile bootstrap confidence interval of a statistic.

    Parameters
    ----------
    values : array-like
        Independent units (e.g. per-landmark or per-slice values; for a paired comparison, the differences).
    n_boot : int
        Number of bootstrap resamples.
    level : float
        Confidence level.
    seed : int
    statistic : callable

    Returns
    -------
    estimate : float
        The statistic of the original values.
    low, high : float
        Interval bounds.
    """
    values = np.asarray(values, float)
    rng = np.random.default_rng(seed)
    stats = [statistic(values[rng.integers(0, len(values), len(values))]) for _ in range(n_boot)]
    alpha = (1 - level) / 2
    return float(statistic(values)), float(np.quantile(stats, alpha)), float(np.quantile(stats, 1 - alpha))


def tuned_config_dict(base_config, params, n_trials, name="pre_all_tuned"):
    """A config file's contents: the base experiment with the tuned training settings.

    Parameters
    ----------
    base_config : ExperimentConfig
    params : dict
        Tuned ``TrainingConfig`` values.
    n_trials : int
        Trials in the search (for the description).
    name : str

    Returns
    -------
    dict
    """
    return {"name": name,
            "description": f"{base_config.description} VoxelMorph training hyperparameters from Bayesian optimization "
                           f"({n_trials} trials on slices {', '.join(TUNING_SLICES)}).",
            "slices": [TEST_SLICE],
            "preprocessing": asdict(base_config.preprocessing),
            "training": {k: (v.item() if hasattr(v, "item") else v) for k, v in params.items()}}


def choose_device():
    """CUDA if available, else CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")
