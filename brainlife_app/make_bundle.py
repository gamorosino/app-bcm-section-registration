"""Write the model that register_section.py uses: every setting, plus the cerebellum template, in brainlife_app/model/voxelmorph/.

Our VoxelMorph network is trained anew for each section (instance-specific registration), so "the model" is not a
weights file. It is the method's settings, fixed once: the preprocessing ("All steps"), the affine and cerebellum
settings, and the VoxelMorph architecture and training hyperparameters (from the Bayesian optimization). With these,
register_section.py trains a network on whatever section it is given, the same way every section in the study was
registered.

Run it in the main repository (it needs slice 77's Slicer scene for the cerebellum template):

    python brainlife_app/make_bundle.py                                   # the current pre_all settings
    python brainlife_app/make_bundle.py --params results/tuning/summary.json   # with the tuned hyperparameters

``--params`` takes the tuning summary (its ``best_params``), a tuned config such as configs/pre_all_tuned.json (its
``training``), or a plain JSON of TrainingConfig values, e.g. ``{"learning_rate": 0.0008, "n_iters": 2000}``.
"""
import argparse
import datetime
import json
import sys
from dataclasses import asdict, fields, replace
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))

from bcm_registration import ExperimentConfig  # noqa: E402
from bcm_registration.cerebellum import load_cerebellum_template  # noqa: E402
from bcm_registration.config import TrainingConfig  # noqa: E402
from bcm_registration.data_io import list_scenes  # noqa: E402

MODEL_DIR = HERE / "model" / "voxelmorph"


def read_params(path):
    """Training hyperparameters from a tuning summary, a config file or a plain dict (see the module docstring).

    Parameters
    ----------
    path : str or pathlib.Path

    Returns
    -------
    dict
        ``{TrainingConfig field: value}``.

    Raises
    ------
    KeyError
        If a name is not a TrainingConfig setting.
    """
    with open(path) as f:
        data = json.load(f)
    params = data.get("best_params") or data.get("training") or data
    known = {f.name for f in fields(TrainingConfig)}
    unknown = set(params) - known
    if unknown:
        raise KeyError(f"{path}: not VoxelMorph training settings: {sorted(unknown)}")
    return params


def model_config(base, params=None):
    """The base experiment with the given training hyperparameters, made independent of any particular slice.

    Parameters
    ----------
    base : ExperimentConfig
    params : dict or None

    Returns
    -------
    ExperimentConfig
    """
    training = replace(base.training, **(params or {}), log_every=500)
    affine = replace(base.affine, lsfm_orientation={})   # per-slice overrides of the study do not apply to new sections
    return replace(base, name="brainlife_model", slices=None, tear_masks={}, training=training, affine=affine,
                   description=f"Settings of '{base.name}' ({base.description.strip()})"
                               + (" with tuned VoxelMorph training hyperparameters." if params else ""))


def write_bundle(config, template, out_dir, info):
    """Save ``config.json``, ``cerebellum_template.npz`` and ``model_info.json``.

    Parameters
    ----------
    config : ExperimentConfig
    template : dict
        From ``cerebellum.load_cerebellum_template`` (``image``, ``mask``, ``region``).
    out_dir : pathlib.Path
    info : dict
        Where the settings came from (saved as model_info.json).
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    settings = asdict(config)
    settings.pop("paths")   # folders of the study's repository; not used by the app
    with open(out_dir / "config.json", "w") as f:
        json.dump(settings, f, indent=1)
    np.savez_compressed(out_dir / "cerebellum_template.npz", image=template["image"].astype(np.float32),
                        mask=template["mask"], region=template["region"])
    with open(out_dir / "model_info.json", "w") as f:
        json.dump(info, f, indent=1, default=str)


def main(argv=None):
    """Build the model folder; returns the exit code (0 = success)."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base", default="configs/pre_all.json", help="experiment with the preprocessing to use")
    parser.add_argument("--params", help="tuned training hyperparameters (tuning summary.json, tuned config, or dict)")
    parser.add_argument("--out", default=str(MODEL_DIR))
    args = parser.parse_args(argv)

    base = ExperimentConfig.from_json(args.base)
    params = read_params(args.params) if args.params else None
    config = model_config(base, params)
    scenes = list_scenes(base.paths.resolve("scene_dir"))
    cb = config.cerebellum
    if cb.template_slice not in scenes:
        raise SystemExit(f"Need slice {cb.template_slice}'s scene in {base.paths.resolve('scene_dir')} for the "
                         f"cerebellum template")
    template = load_cerebellum_template(scenes[cb.template_slice], cb.template_polygon, config.training.max_dim)

    info = {"created": datetime.date.today().isoformat(), "base_experiment": base.name,
            "preprocessing": asdict(config.preprocessing), "training": asdict(config.training),
            "tuned_params_from": args.params, "cerebellum_template": f"slice {cb.template_slice}"}
    if args.params:
        with open(args.params) as f:
            source = json.load(f)
        for key in ("n_trials", "n_complete", "best_trial", "tuning_slices", "tuning_mean_tre", "test_slice"):
            if key in source:
                info[f"tuning_{key}" if not key.startswith("tuning") else key] = source[key]
    write_bundle(config, template, Path(args.out), info)
    print(f"Model written to {args.out}: preprocessing from '{base.name}', "
          f"{'tuned' if params else 'current'} training settings")
    for name in sorted(params or {}):
        print(f"  {name} = {params[name]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
