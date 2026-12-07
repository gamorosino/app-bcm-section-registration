"""LSFM-to-PS-OCT registration of brain slices with VoxelMorph.

Main entry points:

- ``ExperimentConfig.from_json("configs/pre_all.json")``: load an experiment's settings.
- ``run_experiment(config)``: register its slices and write results/<name>/.
- ``compare_experiments(...)`` and the ``visualization`` module: compare experiments.

See the README for the workflow and the meaning of every output.
"""
from .config import ExperimentConfig, REPO_ROOT
from .pipeline import compare_experiments, per_slice_table, register_slice, run_experiment, write_table

__all__ = ["ExperimentConfig", "REPO_ROOT", "compare_experiments", "per_slice_table", "register_slice", "run_experiment",
           "write_table"]
