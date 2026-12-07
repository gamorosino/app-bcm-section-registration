"""SynthMorph (Hoffmann et al., IEEE TMI 2022): the pretrained 2D network as the deformable step.

The network was trained only on synthetic shapes, never on our images, and registers a pair in one prediction (no
per-pair training or fitting). It runs in its own TensorFlow environment (``worker.py``): SynthMorph needs the
TensorFlow voxelmorph and this package uses the PyTorch voxelmorph 0.2, which have the same package name. This module
(PyTorch side) starts the worker, sends it the affine-aligned pair and reads back the flow, in the pipeline's
convention, so the outputs are the same as with VoxelMorph and anatomix.

    from bcm_registration import synthmorph as sm
    config = sm.SynthMorphConfig.from_json("brainlife_app/model/synthmorph/synthmorph.json")
    with sm.Worker(python="/path/to/synthmorph-env/bin/python") as worker:
        flow = worker.flow(pair, config, weights="brainlife_app/model/synthmorph/synthmorph_demo_2d.h5")

The TensorFlow environment's python is found from ``python=``, else ``$SYNTHMORPH_PYTHON``, else
``.venv-synthmorph/bin/python`` in the repository.
"""
import json
import os
import subprocess
import tempfile
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

import numpy as np

WORKER = Path(__file__).resolve().parent / "worker.py"
REPO = Path(__file__).resolve().parents[3]
PAIR_KEYS = ("fixed_w", "moving_a", "fixed_v", "moving_v_a", "fixed_m", "moving_m_a", "work_shape")
RUN_SETTINGS = ("long_side", "passes", "inputs", "normalize", "invert_moving", "mask_inputs", "flow_smooth")


@dataclass
class SynthMorphConfig:
    """How the pretrained network is run. The defaults are the official 2D demo's (the best on the held-out slice).

    Network (must match the weights): ``enc``, ``dec``, ``int_steps``, ``int_resolution``, ``svf_resolution``.
    Run settings (searched by scripts/synthmorph/tune_synthmorph.py):

    - ``long_side``: the pair is resized so that its long side has this many pixels (aspect kept);
    - ``passes``: how many times the moved image is registered again, composing the warps;
    - ``inputs``: ``reference`` (the images the landmarks are scored on) or ``preprocessed`` (VoxelMorph's inputs);
    - ``normalize``: ``minmax`` (official demo) or ``percentile`` (0.5-99.5 %, clipped);
    - ``invert_moving``: use the negative of the LSFM;
    - ``mask_inputs``: set both images to 0 outside their tissue masks;
    - ``flow_smooth``: Gaussian smoothing of the final warp (sigma in network pixels; 0 = none).
    """
    weights: str = "synthmorph_demo_2d.h5"
    enc: list = field(default_factory=lambda: [256, 256, 256, 256])
    dec: list = field(default_factory=lambda: [256] * 8)
    int_steps: int = 7
    int_resolution: int = 2
    svf_resolution: int = 2
    pad_multiple: int = 16
    long_side: int = 256
    passes: int = 1
    inputs: str = "reference"
    normalize: str = "minmax"
    invert_moving: bool = False
    mask_inputs: bool = False
    flow_smooth: float = 0.0

    @classmethod
    def from_json(cls, path):
        """Settings from a JSON file (``description`` and ``notes`` keys are allowed and ignored)."""
        with open(path) as f:
            d = json.load(f)
        known = {f.name for f in fields(cls)}
        unknown = set(d) - known - {"description", "notes"}
        if unknown:
            raise ValueError(f"unknown SynthMorph settings in {path}: {sorted(unknown)}")
        return cls(**{k: v for k, v in d.items() if k in known})

    def to_dict(self):
        return asdict(self)

    def run_settings(self):
        return {k: getattr(self, k) for k in RUN_SETTINGS}


def find_python(python=None):
    """The TensorFlow environment's python: ``python``, ``$SYNTHMORPH_PYTHON`` or ``.venv-synthmorph``."""
    candidates = [python, os.environ.get("SYNTHMORPH_PYTHON"), REPO / ".venv-synthmorph" / "bin" / "python"]
    for c in candidates:
        if c and Path(c).exists():
            return str(c)
    raise FileNotFoundError(
        "SynthMorph needs its TensorFlow environment (see brainlife_app/README.md, 'SynthMorph environment'). "
        "Give its python with --synthmorph-python or set SYNTHMORPH_PYTHON.")


def weights_file(config, model_dir):
    """The weights: ``config.weights`` as given if it exists, else in ``model_dir``."""
    path = Path(config.weights)
    path = path if path.is_file() else Path(model_dir) / config.weights
    if not path.is_file():
        raise FileNotFoundError(f"SynthMorph weights not found: {path}")
    return path


def export_pair(pair, path):
    """The arrays the worker needs, as a plain .npz (the TensorFlow environment has no bcm_registration)."""
    np.savez(path, **{k: np.asarray(pair[k]) for k in PAIR_KEYS})
    return Path(path)


class Worker:
    """The SynthMorph process, started once; ``flow`` registers one pair. Use as a context manager.

    Parameters
    ----------
    python : str or None
        The TensorFlow environment's python (see ``find_python``).
    log : file or None
        Where the worker's messages go (TensorFlow's); None = this process's stderr.
    worker : str, Path or None
        The worker script (None: ``WORKER``; tests use a stand-in).
    """

    def __init__(self, python=None, log=None, worker=None):
        env = {**os.environ, "TF_CPP_MIN_LOG_LEVEL": os.environ.get("TF_CPP_MIN_LOG_LEVEL", "2")}
        self.python = find_python(python)
        self.proc = subprocess.Popen([self.python, str(worker or WORKER)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     stderr=log, text=True, bufsize=1, env=env)
        self.tmp = tempfile.TemporaryDirectory(prefix="synthmorph_")
        self.info = self._read()

    def _read(self):
        line = self.proc.stdout.readline()
        if not line:
            raise RuntimeError(f"the SynthMorph worker stopped (exit code {self.proc.poll()}); see its messages")
        reply = json.loads(line)
        if not reply.get("ok"):
            raise RuntimeError(f"SynthMorph worker: {reply.get('error')}")
        return reply

    def flow_file(self, pair_file, config, weights):
        """Flow for a pair already saved with ``export_pair`` (the tuning reuses one file per slice).

        Parameters
        ----------
        pair_file : str or pathlib.Path
            ``.npz`` written by ``export_pair``.
        config : SynthMorphConfig
            Settings sent to the worker.
        weights : str or pathlib.Path
            The ``.h5`` weights file.

        Returns
        -------
        flow : numpy.ndarray
            (2, rows, cols) displacement in working-grid pixels.
        reply : dict
            The worker's reply (``ok``, ``seconds``).
        """
        out = Path(self.tmp.name) / "flow.npy"
        request = {"pair": str(pair_file), "settings": config.to_dict(), "weights": str(weights), "out": str(out)}
        self.proc.stdin.write(json.dumps(request) + "\n")
        self.proc.stdin.flush()
        reply = self._read()
        return np.load(out), reply

    def flow(self, pair, config, weights):
        """Flow for a ``prepare_pair`` pair (saved to a temporary file, then as ``flow_file``).

        Parameters
        ----------
        pair : dict
            From ``registration.prepare_pair``.
        config : SynthMorphConfig
        weights : str or pathlib.Path

        Returns
        -------
        flow : numpy.ndarray
            (2, rows, cols) displacement in working-grid pixels.
        reply : dict
            The worker's reply.
        """
        pair_file = export_pair(pair, Path(self.tmp.name) / "pair.npz")
        return self.flow_file(pair_file, config, weights)

    def close(self):
        if self.proc.poll() is None:
            self.proc.stdin.close()
            try:
                self.proc.wait(timeout=60)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        self.tmp.cleanup()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def register_pair(pair, config, model_dir, python=None, log=None):
    """Register one pair with SynthMorph, in a worker process started for this call.

    Parameters
    ----------
    pair : dict
        From ``registration.prepare_pair`` (the affine-aligned images and masks).
    config : SynthMorphConfig
        Network and run settings.
    model_dir : str or pathlib.Path
        Folder with the weights (``config.weights``), e.g. ``brainlife_app/model/synthmorph``.
    python : str, optional
        The TensorFlow environment's python (see ``find_python``).
    log : file, optional
        Where the worker's messages go (None: this process's stderr).

    Returns
    -------
    flow : numpy.ndarray
        (2, rows, cols) displacement in working-grid pixels, the same convention as ``anatomix.register_pair``.
    info : dict
        The worker's run time (``seconds``), the number of GPUs TensorFlow saw (``gpus``), the ``weights`` file and
        the ``python`` used.
    """
    weights = weights_file(config, model_dir)
    with Worker(python, log) as worker:
        flow, reply = worker.flow(pair, config, weights)
        info = {"seconds": reply.get("seconds"), "gpus": worker.info.get("gpus"), "weights": str(weights),
                "python": worker.python}
    return flow, info
