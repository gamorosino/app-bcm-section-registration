"""SynthMorph worker: runs the pretrained 2D SynthMorph network in its TensorFlow environment.

    <synthmorph env>/bin/python src/bcm_registration/synthmorph/worker.py

Started by ``bcm_registration.synthmorph`` (the app and the tuning), which run in the project's PyTorch environment.
SynthMorph needs the TensorFlow voxelmorph and the project pins the PyTorch voxelmorph 0.2 (the same package name), so
the two cannot share a process. This file is self-contained: it imports only TensorFlow, voxelmorph, neurite, numpy
and scipy (never ``bcm_registration``).

Protocol: one JSON request per line on stdin, one JSON reply per line on stdout.

    request: {"pair": "<pair>.npz", "settings": {...SynthMorphConfig...}, "weights": "<file>.h5", "out": "<flow>.npy"}
    reply:   {"ok": true, "seconds": ...}   or   {"ok": false, "error": "..."}

The first reply, sent when the worker has started, is ``{"ok": true, "ready": true}``. The network is built and its
weights loaded once per input shape, so later requests only cost the predictions.

The pair file holds the affine-aligned images of the pipeline (``fixed_w``/``moving_a``, ``fixed_v``/``moving_v_a``,
``fixed_m``/``moving_m_a``, ``work_shape``). The saved flow is in the pipeline's convention: ``(2, rows, cols)`` in
working-grid pixels, channel 0 = rows, pull-back on the fixed grid relative to the affine-aligned LSFM, the same as
VoxelMorph and anatomix.

The network, the weight loading, the resizing and the warp conversion are Sophia's
(``deep_registration/synthmorph/model.py`` and ``register.py``), copied unchanged so the app does not depend on that
folder. Please cite SynthMorph: Hoffmann et al., IEEE TMI 2022.
"""
import json
import os
import sys
import time

import numpy as np
from scipy.ndimage import gaussian_filter, zoom

INPUTS = {"reference": ("fixed_w", "moving_a"), "preprocessed": ("fixed_v", "moving_v_a")}


# ---- from deep_registration/synthmorph/model.py (unchanged) ----------------------------------------------------------

def build_network(shape, net_cfg):
    """The registration network (official ``VxmDense`` settings for SynthMorph).

    Parameters
    ----------
    shape : tuple of int
        Spatial input shape (each side divisible by 16).
    net_cfg : dict
        ``config["network"]``: encoder/decoder filters, integration steps, SVF and integration resolution.

    Returns
    -------
    voxelmorph.networks.VxmDense
        Model mapping ``(moving, fixed)`` to ``(moved, warp)``; ``warp`` is a dense displacement in pixels,
        channels last in ij order, pull-back convention (moved(x) = moving(x + warp(x))).
    """
    import voxelmorph as vxm
    return vxm.networks.VxmDense(
        inshape=tuple(shape),
        int_steps=net_cfg["int_steps"],
        int_resolution=net_cfg["int_resolution"],
        svf_resolution=net_cfg["svf_resolution"],
        nb_unet_features=(list(net_cfg["enc"]), list(net_cfg["dec"])),
        reg_field="warp",
    )


def load_network_weights(net, path):
    """Load registration-network weights saved by ``train.py`` or by the official 2D demo.

    Files written by ``train.py`` are Keras 3 ``.weights.h5`` and load directly. The official demo's weights file is a
    Keras 2 full-model file (generators + network); its only weights are the network's, stored as
    ``vxm_dense/<layer>/kernel:0`` and ``bias:0``. Those are copied by layer name, and every weighted layer must match.

    Raises
    ------
    ValueError
        If a legacy file does not contain exactly the network's weighted layers.
    """
    import h5py
    with h5py.File(str(path), "r") as f:
        legacy = "vxm_dense" in f and "keras_version" in f.attrs and str(f.attrs["keras_version"]).startswith("2")
        if legacy:
            group = f["vxm_dense"]
            layers = [layer for layer in net.layers if layer.weights]
            if sorted(group.keys()) != sorted(layer.name for layer in layers):
                raise ValueError(f"layer mismatch: file {sorted(group.keys())} vs network "
                                 f"{sorted(layer.name for layer in layers)}")
            for layer in layers:
                layer.set_weights([group[layer.name]["kernel:0"][()], group[layer.name]["bias:0"][()]])
            return
    net.load_weights(str(path))


# ---- from deep_registration/synthmorph/register.py (unchanged) -------------------------------------------------------

def minmax(x):
    """Min-max normalize to [0, 1] (as the official demo's ``conform``)."""
    x = np.asarray(x, np.float32)
    return (x - x.min()) / (x.max() - x.min() + 1e-8)


def inference_shape(work_shape, long_side):
    """Shape with the given long side and the working grid's aspect ratio."""
    scale = long_side / max(work_shape)
    return tuple(int(round(s * scale)) for s in work_shape)


def resize_image(image, shape):
    """Corner-aligned linear resize (``scipy.ndimage.zoom``, as the pipeline resamples) to an exact shape."""
    out = zoom(image, np.divide(shape, image.shape), order=1)
    assert out.shape == tuple(shape), (out.shape, shape)
    return out


def flow_to_working_grid(flow_inf, work_shape):
    """(rows_i, cols_i, 2) inference-grid warp -> (2, rows, cols) float32 displacement in working-grid pixels.

    With corner-aligned resizing, a position ``p`` on the inference grid corresponds to ``p * (W - 1) / (I - 1)``
    on the working grid (per axis), so displacements are scaled by the same factor.
    """
    ishape = flow_inf.shape[:2]
    factors = (np.array(work_shape, float) - 1) / (np.array(ishape, float) - 1)
    return np.stack([resize_image(flow_inf[..., d], work_shape) * factors[d] for d in range(2)]).astype(np.float32)


def register_pair(net, fixed, moving, passes):
    """Register one padded, normalized pair, optionally in several passes (each re-registers the moved image).

    Parameters
    ----------
    net : voxelmorph.networks.VxmDense
        The SynthMorph network.
    fixed, moving : numpy.ndarray
        (rows, cols) images, normalized to [0, 1] and padded to a multiple of 16.
    passes : int
        Number of predictions; the warps are composed.

    Returns
    -------
    warp : numpy.ndarray
        (rows, cols, 2) displacement (pull-back, ij order, pixels).
    moved : numpy.ndarray
        (rows, cols) moving image warped onto the fixed one.
    """
    import voxelmorph as vxm
    fix = fixed[None, ..., None]
    mov = moving[None, ..., None]
    moved, warp = net.predict((mov, fix), verbose=0)
    for _ in range(passes - 1):
        _, resid = net.predict((moved, fix), verbose=0)
        warp = vxm.layers.ComposeTransform()([warp, resid]).numpy()   # apply warp, then resid
        moved = vxm.layers.SpatialTransformer(fill_value=0)((mov, warp)).numpy()
    return warp[0], moved[0, ..., 0]


# ---- the run settings (see SynthMorphConfig) -------------------------------------------------------------------------

def normalize(image, how):
    """Scale to [0, 1]: min-max (official ``conform``, as ``minmax``) or between the 0.5 and 99.5 percentiles."""
    if how == "minmax":
        return minmax(image)
    lo, hi = (float(v) for v in np.percentile(image, [0.5, 99.5]))
    return np.clip((image - lo) / (hi - lo + 1e-8), 0, 1).astype(np.float32)


class Registrar:
    """Networks built once per (input shape, architecture, weights)."""

    def __init__(self):
        self.nets = {}

    def net(self, shape, s, weights):
        """The network for this input shape and architecture, built and loaded once, then reused.

        Parameters
        ----------
        shape : tuple of int
            Padded input shape (rows, cols).
        s : dict
            Settings (``SynthMorphConfig.to_dict``); only the architecture keys are used.
        weights : str
            The weights file.

        Returns
        -------
        voxelmorph.networks.VxmDense
        """
        net_cfg = {k: s[k] for k in ("enc", "dec", "int_steps", "int_resolution", "svf_resolution")}
        key = (shape, json.dumps(net_cfg, sort_keys=True), str(weights))
        if key not in self.nets:   # fully convolutional: the same weights, built for this shape
            self.nets[key] = build_network(shape, net_cfg)
            load_network_weights(self.nets[key], weights)
        return self.nets[key]

    def flow(self, data, s, weights):
        """Register one pair: resize, normalize and pad the inputs, predict, then return the warp on the working grid.

        Parameters
        ----------
        data : numpy.lib.npyio.NpzFile
            The pair file (``export_pair``): images, masks and ``work_shape``.
        s : dict
            Settings (``SynthMorphConfig.to_dict``): inputs, size, normalization, masking, passes, smoothing.
        weights : str
            The weights file.

        Returns
        -------
        numpy.ndarray
            (2, rows, cols) float32 displacement in working-grid pixels.
        """
        work_shape = tuple(int(v) for v in data["work_shape"])
        ishape = inference_shape(work_shape, int(s["long_side"]))
        m = int(s["pad_multiple"])
        pshape = tuple(-(-v // m) * m for v in ishape)
        fixed_key, moving_key = INPUTS[s["inputs"]]
        images = []
        for key, mask_key, invert in ((fixed_key, "fixed_m", False), (moving_key, "moving_m_a", s["invert_moving"])):
            image = normalize(resize_image(np.asarray(data[key], np.float32), ishape), s["normalize"])
            if invert:
                image = 1.0 - image
            if s["mask_inputs"]:
                image = image * (resize_image(np.asarray(data[mask_key], np.float32), ishape) > 0.5)
            padded = np.zeros(pshape, np.float32)
            padded[:ishape[0], :ishape[1]] = image
            images.append(padded)
        warp, _ = register_pair(self.net(pshape, s, weights), images[0], images[1], int(s["passes"]))
        warp = warp[:ishape[0], :ishape[1]]
        if float(s["flow_smooth"]) > 0:
            warp = np.stack([gaussian_filter(warp[..., d], float(s["flow_smooth"])) for d in range(2)], -1)
        return flow_to_working_grid(warp, work_shape)


def main():
    # replies go on the real stdout; anything else printed (TensorFlow, Keras) goes to stderr
    reply = os.fdopen(os.dup(sys.stdout.fileno()), "w", buffering=1)
    sys.stdout = sys.stderr
    import tensorflow as tf
    gpus = tf.config.list_physical_devices("GPU")
    for gpu in gpus:   # take GPU memory as needed, leaving room for PyTorch in the other process
        tf.config.experimental.set_memory_growth(gpu, True)
    print(f"SynthMorph worker: TensorFlow {tf.__version__}, {len(gpus)} GPU(s)", flush=True)
    reply.write(json.dumps({"ok": True, "ready": True, "gpus": len(gpus)}) + "\n")
    registrar = Registrar()
    for line in sys.stdin:
        if not line.strip():
            continue
        try:
            request = json.loads(line)
            t0 = time.time()
            with np.load(request["pair"]) as data:
                flow = registrar.flow(data, request["settings"], request["weights"])
            np.save(request["out"], flow.astype(np.float32))
            reply.write(json.dumps({"ok": True, "seconds": time.time() - t0}) + "\n")
        except Exception as e:   # report and keep serving
            reply.write(json.dumps({"ok": False, "error": f"{type(e).__name__}: {e}"}) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
