"""Tests of the app on small synthetic slices (no imaging data needed). Run from the repository root with:

    PYTHONPATH=src pytest brainlife_app/tests
"""
import json
import os
import sys
from dataclasses import replace
from pathlib import Path

import nrrd
import numpy as np
import pytest
import zarr
from scipy.ndimage import gaussian_filter, map_coordinates

APP = Path(__file__).resolve().parents[1]
REPO = APP.parent
for p in (APP, REPO / "src", REPO / "zarr_3d_registration"):
    sys.path.insert(0, str(p))

import make_bundle  # noqa: E402
import register_section  # noqa: E402
from bcm_registration import ExperimentConfig  # noqa: E402
from bcm_registration.cerebellum import template_from_image  # noqa: E402
from zreg import qc  # noqa: E402

PSOCT_SHAPE, LSFM_SHAPE = (180, 140), (150, 110)


def tissue(shape, shift=(0.0, 0.0), seed=0):
    """An asymmetric piece of textured 'tissue' on a dark background, sampled on a grid of ``shape``.

    The same continuous picture is sampled for both images (``shift`` moves it, as a fraction of the image), so the
    true registration is a scaling plus that shift.

    Parameters
    ----------
    shape : tuple of int
        (rows, cols) of the image.
    shift : tuple of float
        Shift of the picture (rows, cols), as a fraction of the image.
    seed : int
        Seed of the texture.

    Returns
    -------
    numpy.ndarray
        float32 image.
    """
    rng = np.random.default_rng(seed)
    texture = gaussian_filter(rng.random((64, 64)), 2)
    yy, xx = np.meshgrid(np.linspace(0, 1, shape[0]), np.linspace(0, 1, shape[1]), indexing="ij")
    yy, xx = yy - shift[0], xx - shift[1]
    body = ((yy - 0.5) / 0.36) ** 2 + ((xx - 0.45) / 0.3) ** 2 < 1
    lobe = ((yy - 0.3) / 0.12) ** 2 + ((xx - 0.75) / 0.12) ** 2 < 1
    tex = map_coordinates(texture, [yy * 63, xx * 63], order=1, mode="nearest")
    image = (body | lobe) * (800 + 2400 * (tex - texture.min()) / np.ptp(texture)) + 60
    return image.astype(np.float32)


def write_slice(path, image):
    """A 2D slice as a 3D NRRD with a singleton axis, like the study's scenes."""
    header = {"space": "left-posterior-superior", "space origin": np.zeros(3),
              "space directions": np.diag([0.02, 0.02, 0.05]), "kinds": ["domain"] * 3}
    nrrd.write(str(path), np.round(image).astype(np.uint16)[:, :, None], header)
    return str(path)


def small_model(folder, psoct):
    """A model folder with the study's settings, shrunk so a registration takes seconds on a CPU."""
    base = ExperimentConfig.from_json(REPO / "configs" / "pre_all.json")
    config = make_bundle.model_config(base, {"n_iters": 60, "max_dim": 96})
    config = replace(config, affine=replace(config.affine, iters=40, orientation_iters=20))
    polygon = [[100, 120], [130, 120], [130, 170], [100, 170]]   # a corner of the tissue as the 'cerebellum'
    template = template_from_image(psoct, polygon, config.training.max_dim)
    make_bundle.write_bundle(config, template, Path(folder), {"test": True})
    return str(folder)


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    """One registration of a synthetic pair, with a Zarr of the LSFM stacked into 3 planes."""
    tmp = tmp_path_factory.mktemp("app")
    psoct = tissue(PSOCT_SHAPE)
    lsfm = tissue(LSFM_SHAPE, shift=(0.03, -0.04))
    group = zarr.open_group(str(tmp / "MN31_S042_test_visor_488.zarr"), mode="w")
    stack = np.stack([np.round(lsfm).astype(np.uint16)] * 3)
    group.create_array("0", shape=stack.shape, chunks=stack.shape, dtype="uint16",
                       dimension_names=["z", "y", "x"])[:] = stack
    args = ["--method", "voxelmorph",
            "--psoct", write_slice(tmp / "psoct.nrrd", psoct), "--lsfm", write_slice(tmp / "lsfm.nrrd", lsfm),
            "--zarr", str(tmp / "MN31_S042_test_visor_488.zarr"), "--zarr-orientation", "0,0,0",
            "--model", small_model(tmp / "model", psoct), "--out", "out", "--device", "cpu",
            "--out-scale", "1.0", "--zarr-unregistered"]
    cwd = os.getcwd()
    os.chdir(tmp)   # a relative --out, as BrainLife's ./output
    try:
        assert register_section.main(args) == 0
    finally:
        os.chdir(cwd)
    return tmp / "out", psoct


def test_outputs_are_written(run):
    """The aligned image, the transform, the figures, the summary and the registered Zarr all exist."""
    out, _ = run
    for name in ("registered_lsfm.nrrd", "summary.json", "transforms/042/affine.npy", "transforms/042/flow.npy",
                 "transforms/042/meta.json", "transforms/042/reference.npy", "registration/fig_overlay.png",
                 "registration/metrics.json", "registration/voxelmorph.pt", "MN31_S042_test_visor_488_registered.zarr",
                 "MN31_S042_test_visor_488_unregistered.zarr", "frame_check.png"):
        assert (out / name).exists(), name
    summary = json.loads((out / "summary.json").read_text())
    assert summary["section"] == "042"
    assert summary["settings"]["preprocessing"]["tissue_segmentation"] is True


def test_registered_lsfm_lines_up_with_the_psoct(run):
    """On the PS-OCT grid, the registered LSFM's tissue matches the PS-OCT's, with the PS-OCT's geometry."""
    out, psoct = run
    image, header = nrrd.read(str(out / "registered_lsfm.nrrd"))
    image = np.squeeze(image).astype(np.float32)
    assert image.shape == PSOCT_SHAPE
    assert np.allclose(np.array(header["space directions"])[:2], np.diag([0.02, 0.02, 0.05])[:2])
    a, b = psoct > 300, image > 300
    assert 2 * (a & b).sum() / (a.sum() + b.sum()) > 0.9


def test_zarr_planes_match_the_2d_result(run):
    """Each plane of the registered Zarr is the 2D registered LSFM (the depth axis is untouched), shown with the
    frontal lobe on the left, i.e. with the PS-OCT frame's two axes swapped."""
    out, _ = run
    image = np.squeeze(nrrd.read(str(out / "registered_lsfm.nrrd"))[0]).astype(np.float32)
    source, stack, attrs = qc.read_output(str(out / "MN31_S042_test_visor_488_registered.zarr"))
    assert attrs["layout"] == "frontal-left"
    image = image.T
    planes = np.moveaxis(np.asarray(source[:]), stack, 0).astype(np.float32)
    assert planes.shape[0] == 3 and planes.shape[1:] == image.shape
    for plane in planes:
        assert np.corrcoef(plane.ravel(), image.ravel())[0, 1] > 0.98


def test_brainlife_config_becomes_options(tmp_path):
    """Keys of a BrainLife config.json become options; empty and false values are skipped."""
    path = tmp_path / "config.json"
    path.write_text(json.dumps({"psoct": "a.nrrd", "lsfm": "b.nrrd", "zarr": "", "zarr_level": 2,
                                "no_cerebellum": True, "zarr_unregistered": False}))
    argv = register_section.args_from_brainlife(path)
    assert argv == ["--psoct", "a.nrrd", "--lsfm", "b.nrrd", "--zarr-level", "2", "--no-cerebellum"]
    args = register_section.parse_args(["--brainlife-config", str(path), "--out", "x"])
    assert (args.psoct, args.zarr, args.zarr_level, args.no_cerebellum, args.out) == ("a.nrrd", None, 2, True, "x")


def test_tuned_params_are_read_from_any_tuning_output(tmp_path):
    """The tuning summary, a tuned config and a plain dict all give the training settings; typos are rejected."""
    params = {"learning_rate": 5e-4, "n_iters": 2250}
    for content in ({"best_trial": 7, "best_params": params}, {"name": "pre_all_tuned", "training": params}, params):
        (tmp_path / "p.json").write_text(json.dumps(content))
        assert make_bundle.read_params(tmp_path / "p.json") == params
    (tmp_path / "bad.json").write_text(json.dumps({"learning_rat": 1e-3}))
    with pytest.raises(KeyError):
        make_bundle.read_params(tmp_path / "bad.json")


def test_model_config_keeps_the_preprocessing_and_drops_per_slice_settings():
    """The model keeps 'All steps' and the tuned values, without the study's per-slice orientation overrides."""
    base = ExperimentConfig.from_json(REPO / "configs" / "pre_all.json")
    base = replace(base, affine=replace(base.affine, lsfm_orientation={"096": [180, True]}))
    config = make_bundle.model_config(base, {"smoothness_weight": 2.5})
    assert config.preprocessing == base.preprocessing
    assert config.training.smoothness_weight == 2.5
    assert config.affine.lsfm_orientation == {} and config.tear_masks == {}


def test_saved_model_folder_loads():
    """The shipped model folder (if built) loads into settings and a cerebellum detector."""
    if not (register_section.MODEL_DIR / "config.json").exists():
        pytest.skip("brainlife_app/model/voxelmorph not built yet (python brainlife_app/make_bundle.py)")
    config, detector = register_section.load_model(register_section.MODEL_DIR)
    assert config.preprocessing.tissue_segmentation and config.preprocessing.normalization
    assert detector.template["region"].any()


# ---- anatomix -------------------------------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def run_anatomix(tmp_path_factory):
    """The synthetic pair registered with --method anatomix (pretrained weights from the app's model folder)."""
    import torch  # noqa: F401  (imported by the app anyway)

    tmp = tmp_path_factory.mktemp("app_anatomix")
    psoct = tissue(PSOCT_SHAPE)
    lsfm = tissue(LSFM_SHAPE, shift=(0.03, -0.04))
    group = zarr.open_group(str(tmp / "MN31_S042_test_visor_488.zarr"), mode="w")
    stack = np.stack([np.round(lsfm).astype(np.uint16)] * 3)
    group.create_array("0", shape=stack.shape, chunks=stack.shape, dtype="uint16",
                       dimension_names=["z", "y", "x"])[:] = stack
    settings = {"levels": [4, 2], "iters": [40, 40], "log_every": 0}
    (tmp / "anatomix.json").write_text(json.dumps(settings))
    args = ["--method", "anatomix", "--anatomix-config", str(tmp / "anatomix.json"),
            "--psoct", write_slice(tmp / "psoct.nrrd", psoct), "--lsfm", write_slice(tmp / "lsfm.nrrd", lsfm),
            "--zarr", str(tmp / "MN31_S042_test_visor_488.zarr"), "--zarr-orientation", "0,0,0",
            "--model", small_model(tmp / "model", psoct), "--out", str(tmp / "out"), "--device", "cpu",
            "--out-scale", "1.0"]
    assert register_section.main(args) == 0
    return tmp / "out", psoct


def test_anatomix_writes_the_same_outputs(run_anatomix):
    """--method anatomix writes everything VoxelMorph does (except the network weights) plus the feature figure."""
    out, _ = run_anatomix
    for name in ("registered_lsfm.nrrd", "summary.json", "transforms/042/affine.npy", "transforms/042/flow.npy",
                 "transforms/042/meta.json", "registration/fig_overlay.png", "registration/metrics.json",
                 "registration/fig_anatomix_features.png", "MN31_S042_test_visor_488_registered.zarr"):
        assert (out / name).exists(), name
    assert not (out / "registration" / "voxelmorph.pt").exists()
    summary = json.loads((out / "summary.json").read_text())
    assert summary["method"] == "anatomix" and "anatomix" in summary["settings"]
    assert "anatomix" in json.loads((out / "transforms/042/meta.json").read_text())["experiment"]


def test_anatomix_lines_up_and_the_zarr_matches(run_anatomix):
    """The anatomix result lines up with the PS-OCT, and the Zarr planes equal the 2D result."""
    out, psoct = run_anatomix
    image = np.squeeze(nrrd.read(str(out / "registered_lsfm.nrrd"))[0]).astype(np.float32)
    a, b = psoct > 300, image > 300
    assert 2 * (a & b).sum() / (a.sum() + b.sum()) > 0.9
    source, stack, _ = qc.read_output(str(out / "MN31_S042_test_visor_488_registered.zarr"))
    planes = np.moveaxis(np.asarray(source[:]), stack, 0).astype(np.float32)
    for plane in planes:
        assert np.corrcoef(plane.ravel(), image.T.ravel())[0, 1] > 0.98


def test_anatomix_2d_network_equals_the_3d_network_on_a_stack():
    """The 2D network (depth-summed kernels) gives the pretrained 3D network's features on a stack of copies."""
    import contextlib
    import io

    import torch
    from bcm_registration import anatomix as ax
    from bcm_registration.anatomix._network import Unet

    state = torch.load(register_section.ANATOMIX_DIR / "anatomix.pth", map_location="cpu")
    with contextlib.redirect_stdout(io.StringIO()):
        net3 = Unet(3, 1, **ax.VARIANTS["anatomix"]).eval()
    net3.load_state_dict(state)
    net2 = ax.load_network(ax.AnatomixConfig(), torch.device("cpu"), register_section.ANATOMIX_DIR)
    x = torch.from_numpy(tissue((48, 64)) / 3300.0)[None, None]
    with torch.no_grad():
        f3 = net3(x[:, :, None].repeat(1, 1, 32, 1, 1))
        f2 = net2(x)
    assert torch.allclose(f3[:, :, 16], f2, atol=1e-3 * f2.abs().mean().item())


def test_anatomix_fast_ncc_equals_ncc_loss():
    """The pooled local NCC of the anatomix fit is the same loss as losses.ncc_loss."""
    import torch
    from bcm_registration.anatomix import feature_ncc_loss
    from bcm_registration.losses import ncc_loss

    g = torch.Generator().manual_seed(0)
    a = torch.rand(4, 1, 40, 30, generator=g)
    b = a + 0.3 * torch.rand(4, 1, 40, 30, generator=g)
    w = (torch.rand(4, 1, 40, 30, generator=g) > 0.3).float()
    assert torch.allclose(feature_ncc_loss(a, b, w, 7), ncc_loss(a, b, w, 7), atol=1e-5)


def test_brainlife_main_runs_the_app(tmp_path):
    """The BrainLife entry point (``main``, Python) reads ./config.json and writes ./output, here with anatomix."""
    import subprocess

    psoct = tissue(PSOCT_SHAPE)
    (tmp_path / "anatomix.json").write_text(json.dumps({"levels": [4], "iters": [20], "log_every": 0}))
    config = {"method": "anatomix", "psoct": write_slice(tmp_path / "psoct.nrrd", psoct),
              "lsfm": write_slice(tmp_path / "lsfm.nrrd", tissue(LSFM_SHAPE, shift=(0.03, -0.04))),
              "slice": "042", "model": small_model(tmp_path / "model", psoct),
              "anatomix_config": str(tmp_path / "anatomix.json"), "device": "cpu", "zarr": ""}
    (tmp_path / "config.json").write_text(json.dumps(config))
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(REPO / "src"), str(REPO / "zarr_3d_registration")]))
    result = subprocess.run([sys.executable, str(APP / "main")], cwd=tmp_path, env=env, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr[-2000:]
    summary = json.loads((tmp_path / "output" / "summary.json").read_text())
    assert summary["method"] == "anatomix" and summary["section"] == "042"


# ---- TIFF / JPEG inputs ---------------------------------------------------------------------------------------------

def test_images_convert_to_nrrd_like_the_studys(tmp_path):
    """A 16-bit TIFF and a grayscale JPEG saved as RGB become NRRDs holding the picture transposed, with unit spacing
    (as the study's NRRDs were made from its JPEGs); a colour image becomes luminance."""
    import tifffile
    from PIL import Image

    picture = np.round(tissue((60, 80))).astype(np.uint16)
    tifffile.imwrite(tmp_path / "lsfm.tif", picture)
    out = register_section.image_to_nrrd(tmp_path / "lsfm.tif", tmp_path / "nrrd")
    data, header = nrrd.read(str(out))
    assert data.dtype == np.uint16 and np.array_equal(data[:, :, 0], picture.T)
    assert np.allclose(header["space directions"], np.eye(3)) and header["space"] == "left-posterior-superior"

    gray = (picture // 16).astype(np.uint8)
    Image.fromarray(np.stack([gray] * 3, -1)).save(tmp_path / "psoct.png")   # lossless, so values can be compared
    data, _ = nrrd.read(str(register_section.image_to_nrrd(tmp_path / "psoct.png", tmp_path / "nrrd")))
    assert data.dtype == np.uint8 and np.array_equal(data[:, :, 0], gray.T)

    colour = np.zeros((10, 12, 3), np.uint8)
    colour[..., 0] = 200
    Image.fromarray(colour).save(tmp_path / "colour.png")
    assert np.all(register_section.read_picture(tmp_path / "colour.png") == round(0.299 * 200))

    tifffile.imwrite(tmp_path / "stack.tif", np.stack([picture] * 2))
    with pytest.raises(ValueError):
        register_section.read_picture(tmp_path / "stack.tif")


def save_picture(path, image):
    """Save an app-oriented array as a picture (stored as viewed, i.e. transposed): 16-bit TIFF or 8-bit JPEG."""
    import tifffile
    from PIL import Image

    if path.suffix == ".tif":
        tifffile.imwrite(path, np.round(image).astype(np.uint16).T)
    else:
        Image.fromarray(np.clip(image / 3300 * 255, 0, 255).astype(np.uint8).T).save(path, quality=95)
    return str(path)


@pytest.mark.parametrize("psoct_type,lsfm_type", [(".jpg", ".tif"), (".tif", ".jpg"), (".jpg", ".jpg"),
                                                  (".tif", ".tif")])
def test_jpeg_and_tiff_inputs_run_the_app(tmp_path, psoct_type, lsfm_type):
    """PS-OCT and LSFM can each be a JPEG or a TIFF: both are converted and registered, and the output is on the
    converted PS-OCT's grid."""
    psoct = tissue(PSOCT_SHAPE)
    lsfm = tissue(LSFM_SHAPE, shift=(0.03, -0.04))
    (tmp_path / "anatomix.json").write_text(json.dumps({"levels": [4], "iters": [20], "log_every": 0}))
    args = ["--method", "anatomix", "--anatomix-config", str(tmp_path / "anatomix.json"),
            "--psoct", save_picture(tmp_path / f"psoct{psoct_type}", psoct),
            "--lsfm", save_picture(tmp_path / f"lsfm{lsfm_type}", lsfm), "--slice", "042",
            "--model", small_model(tmp_path / "model", psoct), "--out", str(tmp_path / "out"), "--device", "cpu",
            "--out-scale", "1.0"]
    assert register_section.main(args) == 0
    out = tmp_path / "out"
    assert (out / "inputs" / "psoct.nrrd").exists() and (out / "inputs" / "lsfm.nrrd").exists()
    summary = json.loads((out / "summary.json").read_text())
    assert set(summary["converted_from"]) == {"psoct", "lsfm"}
    image = np.squeeze(nrrd.read(str(out / "registered_lsfm.nrrd"))[0]).astype(np.float32)
    assert image.shape == PSOCT_SHAPE
    a = psoct > 300
    b = image > (300 if lsfm_type == ".tif" else 300 / 3300 * 255)
    assert 2 * (a & b).sum() / (a.sum() + b.sum()) > 0.9


# ---- SynthMorph -----------------------------------------------------------------------------------------------------
# SynthMorph runs in its own TensorFlow environment. The plumbing is tested with a stand-in worker (same protocol, no
# TensorFlow); the real network only when SYNTHMORPH_PYTHON points to that environment's python.

STUB_WORKER = '''
import json, os, sys
import numpy as np
reply = os.fdopen(os.dup(sys.stdout.fileno()), "w", buffering=1)
reply.write(json.dumps({"ok": True, "ready": True, "gpus": 0}) + "\\n")
for line in sys.stdin:
    r = json.loads(line)
    with np.load(r["pair"]) as d:
        rows, cols = (int(v) for v in d["work_shape"])
    assert r["settings"]["long_side"] > 0 and os.path.exists(r["weights"])
    np.save(r["out"], np.zeros((2, rows, cols), np.float32))
    reply.write(json.dumps({"ok": True, "seconds": 0.0}) + "\\n")
'''


def synthmorph_args(tmp, psoct, lsfm):
    """Command-line options for a SynthMorph run of the app on a synthetic pair.

    Parameters
    ----------
    tmp : pathlib.Path
        Test folder: the slices, a small model folder and the output go here.
    psoct, lsfm : numpy.ndarray
        The fixed and moving images (saved as NRRD).

    Returns
    -------
    list of str
        Options for ``register_section.main``.
    """
    return ["--method", "synthmorph", "--slice", "042", "--psoct", write_slice(tmp / "psoct.nrrd", psoct),
            "--lsfm", write_slice(tmp / "lsfm.nrrd", lsfm), "--model", small_model(tmp / "model", psoct),
            "--out", str(tmp / "out"), "--device", "cpu", "--out-scale", "1.0"]


def test_synthmorph_model_folder_holds_the_official_demo_settings_and_weights():
    """model/synthmorph: the official demo's settings (the defaults) and the official demo weights."""
    import hashlib
    from bcm_registration import synthmorph as sm

    folder = register_section.SYNTHMORPH_DIR
    config = sm.SynthMorphConfig.from_json(folder / "synthmorph.json")
    assert config == sm.SynthMorphConfig()
    assert config.run_settings() == {"long_side": 256, "passes": 1, "inputs": "reference", "normalize": "minmax",
                                     "invert_moving": False, "mask_inputs": False, "flow_smooth": 0.0}
    digest = hashlib.sha256((folder / config.weights).read_bytes()).hexdigest()
    assert digest == "041439328868af06d1d91e44e1aef34dbcfb15ed3a297769292327682bfdddb5"


def test_synthmorph_without_its_environment_stops_with_a_clear_message(tmp_path, monkeypatch):
    """Without the TensorFlow environment the app stops before the affine, saying how to give it."""
    from bcm_registration import synthmorph as sm

    monkeypatch.delenv("SYNTHMORPH_PYTHON", raising=False)
    monkeypatch.setattr(sm, "REPO", tmp_path)   # no .venv-synthmorph there
    with pytest.raises(FileNotFoundError, match="synthmorph-python"):
        register_section.main(synthmorph_args(tmp_path, tissue(PSOCT_SHAPE), tissue(LSFM_SHAPE)))


def test_synthmorph_app_plumbing_with_a_stand_in_worker(tmp_path, monkeypatch):
    """--method synthmorph runs the worker in the given python and writes the same outputs as the other methods."""
    from bcm_registration import synthmorph as sm

    (tmp_path / "stub_worker.py").write_text(STUB_WORKER)
    monkeypatch.setattr(sm, "WORKER", tmp_path / "stub_worker.py")
    psoct, lsfm = tissue(PSOCT_SHAPE), tissue(LSFM_SHAPE, shift=(0.03, -0.04))
    assert register_section.main(synthmorph_args(tmp_path, psoct, lsfm) + ["--synthmorph-python", sys.executable]) == 0
    out = tmp_path / "out"
    for name in ("registered_lsfm.nrrd", "summary.json", "transforms/042/affine.npy", "transforms/042/flow.npy",
                 "registration/fig_overlay.png", "registration/metrics.json"):
        assert (out / name).exists(), name
    assert not (out / "registration" / "voxelmorph.pt").exists()
    summary = json.loads((out / "summary.json").read_text())
    assert summary["method"] == "synthmorph" and summary["settings"]["synthmorph"]["long_side"] == 256
    assert not np.load(out / "transforms/042/flow.npy").any()   # the stand-in's zero flow is what was saved


@pytest.mark.skipif(not os.environ.get("SYNTHMORPH_PYTHON"), reason="needs the SynthMorph TensorFlow environment "
                    "(set SYNTHMORPH_PYTHON to its python)")
def test_synthmorph_registers_and_the_zarr_matches(tmp_path):
    """The real network: the result lines up with the PS-OCT, and the Zarr planes equal the 2D result."""
    psoct, lsfm = tissue(PSOCT_SHAPE), tissue(LSFM_SHAPE, shift=(0.03, -0.04))
    group = zarr.open_group(str(tmp_path / "MN31_S042_test_visor_488.zarr"), mode="w")
    stack = np.stack([np.round(lsfm).astype(np.uint16)] * 3)
    group.create_array("0", shape=stack.shape, chunks=stack.shape, dtype="uint16",
                       dimension_names=["z", "y", "x"])[:] = stack
    args = synthmorph_args(tmp_path, psoct, lsfm) + ["--zarr", str(tmp_path / "MN31_S042_test_visor_488.zarr"),
                                                     "--zarr-orientation", "0,0,0"]
    assert register_section.main(args) == 0
    out = tmp_path / "out"
    image = np.squeeze(nrrd.read(str(out / "registered_lsfm.nrrd"))[0]).astype(np.float32)
    a, b = psoct > 300, image > 300
    assert 2 * (a & b).sum() / (a.sum() + b.sum()) > 0.9
    source, stack_axis, _ = qc.read_output(str(out / "MN31_S042_test_visor_488_registered.zarr"))
    for plane in np.moveaxis(np.asarray(source[:]), stack_axis, 0).astype(np.float32):
        assert np.corrcoef(plane.ravel(), image.T.ravel())[0, 1] > 0.98


def test_synthmorph_is_the_default_method(monkeypatch):
    """SynthMorph, the study's chosen model, runs unless another method is asked for (also in BrainLife's config)."""
    seen = {}
    monkeypatch.setattr(register_section, "register", lambda *a, **k: seen.update(k) or (_ for _ in ()).throw(SystemExit(7)))
    monkeypatch.setattr(register_section.sm, "find_python", lambda python=None: "python")
    with pytest.raises(SystemExit):
        register_section.main(["--psoct", "a.nrrd", "--lsfm", "b.nrrd", "--out", "o"])
    assert seen["method"] == "synthmorph"
    example = json.loads((Path(register_section.__file__).parent / "examples" / "config.example.json").read_text())
    assert example["method"] == "synthmorph"
