"""anatomix: a training-free alternative to VoxelMorph for the deformable step.

anatomix (Dey et al., ICLR 2025, https://github.com/neel-dey/anatomix) is a U-Net pretrained on synthetic volumes so
that its features describe anatomy and mostly ignore the imaging modality. Its registration tool fits a deformation
directly to the features of the two images (instance optimization: no network is trained on our data), so the same
pretrained weights serve every section.

Here it replaces only VoxelMorph. Everything before it comes from ``prepare_pair``, the same as for VoxelMorph: the
orientation search, the affine, the cerebellum and the "All steps" tissue masks. The field it returns is in
VoxelMorph's convention, so every output (figures, metrics, ``transforms/``, the registered Zarr) is made the same
way.

How it differs from anatomix's own tool:

- Their tool is 3D (NIfTI volumes, at least 34 voxels per axis). The pretrained network is 3D too, but it uses
  reflect padding, so on a stack of identical planes every layer's output is the same in each plane. A 3D kernel
  summed over depth is therefore exactly a 2D kernel on the slice (``to_2d_state_dict``), and the network is run as a
  2D U-Net. That gives the same features as the 3D network on a stack of copies of the slice, at a fraction of the
  cost.
- Their tool optimizes the deformation with FireANTs. Here the same kind of objective (local cross-correlation of
  the features plus MIND-SSC descriptors, inside the tissue) is optimized with Adam on a stationary velocity field,
  integrated by scaling and squaring as in VoxelMorph, coarse to fine. It uses the same masked loss, tissue-mask
  overlap and folding penalty as our VoxelMorph training, so the two methods differ only in what is compared
  (pretrained features instead of preprocessed intensities) and in how the field is found.
"""
import contextlib
import io
import json
import time
import urllib.request
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .._vxm import vxm
from ..affine import affine_warp
from ..losses import jacobian_determinant, smoothness_loss
from ._mindssc import MINDSSC
from ._network import Unet

# The published weights (model-weights/ in the anatomix repository, and its Hugging Face repository neeldey/anatomix).
VARIANTS = {
    "anatomix": dict(output_nc=16, num_downs=4, ngf=16),
    "anatomix-dev": dict(output_nc=32, num_downs=5, ngf=32, norm="instance", pooling="Avg", interp="bilinear",
                         norm_eps=1e-2),
}
HF_URL = "https://huggingface.co/neeldey/anatomix/resolve/main/{variant}.pth"
CACHE_DIR = Path.home() / ".cache" / "bcm_registration"


@dataclass
class AnatomixConfig:
    """Settings of the anatomix registration (saved as ``brainlife_app/model/anatomix/anatomix.json``)."""

    variant: str = "anatomix"            # pretrained network: "anatomix" (ICLR'25, 6M parameters) or "anatomix-dev"
    weights: str = ""                    # weights file; empty: next to the config, else downloaded from Hugging Face
    features: str = "anatomix+mindssc"   # "anatomix", "mindssc" or both (as anatomix-register.py's default)
    mask_features: bool = True           # set the network features to 0 outside each image's tissue mask
    mind_radius: int = 1
    mind_dilation: int = 2
    ncc_window: int = 7                  # local cross-correlation window (pixels of the working grid)
    levels: list = field(default_factory=lambda: [8, 4, 2])        # velocity grid: working grid / level, per stage
    iters: list = field(default_factory=lambda: [200, 200, 200])   # Adam steps per stage
    learning_rate: float = 0.1           # pixels of the working grid per step
    smoothness_weight: float = 1.0       # on the velocity's gradient
    mask_weight: float = 10.0            # soft Dice of the tissue masks, as in our VoxelMorph training (0: off)
    fold_weight: float = 10.0            # penalty on a negative Jacobian determinant (folding)
    int_steps: int = 7                   # scaling-and-squaring steps (diffeomorphic); 0: plain displacement
    seed: int = 0
    log_every: int = 100

    @classmethod
    def from_json(cls, path):
        """Settings from a JSON file; unknown keys are an error, missing ones keep their defaults."""
        with open(path) as f:
            data = json.load(f)
        known = {f.name for f in fields(cls)}
        unknown = set(data) - known - {"description", "notes"}
        if unknown:
            raise KeyError(f"Unknown anatomix settings in {path}: {sorted(unknown)}")
        return cls(**{k: v for k, v in data.items() if k in known})

    def to_dict(self):
        return asdict(self)


def to_2d_state_dict(state_dict):
    """3D anatomix weights as the equivalent 2D network's: each 3D kernel summed over its depth axis.

    Exact for an image that is constant along depth, because the network pads by reflection: a 3D convolution of such
    a stack is the 2D convolution with the depth-summed kernel in every plane, and normalization, pooling and
    upsampling keep it constant along depth.
    """
    if state_dict and next(iter(state_dict)).startswith("_orig_mod."):   # saved from a torch.compile()'d model
        state_dict = {k.removeprefix("_orig_mod."): v for k, v in state_dict.items()}
    return {k: (v.sum(2) if v.dim() == 5 else v) for k, v in state_dict.items()}


def weights_file(config, model_dir=None):
    """The weights file: ``config.weights``, else ``<variant>.pth`` in ``model_dir``, else the download cache
    (fetched from Hugging Face on first use)."""
    if config.weights:
        path = Path(config.weights)
        if not path.is_absolute() and model_dir is not None and (Path(model_dir) / path).exists():
            path = Path(model_dir) / path
        return path
    if model_dir is not None and (Path(model_dir) / f"{config.variant}.pth").exists():
        return Path(model_dir) / f"{config.variant}.pth"
    path = CACHE_DIR / f"{config.variant}.pth"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        url = HF_URL.format(variant=config.variant)
        print(f"  downloading the {config.variant} weights from {url}", flush=True)
        tmp = path.with_suffix(".part")
        urllib.request.urlretrieve(url, tmp)
        tmp.rename(path)
    return path


def load_network(config, device, model_dir=None):
    """The pretrained anatomix U-Net as a frozen 2D network.

    Parameters
    ----------
    config : AnatomixConfig
    device : torch.device
    model_dir : str or pathlib.Path or None
        Folder searched for ``<variant>.pth`` (the app's model folder).

    Returns
    -------
    torch.nn.Module
    """
    if config.variant not in VARIANTS:
        raise ValueError(f"Unknown anatomix variant {config.variant!r}; known: {sorted(VARIANTS)}")
    with contextlib.redirect_stdout(io.StringIO()):   # the U-Net prints its skip connections when built
        net = Unet(2, 1, **VARIANTS[config.variant])
    state = torch.load(weights_file(config, model_dir), map_location="cpu")
    net.load_state_dict(to_2d_state_dict(state), strict=True)
    return net.to(device).eval().requires_grad_(False)


def extract_features(image, mask, net, config, device):
    """Per-pixel feature channels of one image, on its own grid.

    Parameters
    ----------
    image : numpy.ndarray
        2D image scaled to [0, 1] (the normalized reference images of ``prepare_pair``, background 0).
    mask : numpy.ndarray or None
        Tissue mask; with ``config.mask_features`` the network channels are 0 outside it.
    net : torch.nn.Module or None
        From ``load_network``; not needed for ``features="mindssc"``.
    config : AnatomixConfig
    device : torch.device

    Returns
    -------
    torch.Tensor
        (channels, rows, cols): the network features with unit length per pixel (as anatomix-register.py's default
        "l2" normalization), then the 12 MIND-SSC channels.
    """
    x = torch.from_numpy(np.ascontiguousarray(image, np.float32))[None, None].to(device)
    parts = []
    if "anatomix" in config.features:
        step = 2 ** VARIANTS[config.variant]["num_downs"]
        pad = [0, (-x.shape[3]) % step, 0, (-x.shape[2]) % step]
        with torch.no_grad():
            feats = net(F.pad(x, pad))[:, :, :x.shape[2], :x.shape[3]]
        feats = F.normalize(feats, p=2, dim=1, eps=1e-12)
        if config.mask_features and mask is not None:
            feats = feats * torch.from_numpy(np.asarray(mask, np.float32)).to(device)
        parts.append(feats[0])
    if "mindssc" in config.features:
        with torch.no_grad():
            parts.append(MINDSSC(x[:, :, None], config.mind_radius, config.mind_dilation)[0, :, 0])
    if not parts:
        raise ValueError(f"features must include 'anatomix' and/or 'mindssc', got {config.features!r}")
    return torch.cat(parts, 0)


def feature_ncc_loss(y_true, y_pred, weight, win):
    """``losses.ncc_loss`` (squared local NCC, the same formula and clamps) for many channels at once.

    The window sums come from ``avg_pool2d`` (zero padding counted, so mean x n is the zero-padded sum), which is much
    faster on many channels than the full convolution of ``ncc_loss``; the result agrees up to rounding.

    Parameters
    ----------
    y_true, y_pred : torch.Tensor
        (channels, 1, H, W).
    weight : torch.Tensor
        (channels, 1, H, W) per-pixel weight.
    win : int
        Odd window size.
    """
    n = win * win

    def box(x):
        return F.avg_pool2d(x, win, stride=1, padding=win // 2, count_include_pad=True)

    u_i, u_j = box(y_true), box(y_pred)
    cross = n * (box(y_true * y_pred) - u_i * u_j)
    i_var = (n * (box(y_true * y_true) - u_i * u_i)).clamp(min=0)
    j_var = (n * (box(y_pred * y_pred) - u_j * u_j)).clamp(min=0)
    cc = (cross * cross / (i_var * j_var + 1e-5)).clamp(max=1)
    return -(cc * weight).sum() / weight.sum()


def loss_masks(pair, use_masks):
    """The masks of the loss, as in VoxelMorph training (``registration._fit``).

    ``loss_weight``: inside the LSFM's field of view after the affine and outside the cerebellum (and torn tissue,
    ``pair["tear"]``, if given). With ``use_masks`` also ``fixed`` and ``moving`` (the tissue masks of the mask overlap
    term, the cerebellum counted as background) and, with a tear mask, ``outside_tear``.
    """
    fov = affine_warp(np.ones(pair["work_shape"], np.float32), pair["theta"]) > 0.99
    tear = pair.get("tear")
    left_out = pair["exclude"] if tear is None else pair["exclude"] | tear
    masks = {"loss_weight": ~left_out & fov}
    if use_masks:
        masks.update(fixed=pair["fixed_vm"] & ~left_out, moving=pair["moving_vm_a"])
        if tear is not None:
            masks["outside_tear"] = ~tear
    return masks


class _Field(torch.nn.Module):
    """Stationary velocity on a coarse grid, upsampled to the working grid and integrated (scaling and squaring)."""

    def __init__(self, work_shape, int_steps):
        super().__init__()
        self.work_shape = tuple(work_shape)
        self.integrate = vxm.layers.VecInt(self.work_shape, int_steps) if int_steps > 0 else None
        self.velocity = None

    def set_level(self, level, device):
        """Move to a grid ``level`` times coarser than the working grid, keeping the current field."""
        shape = tuple(max(4, int(np.ceil(s / level))) for s in self.work_shape)
        if self.velocity is None:
            start = torch.zeros((1, 2) + shape, device=device)
        else:   # values are in working-grid pixels, so they carry over without scaling
            start = F.interpolate(self.velocity.data, size=shape, mode="bilinear", align_corners=True)
        self.velocity = torch.nn.Parameter(start)

    def forward(self):
        """(velocity on the working grid, displacement on the working grid), both (1, 2, rows, cols)."""
        vel = F.interpolate(self.velocity, size=self.work_shape, mode="bilinear", align_corners=True)
        return vel, (self.integrate(vel) if self.integrate is not None else vel)


def register_pair(pair, config, device, net=None, model_dir=None, use_masks=True):
    """Fit the deformable field to one prepared pair on anatomix features.

    Parameters
    ----------
    pair : dict
        From ``registration.prepare_pair``.
    config : AnatomixConfig
    device : torch.device
    net : torch.nn.Module or None
        From ``load_network`` (loaded here if None and needed).
    model_dir : str or pathlib.Path or None
        Where to look for the weights.
    use_masks : bool
        Add the tissue-mask overlap term (needs ``pair["fixed_vm"]`` and ``pair["moving_vm_a"]``).

    Returns
    -------
    flow : numpy.ndarray
        (2, rows, cols) displacement in working pixels, mapping the fixed grid into the affine-aligned LSFM: the
        convention of ``registration.train_voxelmorph``.
    info : dict
        ``fixed_features``, ``moving_features`` (numpy, channels first), ``seconds``, ``final_loss``.
    """
    torch.manual_seed(config.seed)
    t0 = time.time()
    if net is None and "anatomix" in config.features:
        net = load_network(config, device, model_dir)
    use_masks = use_masks and config.mask_weight > 0 and pair.get("fixed_vm") is not None \
        and pair.get("moving_vm_a") is not None
    fixed_f = extract_features(pair["fixed_w"], pair["fixed_m"], net, config, device)[:, None]    # (C, 1, H, W)
    moving_f = extract_features(pair["moving_a"], pair["moving_m_a"], net, config, device)[None]  # (1, C, H, W)
    n_channels = fixed_f.shape[0]
    print(f"  anatomix features: {n_channels} channels ({config.features}, {config.variant}) in "
          f"{time.time() - t0:.1f}s", flush=True)

    masks = {k: torch.from_numpy(m.astype(np.float32))[None, None].to(device)
             for k, m in loss_masks(pair, use_masks).items()}
    weight = masks["loss_weight"].expand(n_channels, 1, -1, -1)
    transformer = vxm.layers.SpatialTransformer(tuple(pair["work_shape"])).to(device)
    model = _Field(pair["work_shape"], config.int_steps).to(device)

    loss = torch.zeros(())
    for stage, (level, n_iters) in enumerate(zip(config.levels, config.iters), 1):
        model.set_level(level, device)
        opt = torch.optim.Adam([model.velocity], lr=config.learning_rate)
        for it in range(1, n_iters + 1):
            opt.zero_grad()
            vel, disp = model()
            warped = transformer(moving_f, disp).permute(1, 0, 2, 3)        # (C, 1, H, W), like fixed_f
            loss = feature_ncc_loss(fixed_f, warped, weight, config.ncc_window)
            if use_masks:   # soft Dice of the tissue masks
                wm = transformer(masks["moving"], disp)
                if "outside_tear" in masks:
                    wm = wm * masks["outside_tear"]
                loss = loss + config.mask_weight * (1 - 2 * (wm * masks["fixed"]).sum()
                                                    / (wm.sum() + masks["fixed"].sum() + 1e-6))
            loss = loss + config.smoothness_weight * smoothness_loss(vel)
            loss = loss + config.fold_weight * torch.relu(-jacobian_determinant(disp)).mean() * 100
            loss.backward()
            opt.step()
            if config.log_every and it % config.log_every == 0:
                print(f"  stage {stage}/{len(config.levels)} (grid 1/{level}) iter {it}/{n_iters} | loss "
                      f"{loss.item():.4f} | {time.time() - t0:.0f}s", flush=True)

    with torch.no_grad():
        _, disp = model()
    info = {"fixed_features": fixed_f[:, 0].cpu().numpy(), "moving_features": moving_f[0].cpu().numpy(),
            "seconds": time.time() - t0, "final_loss": float(loss.item())}
    return disp[0].cpu().numpy(), info


def plot_features(info, pair, path, n_network=None):
    """Picture of the features: the first three principal components of the network channels as colours, for the
    PS-OCT and the affine-aligned LSFM. Matching colours mean the network sees the same structure in both.

    Parameters
    ----------
    info : dict
        From ``register_pair``.
    pair : dict
    path : pathlib.Path
    n_network : int or None
        How many of the leading channels are network features (default: all but the 12 MIND-SSC channels if there
        are more than 12).
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fixed, moving = info["fixed_features"], info["moving_features"]
    if n_network is None:
        n_network = fixed.shape[0] - 12 if fixed.shape[0] > 12 else fixed.shape[0]
    fixed, moving = fixed[:n_network], moving[:n_network]
    inside = pair["fixed_m"] | pair["moving_m_a"]
    both = np.concatenate([fixed[:, pair["fixed_m"]], moving[:, pair["moving_m_a"]]], 1).T
    mean = both.mean(0)
    _, _, vt = np.linalg.svd(both[::max(1, len(both) // 20000)] - mean, full_matrices=False)

    def rgb(feats, mask):
        proj = np.tensordot(vt[:3], feats - mean[:, None, None], axes=1)
        lo, hi = np.percentile(proj[:, inside], [1, 99], axis=1)
        out = np.clip((proj - lo[:, None, None]) / (hi - lo + 1e-8)[:, None, None], 0, 1).transpose(1, 2, 0)
        return out * mask[..., None]

    fig, axes = plt.subplots(2, 2, figsize=(10, 10 * pair["work_shape"][0] / pair["work_shape"][1] + 0.6))
    for ax, image, title in zip(axes.flat, [pair["fixed_w"], pair["moving_a"], rgb(fixed, pair["fixed_m"]),
                                            rgb(moving, pair["moving_m_a"])],
                                ["PS-OCT", "LSFM after the affine", "PS-OCT: anatomix features",
                                 "LSFM: anatomix features"]):
        ax.imshow(image, cmap=None if image.ndim == 3 else "gray")
        ax.set_title(title)
        ax.axis("off")
    fig.suptitle("anatomix features (first 3 principal components as RGB): similar colours = similar structure")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
