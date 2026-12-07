"""Registration of one slice pair: shared reference images, affine pre-alignment, cerebellum, VoxelMorph.

``prepare_pair`` does everything before VoxelMorph and is identical in every experiment except for the images
VoxelMorph is trained on (the preprocessing under test). ``train_voxelmorph`` fits one network to the pair, or loads
saved weights.
"""
import time

import numpy as np
import torch
from scipy.ndimage import zoom

from ._vxm import vxm
from .affine import affine_warp, fit_affine, fit_orientation
from .losses import jacobian_determinant, ncc_loss, smoothness_loss
from .masks import tissue_mask
from .preprocessing import normalize_tissue, prepare_for_voxelmorph


def prepare_pair(fixed, moving, config, detector, orientation=None):
    """Everything before VoxelMorph, at working resolution.

    1. Shared reference images: tissue masks, PS-OCT and log-scaled LSFM normalized inside the tissue. They drive the
       affine and the cerebellum and are used for evaluation and figures, so these are the same in every experiment.
    2. Orientation search and first (coverage) affine pass, cerebellum detection, then a Dice affine pass on the
       PS-OCT tissue without the cerebellum.
    3. The preprocessing under test, giving the images VoxelMorph is trained on.

    Parameters
    ----------
    fixed, moving : numpy.ndarray
        PS-OCT and LSFM at full resolution.
    config : ExperimentConfig
    detector : CerebellumDetector
    orientation : sequence or None
        Force the LSFM orientation (degrees, mirrored).

    Returns
    -------
    dict
        ``work_shape``; reference images ``fixed_w``, ``moving_w`` and masks ``fixed_m``, ``moving_m``; ``exclude``
        (cerebellum); ``theta`` (affine) and ``orientation``; ``moving_a`` and ``moving_m_a`` (after the affine);
        ``fixed_v``, ``moving_v_a``, ``fixed_vm``, ``moving_vm_a`` (VoxelMorph inputs and their masks, or None);
        ``orientation_margin`` and ``affine_overlap``.
    """
    acfg = config.affine
    # working resolution: longest side at most max_dim
    work_shape = tuple(int(round(s * min(1.0, config.training.max_dim / max(fixed.shape)))) for s in fixed.shape)
    fixed_r = zoom(fixed, np.divide(work_shape, fixed.shape), order=1)
    moving_r = zoom(moving, np.divide(work_shape, moving.shape), order=1)

    fixed_m, moving_m = tissue_mask(fixed_r), tissue_mask(moving_r)
    fixed_w = normalize_tissue(fixed_r, fixed_m)
    moving_w = normalize_tissue(np.log1p(np.maximum(moving_r, 0)), moving_m)

    theta0, rotation, flip, margin = fit_orientation(fixed_w, moving_w, fixed_m, moving_m, acfg, orientation)
    theta1, _ = fit_affine(fixed_m, moving_m, theta0, acfg.cover_fn_weight, acfg.sigmas, acfg.iters, acfg.learning_rate)
    exclude = detector.detect(fixed_w, fixed_m, affine_warp(moving_m, theta1) > 0.5)
    theta, overlap = fit_affine(fixed_m & ~exclude, moving_m, theta1, 1.0, acfg.sigmas, acfg.iters, acfg.learning_rate)

    fixed_v, fixed_vm = prepare_for_voxelmorph(fixed_r, False, config.preprocessing)
    moving_v, moving_vm = prepare_for_voxelmorph(moving_r, True, config.preprocessing)
    return dict(work_shape=work_shape, fixed_w=fixed_w, moving_w=moving_w, fixed_m=fixed_m, moving_m=moving_m,
                exclude=exclude, theta=theta, orientation=(90 * rotation, flip), orientation_margin=margin,
                affine_overlap=overlap,
                moving_a=affine_warp(moving_w, theta), moving_m_a=affine_warp(moving_m, theta) > 0.5,
                fixed_v=fixed_v, moving_v_a=affine_warp(moving_v, theta), fixed_vm=fixed_vm,
                moving_vm_a=None if moving_vm is None else affine_warp(moving_vm, theta) > 0.5)


def build_model(inshape, config, device):
    """VoxelMorph network (VxmDense, diffeomorphic) for a padded image shape.

    Parameters
    ----------
    inshape : tuple
        Padded (rows, cols), divisible by 16.
    config : TrainingConfig
    device : torch.device

    Returns
    -------
    voxelmorph.networks.VxmDense
    """
    return vxm.networks.VxmDense(inshape=inshape,
                                 nb_unet_features=[list(config.enc_features), list(config.dec_features)],
                                 int_steps=config.int_steps, int_downsize=config.int_downsize).to(device)


def train_voxelmorph(pair, config, use_masks, device, weights_path=None):
    """Fit VoxelMorph to one pair, or load saved weights, and return the displacement field.

    The image loss (local NCC) is only scored inside the LSFM's field of view after the affine and outside the
    cerebellum (and outside ``pair["tear"]``, torn or missing tissue, if present). With ``use_masks`` a tissue-mask
    overlap loss is added, with the cerebellum counted as background and torn tissue left out of both masks.

    Parameters
    ----------
    pair : dict
        From ``prepare_pair``.
    config : TrainingConfig
    use_masks : bool
        Use the mask overlap loss (needs ``pair["fixed_vm"]`` and ``pair["moving_vm_a"]``).
    device : torch.device
    weights_path : pathlib.Path or None
        If this file exists, the weights are loaded and no training happens.

    Returns
    -------
    flow : numpy.ndarray
        (2, rows, cols) displacement in working voxels, mapping the fixed grid into the affine-aligned LSFM.
    model : voxelmorph.networks.VxmDense
        The trained (or loaded) network.
    """
    torch.manual_seed(config.seed)
    np.random.seed(config.seed)
    crop = tuple(slice(0, s) for s in pair["work_shape"])
    # zero-padded so both sizes are divisible by 16 (the U-Net halves the size four times), as (1, 1, H, W) tensors
    fixed_t, moving_t = (torch.from_numpy(np.pad(a, [(0, (-s) % 16) for s in a.shape]))[None, None].float().to(device)
                         for a in (pair["fixed_v"], pair["moving_v_a"]))
    model = build_model(fixed_t.shape[2:], config, device)

    if weights_path is not None and weights_path.exists():
        model.load_state_dict(torch.load(weights_path, map_location=device))
        print(f"  loaded weights {weights_path.name}")
    else:
        _fit(model, pair, fixed_t, moving_t, config, use_masks, device)

    model.eval()
    with torch.no_grad():
        _, flow = model(moving_t, fixed_t, registration=True)
    return flow.cpu().numpy()[0][(slice(None),) + crop], model


def _fit(model, pair, fixed_t, moving_t, config, use_masks, device):
    """Train the VoxelMorph network on one slice pair (instance-specific: one network per pair), in place.

    The loss is the masked local NCC of the images, plus ``smoothness_weight`` times the smoothness of the velocity
    field, plus (with ``use_masks``) ``mask_weight`` times the soft Dice loss of the tissue masks, plus
    ``fold_weight`` times the folding penalty (negative Jacobian determinants). The cerebellum, torn tissue
    (``pair["tear"]``) and the area outside the affine-warped LSFM are left out of the loss.

    Parameters
    ----------
    model : voxelmorph.networks.VxmDense
        The network to train (from ``train_voxelmorph``); its weights are updated in place.
    pair : dict
        From ``prepare_pair``: masks, affine ``theta``, excluded region and working-grid shape.
    fixed_t, moving_t : torch.Tensor
        (1, 1, rows, cols) fixed (PS-OCT) and affine-aligned moving (LSFM) images, padded to a multiple of 16,
        on ``device``.
    config : TrainingConfig
        Iterations, learning rate and decay, NCC window and loss weights.
    use_masks : bool
        Add the tissue-mask overlap (soft Dice) term to the loss.
    device : torch.device
        Where the masks are put (the model and images are already there).

    Returns
    -------
    None
        Progress is printed every ``config.log_every`` iterations.
    """
    # LSFM field of view after the affine: outside it the image is 0, and that artificial border would drive the fit
    fov = affine_warp(np.ones(pair["work_shape"], np.float32), pair["theta"]) > 0.99
    # left out of the loss: the cerebellum, and torn or missing tissue where a tear mask is given (pair["tear"])
    tear = pair.get("tear")
    left_out = pair["exclude"] if tear is None else pair["exclude"] | tear
    masks = {"loss_weight": ~left_out & fov}
    if use_masks:
        masks.update(fixed=pair["fixed_vm"] & ~left_out, moving=pair["moving_vm_a"])
        if tear is not None:
            masks["outside_tear"] = ~tear   # the warped LSFM mask is also cut there, so both sides match
    # padded like the images (see train_voxelmorph)
    masks = {k: torch.from_numpy(np.pad(m.astype(np.float32), [(0, (-s) % 16) for s in m.shape]))[None, None].to(device)
             for k, m in masks.items()}

    opt = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    sched = (torch.optim.lr_scheduler.CosineAnnealingLR(opt, config.n_iters, eta_min=0.05 * config.learning_rate)
             if config.lr_decay else None)
    t0 = time.time()
    model.train()
    for it in range(1, config.n_iters + 1):
        opt.zero_grad()
        vel = model.flow(model.unet_model(torch.cat([moving_t, fixed_t], dim=1)))
        if model.resize:
            vel = model.resize(vel)
        disp = model.integrate(vel) if model.integrate else vel
        if model.fullsize:
            disp = model.fullsize(disp)
        mask_term = 0
        if use_masks:   # soft Dice loss of the tissue masks
            warped = model.transformer(masks["moving"], disp)
            if "outside_tear" in masks:
                warped = warped * masks["outside_tear"]
            mask_term = config.mask_weight * (1 - 2 * (warped * masks["fixed"]).sum()
                                              / (warped.sum() + masks["fixed"].sum() + 1e-6))
        fold_term = torch.relu(-jacobian_determinant(disp)).mean() * 100   # negative Jacobian determinant = folding
        loss = (ncc_loss(fixed_t, model.transformer(moving_t, disp), masks["loss_weight"], config.ncc_window)
                + config.smoothness_weight * smoothness_loss(vel) + mask_term + config.fold_weight * fold_term)
        loss.backward()
        opt.step()
        if sched:
            sched.step()
        if config.log_every and it % config.log_every == 0:
            print(f"  iter {it}/{config.n_iters} | loss {loss.item():.4f} | {time.time() - t0:.0f}s", flush=True)
