"""Cerebellum detection, so it can be left out of the registration (the LSFM has no cerebellum).

The cerebellum is outlined once on a template PS-OCT slice. For each slice, its PS-OCT is affinely fitted to the
template's PS-OCT (same modality, so the fit is reliable) and the outline carried over; PS-OCT tissue next to it that
the LSFM does not cover is added, for parts of a larger cerebellum the outline misses.
"""
import tempfile

import numpy as np
import torch
import torch.nn.functional as F
from matplotlib.path import Path as MplPath
from scipy.ndimage import binary_dilation, binary_fill_holes, binary_opening, gaussian_filter, label, zoom

from .affine import affine_warp, init_theta
from .data_io import extract_scene, read_image
from .losses import ncc_loss
from .masks import tissue_mask
from .preprocessing import normalize_tissue


def load_cerebellum_template(scene_path, polygon, max_dim):
    """Build the template: the template slice's PS-OCT, its tissue mask and the outlined cerebellum.

    Parameters
    ----------
    scene_path : str
        Scene (.mrb) of the template slice.
    polygon : sequence
        Cerebellum outline as (column, row) points in full-resolution PS-OCT pixels.
    max_dim : int
        Longest side of the working resolution.

    Returns
    -------
    dict
        ``image`` (normalized PS-OCT), ``mask`` (tissue) and ``region`` (cerebellum), all at working resolution.
    """
    with tempfile.TemporaryDirectory() as tmp:
        image, _ = read_image(extract_scene(scene_path, tmp)["fixed"])
    return template_from_image(image, polygon, max_dim)


def template_from_image(image, polygon, max_dim):
    """The template from a full-resolution PS-OCT image and its cerebellum outline (see ``load_cerebellum_template``).

    Parameters
    ----------
    image : numpy.ndarray
        Full-resolution PS-OCT of the template slice.
    polygon : sequence
        Cerebellum outline as (column, row) points in full-resolution PS-OCT pixels.
    max_dim : int
        Longest side of the working resolution.

    Returns
    -------
    dict
        ``image``, ``mask`` and ``region`` at working resolution.
    """
    ws = tuple(int(round(s * min(1.0, max_dim / max(image.shape)))) for s in image.shape)
    small = zoom(image, np.divide(ws, image.shape), order=1)
    mask = tissue_mask(small)
    poly = np.array(polygon, float) * [(ws[1] - 1) / (image.shape[1] - 1), (ws[0] - 1) / (image.shape[0] - 1)]
    rr, cc = np.mgrid[0:ws[0], 0:ws[1]]
    region = MplPath(poly).contains_points(np.c_[cc.ravel(), rr.ravel()]).reshape(ws)
    return {"image": normalize_tissue(small, mask), "mask": mask, "region": region}


def fit_to_template(fixed_image, fixed_mask, template, sigmas=(8, 4, 2), iters=300, learning_rate=2e-3):
    """Affine from a slice's PS-OCT to the template PS-OCT (mask Dice plus local image correlation).

    Parameters
    ----------
    fixed_image, fixed_mask : numpy.ndarray
        This slice's normalized PS-OCT and tissue mask, at working resolution.
    template : dict
        From ``load_cerebellum_template``.
    sigmas, iters, learning_rate
        Optimization settings, as in ``affine.fit_affine``.

    Returns
    -------
    numpy.ndarray
        (2, 3) affine, this slice's grid to the template grid.
    """
    t_img, t_mask = template["image"], template["mask"]
    if t_img.shape != fixed_image.shape:
        t_mask = zoom(t_mask.astype(np.float32), np.divide(fixed_image.shape, t_mask.shape), order=1) > 0.5
        t_img = zoom(t_img, np.divide(fixed_image.shape, t_img.shape), order=1)
    theta_t = torch.tensor(init_theta(fixed_mask, t_mask), dtype=torch.float32, requires_grad=True)
    opt = torch.optim.Adam([theta_t], lr=learning_rate)
    weight = torch.from_numpy(fixed_mask.astype(np.float32))[None, None]

    for sigma in sigmas:
        # masks blurred by sigma and images by sigma / 2, as (1, 1, H, W) tensors
        f_m, t_m, f_i, t_i = (torch.from_numpy(gaussian_filter(a.astype(np.float32), s))[None, None]
                              for a, s in ((fixed_mask, sigma), (t_mask, sigma),
                                           (fixed_image, sigma / 2), (t_img, sigma / 2)))
        for _ in range(iters):
            opt.zero_grad()
            grid = F.affine_grid(theta_t[None], f_m.shape, align_corners=True)
            t_m_warped = F.grid_sample(t_m, grid, align_corners=True)
            loss = (1 - 2 * (t_m_warped * f_m).sum() / (t_m_warped.sum() + f_m.sum() + 1e-6)   # soft Dice loss
                    + ncc_loss(f_i, F.grid_sample(t_i, grid, align_corners=True), weight, 15))
            loss.backward()
            opt.step()
    return theta_t.detach().numpy()


class CerebellumDetector:
    """Finds the cerebellum on any slice from one outlined template slice.

    Parameters
    ----------
    template : dict
        From ``load_cerebellum_template``.
    cerebellum_config : CerebellumConfig
    affine_config : AffineConfig
        Optimization settings for the template fit.
    """

    def __init__(self, template, cerebellum_config, affine_config):
        """Store the template and settings (see the class docstring)."""
        self.template = template
        self.config = cerebellum_config
        self.affine_config = affine_config

    @classmethod
    def from_scenes(cls, scenes, cerebellum_config, affine_config, max_dim):
        """Build the detector from the template slice's scene.

        Parameters
        ----------
        scenes : dict
            ``{slice id: scene path}`` (from ``data_io.list_scenes``); must include the template slice.
        cerebellum_config : CerebellumConfig
        affine_config : AffineConfig
        max_dim : int
            Longest side of the working resolution.

        Returns
        -------
        CerebellumDetector
        """
        if cerebellum_config.template_slice not in scenes:
            raise FileNotFoundError(f"Cerebellum template slice {cerebellum_config.template_slice} has no scene")
        template = load_cerebellum_template(scenes[cerebellum_config.template_slice],
                                            cerebellum_config.template_polygon, max_dim)
        return cls(template, cerebellum_config, affine_config)

    def detect(self, fixed_image, fixed_mask, moving_aligned_mask):
        """Cerebellum region on one slice.

        Parameters
        ----------
        fixed_image, fixed_mask : numpy.ndarray
            The slice's normalized PS-OCT and tissue mask, at working resolution.
        moving_aligned_mask : numpy.ndarray
            LSFM tissue mask after the first affine pass, on the same grid.

        Returns
        -------
        numpy.ndarray
            Boolean cerebellum region.
        """
        region_t = self.template["region"]
        if region_t.shape != fixed_image.shape:
            region_t = zoom(region_t.astype(np.float32), np.divide(fixed_image.shape, region_t.shape), order=1) > 0.5
        theta = fit_to_template(fixed_image, fixed_mask, self.template, self.affine_config.sigmas,
                                self.affine_config.iters, self.affine_config.learning_rate)
        region = affine_warp(region_t, theta) > 0.5
        uncovered = binary_opening(fixed_mask & ~moving_aligned_mask, iterations=self.config.exclude_open)
        labels, _ = label(uncovered & binary_dilation(region, iterations=self.config.grow))
        touching = np.setdiff1d(np.unique(labels[region & (labels > 0)]), [0])
        if len(touching):
            added = binary_dilation(np.isin(labels, touching), iterations=self.config.exclude_margin)
        else:
            added = np.zeros_like(region)
        return binary_fill_holes(region | added)
