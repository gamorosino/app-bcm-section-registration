"""anatomix: the pretrained-feature alternative to VoxelMorph for the deformable step (see ``registration``).

``_network.py`` and ``_mindssc.py`` are copied unchanged from the anatomix repository (MIT license, in
``brainlife_app/model/anatomix/LICENSE``).
"""
from .registration import (AnatomixConfig, VARIANTS, extract_features, feature_ncc_loss, load_network,
                           plot_features, register_pair, to_2d_state_dict)

__all__ = ["AnatomixConfig", "VARIANTS", "extract_features", "feature_ncc_loss", "load_network", "plot_features",
           "register_pair", "to_2d_state_dict"]
