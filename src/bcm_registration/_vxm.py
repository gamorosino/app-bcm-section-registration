"""Imports VoxelMorph with its PyTorch backend.

VoxelMorph picks its backend from environment variables at import time, and VoxelMorph 0.2 calls
``inspect.getargspec``, which was removed in Python 3.11; both are handled here so other modules can simply use
``from ._vxm import vxm``.
"""
import inspect
import os

os.environ.setdefault("VXM_BACKEND", "pytorch")
os.environ.setdefault("NEURITE_BACKEND", "pytorch")
if not hasattr(inspect, "getargspec"):
    inspect.getargspec = lambda func: inspect.getfullargspec(func)[:4]

import voxelmorph as vxm  # noqa: E402  (must come after the settings above)

__all__ = ["vxm"]
