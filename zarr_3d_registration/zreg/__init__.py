"""Apply a saved 2D registration to every plane of a 3D LSFM Zarr volume.

The registration of a tissue section was computed in 2D (an affine plus a VoxelMorph deformation field). Here the
same 2D transform is applied, on a GPU, to each plane of that section's 3D volume; the stacking axis (the third
dimension) is left unchanged.

Modules:

- ``transform``: load a saved 2D registration and build the sampling grid from it.
- ``warp``: resample a stack of planes with that grid (PyTorch, GPU or CPU).
- ``zarr_io``: find the volume inside a Zarr store, read planes in batches, write the registered Zarr.
- ``strips``: read a light-sheet store made of strips (``..._Pos0``, ``..._Pos1``, ...) as one stitched volume.
- ``orientation``: the 8 ways the stored planes can be turned relative to the 2D images, and how to tell which.
"""
