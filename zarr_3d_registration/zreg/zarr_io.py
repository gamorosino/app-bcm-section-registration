"""Finding the 3D volume inside a Zarr store, reading planes in batches, and writing the registered Zarr.

The layout of the store is not assumed: the array is found by name or by size, axes of length 1 are set aside, and the
stacking axis (the third dimension, which stays unchanged) is taken from the axis names if the store has them and
otherwise from the shortest axis. Every choice can be overridden, and ``inspect_zarr.py`` shows what is there.
"""
import re

import numpy as np
import zarr


def open_store(path, mode="r"):
    """Open a Zarr store (array or group).

    Parameters
    ----------
    path : str or pathlib.Path
    mode : str
        ``"r"`` to read.

    Returns
    -------
    zarr.Array or zarr.Group
    """
    return zarr.open(str(path), mode=mode)


def axis_names(array, group=None, name=None):
    """Axis names of an array, from Zarr v3 dimension names or the OME-Zarr ``multiscales`` metadata.

    Parameters
    ----------
    array : zarr.Array
    group : zarr.Group or None
        The group holding the array (for OME-Zarr metadata).
    name : str or None
        The array's name in that group.

    Returns
    -------
    list of str or None
        One lower-case name per axis, or None if the store has none.
    """
    names = getattr(array.metadata, "dimension_names", None)
    if names and all(names):
        return [str(n).lower() for n in names]
    if group is not None:
        attrs = group.attrs.asdict()
        attrs = attrs.get("ome", attrs)
        for ms in attrs.get("multiscales", []):
            axes = ms.get("axes")
            if axes and len(axes) == array.ndim:
                return [str(a["name"] if isinstance(a, dict) else a).lower() for a in axes]
    return None


def list_arrays(node, prefix=""):
    """All arrays in a store, recursively.

    Parameters
    ----------
    node : zarr.Array or zarr.Group
    prefix : str
        Path of ``node`` (used for recursion).

    Returns
    -------
    list of tuple
        ``(path, array, names)`` per array; ``names`` are the axis names or None.
    """
    if isinstance(node, zarr.Array):
        return [(prefix or "/", node, axis_names(node))]
    found = []
    for name, child in node.arrays():
        found.append((f"{prefix}/{name}".lstrip("/"), child, axis_names(child, node, name)))
    for name, child in node.groups():
        found += list_arrays(child, f"{prefix}/{name}".lstrip("/"))
    return found


def choose_array(root, path=None):
    """The array to register: the one at ``path``, or else the largest array with at least 3 dimensions.

    Parameters
    ----------
    root : zarr.Array or zarr.Group
    path : str or None
        Path inside the store, e.g. ``"0"`` or ``"scale0/image"``.

    Returns
    -------
    path : str
    array : zarr.Array
    names : list of str or None

    Raises
    ------
    ValueError
        If the array is not found, or the store has no array with 3 or more dimensions.
    """
    arrays = list_arrays(root)
    if path is not None:
        for p, a, names in arrays:
            if p.strip("/") == path.strip("/"):
                return p, a, names
        raise ValueError(f"No array '{path}' in the store; arrays: {[p for p, _, _ in arrays]}")
    big = [(p, a, n) for p, a, n in arrays if a.ndim >= 3]
    if not big:
        raise ValueError(f"No array with 3 or more dimensions in the store; arrays: {[p for p, _, _ in arrays]}")
    return max(big, key=lambda t: int(np.prod(t[1].shape)))


def parse_select(text):
    """Parse ``"0=0,1=2"`` (array axis = index) into ``{0: 0, 1: 2}``.

    Parameters
    ----------
    text : str or None

    Returns
    -------
    dict
    """
    if not text:
        return {}
    return {int(a): int(i) for a, i in (part.split("=") for part in text.split(","))}


class Volume:
    """Three axes of a Zarr array viewed as a stack of 2D planes.

    Axes of length 1 (and axes fixed with ``select``) are set to one index and dropped. Of the three that remain, one is
    the stacking axis (the third dimension, which stays unchanged) and the other two are the plane axes, in stored order.

    Parameters
    ----------
    array : zarr.Array
    names : list of str or None
        Axis names of the array, if known.
    select : dict or None
        ``{array axis: index}`` for axes to fix (e.g. a channel).
    stack_axis : int or str or None
        The stacking axis, as an array axis number or an axis name. None: an axis named z/depth, else the shortest.

    Raises
    ------
    ValueError
        If other than three axes remain, or ``stack_axis`` is not one of them.
    """

    def __init__(self, array, names=None, select=None, stack_axis=None):
        self.array, self.names = array, names
        self.fixed = dict(select or {})
        for axis, size in enumerate(array.shape):
            if size == 1:
                self.fixed.setdefault(axis, 0)
        self.axes = [a for a in range(array.ndim) if a not in self.fixed]
        if len(self.axes) != 3:
            raise ValueError(f"Expected 3 axes after fixing {self.fixed} in array of shape {array.shape}; got "
                             f"{len(self.axes)}. Fix the extra axes with --select AXIS=INDEX.")
        self.shape3 = tuple(array.shape[a] for a in self.axes)
        self.stack_axis = self._pick_stack_axis(stack_axis)
        self.stack = self.axes.index(self.stack_axis)
        self.plane_axes = [a for a in self.axes if a != self.stack_axis]
        self.plane_shape = tuple(array.shape[a] for a in self.plane_axes)
        self.depth = array.shape[self.stack_axis]

    def _pick_stack_axis(self, stack_axis):
        if stack_axis is not None:
            if isinstance(stack_axis, str) and not stack_axis.lstrip("-").isdigit():
                if not self.names or stack_axis.lower() not in self.names:
                    raise ValueError(f"No axis named '{stack_axis}' (names: {self.names})")
                stack_axis = self.names.index(stack_axis.lower())
            stack_axis = int(stack_axis)
            if stack_axis not in self.axes:
                raise ValueError(f"Stacking axis {stack_axis} is not one of the volume's axes {self.axes}")
            return stack_axis
        if self.names:
            for a in self.axes:
                if self.names[a] in ("z", "depth"):
                    return a
        return min(self.axes, key=lambda a: self.array.shape[a])

    def describe(self):
        """One line saying which axes are used, for the log."""
        names = [self.names[a] if self.names else str(a) for a in self.axes]
        return (f"axes {self.axes} ({', '.join(names)}), shape {self.shape3}; stacking axis {self.stack_axis} "
                f"(length {self.depth}), planes {self.plane_shape} from axes {self.plane_axes}")

    def read(self, indices, stride=1):
        """Read planes of the stack.

        Parameters
        ----------
        indices : sequence of int
            Positions along the stacking axis.
        stride : int
            Read every ``stride``-th row and column only (for quick looks).

        Returns
        -------
        numpy.ndarray
            (len(indices), rows, cols), the plane axes in stored order.
        """
        def read_range(z0, z1):
            sel = [slice(None)] * self.array.ndim
            for axis, i in self.fixed.items():
                sel[axis] = i
            for axis in self.plane_axes:
                sel[axis] = slice(None, None, stride) if stride > 1 else slice(None)
            sel[self.stack_axis] = slice(z0, z1)
            return np.moveaxis(np.asarray(self.array[tuple(sel)]), self.stack, 0)

        indices = list(indices)
        if indices == list(range(indices[0], indices[0] + len(indices))):
            return read_range(indices[0], indices[0] + len(indices))
        return np.concatenate([read_range(i, i + 1) for i in indices], axis=0)


def open_volume(path, array=None, select=None, stack_axis=None, level=2, strip_step=None):
    """Open a Zarr store and pick the 3D volume in it (what the command-line scripts do).

    A store made of strips (groups ``..._Pos0``, ``..._Pos1``, ...) is read as one stitched volume (``strips.StripVolume``)
    unless ``array`` names a single array.

    Parameters
    ----------
    path : str or pathlib.Path
        Zarr store.
    array : str or None
        Array path inside the store (None: the stitched strips if there are any, else the largest array with at least
        3 dimensions).
    select : str or None
        ``"AXIS=INDEX,..."`` for extra axes to fix.
    stack_axis : int or str or None
        The stacking axis (see ``Volume``).
    level : int
        Pyramid level of a strip store (0 = full size).
    strip_step : float or None
        Strip spacing of a strip store in level-0 columns (None: measured from the data).

    Returns
    -------
    array_path : str
    volume : Volume or strips.StripVolume
    """
    from . import strips

    root = open_store(path)
    if array is None and strips.strip_groups(root):
        volume = strips.StripVolume(root, path, level, strip_step)
        return f"{len(volume.groups)} strips, level {level}", volume
    array_path, arr, names = choose_array(root, array)
    return array_path, Volume(arr, names, parse_select(select), stack_axis)


def create_output(path, volume, out_plane_shape, n_planes, z_chunk, overwrite=False):
    """Create the registered Zarr: the volume's three axes in the same order, plane axes replaced by the output frame.

    Parameters
    ----------
    path : str or pathlib.Path
        Zarr store to create (a group holding the array ``registered``).
    volume : Volume
    out_plane_shape : tuple
        (rows, cols) of the output planes.
    n_planes : int
        Length of the stacking axis in the output.
    z_chunk : int
        Chunk length along the stacking axis.
    overwrite : bool
        Replace an existing store.

    Returns
    -------
    group : zarr.Group
    array : zarr.Array
    """
    planes = iter(out_plane_shape)
    shape = [n_planes if pos == volume.stack else next(planes) for pos in range(3)]
    chunks = [min(z_chunk, n_planes) if pos == volume.stack else min(1024, shape[pos]) for pos in range(3)]
    group = zarr.open_group(str(path), mode="w" if overwrite else "w-")
    array = group.create_array("registered", shape=tuple(shape), chunks=tuple(chunks), dtype=volume.array.dtype)
    return group, array


def write_planes(array, volume, first, data):
    """Write consecutive output planes.

    Parameters
    ----------
    array : zarr.Array
        From ``create_output``.
    volume : Volume
    first : int
        Output position of the first plane along the stacking axis.
    data : numpy.ndarray
        (n, rows, cols) registered planes.
    """
    sel = [slice(None)] * 3
    sel[volume.stack] = slice(first, first + data.shape[0])
    array[tuple(sel)] = np.moveaxis(data, 0, volume.stack)


def infer_slice(path):
    """Section number from a name like ``MN31_S097_251018_visor_488.zarr`` (``_S<number>_``).

    Parameters
    ----------
    path : str or pathlib.Path

    Returns
    -------
    str or None
        Three-digit slice number, or None if the name has none.
    """
    match = re.search(r"_S(\d+)_", str(path))
    return f"{int(match.group(1)):03d}" if match else None
