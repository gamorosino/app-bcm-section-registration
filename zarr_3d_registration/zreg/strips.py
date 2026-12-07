"""Reading a light-sheet Zarr stored as strips, as one stitched volume.

The LSFM Zarr of a section holds one group per strip (``visor_488_Pos0`` ... ``visor_488_Pos20``), each a pyramid of
arrays ``0`` (full size) to ``5`` with axes (t, c, z, y, x):

- z: the stage scan across the section (the long side of the section, 2.5 µm per step at level 0);
- y: depth through the tissue (the third dimension, which stays unchanged);
- x: across the strip; the strips lie side by side along this axis, overlapping a little.

Placing the strips side by side along x gives the en-face view of the section, (z, stitched x), which is the view the
2D registration was computed on. ``StripVolume`` presents the store as a stack of such stitched planes, one per depth
row, with the same interface as ``zarr_io.Volume``. Where neighbouring strips overlap, each keeps its half of the
overlap. The overlap is measured from the data (``estimate_step``).
"""
import json
import re
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter

POS = re.compile(r"_Pos(\d+)$")


def strip_groups(root):
    """Names of the strip groups of a store, in strip order (``..._Pos0``, ``..._Pos1``, ...); empty if there are none.

    Parameters
    ----------
    root : zarr.Group or zarr.Array

    Returns
    -------
    list of str
    """
    if not hasattr(root, "groups"):
        return []
    names = [name for name, _ in root.groups() if POS.search(name)]
    return sorted(names, key=lambda n: int(POS.search(n).group(1)))


def levels(group):
    """Pyramid levels of a strip group, as sorted integers."""
    return sorted(int(name) for name, _ in group.arrays() if name.isdigit())


def plane_block(array):
    """(z, y, x) view of a 5D (t, c, z, y, x) or 3D strip array, for reading."""
    return (lambda sel: array[(0, 0) + sel]) if array.ndim == 5 else (lambda sel: array[sel])


def read_metadata(store_path):
    """The ``acqinfo_metadata.json`` next to the store, or None.

    Parameters
    ----------
    store_path : str or pathlib.Path

    Returns
    -------
    dict or None
    """
    path = Path(store_path).resolve().parent / "acqinfo_metadata.json"
    if not path.exists():
        return None
    with open(path) as f:
        return json.load(f)


def stitch(pieces, offsets, width):
    """Place strips side by side along their last axis.

    Parameters
    ----------
    pieces : iterable of numpy.ndarray
        One per strip, (..., cols), same shape; read one at a time, so a generator keeps only one strip in memory.
    offsets : sequence of int
        Column of the stitched image where each strip starts (increasing).
    width : int
        Columns of the stitched image.

    Returns
    -------
    numpy.ndarray
        (..., width). Where neighbours overlap, the boundary is the middle of the overlap; gaps stay 0.
    """
    out, n = None, len(offsets)
    for i, piece in enumerate(pieces):
        if out is None:
            out = np.zeros(piece.shape[:-1] + (width,), dtype=piece.dtype)
        cols = piece.shape[-1]
        start = offsets[i]
        end = min(width, start + cols)
        lo = start if i == 0 else max(start, (offsets[i] + offsets[i - 1] + cols) // 2)
        hi = end if i == n - 1 else min(end, (offsets[i + 1] + end) // 2)
        if hi > lo:
            out[..., lo:hi] = piece[..., lo - start:hi - start]
    return out


def tissue_rows(arrays):
    """Depth rows that contain tissue, from a coarse level: where the mean intensity rises above the background.

    Parameters
    ----------
    arrays : list of zarr.Array
        The strips at one (coarse) level.

    Returns
    -------
    profile : numpy.ndarray
        Mean intensity per depth row.
    rows : tuple
        (first, stop) rows at that level, one row of margin on each side.
    """
    profile = np.mean([np.asarray(plane_block(a)((slice(None),) * 3), dtype=np.float64).mean(axis=(0, 2))
                       for a in arrays], axis=0)
    low, high = np.percentile(profile, 5), profile.max()
    inside = np.flatnonzero(profile > low + 0.25 * (high - low))
    if inside.size == 0:
        return profile, (0, len(profile))
    return profile, (max(0, int(inside[0]) - 1), min(len(profile), int(inside[-1]) + 2))


def estimate_step(views, max_fraction=0.4):
    """Spacing of the strips in columns, from the overlap where neighbours show the same tissue.

    For each possible overlap, the last columns of every strip are compared with the first columns of the next one
    (correlation of the high-passed images, summed over all neighbour pairs); the best overlap gives the spacing.

    Parameters
    ----------
    views : list of numpy.ndarray
        En-face view of each strip, (z, x), all the same shape.
    max_fraction : float
        Largest overlap tried, as a fraction of the strip width.

    Returns
    -------
    step : int
        Spacing in columns (strip width minus overlap).
    score : float
        Correlation at that overlap (near 1 = the overlap shows the same tissue).
    """
    width = views[0].shape[1]
    hp = []
    for v in views:
        v = np.log1p(np.maximum(v.astype(np.float32), 0))
        hp.append(v - gaussian_filter(v, 3))
    best, best_score = width, -np.inf
    for overlap in range(2, max(3, int(width * max_fraction)) + 1):
        num = den_a = den_b = 0.0
        for a, b in zip(hp[:-1], hp[1:]):
            pa, pb = a[:, width - overlap:], b[:, :overlap]
            pa, pb = pa - pa.mean(), pb - pb.mean()
            num += float((pa * pb).sum())
            den_a += float((pa * pa).sum())
            den_b += float((pb * pb).sum())
        score = num / np.sqrt(den_a * den_b + 1e-12)
        if score > best_score:
            best, best_score = width - overlap, score
    return best, best_score


class StripVolume:
    """The strips of a light-sheet Zarr as one stack of stitched en-face planes, one plane per depth row.

    Same interface as ``zarr_io.Volume``: ``read`` returns planes (z, stitched x) at the chosen pyramid level, and
    ``depth`` is the number of depth rows. Quick looks (``read`` with a stride) use coarser levels of the pyramid.

    Parameters
    ----------
    root : zarr.Group
        The store.
    store_path : str or pathlib.Path
        Its path (for ``acqinfo_metadata.json`` next to it).
    level : int
        Pyramid level to register (0 = full size; each level halves every axis).
    step0 : float or None
        Strip spacing in level-0 columns; None: measured from the data.
    """

    def __init__(self, root, store_path, level=2, step0=None):
        self.groups = [root[name] for name in strip_groups(root)]
        self.group_names = strip_groups(root)
        common = set(levels(self.groups[0]))
        for g in self.groups[1:]:
            common &= set(levels(g))
        self.levels = sorted(common)
        if level not in self.levels:
            raise ValueError(f"Level {level} is not in every strip (levels: {self.levels})")
        self.level = level
        self.arrays = [g[str(level)] for g in self.groups]
        self.array = self.arrays[0]
        self.names = ["z", "y", "x"]
        self.stack, self.stack_axis = 0, "y"
        _, self.depth, self.strip_width = self.array.shape[-3:]
        self.scan_rows = self.array.shape[-3]

        coarse = [g[str(self.levels[-1])] for g in self.groups]
        self.profile, rows = tissue_rows(coarse)
        factor = 2 ** (self.levels[-1] - level)
        self.tissue = (rows[0] * factor, min(self.depth, rows[1] * factor))
        self.look_range = self.tissue

        self.step_score = None
        if step0 is None:
            est_level = self.levels[-2] if len(self.levels) > 1 else self.levels[-1]
            r0, r1 = (r * 2 ** (self.levels[-1] - est_level) for r in rows)
            views = [np.asarray(plane_block(g[str(est_level)])((slice(None), slice(r0, r1), slice(None))),
                                dtype=np.float32).mean(axis=1) for g in self.groups]
            step, self.step_score = estimate_step(views)
            step0 = step * 2 ** est_level
        self.step0 = float(step0)
        self.offsets = self.offsets_at(level)
        self.plane_shape = (self.scan_rows, self.offsets[-1] + self.strip_width)

        self.metadata = read_metadata(store_path)
        self.pixel_um = self._pixel_um()

    def offsets_at(self, level, stride=1):
        """Starting column of each strip in the stitched plane at a pyramid level (and a further stride)."""
        return [int(round(i * self.step0 / 2 ** level / stride)) for i in range(len(self.groups))]

    def _pixel_um(self):
        """(row, column) pixel size in µm at the chosen level, from the acquisition metadata; None if unknown."""
        try:
            positions = self.metadata["positions"]
            scan_um = float(positions[0]["x_step_um"])
            spacing_um = abs(float(positions[1]["y_start_um"]) - float(positions[0]["y_start_um"]))
        except (TypeError, KeyError, IndexError, ValueError):
            return None
        return scan_um * 2 ** self.level, spacing_um / self.step0 * 2 ** self.level

    def describe(self):
        """A few lines saying how the strips are read and stitched, for the log."""
        lines = [f"{len(self.groups)} strips ({self.group_names[0]} ... {self.group_names[-1]}), level {self.level} of "
                 f"{self.levels}, each (z {self.scan_rows}, depth {self.depth}, x {self.strip_width})",
                 f"strip spacing {self.step0:.0f} level-0 columns (overlap "
                 f"{self.strip_width * 2 ** self.level - self.step0:.0f})"
                 + (f", overlap match {self.step_score:.2f}" if self.step_score is not None else ""),
                 f"stitched en-face planes {self.plane_shape} (z, x); stacking axis = depth, {self.depth} rows; "
                 f"tissue in rows {self.tissue[0]}-{self.tissue[1] - 1}"]
        if self.pixel_um:
            lines.append(f"pixel {self.pixel_um[0]:.2f} x {self.pixel_um[1]:.2f} µm (scan step x strip spacing / "
                         f"measured spacing); section {self.plane_shape[0] * self.pixel_um[0] / 1000:.1f} x "
                         f"{self.plane_shape[1] * self.pixel_um[1] / 1000:.1f} mm")
        return "\n  ".join(lines)

    def _stitched(self, arrays, offsets, rows, stride):
        """Stitch the strips side by side for a range of depth rows.

        Parameters
        ----------
        arrays : list of zarr.Array
            One pyramid level of every strip.
        offsets : list of int
            Starting column of each strip in the stitched plane (at this level and stride).
        rows : slice
            Depth rows to read.
        stride : int
            Step along the scan and across axes (quick looks).

        Returns
        -------
        numpy.ndarray
            (depth rows, scan rows, stitched columns).
        """
        cols = len(range(0, arrays[0].shape[-1], stride))
        pieces = (np.moveaxis(np.asarray(plane_block(a)((slice(None, None, stride), rows, slice(None, None, stride)))),
                              1, 0) for a in arrays)
        return stitch(pieces, offsets, offsets[-1] + cols)

    def read(self, indices, stride=1):
        """Read stitched planes.

        Parameters
        ----------
        indices : sequence of int
            Depth rows at the chosen level.
        stride : int
            Read every ``stride``-th row and column only (for quick looks); a coarser pyramid level is used where
            one fits.

        Returns
        -------
        numpy.ndarray
            (len(indices), z, stitched x).
        """
        indices = list(indices)
        if stride > 1:
            extra = 0
            while self.level + extra + 1 in self.levels and 2 ** (extra + 1) <= stride:
                extra += 1
            level, rest = self.level + extra, max(1, stride // 2 ** extra)
            arrays = [g[str(level)] for g in self.groups]
            offsets = self.offsets_at(level, rest)
            return np.concatenate([self._stitched(arrays, offsets, slice(i >> extra, (i >> extra) + 1), rest)
                                   for i in indices])
        chunk = self.array.chunks[-2]
        out = []
        for i in indices:
            b0 = i // chunk * chunk
            if getattr(self, "_cache_start", None) != b0:
                # Read whole chunks of depth rows at once: every chunk is decoded once, not once per row.
                self._cache = self._stitched(self.arrays, self.offsets, slice(b0, min(self.depth, b0 + chunk)), 1)
                self._cache_start = b0
            out.append(self._cache[i - b0])
        return np.stack(out)
