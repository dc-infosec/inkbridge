"""Evaluate a target-to-source inverse map in bounded-memory tiles."""

import numpy as np

from .geometry import project


def _safe_cells(offsets, step):
    # If both offset derivatives have length <=0.35, the Frobenius norm
    # of the displacement Jacobian is < 0.5 throughout the bilinear cell.
    # A local orientation reversal is then impossible.
    dy = np.linalg.norm(np.diff(offsets, axis=0), axis=2) <= 0.35 * step
    dx = np.linalg.norm(np.diff(offsets, axis=1), axis=2) <= 0.35 * step
    return dy[:, :-1] & dy[:, 1:] & dx[:-1, :] & dx[1:, :]


class Field:
    """Knot (0,0) is half a cell outside the top left of the target.

    An invalid or inconsistent knot disables every cell touching it. Invalid
    pixels must never silently acquire a negative training label.
    """

    def __init__(self, offsets, step, target_shape, source_shape):
        self.cells = _safe_cells(offsets, step)
        self.offsets = np.nan_to_num(offsets, nan=0.0, posinf=0.0, neginf=0.0)
        self.step = step
        self.shape = tuple(map(int, target_shape))
        self.source_shape = tuple(map(int, source_shape))

    def _axis(self, x, j):
        u = x + self.step // 2
        i = np.clip(u // self.step, 0, self.cells.shape[j] - 1)
        return i, ((u - i * self.step) / self.step).astype(np.float32)

    def at(self, points):
        """Interpolate unrounded coordinates for integer target points."""
        iy, y = self._axis(points[:, 0], 0)
        ix, x = self._axis(points[:, 1], 1)
        o = self.offsets
        a = o[iy, ix] + y[:, None] * (o[iy + 1, ix] - o[iy, ix])
        b = o[iy, ix + 1] + y[:, None] * (o[iy + 1, ix + 1] - o[iy, ix + 1])
        mapped = points + (a + x[:, None] * (b - a))
        ok = self.cells[iy, ix] & ((points >= 0) & (points < self.shape)).all(1)
        ok &= ((mapped >= -0.5) & (mapped < np.array(self.source_shape) - 0.5)).all(1)
        return mapped, ok

    def tile(self, y0, x0, y1, x1):
        """Return nearest source rows, columns, and accepted mask for half-open ROI."""
        if not (0 <= y0 < y1 <= self.shape[0] and 0 <= x0 < x1 <= self.shape[1]):
            raise ValueError("Target tile out of bounds")
        rows = np.arange(y0, y1, dtype=np.int32)
        cols = np.arange(x0, x1, dtype=np.int32)
        iy, y = self._axis(rows, 0)
        ix, x = self._axis(cols, 1)
        ok = self.cells[iy[:, None], ix]
        pos = []
        for j, base in enumerate((rows[:, None], cols)):
            # Interpolate differences before adding integer pixel positions.
            # This preserves subpixel precision even on a 100k-wide canvas.
            grid = self.offsets[:, ix[0] : ix[-1] + 2, j]
            edges = grid[iy] + y[:, None] * (grid[iy + 1] - grid[iy])
            left = edges[:, ix - ix[0]]
            right = edges[:, ix - ix[0] + 1]
            shift = left + x * (right - left)
            location = base + np.floor(shift + 0.5).astype(np.int32)
            ok &= (location >= 0) & (location < self.source_shape[j])
            pos.append(location)
        return *pos, ok


def build(source, target, *, step=32, max_separation=16):
    """Project knots on the actual render canvas. The grid is never resized."""
    if step <= 0 or step % 2:
        raise ValueError("Use a positive even step")
    iy, ix = [np.arange(-step // 2, n + step, step) for n in target.shape]
    offsets = np.full((len(iy), len(ix), 2), np.nan, dtype=np.float32)
    strip = max(1, 65536 // len(ix))
    for r0 in range(0, len(iy), strip):
        y = iy[r0 : r0 + strip]
        points = np.stack(np.meshgrid(y, ix, indexing="ij"), axis=-1).reshape(-1, 2)
        match = project(target, source, points)
        diff = match.yx - points
        diff[~match.good(max_separation)] = np.nan
        offsets[r0 : r0 + strip] = diff.reshape(len(y), len(ix), 2)
    return Field(offsets, step, target.shape, source.shape)
