"""Local normal projection between registrations of the same flattened sheet.

The input point order is (row, column). The last dimension of a mesh stores
physical (X, Y, Z) positions in the common scan's voxel coordinates.
"""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import tifffile


def dot(a, b):
    return np.einsum("...i,...i->...", a, b)


class Mesh:
    def __init__(self, xyz, scale_yx, shape):
        self.scale = np.array(scale_yx, dtype=float)
        self.shape = np.array(shape, dtype=int)
        if self.scale.shape != (2,) or not np.all(np.isfinite(self.scale) & (self.scale > 0)):
            raise ValueError("Expected two finite, positive grid scales")
        if self.shape.shape != (2,) or min(self.shape) < 2:
            raise ValueError("Expected a positive, two-dimensional canvas")
        if xyz.ndim != 3 or xyz.shape[-1] != 3 or min(xyz.shape[:2]) < 2:
            raise ValueError("Expected a grid of XYZ points")
        if np.max(np.abs(np.array(xyz.shape[:2]) / self.scale - self.shape)) > 1:
            raise ValueError("Mesh and full-resolution canvas sizes disagree")
        self.xyz = np.asarray(xyz, dtype=np.float32)
        self.valid = np.isfinite(xyz).all(-1) & ~(xyz == -1).all(-1)
        # vc_render_tifxyz centres the pixel grid on count / 2 in grid units.
        self.origin = np.array(xyz.shape[:2]) * 0.5 - (self.shape - 1) * 0.5 * self.scale

    @classmethod
    def read(cls, path: Path, shape):
        meta = json.loads((path / "meta.json").read_text())
        xyz = np.stack([tifffile.imread(path / f"{axis}.tif") for axis in "xyz"], axis=-1)
        return cls(xyz, meta["scale"][::-1], shape)

    def surface(self, yx):
        """Bilinear patch value and its two tangents, in voxels per pixel."""
        grid = self.origin + yx * self.scale
        ok = np.isfinite(grid).all(-1) & (yx >= 0).all(-1) & (yx < self.shape).all(-1)
        safe = np.where(ok[:, None], grid, 0)
        iy, ix = np.floor(safe).astype(np.int64).T
        h, w = self.valid.shape
        ok &= (iy >= 0) & (ix >= 0) & (iy + 1 < h) & (ix + 1 < w)
        iy = np.clip(iy, 0, h - 2)
        ix = np.clip(ix, 0, w - 2)
        ok &= self.valid[iy, ix] & self.valid[iy + 1, ix]
        ok &= self.valid[iy, ix + 1] & self.valid[iy + 1, ix + 1]
        y = (safe[:, 0] - iy)[:, None]
        x = (safe[:, 1] - ix)[:, None]
        a, b = self.xyz[iy, ix], self.xyz[iy, ix + 1]
        c, d = self.xyz[iy + 1, ix], self.xyz[iy + 1, ix + 1]
        top = a + x * (b - a)
        bottom = c + x * (d - c)
        point = top + y * (bottom - top)
        dy = (bottom - top) * self.scale[0]
        dx = ((1 - y) * (b - a) + y * (d - c)) * self.scale[1]
        point[~ok] = np.nan
        return point, dy, dx

    def sample(self, yx):
        return self.surface(yx)[0]


def _nearest(mesh, wanted, seed, rounds):
    # A local search only. A global nearest-neighbour lookup can silently
    # select the adjacent winding in a tightly packed part of a scroll.
    loc = seed.copy()
    for _ in range(rounds):
        point, dy, dx = mesh.surface(loc)
        residual = wanted - point
        a, b, c = dot(dy, dy), dot(dy, dx), dot(dx, dx)
        det = a * c - b * b
        det = np.where(det > 1e-5, det, np.nan)
        ry, rx = dot(dy, residual), dot(dx, residual)
        delta = np.column_stack(((c * ry - b * rx) / det, (a * rx - b * ry) / det))
        loc += np.clip(delta, -48, 48)
    return loc


@dataclass(frozen=True)
class Match:
    yx: np.ndarray
    separation: np.ndarray
    cosine: np.ndarray
    roundtrip: np.ndarray
    displacement: np.ndarray

    def good(self, max_separation):
        """Only keep local, similarly oriented, mutually consistent matches."""
        return (
            (self.separation <= max_separation)
            & (self.cosine >= 0.90)
            & (self.roundtrip <= 2.0)
            & (self.displacement <= 96)
        )


def project(target: Mesh, source: Mesh, yx: np.ndarray) -> Match:
    """Locate target pixels on source. Source and target must share a CT frame."""
    yx = np.asarray(yx, dtype=float)
    seed = (yx + 0.5) * source.shape / target.shape - 0.5
    p, ty, tx = target.surface(yx)
    location = _nearest(source, p, seed, 4)
    q, sy, sx = source.surface(location)
    back = _nearest(target, q, yx, 2)
    nt, ns = np.cross(ty, tx), np.cross(sy, sx)
    length = np.sqrt(dot(nt, nt) * dot(ns, ns))
    cosine = dot(nt, ns) / np.where(length > 1e-6, length, np.nan)
    return Match(
        location,
        np.linalg.norm(p - q, axis=-1),
        cosine,
        np.linalg.norm(back - yx, axis=-1),
        np.linalg.norm(location - seed, axis=-1),
    )
