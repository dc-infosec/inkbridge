"""Independent photometric measurement. No mesh coordinates are used here."""

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter, uniform_filter
from scipy.signal import correlate


def anchors(supervised_16, old_shape, new_shape, count=12):
    """Centre of a t2 chunk near published supervision, maximin spread.

    Use only canvas sizes and the old supervision mask sampled every 16 pixels.
    Positions are fixed before reading any surface geometry or CT intensities.
    """
    grid = np.mgrid[192 : new_shape[0] - 128 : 128, 192 : new_shape[1] - 128 : 128]
    candidates = grid.reshape(2, -1).T
    rows, cols = np.rint(((candidates + 0.5) * old_shape / new_shape - 0.5) / 16).astype(int).T
    candidates = candidates[supervised_16[rows, cols] > 0]
    if len(candidates) < count or count < 1:
        raise ValueError("Too few eligible windows or invalid count")
    picks = []
    closest = np.full(len(candidates), np.inf)
    selected = ((candidates - candidates.mean(0)) ** 2).sum(1).argmin()
    for _ in range(count):
        point = candidates[selected]
        picks.append(point)
        closest = np.minimum(closest, ((candidates - point) ** 2).sum(1))
        selected = closest.argmax()
    return np.array(picks)


@dataclass(frozen=True)
class Peak:
    offset: np.ndarray
    score: float
    margin: float
    interior: bool

    @property
    def reliable(self):
        return self.interior and self.score >= 0.55 and self.margin >= 0.07


def _details(a):
    x = a.astype(np.float32)
    return x - gaussian_filter(x, (0, 2, 2))


def locate(search, patch):
    """Find a patch in a larger ZYX window by normalized cross-correlation.

    The returned (depth, row, column) offset is relative to the search centre.
    Search and patch must have odd dimensions. Reject weak, ambiguous and
    boundary peaks even when the candidate registration predicts them.
    """
    shape = np.array(patch.shape)
    if (
        search.ndim != 3
        or patch.ndim != 3
        or not np.all(shape % 2)
        or not np.all(np.array(search.shape) % 2)
        or np.any(shape >= search.shape)
    ):
        raise ValueError("Require odd ZYX shapes with the search larger on each axis")
    key = _details(patch)
    key -= key.mean()
    norm = np.linalg.norm(key)
    if norm < 1e-6:
        return Peak(np.zeros(3), 0.0, 0.0, False)
    half = shape // 2
    crop = tuple(slice(k, n - k) for k, n in zip(half, search.shape))
    signal = _details(search)
    energy = uniform_filter(signal**2, size=patch.shape)[crop]
    variance = energy - uniform_filter(signal, size=patch.shape)[crop] ** 2
    scores = correlate(signal, key / norm, mode="valid", method="fft")
    scores /= np.sqrt(np.maximum(variance, 1e-9) * patch.size)
    pos = np.array(np.unravel_index(scores.argmax(), scores.shape))
    peak = float(scores[tuple(pos)])
    delta = pos - np.array(scores.shape) // 2
    interior = bool(np.all(pos > 0) and np.all(pos + 1 < scores.shape))
    refine = np.zeros(3)
    if interior:
        for axis, unit in enumerate(np.eye(3, dtype=int)):
            a, b = scores[tuple(pos - unit)], scores[tuple(pos + unit)]
            curvature = 2 * peak - a - b
            if curvature > 1e-6:
                refine[axis] = 0.5 * (b - a) / curvature
    scores[tuple(slice(max(p - 4, 0), p + 5) for p in pos)] = -1
    return Peak(delta + refine, peak, peak - float(scores.max()), interior)
