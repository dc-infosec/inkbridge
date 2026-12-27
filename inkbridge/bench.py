"""Compare the actual export map to independent 3-D CT matches."""

import numpy as np

from .check import locate
from .window import paired


def affine(field, points):
    """Fit one global affine from a regular 128-pixel subsample of safe knots."""
    stride = max(1, min(128 // field.step, min(field.cells.shape) // 8))
    rows, cols = np.nonzero(field.cells[::stride, ::stride])
    rows, cols = rows * stride, cols * stride
    grid = np.column_stack((rows, cols)) * field.step - field.step // 2
    design = np.column_stack((grid, np.ones(len(grid))))
    fit, _, rank, _ = np.linalg.lstsq(design, field.offsets[rows, cols], rcond=None)
    if rank < 3:
        raise ValueError("Not enough independent control points for an affine")
    return points + np.column_stack((points, np.ones(len(points)))) @ fit


def scores(rows):
    if not rows:
        raise ValueError("Empty set of sites")
    used = [r for r in rows if r["usable"]]
    out = {"planned": len(rows), "used": len(used)}
    for method in ("same", "resize", "affine", "local", "nearest"):
        data = [r[method] for r in used]
        out[method] = (
            dict(zip(("median", "p95", "max"), np.percentile(data, [50, 95, 100]).tolist()))
            if data
            else None
        )
    return out


def compare(field, read, root, case, points):
    predicted, ok = field.at(points)
    planar = affine(field, points)
    resized = (points + 0.5) * field.source_shape / field.shape - 0.5
    records = []
    for k, point in enumerate(points):
        block, patch, guess = paired(read, root, case, point)
        peak = locate(block, patch)
        reference = guess + peak.offset[1:]

        def error(q, anchor=reference):
            return float(np.linalg.norm(q - anchor))

        records.append(
            {
                "target_yx": point.tolist(),
                "source_yx": reference.tolist(),
                "predicted_yx": predicted[k].tolist() if ok[k] else None,
                "depth_shift": float(peak.offset[0]),
                "peak": peak.score,
                "margin": peak.margin,
                "ct_ok": peak.reliable,
                "map_ok": bool(ok[k]),
                "usable": bool(peak.reliable and ok[k]),
                "same": error(point),
                "resize": error(resized[k]),
                "affine": error(planar[k]),
                "local": error(predicted[k]) if ok[k] else None,
                "nearest": error(np.floor(predicted[k] + 0.5)) if ok[k] else None,
            }
        )
    return {"summary": scores(records), "windows": records}
