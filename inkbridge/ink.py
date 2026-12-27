"""Secondary check against a pre-existing ink score image.

Training overlap with the score model cannot be ruled out. These statistics
measure spatial agreement, never the accuracy of a new ink predictor.
"""

import hashlib
import json
from pathlib import Path

import numpy as np
import tifffile
import zarr

from .bench import affine


def predictions():
    return json.loads(Path(__file__).with_name("predictions.json").read_text())


def score(field, directory, case, path, ref):
    """Measure a published t2 image against the already transferred masks."""
    record = json.loads((directory / "transfer.json").read_text())
    if record["new_render"] != case["next"] or record["source_labels"] != case["label"]:
        raise ValueError("Selected masks are from a different render")
    with path.open("rb") as handle:
        if handle.seek(0, 2) != ref["nbytes"]:
            raise ValueError("Prediction file size differs from the published one")
        handle.seek(0)
        if hashlib.file_digest(handle, "sha256").hexdigest() != ref["sha256"]:
            raise ValueError("Prediction file digest differs from the published one")
        handle.seek(0)
        with tifffile.TiffFile(handle) as image:
            values = image.pages[0].asarray(maxworkers=2)
    labels = [
        zarr.open_array(directory / (key + ".zarr") / "4", mode="r")[:]
        for key in ("inklabels", "supervision")
    ]
    return agreement(field, *labels, values) | ref


def auc(truth, score):
    """Fraction of correctly ordered positive-negative pairs, ties weighted 1/2."""
    pos = np.bincount(score[truth], minlength=256)
    neg = np.bincount(score[~truth], minlength=256)
    if not pos.sum() or not neg.sum():
        raise ValueError("AUC requires both classes")
    return float(pos @ (np.cumsum(neg) - 0.5 * neg) / (float(pos.sum()) * neg.sum()))


def agreement(field, ink_level4, supervision_level4, prediction):
    """Same annotated samples for every method, using the 16-pixel subgrid."""
    expected = tuple((v + 15) // 16 for v in field.shape)
    if (
        prediction.shape != field.shape
        or prediction.dtype != np.uint8
        or ink_level4.shape != expected
        or supervision_level4.shape != expected
    ):
        raise ValueError("Unexpected ink canvas shape or type")
    sel = np.nonzero(supervision_level4)
    sites = np.column_stack(sel) * 16
    labels = ink_level4[sel] > 0
    loc, ok = field.at(sites)
    if not ok.all():
        raise ValueError("Supervision outside mapping support")
    old = np.floor(loc + 0.5)
    # Invert the geometry-only transform. Every predicted position refers
    # to exactly the same old mask sample as the local transfer.
    basis = affine(field, np.array([[0, 0], [1, 0], [0, 1]]))
    matrix = basis[1:] - basis[0]
    proposals = {
        "local": sites,
        "same": old,
        "resize": (old + 0.5) * field.shape / field.source_shape - 0.5,
        "affine": (old - basis[0]) @ np.linalg.inv(matrix),
    }
    indices = {}
    for name, points in proposals.items():
        pix = np.floor(points + 0.5).astype(np.int32)
        ok &= ((pix >= 0) & (pix < field.shape)).all(1)
        indices[name] = pix
    truth = labels[ok]
    scores = {key: auc(truth, prediction[tuple(coords[ok].T)]) for key, coords in indices.items()}
    return {
        "supervised": len(labels),
        "included": len(truth),
        "positives": int(truth.sum()),
        "auc": scores,
    }
