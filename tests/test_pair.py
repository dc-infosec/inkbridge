"""Exercise both raster readers and the independent CT comparison together."""

import json

import numpy as np
import pytest


def test_discover_translation_from_ct_independent_of_predicted_mapping(tmp_path):
    from inkbridge.bench import compare
    from inkbridge.warp import Field

    shape = (28, 384, 384)
    old = np.random.default_rng(719).integers(0, 255, shape, dtype="u1")
    # Each target point samples the old image at (z+2, row-11, column+24).
    data = {"old": old, "new": np.roll(old, (-2, 11, -24), axis=(0, 1, 2))}
    metadata = {
        "shape": shape,
        "chunks": [28, 128, 128],
        "order": "C",
        "compressor": None,
        "dtype": "|u1",
        "dimension_separator": "/",
        "zarr_format": 2,
        "filters": None,
    }
    for name in data:
        p = tmp_path / name / "0"
        p.mkdir(parents=True)
        (p / ".zarray").write_text(json.dumps(metadata))

    def read(key, start, end):
        name, _, _, row, col = key.split("/")
        y, x = int(row) * 128, int(col) * 128
        return data[name][:, y : y + 128, x : x + 128].tobytes()[start:end]

    points = np.array([[192, 192], [226, 160]])
    knots = np.broadcast_to([-11, 24], (14, 14, 2)).astype("f4")
    case = {"old": "old/", "next": "new/"}

    def run(mapping):
        field = Field(mapping, 32, shape[1:], shape[1:])
        return compare(field, read, tmp_path, case, points)

    report = run(knots)
    assert report["summary"]["used"] == report["summary"]["planned"] == 2
    assert report["summary"]["nearest"]["max"] < 0.04
    assert report["summary"]["resize"]["median"] == pytest.approx(np.hypot(11, 24), abs=0.04)
    wrong = run(-knots)
    assert wrong["summary"]["nearest"]["median"] > 50
    for a, b in zip(report["windows"], wrong["windows"], strict=True):
        assert a["source_yx"] == b["source_yx"]
        assert a["depth_shift"] == pytest.approx(2, abs=0.04)
        assert a["ct_ok"] and a["usable"] and b["ct_ok"]

    knots[6, 6] = np.nan
    censored = run(knots)
    assert censored["summary"]["used"] < censored["summary"]["planned"]
    assert censored["windows"][0]["ct_ok"] and not censored["windows"][0]["map_ok"]
    assert censored["windows"][0]["local"] is None
