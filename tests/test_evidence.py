"""Offline checks of the numerical claims, including failed or excluded sites."""

import json
from pathlib import Path

import numpy as np
import pytest

from inkbridge.assets import catalogue, paths
from inkbridge.bench import scores
from inkbridge.ink import predictions

EVIDENCE = Path(__file__).resolve().parents[1] / "evidence"


def read(name):
    return json.loads((EVIDENCE / (name + ".json")).read_text())


def test_every_frozen_site_contributes_once():
    registry = catalogue()
    checks, native = read("ct"), read("villa")
    assert set(checks) == set(registry) == set(native)
    test = []
    raster = []
    for key, case in registry.items():
        sites = checks[key]["windows"]
        baseline = native[key]["windows"]
        assert len(sites) == len(baseline) == len({tuple(s["target_yx"]) for s in sites}) == 12
        assert scores(sites) == checks[key]["summary"]
        for peak, pair in zip(sites, baseline, strict=True):
            assert peak["ct_ok"] and peak["usable"] and pair["ct_ok"]
            assert peak["target_yx"] == pair["target_yx"]
            assert peak["peak"] >= 0.55 and peak["margin"] >= 0.07
            ref = np.array(peak["source_yx"])
            for model in ("inkbridge", "villa"):
                xy = np.array(pair[model + "_yx"])
                assert np.linalg.norm(xy - ref) == pytest.approx(pair[model + "_px"])
            assert pair["inkbridge_px"] == pytest.approx(peak["nearest"])
            assert np.linalg.norm(peak["predicted_yx"] - ref) == pytest.approx(peak["local"])
        if case["split"] == "test":
            summary = scores(sites)
            assert summary["local"]["median"] < min(0.5, summary["resize"]["median"])
            test.extend(sites)
            raster.extend(baseline)
    total = scores(test)
    assert total["planned"] == total["used"] == 144
    for key, value in {
        "same": 41.755657,
        "resize": 26.726433,
        "affine": 2.162990,
        "local": 0.099172,
        "nearest": 0.384310,
    }.items():
        assert total[key]["median"] == pytest.approx(value, abs=0.000001)
    assert total["local"]["p95"] < 0.292
    native_errors = [r["villa_px"] for r in raster]
    assert np.percentile(native_errors, [50, 95]) == pytest.approx(
        [0.405977, 0.786765], abs=0.000001
    )
    assert sum(r["villa_yx"] == r["inkbridge_yx"] for r in raster) == 114
    assert sum(r["villa_px"] > r["inkbridge_px"] for r in raster) == 25


def test_accounting_by_case_and_by_channel():
    registry = catalogue()
    counts, pyramids, source = read("counts"), read("pyramids"), read("source-folders")
    assert set(counts) == set(registry) == set(pyramids) == set(source)
    assert len({k for val in registry.values() for k in paths(val)}) == 286
    assert sum(f[0] for val in registry.values() for f in val["files"]) == 579040750
    assert sum(r["input_supervision"] for r in counts.values()) == 652152256
    assert sum(r["source_supervision_hit"] for r in counts.values()) == 646503111
    assert sum(r["output"]["supervision"] for r in counts.values()) == 655002989
    assert (
        sum(r["output"]["inklabels"] - r["ink_outside_supervision"] for r in counts.values())
        == 156493259
    )
    assert sum(len(levels) for masks in pyramids.values() for levels in masks.values()) == 348
    for key, case in registry.items():
        r = counts[key]
        assert r["input_supervision"] == case["n"] and r["input_inklabels"] == case["ink"]
        assert r["source_labels"] == case["label"] and r["new_render"] == case["next"]
        assert set(pyramids[key]) == set(case["arrays"]) | {"warp_support"}
        assert sorted(n + ".zarr" for n in case["arrays"]) == source[key]["folders"]
        assert all(len(a) == 6 and a[0] == r["output"][k] for k, a in pyramids[key].items())


def test_secondary_agreement_uses_equal_segment_weights():
    cases = read("agreement")
    assert set(cases) == set(predictions())
    for key, ref in predictions().items():
        assert all(cases[key][k] == v for k, v in ref.items())
        assert cases[key]["included"] == cases[key]["supervised"]
    assert sum(r["included"] for r in cases.values()) == 1960470
    assert sum(r["positives"] for r in cases.values()) == 470605
    for name, expected in {
        "local": 0.915849,
        "resize": 0.907389,
        "affine": 0.915690,
        "same": 0.768048,
    }.items():
        assert np.mean([r["auc"][name] for r in cases.values()]) == pytest.approx(
            expected, abs=0.000001
        )
