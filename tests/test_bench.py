import numpy as np
import pytest


def test_global_affine_fitted_without_ct_or_geometry_holes():
    from inkbridge.bench import affine
    from inkbridge.warp import Field

    yy, xx = np.mgrid[-8:89:16, -8:89:16]
    d = np.stack([yy * 0.02, 1 + yy * 0.03 - xx * 0.05], -1)
    d[2, 3] = np.nan
    field = Field(d, 16, (80, 80), (83, 78))
    p = np.array([[8, 25], [70, 74], [20, 13]])
    result = affine(field, p)
    np.testing.assert_allclose(
        result, np.c_[p[:, 0] * 1.02, 1 + p[:, 0] * 0.03 + p[:, 1] * 0.95], atol=1e-5
    )
    field.cells[:] = False
    with pytest.raises(ValueError, match="control"):
        affine(field, p)


def test_summary_never_counts_invalid_sites_or_masks_empty_run():
    from inkbridge.bench import scores

    row = {
        "usable": True,
        "peak": 0.9,
        "resize": 40,
        "same": 12,
        "affine": 4,
        "local": 0.2,
        "nearest": 0.5,
    }
    got = scores([row, row | {"local": 10, "usable": False}, row | {"local": 0.4}])
    assert got["used"] == 2 and got["planned"] == 3
    assert got["local"]["median"] == pytest.approx(0.3)
    assert got["local"]["p95"] == pytest.approx(0.39)
    assert scores([row | {"usable": False}])["local"] is None
    with pytest.raises(ValueError):
        scores([])
