import numpy as np
import pytest


def test_tied_scores_get_half_credit():
    from inkbridge.ink import auc

    truth = np.array([1, 1, 0, 0], bool)
    assert auc(truth, np.array([1, 2, 0, 1])) == pytest.approx(0.875)
    assert auc(truth, np.arange(4)) == 0
    assert auc(truth, np.zeros(4, dtype=int)) == 0.5
    with pytest.raises(ValueError):
        auc(~np.zeros(4, bool), np.arange(4))


def test_fixed_mask_under_multiple_mappings():
    from inkbridge.ink import agreement
    from inkbridge.warp import Field

    dy, dx = np.mgrid[-8:528:16, -8:528:16]
    field = Field(
        np.stack((np.full_like(dy, 3.4), np.full_like(dx, -5)), axis=-1).astype("f4"),
        16,
        (512, 512),
        (512, 512),
    )
    truth = np.random.default_rng(77).integers(0, 2, size=(32, 32), dtype=np.uint8) * 255
    sup = np.zeros_like(truth)
    sup[1:-1, 1:-1] = 255
    prediction = np.zeros((512, 512), dtype=np.uint8)
    prediction[::16, ::16] = truth
    out = agreement(field, truth, sup, prediction)
    assert out["included"] == 900 and out["supervised"] == 900
    assert out["auc"]["local"] == 1.0 and out["auc"]["affine"] == 1.0
    assert out["auc"]["same"] == 0.5 and out["auc"]["resize"] == 0.5
    with pytest.raises(ValueError, match="shape"):
        agreement(field, truth, sup, prediction[:-1])
