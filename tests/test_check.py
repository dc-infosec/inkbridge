import numpy as np
import pytest
from scipy.ndimage import gaussian_filter, shift


def test_choose_dispersed_supervised_anchors():
    from inkbridge.check import anchors

    coarse = np.zeros((128, 128), dtype=bool)
    coarse[10:112] = True
    a = anchors(coarse, (2048, 2048), (2061, 2040), count=12)
    assert len(set(map(tuple, a))) == 12
    np.testing.assert_array_equal(a, anchors(coarse, (2048, 2048), (2061, 2040), count=12))
    assert (a % 128 == 64).all()
    assert np.ptp(a[:, 0]) >= 1400 and np.ptp(a[:, 1]) >= 1400
    with pytest.raises(ValueError, match="eligible"):
        anchors(coarse & False, (2048, 2048), (2061, 2040), count=1)


@pytest.mark.parametrize("dz,dy,dx", [(3, 21, -17), (-2.2, -44.6, 7.25), (0, 0, 0)])
def test_photometric_anchor_finds_shift_without_mesh(dz, dy, dx):
    from inkbridge.check import locate

    a = gaussian_filter(np.random.default_rng(872).normal(size=(25, 163, 163)), 1)
    target = a[9:16, 66:97, 66:97]
    measured = locate(13 + 5 * shift(a, (dz, dy, dx), order=3), target)
    assert measured.reliable
    np.testing.assert_allclose(measured.offset, (dz, dy, dx), atol=0.1)


def test_blank_matching_is_not_evidence():
    from inkbridge.check import locate

    assert not locate(np.ones((13, 41, 41)), np.ones((7, 31, 31))).reliable


def test_repeated_pattern_ambiguous():
    from inkbridge.check import locate

    a = np.tile(np.random.default_rng(456).normal(size=(15, 15, 15)), (1, 5, 5))
    assert not locate(a, a[4:11, 22:53, 22:53]).reliable


def test_unaligned_bytes_and_shapes_rejected():
    from inkbridge.check import locate

    with pytest.raises(ValueError, match="odd"):
        locate(np.ones((12, 42, 41)), np.ones((7, 31, 31)))
