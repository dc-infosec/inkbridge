import numpy as np
import pytest
from test_geometry import plane


def constant_warp(shift=(2.4, -1.2), shape=(49, 51)):
    from inkbridge.warp import Field

    offsets = np.broadcast_to(np.float32(shift), (8, 8, 2)).copy()
    return Field(offsets, 8, shape, shape)


def test_accepted_cells_have_four_safe_corners_and_no_folds():
    from inkbridge.warp import Field

    raw = np.zeros((5, 5, 2), dtype=np.float32)
    raw[1, 1] = np.nan
    raw[3, 3] = (0, -17)
    w = Field(raw, 16, (48, 48), (48, 48))
    np.testing.assert_array_equal(w.cells, [[0, 0, 1, 1], [0, 0, 1, 1], [1, 1, 0, 0], [1, 1, 0, 0]])


def test_clipped_tile_uses_half_up_nearest_and_validity():
    w = constant_warp()
    rows, cols, ok = w.tile(0, 0, 49, 51)
    assert rows.shape == cols.shape == ok.shape == (49, 51)
    assert (rows[5, 6], cols[5, 6]) == (7, 5)
    assert ok.sum() == 47 * 50
    assert not ok[0, 0] and not ok[47, 47]
    assert ok[0, 1] and ok[46, 49]
    r, c, _ = constant_warp((2.5, -1.5)).tile(4, 6, 13, 17)
    assert (r[0, 0], c[0, 0]) == (7, 5)


def test_tile_and_point_evaluation_reproduce_affine():
    from inkbridge.warp import Field

    dy, dx = np.mgrid[-4:62:8, -4:62:8]
    w = Field(np.stack([dy * 0.07 + 2, dx * -0.06 - 1], -1).astype("f4"), 8, (49, 51), (55, 56))
    p = np.array([[4, 8], [30, 25], [47, 43]])
    got, ok = w.at(p)
    assert ok.all()
    expected = p * (1.07, 0.94) + (2, -1)
    np.testing.assert_allclose(got, expected, atol=0.0001)
    r, c, mask = w.tile(4, 6, 49, 51)
    rr, cc = (p - (4, 6)).T
    assert mask[rr, cc].all()
    np.testing.assert_array_equal(np.stack([r[rr, cc], c[rr, cc]], -1), np.floor(expected + 0.5))
    with pytest.raises(ValueError, match="bounds"):
        w.tile(-1, 0, 30, 30)


def test_invalid_neighbors_do_not_produce_spurious_samples():
    from inkbridge.warp import Field

    raw = np.zeros((5, 5, 2), dtype="f4")
    raw[2, 2] = np.nan
    w = Field(raw, 16, (48, 48), (48, 48))
    r, c, ok = w.tile(0, 0, 48, 48)
    assert ok.sum() == 48 * 48 - 32 * 32
    assert not ok[23, 23]
    assert ok[41, 41]
    assert r.shape == c.shape


def test_build_rejects_neighbor_sheet_and_returns_real_locations():
    from inkbridge.geometry import Mesh
    from inkbridge.warp import build

    a = Mesh(plane(), (0.5, 0.4), (60, 50))
    b = Mesh(plane(shift=(2, -3), height=2.5), (0.5, 0.4), (60, 50))
    w = build(a, b, step=8, max_separation=4)
    p = np.array([[20, 20], [26, 30]])
    loc, ok = w.at(p)
    assert ok.all()
    np.testing.assert_allclose(loc, p + (2, -3), atol=1e-4)
    assert not build(a, b, step=8, max_separation=2).cells.any()


def test_disconnected_surface_has_no_extrapolation():
    w = constant_warp()
    _, ok = w.at(np.array([[-1, 20], [20, -1], [22, 21], [5, 59], [48, 48]]))
    assert ok.tolist() == [False, False, True, False, False]
