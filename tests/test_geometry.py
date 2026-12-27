"""The two canvases need not have equal dimensions or equal vertex spacing."""

import json

import numpy as np
import pytest
import tifffile


def plane(shape=(30, 20), scale=(0.5, 0.4), shift=(0, 0), height=0.0):
    iy, ix = np.indices(shape)
    y = (iy - shape[0] / 2) / scale[0] + shift[0]
    x = (ix - shape[1] / 2) / scale[1] + shift[1]
    return np.stack([x + 100, y + 150, np.full_like(x, height + 40)], axis=-1)


def test_xy_on_disk_yx_in_memory_and_center_convention(tmp_path):
    from inkbridge.geometry import Mesh

    (tmp_path / "meta.json").write_text(json.dumps({"scale": [0.4, 0.5]}))
    xyz = plane().astype("f4")
    for j, name in enumerate("xyz"):
        tifffile.imwrite(tmp_path / f"{name}.tif", xyz[..., j])
    mesh = Mesh.read(tmp_path, (60, 50))
    points = np.array([[29.5, 24.5], [10.5, 12.5], [43, 22]])
    np.testing.assert_allclose(
        mesh.sample(points), [[100, 150, 40], [88, 131, 40], [97.5, 163.5, 40]], atol=1e-5
    )


def test_pixel_match_recovers_translation_depth_and_grid_spacing():
    from inkbridge.geometry import Mesh, project

    a = Mesh(plane(), (0.5, 0.4), (60, 50))
    b = Mesh(plane((17, 18), (0.25, 0.25), (4.7, -2.2), 3), (0.25, 0.25), (68, 72))
    xy = np.array([[34.6, 37.1], [42.5, 42.0], [19.6, 30.3]])
    hit = project(b, a, xy)
    # The new canvas is (8,22) larger. Pixel centres move by (-4,-11).
    np.testing.assert_allclose(hit.yx, xy + (0.7, -13.2), atol=0.0001)
    np.testing.assert_allclose(hit.separation, [3, 3, 3], atol=0.0001)
    np.testing.assert_allclose(hit.roundtrip, 0, atol=0.0001)
    np.testing.assert_allclose(hit.cosine, 1, atol=0.0001)
    assert hit.good(4).all() and not hit.good(2).any()


@pytest.mark.parametrize("defect", ["hole", "nonfinite", "degenerate", "inverted"])
def test_missing_or_folded_area_cannot_contribute_training_labels(defect):
    from inkbridge.geometry import Mesh, project

    xyz = plane()
    b = Mesh(xyz.copy(), (0.5, 0.4), (60, 50))
    if defect == "hole":
        xyz[14:17, 9:12] = -1
    elif defect == "nonfinite":
        xyz[15, 10, 1] = np.nan
    elif defect == "degenerate":
        xyz[:] = [100, 150, 40]
    else:
        xyz = xyz[:, ::-1].copy()
    a = Mesh(xyz, (0.5, 0.4), (60, 50))
    assert not project(b, a, np.array([[29.5, 24.5]])).good(12)[0]


def test_no_search_past_boundaries():
    from inkbridge.geometry import Mesh, project

    ref = Mesh(plane(), (0.5, 0.4), (60, 50))
    samples = np.array([[-2.0, 14.0], [22.1, 56.0], [20.2, 18.1]])
    assert project(ref, ref, samples).good(2).tolist() == [False, False, True]


@pytest.mark.parametrize("scale", [(0, 1), (1, -1), (np.inf, 1)])
def test_invalid_scale(scale):
    from inkbridge.geometry import Mesh

    with pytest.raises(ValueError, match="scale"):
        Mesh(plane(), scale, (60, 50))
