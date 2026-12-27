import json

import numpy as np
import pytest
import zarr

from inkbridge.warp import Field


def inputs(shape=(33, 49), shift=(0.0, 0.0)):
    off = np.broadcast_to(np.float32(shift), (9, 9, 2)).copy()
    field = Field(off, 8, shape, shape)
    data = {name: np.zeros(shape, np.uint8) for name in ("inklabels", "supervision", "validation")}
    data["supervision"][1:24, 8:31] = 255
    data["inklabels"][0:8, 10:18] = 255
    data["validation"][:, :16] = 255
    case = {
        "sample": "fixture",
        "entry": "fixture/c1",
        "old": "old/",
        "next": "t2/",
        "um": 2.4,
        "arrays": list(data),
        "n": 23**2,
        "ink": 64,
        "id": "seg",
        "label": "old-labels/",
    }
    return case, field, data


def read(path, name, level=0):
    return zarr.open_array(path / (name + ".zarr") / str(level), mode="r")[:]


def test_native_levels_uncertain_pixels_and_unsupervised_ink(tmp_path):
    from inkbridge.export import export

    case, field, data = inputs()
    field.cells[0, 0] = False
    path = tmp_path / "product"
    report = export(path, case, field, data)
    assert report == json.loads((path / "transfer.json").read_text())
    assert report["source_supervision_hit"] == 529
    assert report["output"]["inklabels"] == 64
    assert report["ink_outside_supervision"] == 8
    assert report["output"]["warp_support"] == 33 * 49 - 16
    for name, source in data.items():
        source[:4, :4] = 0
        root = zarr.open_group(path / (name + ".zarr"), mode="r")
        desc = root.attrs["ome"]["multiscales"][0]
        assert len(desc["datasets"]) == 6
        assert desc["datasets"][2]["coordinateTransformations"][0]["scale"] == [9.6, 9.6]
        for level in range(6):
            step = 2**level
            np.testing.assert_array_equal(read(path, name, level), source[::step, ::step])
    assert read(path, "inklabels")[0, 11] == 255 and read(path, "supervision")[0, 11] == 0
    assert read(path, "warp_support")[0, 0] == 0 and read(path, "warp_support")[4, 4] == 255
    with pytest.raises(FileExistsError):
        export(path, case, field, data)


def test_shifted_no_validation_and_unique_hit_count(tmp_path):
    from inkbridge.export import export

    case, field, data = inputs(shift=(0, 2.75))
    data.pop("validation")
    case["arrays"] = list(data)
    report = export(tmp_path / "p", case, field, data)
    new = read(tmp_path / "p", "inklabels")
    np.testing.assert_array_equal(new[:, :-3], data["inklabels"][:, 3:])
    assert not new[:, -3:].any()
    assert "validation" not in report["output"]
    assert report["source_supervision_hit"] == 529


def test_supervision_hit_does_not_double_count_compaction(tmp_path):
    from inkbridge.export import export

    case, field, data = inputs()
    field.offsets[:, :, 1] = (-0.2 * (np.arange(9) * 8 - 4))[None, :]
    report = export(tmp_path / "p", case, field, data)
    assert report["source_supervision_hit"] == case["n"]
    assert report["output"]["supervision"] > case["n"]


def test_invalid_inputs_leave_no_product(tmp_path):
    from inkbridge.export import export

    case, field, data = inputs()
    data["inklabels"][9, 10] = 56
    with pytest.raises(ValueError, match="binary"):
        export(tmp_path / "bad", case, field, data)
    assert not (tmp_path / "bad").exists()
    data["inklabels"] = data["inklabels"][:-1]
    with pytest.raises(ValueError, match="shape"):
        export(tmp_path / "bad", case, field, data)
