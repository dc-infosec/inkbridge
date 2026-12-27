"""The tile index must agree with the delivered rasters, including edges."""

import hashlib
import json

import numpy as np
import pytest


def test_tile_index_counts_only_supervised_ink_and_keeps_flag_unknown():
    from inkbridge.tiles import tile_rows

    a = np.zeros((259, 201), dtype="u1")
    a[125:130, 125:130] = 255
    a[-1, -1] = 255
    ink = np.zeros_like(a)
    ink[:, 128:] = 255
    layers = {"inklabels": ink, "supervision": a, "warp_support": a}
    rows = tile_rows(layers, 256, 384)
    assert rows == [
        [2, 3, 9, 0, None, None],
        [2, 4, 6, 6, None, None],
        [3, 3, 6, 0, None, None],
        [3, 4, 4, 4, None, None],
        [4, 4, 1, 1, None, None],
    ]
    val = np.zeros_like(a)
    val[128:] = 255
    rows = tile_rows(layers | {"validation": val}, 256, 384)
    assert rows == [
        [2, 3, 9, 0, 0, 0],
        [2, 4, 6, 6, 0, 0],
        [3, 3, 6, 0, 6, 0],
        [3, 4, 4, 4, 4, 4],
        [4, 4, 1, 1, 1, 1],
    ]
    with pytest.raises(ValueError, match="aligned"):
        tile_rows(layers, 32, 0)
    with pytest.raises(ValueError, match="support"):
        tile_rows(layers | {"warp_support": val}, 0, 0)


def fixture(tmp_path):
    from test_export import inputs

    from inkbridge.assets import Cache
    from inkbridge.export import export

    case, field, data = inputs()
    case["next"] = "PHercFixture/surface/xx.zarr/"
    folder = tmp_path / "masks"
    export(folder, case, field, data)
    root = tmp_path / "cache"
    meta = root / case["next"] / "0/.zarray"
    meta.parent.mkdir(parents=True)
    raw = json.dumps(
        {
            "shape": [28, 33, 49],
            "chunks": [28, 128, 128],
            "compressor": None,
            "order": "C",
            "zarr_format": 2,
            "dimension_separator": "/",
            "filters": None,
            "dtype": "|u1",
        }
    ).encode()
    meta.write_bytes(raw)
    case["files"] = [None, [len(raw), hashlib.sha256(raw).hexdigest()]]
    ct = np.arange(28 * 128 * 128, dtype=np.uint8).reshape(28, 128, 128)
    chunk = root / "chunks" / case["next"] / "0/0/0/0.0-0"
    chunk.parent.mkdir(parents=True)
    chunk.write_bytes(ct.tobytes())
    return folder, case, Cache(root), chunk, ct, data


def test_paired_stack_uses_full_t2_depth_and_masks_at_edge(tmp_path):
    from inkbridge.tiles import TileSet

    folder, case, cache, chunk, ct, data = fixture(tmp_path)
    ds = TileSet(folder, case, cache)
    assert len(ds) == 1 and ds.rows == [[0, 0, 529, 56, 184, 42]]
    sample = ds[0]
    np.testing.assert_array_equal(sample["ct"], ct[:, :33, :49])
    for name, a in data.items():
        np.testing.assert_array_equal(sample[name], a)
    assert sample["warp_support"].all()
    with pytest.raises(IndexError):
        ds[1]
    chunk.write_bytes(b"truncated")
    with pytest.raises(ValueError, match="length"):
        ds[0]
    chunk.unlink()
    with pytest.raises(FileNotFoundError, match="download"):
        ds[0]


def test_bad_index_or_wrong_case_rejected(tmp_path):
    from inkbridge.tiles import TileSet

    folder, case, cache, _chunk, _ct, _data = fixture(tmp_path)
    with pytest.raises(ValueError, match="render"):
        TileSet(folder, case | {"next": "different/"}, cache)
    ix = folder / "tiles.json"
    payload = json.loads(ix.read_text())
    original = payload["rows"][0]
    for rows in [[], [original, original], [[-1, *original[1:]]], [[0, 5, *original[2:]]]]:
        ix.write_text(json.dumps(payload | {"rows": rows}))
        with pytest.raises(ValueError, match="index"):
            TileSet(folder, case, cache)
    original[3] -= 1
    ix.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="counts"):
        TileSet(folder, case, cache)[0]
