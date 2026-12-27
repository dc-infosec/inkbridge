import numpy as np
import pytest


def metadata(nz=27):
    return {
        "shape": [nz, 377, 379],
        "chunks": [nz, 128, 128],
        "dimension_separator": "/",
        "compressor": None,
        "filters": None,
        "order": "C",
        "dtype": "|u1",
        "zarr_format": 2,
    }


def test_cross_tile_against_direct_reference():
    from inkbridge.window import window

    a = np.random.default_rng(93).integers(0, 255, size=(27, 384, 384), dtype=np.uint8)
    requests = []

    def reader(name, start, stop):
        _, y, x = map(int, name.split("/")[-3:])
        tile = a[:, y * 128 : (y + 1) * 128, x * 128 : (x + 1) * 128].tobytes()
        requests.append((y, x, start, stop))
        return tile[start:stop]

    got = window(reader, "some.zarr/", metadata(), (128, 256), 5, 20)
    np.testing.assert_array_equal(got, a[8:19, 108:149, 236:277])
    assert len(requests) == 4
    assert all(pair[2:] == (8 * 128**2, 19 * 128**2) for pair in requests)


@pytest.mark.parametrize(
    "change",
    [
        {"compressor": "zstd"},
        {"order": "F"},
        {"filters": [1]},
        {"chunks": [1, 128, 128]},
        {"dtype": "<u2"},
        {"dimension_separator": "."},
    ],
)
def test_wrong_storage_is_an_error(change):
    from inkbridge.window import window

    with pytest.raises(ValueError, match="Unsupported"):
        window(None, "a/", metadata() | change, (180, 180), 5, 15)


def test_bad_request_cannot_be_treated_as_empty_papyrus():
    from inkbridge.window import window

    with pytest.raises(ValueError, match="length"):
        window(lambda *args: b"", "a/", metadata(), (180, 180), 5, 15)
    with pytest.raises(ValueError, match="outside"):
        window(None, "a/", metadata(), (5, 5), 2, 15)


def test_compressed_source_case():
    from numcodecs import Blosc

    from inkbridge.window import window

    a = np.random.default_rng(94).integers(0, 255, size=(27, 128, 128), dtype=np.uint8)
    meta = metadata() | {"compressor": {"id": "blosc", "clevel": 3}, "dimension_separator": "."}

    def reader(key, start, stop):
        assert key == "a/0/0.0.0" and start is None and stop is None
        return Blosc(clevel=3).encode(a)

    np.testing.assert_array_equal(
        window(reader, "a/", meta, (64, 64), 5, 15), a[8:19, 49:80, 49:80]
    )
