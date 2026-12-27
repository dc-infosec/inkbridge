import hashlib

import pytest


class Transport:
    def __init__(self, status=200, body=b"scan", interval=None):
        self.status, self.body, self.interval = status, body, interval
        self.calls = []

    def request(self, *args, **kwargs):
        self.calls.append((args, kwargs))

    def getresponse(self):
        return self

    def read(self, limit):
        return self.body[:limit]

    def getheader(self, key, default=None):
        return self.interval if key == "Content-Range" else default

    def close(self):
        pass


def mock(monkeypatch, **params):
    from inkbridge import assets

    peer = Transport(**params)
    monkeypatch.setattr(assets, "HTTPSConnection", lambda *args, **kwargs: peer)
    return peer


def test_local_content_addressing_never_implicitly_downloads(tmp_path, monkeypatch):
    from inkbridge.assets import Cache

    peer = mock(monkeypatch)
    key = "PHerc1234/some/x.tif"
    lock = [4, hashlib.sha256(b"scan").hexdigest()]
    with pytest.raises(FileNotFoundError):
        Cache(tmp_path).verify(key, lock)
    assert peer.calls == []
    cache = Cache(tmp_path, download=True)
    cache.verify(key, lock)
    assert (tmp_path / key).read_bytes() == b"scan"
    Cache(tmp_path).verify(key, lock)
    assert len(peer.calls) == 1
    (tmp_path / key).write_bytes(b"edit")
    with pytest.raises(ValueError, match="digest"):
        cache.verify(key, lock)
    assert (tmp_path / key).read_bytes() == b"edit"


@pytest.mark.parametrize(
    "key",
    [
        "../orders",
        "PHerc1/a/../../b",
        "/path",
        "https://bad.invalid/",
        "PHerc1/.",
        "PHerc3/x?q=1",
        "PHerc1/a\\b",
        "PHerc1/x#b",
    ],
)
def test_only_opaque_paths_inside_cache(tmp_path, key):
    from inkbridge.assets import Cache

    with pytest.raises(ValueError):
        Cache(tmp_path).read(key, None, None)


def test_existing_symlink_cannot_escape(tmp_path):
    from inkbridge.assets import Cache

    (tmp_path / "cache/chunks").mkdir(parents=True)
    (tmp_path / "cache/chunks/PHerc1234").symlink_to(tmp_path)
    with pytest.raises(ValueError, match="cache"):
        Cache(tmp_path / "cache").read("PHerc1234/x", None, None)


@pytest.mark.parametrize(
    "status,span", [(200, None), (206, "bytes 5-8/20"), (206, "bytes 2-6/20"), (403, None)]
)
def test_reject_unhonoured_range(tmp_path, monkeypatch, status, span):
    from inkbridge.assets import Cache

    mock(monkeypatch, status=status, interval=span)
    with pytest.raises(ValueError):
        Cache(tmp_path, download=True).read("PHerc1/test", 2, 6)
    assert not list(tmp_path.rglob("*.part"))


def test_range_and_whole_block(tmp_path, monkeypatch):
    from inkbridge.assets import Cache

    peer = mock(monkeypatch, status=206, interval="bytes 2-5/20")
    cache = Cache(tmp_path, download=True)
    assert cache.read("PHerc1/0", 2, 6) == b"scan"
    assert peer.calls[0][1]["headers"]["Range"] == "bytes=2-5"
    assert Cache(tmp_path).read("PHerc1/0", 2, 6) == b"scan"
    peer.status = 200
    assert cache.read("PHerc1/0", None, None) == b"scan"
    assert len(peer.calls) == 2


def test_bad_download_never_committed(tmp_path, monkeypatch):
    from inkbridge.assets import Cache

    mock(monkeypatch)
    for lock in ([4, "f" * 64], [5, "f" * 64]):
        with pytest.raises(ValueError):
            Cache(tmp_path, download=True).verify("PHerc1/x", lock)
        assert not (tmp_path / "PHerc1/x").exists()


def test_pinned_catalogue_has_both_render_versions_and_all_masks():
    from inkbridge.assets import catalogue, paths

    cases = catalogue()
    assert len(cases) == 16
    assert sum(c["n"] for c in cases.values()) == 652152256
    assert len({f["next"] for f in cases.values()}) == 16
    for c in cases.values():
        assert c["volume"] in c["source_mesh"] and c["volume"] in c["target_mesh"]
        assert "-t2.zarr" in c["next"] and "-t2.zarr" not in c["old"]
        assert c["sample"] in c["label"]
        assert len(c["files"]) == len(list(paths(c))) == 10 + 3 * len(c["arrays"])
        assert all(len(digest) == 64 and size > 0 for size, digest in c["files"])
