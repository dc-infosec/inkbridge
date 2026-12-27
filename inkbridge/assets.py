"""Read only the specific public scan assets needed for a transfer."""

import hashlib
import json
import re
from http.client import HTTPSConnection
from pathlib import Path
from tempfile import NamedTemporaryFile

HOST = "vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com"


def catalogue():
    return json.loads(Path(__file__).with_name("cases.json").read_text())


def paths(case):
    for render in (case["old"], case["next"]):
        yield render + "0/.zarray"
    for mesh in (case["source_mesh"], case["target_mesh"]):
        for name in ("meta.json", "x.tif", "y.tif", "z.tif"):
            yield mesh + name
    for channel in case["arrays"]:
        for name in ("zarr.json", "0/zarr.json", "0/c/0/0"):
            yield case["label"] + channel + ".zarr/" + name


def _get(key, limit, start=None, end=None):
    headers = {"User-Agent": "InkBridge/1.0 (Vesuvius open data)"}
    if start is not None:
        headers["Range"] = f"bytes={start}-{end - 1}"
    conn = HTTPSConnection(HOST, timeout=45)
    try:
        conn.request("GET", "/" + key, headers=headers)
        response = conn.getresponse()
        expect = 206 if start is not None else 200
        if response.status != expect:
            raise ValueError(f"{key}: HTTP {response.status}, expected {expect}")
        if start is not None:
            header = response.getheader("Content-Range", "")
            if not re.fullmatch(rf"bytes {start}-{end - 1}/[0-9]+", header):
                raise ValueError(f"{key}: wrong byte range")
        data = response.read(limit + 1)
        if not data or len(data) > limit or (start is not None and len(data) != end - start):
            raise ValueError(f"{key}: unexpected response size")
        return data
    finally:
        conn.close()


def _save(dest, data):
    dest.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=dest.parent, suffix=".part", delete=False) as output:
        tmp = Path(output.name)
        output.write(data)
    try:
        dest.hardlink_to(tmp)
    finally:
        tmp.unlink(missing_ok=True)


class Cache:
    def __init__(self, root: Path, *, download=False):
        self.root = root.resolve()
        self.download = download

    def _path(self, key, *, suffix=""):
        if not re.fullmatch(r"PHerc[A-Za-z0-9]+/[A-Za-z0-9_./-]+", key) or any(
            x in ("", ".", "..") for x in key.split("/")
        ):
            raise ValueError("Invalid asset key")
        path = (self.root / "chunks" if suffix else self.root) / (key + suffix)
        if not path.resolve().is_relative_to(self.root):
            raise ValueError("Path outside cache")
        if not self.download and not path.is_file():
            raise FileNotFoundError(f"Missing {path}. Supply --download to fetch it.")
        return path

    def verify(self, key, lock):
        size, digest = lock
        if not 0 < size <= 100_000_000:
            raise ValueError("Asset exceeds the per-file size limit")
        path = self._path(key)
        if path.exists():
            if path.stat().st_size != size:
                raise ValueError(f"Unexpected size: {key}")
            with path.open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                    raise ValueError(f"File digest changed: {key}")
            return
        data = _get(key, size)
        if len(data) != size or hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f"Download size or digest changed: {key}")
        _save(path, data)

    def prepare(self, case):
        for key, lock in zip(paths(case), case["files"], strict=True):
            self.verify(key, lock)

    def read(self, key, start, end):
        """CT evidence only. Never parse a missing chunk as zero intensity."""
        path = self._path(key, suffix=f".{start or 0}-{end or 0}")
        limit = 2_250_000
        if not path.exists():
            _save(path, _get(key, limit, start, end))
        if not 0 < path.stat().st_size <= limit:
            raise ValueError(f"Invalid CT chunk size: {key}")
        return path.read_bytes()
