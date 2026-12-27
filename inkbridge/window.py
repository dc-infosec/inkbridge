"""Read level-0 CT windows, using byte ranges except for the Blosc stack."""

import json
from pathlib import Path

import numpy as np
from numcodecs import Blosc


def window(read, prefix, meta, yx, dz, radius):
    depth, height, width = meta["shape"]
    compressed = meta["compressor"] == {"id": "blosc", "clevel": 3}
    separator = "." if compressed else "/"
    if (
        meta["chunks"] != [depth, 128, 128]
        or meta["order"] != "C"
        or depth > 128
        or meta["dimension_separator"] != separator
        or meta["dtype"] != "|u1"
        or (not compressed and meta["compressor"] is not None)
        or meta["filters"]
        or meta["zarr_format"] != 2
    ):
        raise ValueError("Unsupported stack layout")
    y, x = map(int, yx)
    z0, z1 = depth // 2 - dz, depth // 2 + dz + 1
    y0, x0 = y - radius, x - radius
    y1, x1 = y + radius + 1, x + radius + 1
    if min(z0, y0, x0, dz, radius) < 0 or z1 > depth or y1 > height or x1 > width:
        raise ValueError("Window outside the volume")
    block = np.empty((z1 - z0, y1 - y0, x1 - x0), dtype=np.uint8)
    start, end = z0 * 128**2, z1 * 128**2
    for r in range(y0 // 128, (y1 - 1) // 128 + 1):
        for c in range(x0 // 128, (x1 - 1) // 128 + 1):
            path = f"{prefix}0/0{separator}{r}{separator}{c}"
            if compressed:
                blob = read(path, None, None)
                if int.from_bytes(blob[4:8], "little") != depth * 128**2:
                    raise ValueError(f"Unexpected uncompressed length for {path}")
                raw = Blosc().decode(blob)[start:end]
            else:
                raw = read(path, start, end)
            if len(raw) != end - start:
                raise ValueError(f"Unexpected byte length for {path}")
            slab = np.frombuffer(raw, np.uint8).reshape(z1 - z0, 128, 128)
            a, b = max(y0, r * 128), min(y1, (r + 1) * 128)
            d, e = max(x0, c * 128), min(x1, (c + 1) * 128)
            block[:, a - y0 : b - y0, d - x0 : e - x0] = slab[
                :, a - r * 128 : b - r * 128, d - c * 128 : e - c * 128
            ]
    return block


def paired(read, directory: Path, case, point):
    """Only the ratio of the two canvas dimensions seeds the CT search."""
    old, new = [
        json.loads((directory / case[k] / "0/.zarray").read_text()) for k in ("old", "next")
    ]
    guess = np.rint((np.array(point) + 0.5) * old["shape"][1:] / new["shape"][1:] - 0.5).astype(int)
    half_depth = min(18, (old["shape"][0] - 1) // 2)
    source = window(read, case["old"], old, guess, half_depth, 79)
    patch = window(read, case["next"], new, point, 3, 15)
    return source, patch, guess
