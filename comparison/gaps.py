"""How isolated are supervised source pixels skipped by the transfer?"""

import argparse
import json
from pathlib import Path

import numpy as np
import zarr

from inkbridge.assets import Cache, catalogue
from inkbridge.geometry import Mesh
from inkbridge.warp import build


def capture(output, field):
    h, w = field.source_shape
    result = np.zeros((h, (w + 7) // 8), np.uint8)
    rows = json.loads((output / "tiles.json").read_text())["rows"]
    chunks = sorted({(r // 16, c // 16) for r, c, *_ in rows})
    mask = zarr.open_array(output / "supervision.zarr" / "0", mode="r")
    total = 0
    for r, c in chunks:
        y, x = 2048 * r, 2048 * c
        y1, x1 = min(y + 2048, field.shape[0]), min(x + 2048, field.shape[1])
        sup = mask[y:y1, x:x1] > 0
        a, b, ok = field.tile(y, x, y1, x1)
        if not ok[sup].all():
            raise ValueError("Supervision outside the transfer domain")
        iy, ix = a[sup], b[sup]
        np.bitwise_or.at(result, (iy, ix // 8), (1 << (ix % 8)).astype(np.uint8))
        total += int(sup.sum())
    if total != sum(row[2] for row in rows):
        raise ValueError("Index disagrees with output")
    return result


def measure(packed, supervision, ink, block=4096):
    """Count unhit source pixels with no hit inside a centred square."""
    h, w = supervision.shape
    radii = (1, 4, 16)
    if block % 8 or not 0 < block <= 4096:
        raise ValueError("Use byte-aligned blocks up to 4096")
    out = {"sampled": 0, "missed": 0, "missed_ink": 0}
    for radius in radii:
        out["outside_" + str(radius)] = 0
        out["missed_ink_outside_" + str(radius)] = 0
    for y in range(0, h, block):
        for x in range(0, w, block):
            y1, x1 = min(y + block, h), min(x + block, w)
            label = supervision[y:y1, x:x1] > 0
            a, b = max(0, y - 16), max(0, x - 16)
            patch = np.unpackbits(
                packed[a : y1 + 16, b // 8 : (x1 + 23) // 8], axis=1, bitorder="little"
            )
            sampled = patch[y - a : y1 - a, x - b : x1 - b] != 0
            if np.any(sampled & ~label):
                raise ValueError("A sampled pixel lacks source supervision")
            out["sampled"] += int(sampled.sum())
            dy, dx = np.nonzero(label & ~sampled)
            if not len(dy):
                continue
            positive = ink[y:y1, x:x1][dy, dx] > 0
            out["missed"] += len(dy)
            out["missed_ink"] += int(positive.sum())
            cy, cx = dy + y - a, dx + x - b
            table = (
                np.pad(patch, ((1, 0), (1, 0))).cumsum(0, dtype=np.int32).cumsum(1, dtype=np.int32)
            )
            for radius in radii:
                upper, left = np.maximum(cy - radius, 0), np.maximum(cx - radius, 0)
                lower, right = (
                    np.minimum(cy + radius + 1, patch.shape[0]),
                    np.minimum(cx + radius + 1, patch.shape[1]),
                )
                n = (
                    table[lower, right]
                    - table[lower, left]
                    - table[upper, right]
                    + table[upper, left]
                )
                out["outside_" + str(radius)] += int(np.count_nonzero(n == 0))
                out["missed_ink_outside_" + str(radius)] += int(
                    np.count_nonzero((n == 0) & positive)
                )
    return out


def inspect(cache, case, output):
    Cache(cache).prepare(case)
    report = json.loads((output / "transfer.json").read_text())
    if report["source_labels"] != case["label"] or report["new_render"] != case["next"]:
        raise ValueError("Wrong transfer")
    source = Mesh.read(cache / case["source_mesh"], report["source_shape_yx"])
    target = Mesh.read(cache / case["target_mesh"], report["shape_yx"])
    field = build(source, target, max_separation=5 if case["um"] > 5 else 16)
    seen = capture(output, field)
    masks = [
        zarr.open_array(cache / case["label"] / (n + ".zarr") / "0", mode="r")
        for n in ("supervision", "inklabels")
    ]
    stats = measure(seen, *masks)
    if (
        stats["sampled"] != report["source_supervision_hit"]
        or stats["sampled"] + stats["missed"] != case["n"]
    ):
        raise ValueError("Count mismatch")
    return stats


if __name__ == "__main__":
    cases = catalogue()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=cases)
    parser.add_argument("masks", type=Path)
    parser.add_argument("--cache", type=Path, default=Path("cache"))
    ns = parser.parse_args()
    print(json.dumps(inspect(ns.cache, cases[ns.case], ns.masks / ns.case), indent=2))
