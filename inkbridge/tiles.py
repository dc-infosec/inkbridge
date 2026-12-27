"""Index supervision by native t2 Zarr chunk and fetch one paired sample."""

import json

import numpy as np
import zarr

SIZE = 128
COLUMNS = ["row", "col", "supervised", "positive", "flagged", "flagged_positive"]


def _counts(mask):
    h, w = mask.shape
    if h % SIZE or w % SIZE:
        mask = np.pad(mask, ((0, -h % SIZE), (0, -w % SIZE)))
    return mask.reshape(mask.shape[0] // SIZE, SIZE, -1, SIZE).sum(axis=(1, 3), dtype=np.int32)


def tile_rows(layers, y0, x0):
    """Count only labelled pixels with supervision. Never invent split flags."""
    if y0 % SIZE or x0 % SIZE:
        raise ValueError("Counts require chunk-aligned origins")
    sup = layers["supervision"] > 0
    if np.any(sup & (layers["warp_support"] == 0)):
        raise ValueError("Found supervision outside warp support")
    if not sup.any():
        return []
    pos = sup & (layers["inklabels"] > 0)
    counts = [_counts(sup), _counts(pos)]
    if "validation" in layers:
        flag = layers["validation"] > 0
        counts.extend((_counts(sup & flag), _counts(pos & flag)))
    return [
        [
            int(y + y0 // SIZE),
            int(x + x0 // SIZE),
            *[int(k[y, x]) for k in counts],
            *([None, None] if len(counts) == 2 else []),
        ]
        for y, x in zip(*np.nonzero(counts[0]), strict=True)
    ]


def _layout(meta, shape):
    z, h, w = meta["shape"]
    if (
        not 0 < z <= 128
        or [h, w] != shape
        or meta["chunks"] != [z, SIZE, SIZE]
        or meta["compressor"] is not None
        or meta["order"] != "C"
        or meta["dimension_separator"] != "/"
        or meta["filters"]
        or meta["dtype"] != "|u1"
        or meta["zarr_format"] != 2
    ):
        raise ValueError("Unexpected target stack layout")
    return z


class TileSet:
    """Full-depth CT and matched masks. Takes an existing export and a Cache.

    Iteration over rows uses only the small local index. Indexing the set by
    integer loads one full-resolution tile and the corresponding CT chunk.
    """

    def __init__(self, directory, case, cache):
        report = json.loads((directory / "transfer.json").read_text())
        if report["new_render"] != case["next"] or report["source_labels"] != case["label"]:
            raise ValueError("Masks are from a different render")
        self.cache = cache
        self.prefix = case["next"] + "0/"
        meta = self.prefix + ".zarray"
        cache.verify(meta, case["files"][1])
        self.depth = _layout(json.loads((cache.root / meta).read_text()), report["shape_yx"])
        self.height, self.width = report["shape_yx"]
        index = json.loads((directory / "tiles.json").read_text())
        self.rows = index["rows"]
        if index["columns"] != COLUMNS or index["size"] != SIZE:
            raise ValueError("Unexpected tile index format")
        previous = (-1, -1)
        total = 0
        for row in self.rows:
            if len(row) != len(COLUMNS):
                raise ValueError("Invalid index row")
            y, x, n, positive, _, _ = row
            if (
                any(type(i) is not int for i in row[:4])
                or not 0 <= y * SIZE < self.height
                or not 0 <= x * SIZE < self.width
                or not 0 < n <= SIZE**2
                or not 0 <= positive <= n
                or (y, x) <= previous
            ):
                raise ValueError("Invalid or duplicate tile index")
            previous = (y, x)
            total += n
        if total != report["output"]["supervision"]:
            raise ValueError("Incomplete tile index")
        self.layers = {
            key: zarr.open_array(directory / (key + ".zarr") / "0", mode="r")
            for key in [*case["arrays"], "warp_support"]
        }

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        r, c = row[:2]
        y, x = r * SIZE, c * SIZE
        h, w = min(SIZE, self.height - y), min(SIZE, self.width - x)
        masks = {key: a[y : y + h, x : x + w] for key, a in self.layers.items()}
        if tile_rows(masks, y, x) != [row]:
            raise ValueError("Tile counts disagree with local index")
        raw = self.cache.read(f"{self.prefix}0/{r}/{c}", None, None)
        if len(raw) != self.depth * SIZE**2:
            raise ValueError("Unexpected target CT chunk length")
        masks["ct"] = np.frombuffer(raw, np.uint8).reshape(self.depth, SIZE, SIZE)[:, :h, :w]
        return masks
