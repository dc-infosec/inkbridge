"""Bounded-memory nearest-neighbour transfer and multiscale OME-Zarr export."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import zarr
from zarr.codecs import BloscCodec

from .tiles import COLUMNS, SIZE, tile_rows

TILE = 4096
LEVELS = 6


def _layers(path, name, shape, case):
    datasets = []
    sizes = []
    for level in range(LEVELS):
        scale = 2**level
        sizes.append(tuple((n + scale - 1) // scale for n in shape))
        datasets.append(
            {
                "path": str(level),
                "coordinateTransformations": [{"type": "scale", "scale": [scale * case["um"]] * 2}],
            }
        )
    attrs = {
        "ome": {
            "version": "0.5",
            "multiscales": [
                {
                    "name": name,
                    "axes": [{"name": k, "type": "space", "unit": "micrometer"} for k in "yx"],
                    "datasets": datasets,
                }
            ],
        },
        "inkbridge": {
            "target": case["next"],
            "source_labels": case["label"],
            "source_entry": case["entry"],
            "method": "nearest",
            "status": "research",
        },
    }
    group = zarr.open_group(path / (name + ".zarr"), mode="w-", zarr_format=3, attributes=attrs)
    result = []
    for level, size in enumerate(sizes):
        block = min(TILE >> level, max(64, 1 << (max(size) - 1).bit_length()))
        result.append(
            group.create_array(
                str(level),
                shape=size,
                chunks=(min(512, block),) * 2,
                shards=(block,) * 2,
                dtype="u1",
                fill_value=0,
                dimension_names=("y", "x"),
                compressors=[BloscCodec(cname="zstd", clevel=3, shuffle="bitshuffle")],
            )
        )
    return result


def _nearest(arr, rows, cols, ok):
    y0, x0 = int(rows.min()), int(cols.min())
    crop = arr[y0 : int(rows.max()) + 1, x0 : int(cols.max()) + 1]
    if not np.all((crop == 0) | (crop == 255)):
        raise ValueError("Expected binary masks encoded as 0/255")
    tile = crop[rows - y0, cols - x0]
    tile[~ok] = 0
    return tile


def _write(levels, y, x, tile):
    if not tile.any():
        return
    for level, target in enumerate(levels):
        step = 2**level
        reduced = tile[::step, ::step]
        a, b = y // step, x // step
        target[a : a + reduced.shape[0], b : b + reduced.shape[1]] = reduced


def _produce(path, case, field, masks):
    names = [*case["arrays"], "warp_support"]
    layers = {n: _layers(path, n, field.shape, case) for n in names}
    output = {n: 0 for n in names}
    # Count distinct old supervised pixels sampled at least once. More
    # output pixels in an expanded raster are not additional annotations.
    h, w = field.source_shape
    seen = np.zeros((h, (w + 7) // 8), np.uint8)
    outside = 0
    rows = []
    height, width = field.shape
    for y in range(0, height, TILE):
        for x in range(0, width, TILE):
            r, c, ok = field.tile(y, x, min(y + TILE, height), min(x + TILE, width))
            if not ok.any():
                continue
            k = int(ok.argmax())
            r[~ok], c[~ok] = r.flat[k], c.flat[k]
            values = {n: _nearest(masks[n], r, c, ok) for n in case["arrays"]}
            values["warp_support"] = ok.astype(np.uint8) * 255
            rows.extend(tile_rows(values, y, x))
            sup = values["supervision"] > 0
            ys, xs = r[sup], c[sup]
            np.bitwise_or.at(seen, (ys, xs // 8), (1 << (xs % 8)).astype(np.uint8))
            outside += int(np.count_nonzero((values["inklabels"] > 0) & ~sup))
            for name, tile in values.items():
                output[name] += int(np.count_nonzero(tile))
                _write(layers[name], y, x, tile)
    hits = int(np.bitwise_count(seen).sum())
    if hits > case["n"]:
        raise ValueError("Source supervision count disagrees with catalogue")
    if (
        sum(r[2] for r in rows) != output["supervision"]
        or sum(r[3] for r in rows) != output["inklabels"] - outside
    ):
        raise ValueError("Tile totals disagree with exported masks")
    index = {"size": SIZE, "columns": COLUMNS, "rows": sorted(rows)}
    (path / "tiles.json").write_text(json.dumps(index, separators=(",", ":")) + "\n")
    return {
        "entry": case["entry"],
        "sample": case["sample"],
        "segment": case["id"],
        "old_render": case["old"],
        "new_render": case["next"],
        "source_labels": case["label"],
        "shape_yx": list(field.shape),
        "source_shape_yx": list(field.source_shape),
        "input_supervision": case["n"],
        "input_inklabels": case["ink"],
        "source_supervision_hit": hits,
        "ink_outside_supervision": outside,
        "output": output,
        "knot_spacing": field.step,
        "pyramid": "[::2, ::2]",
        "units": "pixel counts",
    }


def export(path: Path, case, field, masks):
    """Write into a sibling temporary directory. Leave existing exports intact."""
    if path.exists() or path.is_symlink():
        raise FileExistsError(path)
    for name in case["arrays"]:
        if masks[name].shape != field.source_shape or masks[name].dtype != np.uint8:
            raise ValueError(f"{name}: wrong mask shape or type")
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent, prefix=".transfer-") as tmp:
        output = Path(tmp) / "masks"
        output.mkdir()
        report = _produce(output, case, field, masks)
        (output / "transfer.json").write_text(json.dumps(report, indent=2) + "\n")
        output.rename(path)
    return report
