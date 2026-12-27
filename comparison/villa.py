"""Compare integer sampling locations with the Villa native triangle transfer."""

import json
from pathlib import Path

import numpy as np
from tifxyz_label_transfer.core import Surface, SurfaceMapper, automatic_max_distance
from tifxyz_label_transfer.native import NativeRasterizer

from inkbridge.assets import Cache, catalogue
from inkbridge.geometry import Mesh
from inkbridge.warp import build


def evaluate(root, case, windows, workers=6):
    cache = Cache(root)
    cache.prepare(case)
    shapes = [
        json.loads((root / case[k] / "0/.zarray").read_text())["shape"][1:] for k in ("old", "next")
    ]
    meshes = [
        Mesh.read(root / case[k], shape)
        for k, shape in zip(("source_mesh", "target_mesh"), shapes, strict=True)
    ]
    source, target = [Surface(*np.moveaxis(m.xyz, 2, 0), scale_yx=tuple(m.scale)) for m in meshes]
    positions = np.array([r["target_yx"] for r in windows])
    limit = automatic_max_distance(target)
    mapper = SurfaceMapper(source)
    y, x, _, valid = mapper.build_target_uv_map(
        target, limit, workers=workers, query_batch_size=8192
    )
    sampler = NativeRasterizer(
        target_fields=(target.x, target.y, target.z),
        target_valid=target.valid,
        uv_rows=y,
        uv_cols=x,
        uv_valid=valid,
        source_fields=(mapper.tx, mapper.ty, mapper.tz),
        source_valid=source.valid,
        label_shape=tuple(shapes[0]),
        output_shape=tuple(shapes[1]),
        max_distance=limit,
    )
    field = build(*meshes, step=32, max_separation=5 if case["um"] > 5 else 16)
    records = []
    for (row, col), ref in zip(positions, windows, strict=True):
        y, x = int(row), int(col)
        tile = (y, y + 1, x, x + 1)
        target = ref["source_yx"]
        raster = sampler.rasterize(tile)
        native = int(raster.source_indices.item())
        measured = int(raster.validity.item()) == 255 and native >= 0
        xy = list(divmod(native, shapes[0][1])) if measured else None
        iy, ix, ok = field.tile(y, x, y + 1, x + 1)
        proposed = [int(iy.item()), int(ix.item())] if ok.item() else None

        def error(point, reference=target):
            return None if point is None else float(np.linalg.norm(np.array(point) - reference))

        if ref["usable"] and not np.isclose(error(proposed), ref["nearest"], atol=1e-6, rtol=0):
            raise ValueError("Tile and point sampling disagree")
        records.append(
            {
                "target_yx": [y, x],
                "villa_yx": xy,
                "inkbridge_yx": proposed,
                "ct_ok": ref["ct_ok"],
                "villa_px": error(xy),
                "inkbridge_px": error(proposed),
            }
        )
    return {"max_distance": float(limit), "windows": records}


if __name__ == "__main__":
    import argparse

    registry = catalogue()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=registry)
    parser.add_argument("--cache", type=Path, default=Path("cache"))
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    references = Path(__file__).resolve().parents[1] / "evidence" / "ct.json"
    sites = json.loads(references.read_text())[args.case]["windows"]
    print(
        json.dumps(
            evaluate(args.cache, registry[args.case], sites, args.workers),
            indent=2,
            allow_nan=False,
        )
    )
