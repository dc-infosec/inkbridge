"""Build label pyramids or check geometry independently against CT data."""

import argparse
import json
import sys
from pathlib import Path

import zarr

from .assets import Cache, catalogue
from .bench import compare
from .check import anchors
from .export import export
from .geometry import Mesh
from .ink import predictions, score
from .warp import build


def main(args=None):
    cases = catalogue()
    parser = argparse.ArgumentParser(prog="python -m inkbridge", description=__doc__)
    tasks = parser.add_subparsers(dest="action", required=True)
    tasks.add_parser("list", help="List cases, data split and input sizes.")
    for action, description in [
        ("export", "Write t2 masks."),
        ("check", "Check against 12 CT windows."),
        ("score", "Compare an existing export with a published t2 prediction."),
    ]:
        sub = tasks.add_parser(action, help=description)
        sub.add_argument("case", choices=predictions() if action == "score" else cases)
        if action == "export":
            sub.add_argument(
                "output",
                type=Path,
                help="Parent directory. A new folder named after the case is created.",
            )
        elif action == "score":
            sub.add_argument("masks", type=Path, help="Parent directory of the exported case.")
            sub.add_argument(
                "--prediction",
                type=Path,
                required=True,
                help="Local prediction TIFF for this case.",
            )
        sub.add_argument("--cache", type=Path, default=Path("cache"))
        sub.add_argument(
            "--download",
            action="store_true",
            help="Permit fetching missing files from the public S3 bucket.",
        )
    ns = parser.parse_args(args)
    if ns.action == "list":
        for key, c in cases.items():
            print(
                key,
                c["split"],
                str(c["um"]) + " µm",
                sum(p[0] for p in c["files"]),
                "input bytes",
                c["entry"],
                sep="\t",
            )
        return 0
    case = cases[ns.case]
    destination = ns.output / ns.case if ns.action == "export" else None
    if destination is not None and (destination.is_symlink() or destination.exists()):
        raise FileExistsError(destination)
    cache = Cache(ns.cache, download=ns.download)
    cache.prepare(case)
    source, target = [
        json.loads((cache.root / case[k] / "0/.zarray").read_text())["shape"][1:]
        for k in ("old", "next")
    ]
    zarr.config.set({"async.concurrency": 4, "threading.max_workers": 4})
    inputs = {
        n: zarr.open_array(cache.root / case["label"] / (n + ".zarr") / "0", mode="r")
        for n in case["arrays"]
    }
    if ns.action == "check":
        points = anchors(inputs["supervision"][::16, ::16], source, target)
    field = build(
        Mesh.read(cache.root / case["source_mesh"], source),
        Mesh.read(cache.root / case["target_mesh"], target),
        step=32,
        max_separation=5 if case["um"] > 5 else 16,
    )
    if ns.action == "check":
        report = compare(field, cache.read, cache.root, case, points)
    elif ns.action == "score":
        report = score(field, ns.masks / ns.case, case, ns.prediction, predictions()[ns.case])
    else:
        report = export(destination, case, field, inputs)
    print(json.dumps(report, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError) as exc:
        sys.exit(f"inkbridge: {exc}")
