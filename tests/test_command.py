import json
import subprocess
import sys

import numpy as np
import pytest
import tifffile
import zarr
from test_geometry import plane


def fixture_case(tmp_path, monkeypatch):
    import inkbridge.__main__ as cli

    shape = (240, 250)
    case = {
        "sample": "fixture",
        "entry": "fixture/test",
        "id": "flat",
        "label": "inputs/",
        "source_mesh": "xyz/",
        "target_mesh": "other/",
        "old": "old/",
        "next": "new/",
        "n": 60000,
        "ink": 120,
        "um": 2.4,
        "arrays": ["inklabels", "supervision"],
        "files": [],
        "split": "development",
    }
    xyz = plane((120, 100), (0.5, 0.4))
    for folder in ["xyz", "other"]:
        p = tmp_path / folder
        p.mkdir()
        (p / "meta.json").write_text(json.dumps({"scale": [0.4, 0.5]}))
        for j, axis in enumerate("xyz"):
            tifffile.imwrite(p / f"{axis}.tif", xyz[..., j].astype("f4"))
    for render in ["old", "new"]:
        p = tmp_path / render / "0"
        p.mkdir(parents=True)
        (p / ".zarray").write_text(json.dumps({"shape": [109, *shape]}))
    for channel in case["arrays"]:
        img = zarr.open_array(
            tmp_path / "inputs" / (channel + ".zarr") / "0", shape=shape, dtype="u1", mode="w"
        )
        if channel == "inklabels":
            img[75:85, 80:92] = 255
        else:
            img[:] = 255
    monkeypatch.setattr(cli, "catalogue", lambda: {"test": case})
    monkeypatch.setattr(cli.Cache, "prepare", lambda self, case: None)
    return cli


def test_list_and_reject_unknown_case():
    cli = [sys.executable, "-m", "inkbridge"]
    out = subprocess.run(cli + ["list"], check=True, capture_output=True, text=True).stdout
    assert len(out.splitlines()) == 16
    assert "1667-w029" in out and "0139-w035" in out
    bad = subprocess.run(
        cli + ["export", "missing-case", "out"], check=False, capture_output=True, text=True
    )
    assert bad.returncode == 2 and "invalid choice" in bad.stderr


def test_command_exports_to_named_child_and_protects_existing(tmp_path, monkeypatch, capsys):
    cli = fixture_case(tmp_path, monkeypatch)
    args = ["export", "test", str(tmp_path / "out"), "--cache", str(tmp_path)]
    assert cli.main(args) == 0
    assert json.loads(capsys.readouterr().out)["output"]["inklabels"] == 120
    assert (tmp_path / "out/test/transfer.json").is_file()
    with pytest.raises(FileExistsError):
        cli.main(args)


def test_check_only_does_not_write_masks(tmp_path, monkeypatch, capsys):
    cli = fixture_case(tmp_path, monkeypatch)
    monkeypatch.setattr(cli, "anchors", lambda *args: np.array([[64, 64]]))
    monkeypatch.setattr(
        cli, "compare", lambda field, read, root, case, points: {"points": points.tolist()}
    )
    assert cli.main(["check", "test", "--cache", str(tmp_path)]) == 0
    assert json.loads(capsys.readouterr().out)["points"] == [[64, 64]]
    assert not (tmp_path / "transfer.json").exists()
