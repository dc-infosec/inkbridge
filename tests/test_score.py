import hashlib
import json

import numpy as np
import pytest
import tifffile


def test_secondary_comparison_checks_tiff_and_export(tmp_path, monkeypatch, capsys):
    from test_command import fixture_case

    cli = fixture_case(tmp_path, monkeypatch)
    out = tmp_path / "out"
    main = ["test", str(out), "--cache", str(tmp_path)]
    cli.main(["export", *main])
    capsys.readouterr()
    path = tmp_path / "prediction.tif"
    values = np.zeros((240, 250), dtype="u1")
    values[75:85, 80:92] = 255
    tifffile.imwrite(path, values)
    fingerprint = {
        "path": "prediction.tif",
        "nbytes": path.stat().st_size,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }
    monkeypatch.setattr(cli, "predictions", lambda: {"test": fingerprint})
    args = ["score", *main, "--prediction", str(path)]
    assert cli.main(args) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["auc"]["local"] == 1.0
    assert report["included"] > 0
    assert report["sha256"] == fingerprint["sha256"]
    path.write_bytes(path.read_bytes()[:-1] + b"X")
    with pytest.raises(ValueError, match="digest"):
        cli.main(args)
    path.write_bytes(b"")
    with pytest.raises(ValueError, match="size"):
        cli.main(args)


def test_six_known_prediction_files():
    from inkbridge.assets import catalogue
    from inkbridge.ink import predictions

    records = predictions()
    assert len(records) == 6
    for name, ref in records.items():
        assert name.startswith("1667-")
        assert catalogue()[name]["id"] in ref["path"]
        assert len(ref["sha256"]) == 64
        assert 0 < ref["nbytes"] < 1_000_000_000
        assert ref["path"].endswith(".tif") and "-t2-" in ref["path"]
