import json
import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_eval_baseline_synthetic(tmp_path, monkeypatch):
    out = tmp_path / "baseline.json"
    argv = ["eval_baseline.py", "--synthetic", "--backbone", "tiny", "--batch-size", "8", "--out", str(out)]
    monkeypatch.setattr(sys, "argv", argv)
    try:
        runpy.run_path(str(ROOT / "scripts" / "eval_baseline.py"), run_name="__main__")
    except SystemExit as e:
        assert e.code == 0
    data = json.loads(out.read_text())
    m = data["metrics"]
    assert data["backbone"] == "tiny"
    assert m["queries"] > 0 and m["gallery"] > 0
    assert 0.0 <= m["recall@1"] <= m["recall@5"] <= m["recall@50"] <= 1.0


def test_train_script_synthetic(tmp_path, monkeypatch):
    out = tmp_path / "finetune.json"
    argv = [
        "train.py", "--synthetic", "--backbone", "tiny", "--epochs", "2", "--batch-size", "16",
        "--trainable-blocks", "-1", "--margin", "none", "--loss", "triplet",
        "--out-dir", str(tmp_path / "run"), "--out", str(out),
    ]
    monkeypatch.setattr(sys, "argv", argv)
    try:
        runpy.run_path(str(ROOT / "scripts" / "train.py"), run_name="__main__")
    except SystemExit as e:
        assert e.code == 0
    data = json.loads(out.read_text())
    assert data["config"]["margin"] is None and data["config"]["trainable_blocks"] == -1
    assert len(data["history"]) == 2
    assert 0.0 <= data["metrics"]["recall@1"] <= 1.0


def test_compare_models_synthetic(tmp_path, monkeypatch):
    out = tmp_path / "compare.json"
    argv = ["compare_models.py", "--synthetic", "--batch-size", "8", "--out", str(out)]
    monkeypatch.setattr(sys, "argv", argv)
    try:
        runpy.run_path(str(ROOT / "scripts" / "compare_models.py"), run_name="__main__")
    except SystemExit as e:
        assert e.code == 0
    data = json.loads(out.read_text())
    n = data["overall"]["queries"]
    assert n > 0
    assert data["fixed"] + data["broken"] + data["both_hit"] + data["both_miss"] == n
    assert 0.0 <= data["overall"]["b_recall@1"] <= data["overall"]["b_recall@10"] <= 1.0


def test_compare_models_table_only(tmp_path, monkeypatch, capsys):
    res = tmp_path / "results"
    res.mkdir()
    metrics = {"recall@1": 0.3, "recall@10": 0.6, "recall@20": 0.7, "map@100": 0.2}
    (res / "baseline_tiny.json").write_text(json.dumps({"experiment": "frozen_baseline", "backbone": "tiny", "metrics": metrics}))
    argv = ["compare_models.py", "--table-only", "--results-dir", str(res), "--plot", str(res / "curves.png")]
    monkeypatch.setattr(sys, "argv", argv)
    try:
        runpy.run_path(str(ROOT / "scripts" / "compare_models.py"), run_name="__main__")
    except SystemExit as e:
        assert e.code == 0
    assert "Tiny CNN, frozen" in capsys.readouterr().out


def test_train_logo_detector_synthetic(tmp_path, monkeypatch):
    import pytest

    pytest.importorskip("ultralytics")
    out = tmp_path / "logo.json"
    monkeypatch.setattr(sys, "argv", ["train_logo_detector.py", "--synthetic", "--out", str(out)])
    try:
        runpy.run_path(str(ROOT / "scripts" / "train_logo_detector.py"), run_name="__main__")
    except SystemExit as e:
        assert e.code == 0
    data = json.loads(out.read_text())
    assert data["experiment"] == "logo_detection" and data["dataset_info"]["single_class"] is True
    assert 0.0 <= data["test"]["map50"] <= 1.0
