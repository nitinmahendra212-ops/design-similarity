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
