import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from designsim.calibrate import level_stats, pick_thresholds, top1_matches
from designsim.check import load_thresholds
from designsim.embed import Embeddings
from designsim.index import GalleryIndex
from designsim.model import build_model, save_model

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def _load_script(name):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _one_hot(n):
    ids = [f"item{i}" for i in range(n)]
    return Embeddings(vectors=np.eye(n, dtype=np.float32), ids=ids, paths=ids)


def test_top1_matches_without_absent_items():
    emb = _one_hot(6)
    scores, is_match = top1_matches(emb, emb)
    assert is_match.all()
    assert scores == pytest.approx(np.ones(6))


def test_absent_items_never_match():
    emb = _one_hot(10)
    scores, is_match = top1_matches(emb, emb, absent_share=0.4, seed=1)
    assert is_match.sum() == 6
    assert (scores[~is_match] < 0.5).all()
    again = top1_matches(emb, emb, absent_share=0.4, seed=1)[1]
    assert (again == is_match).all()


def test_top1_matches_edge_cases():
    emb = _one_hot(3)
    with pytest.raises(ValueError):
        top1_matches(emb, emb, absent_share=1.0)
    empty = Embeddings(vectors=np.zeros((0, 3), dtype=np.float32), ids=[], paths=[])
    for q, g in ((empty, emb), (emb, empty)):
        scores, is_match = top1_matches(q, g)
        assert len(scores) == len(is_match) == 0


def test_pick_thresholds_and_level_stats():
    scores = [0.9, 0.8, 0.7, 0.6, 0.5, 0.4]
    is_match = [True, True, True, False, False, False]
    th = pick_thresholds(scores, is_match, 0.9, 0.6, min_support=1)
    assert th == {"high": 0.7, "medium": 0.5}
    stats = level_stats(scores, is_match, th)
    assert stats["high"] == {"queries": 3, "share": 0.5, "precision": 1.0}
    assert stats["medium"]["precision"] == 0.0
    assert sum(s["queries"] for s in stats.values()) == 6
    with pytest.raises(ValueError):
        pick_thresholds(scores, is_match, 0.5, 0.9)


def test_min_support_ignores_lucky_top_scores():
    scores = [0.9, 0.8, 0.7, 0.6]
    is_match = [True, False, False, False]
    assert pick_thresholds(scores, is_match, 0.9, 0.5, min_support=1)["high"] == 0.9
    th = pick_thresholds(scores, is_match, 0.9, 0.5, min_support=3)
    assert th == {"high": None, "medium": None}
    stats = level_stats(scores, is_match, th)
    assert stats["low"]["queries"] == 4 and stats["high"]["precision"] is None


def test_load_thresholds(tmp_path):
    path = tmp_path / "cal.json"
    path.write_text(json.dumps({"backbone": "tiny", "fine_tuned": True, "thresholds": {"high": None, "medium": 0.6}}))
    assert load_thresholds(path, "tiny", True) == {"high": float("inf"), "medium": 0.6}
    with pytest.raises(ValueError, match="backbone"):
        load_thresholds(path, "dinov2_vits14")
    with pytest.raises(ValueError, match="fine_tuned"):
        load_thresholds(path, "tiny", False)


def test_calibrate_script_feeds_check_design(tmp_path, capsys):
    ckpt = save_model(build_model("tiny", out_dim=16, hidden_dim=0, pretrained=False), tmp_path / "m.pt", "tiny")
    cal = tmp_path / "calibration.json"
    args = ["--synthetic", "--checkpoint", str(ckpt), "--batch-size", "16", "--out", str(cal)]
    assert _load_script("calibrate_thresholds").main(args) == 0
    data = json.loads(cal.read_text())
    assert data["fine_tuned"] is True and data["backbone"] == "tiny"
    for split in ("val", "test"):
        assert sum(s["queries"] for s in data["levels"][split].values()) == 40
        assert sum(s["share"] for s in data["levels"][split].values()) == pytest.approx(1.0)

    photo = tmp_path / "photo.jpg"
    Image.new("RGB", (64, 64), (200, 30, 30)).save(photo)
    gallery = GalleryIndex(16)
    gallery.add(np.eye(16, dtype=np.float32), [str(i) for i in range(16)], [str(i) for i in range(16)])
    gallery.save(tmp_path / "gallery")
    data["thresholds"] = {"high": None, "medium": -1.0}
    cal.write_text(json.dumps(data))
    capsys.readouterr()
    base = [str(photo), "--checkpoint", str(ckpt), "--gallery", str(tmp_path / "gallery"), "--image-size", "64",
            "--calibration", str(cal)]
    check = _load_script("check_design")
    assert check.main(base) == 0
    assert json.loads(capsys.readouterr().out)["level"] == "medium"
    assert check.main([*base, "--high", "-1"]) == 0
    assert json.loads(capsys.readouterr().out)["level"] == "high"


def test_calibrate_script_needs_both_splits(c2s_root, tmp_path):
    # the shared fixture has no val split
    with pytest.raises(SystemExit):
        _load_script("calibrate_thresholds").main(["--root", str(c2s_root), "--backbone", "tiny", "--workers", "0",
                                                   "--out", str(tmp_path / "c.json")])
    assert not (tmp_path / "c.json").exists()
