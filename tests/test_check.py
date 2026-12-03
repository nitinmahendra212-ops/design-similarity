import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from designsim.augment import eval_transform
from designsim.check import DesignChecker, check_design, similarity_level, threshold_for_precision
from designsim.data import C2SIndex, ImageListDataset
from designsim.embed import embed_dataset
from designsim.index import GalleryIndex
from designsim.model import build_model, load_model, save_model

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def _load_script(name):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class FakeDetector:
    def __init__(self, rows):
        self.rows = np.asarray(rows, dtype=float).reshape(-1, 6)  # x1 y1 x2 y2 conf cls

    def predict(self, image, conf=0.25, verbose=False):
        keep = self.rows[self.rows[:, 4] >= conf]
        boxes = SimpleNamespace(xyxy=torch.tensor(keep[:, :4]), conf=torch.tensor(keep[:, 4]), cls=torch.tensor(keep[:, 5]))
        return [SimpleNamespace(boxes=boxes, names={0: "logo", 1: "acme"})]


@pytest.fixture(scope="module")
def setup(c2s_root, tmp_path_factory):
    torch.manual_seed(0)
    model = build_model("tiny", out_dim=32, hidden_dim=0, pretrained=False).eval()
    index = C2SIndex(c2s_root)
    _, gallery_items = index.retrieval_sets("test")
    transform = eval_transform(64)
    emb = embed_dataset(model, ImageListDataset(index, gallery_items, transform), batch_size=4, device="cpu")
    gallery = GalleryIndex(emb.vectors.shape[1])
    gallery.add(emb.vectors, emb.ids, emb.paths)
    return model, index, gallery, transform, gallery_items


def test_gallery_image_matches_itself(setup):
    model, index, gallery, transform, items = setup
    checker = DesignChecker(model, gallery, transform, k=3, device="cpu")
    path, item_id = items[0]
    result = check_design(index.load(path), checker)
    assert result.matches[0].item_id == item_id
    assert result.similarity == pytest.approx(1.0, abs=1e-3)
    assert result.level == "high" and result.needs_review
    assert len(result.matches) == 3
    assert [m.similarity for m in result.matches] == sorted((m.similarity for m in result.matches), reverse=True)


def test_logos_and_serialisation(setup, c2s_root):
    model, index, gallery, transform, items = setup
    detector = FakeDetector([[10, 12, 30, 40, 0.9, 1], [0, 0, 5, 5, 0.2, 0], [50, 50, 60, 60, 0.5, 0]])
    checker = DesignChecker(model, gallery, transform, detector=detector, high=1.01, medium=1.01, logo_conf=0.35, device="cpu")
    result = checker.check(c2s_root / items[0][0])
    assert result.level == "low"
    assert [lg.label for lg in result.logos] == ["acme", "logo"]
    assert result.logos[0].box == (10.0, 12.0, 30.0, 40.0)
    assert result.reasons == ["2 logo(s) detected: acme, logo"]
    payload = json.loads(json.dumps(result.to_dict()))
    assert payload["needs_review"] is True and len(payload["logos"]) == 2


def test_no_reasons_when_dissimilar_and_no_logos(setup):
    model, index, gallery, transform, items = setup
    checker = DesignChecker(model, gallery, transform, high=1.01, medium=1.01, device="cpu")
    result = checker.check(index.load(items[0][0]))
    assert not result.needs_review and result.logos == []


def test_similarity_level_and_threshold_validation(setup):
    assert similarity_level(0.9, 0.85, 0.7) == "high"
    assert similarity_level(0.7, 0.85, 0.7) == "medium"
    assert similarity_level(0.2, 0.85, 0.7) == "low"
    model, _, gallery, transform, _ = setup
    with pytest.raises(ValueError):
        DesignChecker(model, gallery, transform, high=0.5, medium=0.7)


def test_threshold_for_precision():
    scores = [0.95, 0.9, 0.8, 0.8, 0.6, 0.5]
    matches = [True, True, True, False, True, False]
    assert threshold_for_precision(scores, matches, 1.0) == 0.9
    assert threshold_for_precision(scores, matches, 0.85) == 0.9
    assert threshold_for_precision(scores, matches, 0.75) == 0.6
    assert threshold_for_precision(scores, matches, 0.5) == 0.5
    assert threshold_for_precision([0.9], [False], 0.5) is None
    assert threshold_for_precision([], [], 0.5) is None


def test_checkpoint_keeps_backbone_name(tmp_path):
    model = build_model("tiny", out_dim=16, hidden_dim=0, pretrained=False)
    assert model.backbone_name == "tiny"
    assert load_model(save_model(model, tmp_path / "m.pt", "tiny")).backbone_name == "tiny"


def test_build_gallery_and_check_scripts(tmp_path, c2s_root, capsys):
    out = tmp_path / "gallery"
    assert _load_script("build_gallery").main(["--synthetic", "--backbone", "tiny", "--out", str(out), "--batch-size", "4"]) == 0
    assert out.with_suffix(".index").exists()
    meta = json.loads(out.with_suffix(".json").read_text())
    assert meta["ids"] and meta["paths"]

    model = build_model("tiny", out_dim=32, hidden_dim=0, pretrained=False)
    ckpt = save_model(model, tmp_path / "m.pt", "tiny")
    folder = tmp_path / "catalogue" / "item_a"
    folder.mkdir(parents=True)
    img = C2SIndex(c2s_root).load(C2SIndex(c2s_root).retrieval_sets("test")[1][0][0])
    img.save(folder / "1.jpg")
    gal = tmp_path / "catalogue_gallery"
    args = ["--checkpoint", str(ckpt), "--images-dir", str(tmp_path / "catalogue"), "--out", str(gal), "--image-size", "64"]
    assert _load_script("build_gallery").main(args) == 0
    capsys.readouterr()
    args = [str(folder / "1.jpg"), "--checkpoint", str(ckpt), "--gallery", str(gal), "--image-size", "64", "--k", "1"]
    assert _load_script("check_design").main(args) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["matches"][0]["item_id"] == "item_a"
    assert result["level"] == "high"
