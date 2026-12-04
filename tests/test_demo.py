import importlib.util
from pathlib import Path

import pytest
import torch
from PIL import Image

from designsim.augment import eval_transform
from designsim.check import DesignChecker, Logo
from designsim.data import C2SIndex, ImageListDataset
from designsim.demo import draw_logos, run_check, side_by_side
from designsim.embed import embed_dataset
from designsim.index import GalleryIndex
from designsim.model import build_model

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


@pytest.fixture(scope="module")
def checker_and_items(c2s_root):
    torch.manual_seed(0)
    model = build_model("tiny", out_dim=32, hidden_dim=0, pretrained=False).eval()
    index = C2SIndex(c2s_root)
    _, items = index.retrieval_sets("test")
    transform = eval_transform(64)
    emb = embed_dataset(model, ImageListDataset(index, items, transform), batch_size=4, device="cpu")
    gallery = GalleryIndex(emb.vectors.shape[1])
    gallery.add(emb.vectors, emb.ids, emb.paths)
    return DesignChecker(model, gallery, transform, k=3, device="cpu"), index, items


def test_draw_logos_changes_pixels_inside_box():
    img = Image.new("RGB", (100, 100), "white")
    out = draw_logos(img, [Logo(box=(10, 20, 60, 70), confidence=0.9, label="acme")])
    assert out.size == img.size
    assert out.getpixel((10, 40)) != (255, 255, 255)
    assert out.getpixel((90, 90)) == (255, 255, 255)
    assert img.getpixel((10, 40)) == (255, 255, 255)


def test_side_by_side():
    out = side_by_side(Image.new("RGB", (10, 20)), Image.new("RGB", (30, 15)), gap=2)
    assert out.size == (42, 20)


def test_run_check(checker_and_items, c2s_root):
    checker, index, items = checker_and_items
    out = run_check(index.load(items[0][0]), checker, image_root=c2s_root)
    assert out.summary["level"] == "high" and out.summary["needs_review"]
    assert len(out.matches) == 3
    assert out.matches[0][1].startswith(items[0][1])
    assert out.explanation is not None and out.explanation.width > out.explanation.height
    quick = run_check(index.load(items[0][0]), checker, image_root=c2s_root, explain=False)
    assert quick.explanation is None


def test_run_check_missing_gallery_files(checker_and_items, tmp_path):
    checker, index, items = checker_and_items
    out = run_check(index.load(items[0][0]), checker, image_root=tmp_path, explain=False)
    assert all(thumb.size == (64, 64) for thumb, _ in out.matches)


def test_build_demo_script():
    pytest.importorskip("gradio")
    spec = importlib.util.spec_from_file_location("demo_script", SCRIPTS / "demo.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.main(["--synthetic", "--no-launch"]) == 0
