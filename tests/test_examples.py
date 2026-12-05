import importlib.util
import json
from pathlib import Path

import pytest
import torch

from designsim.augment import eval_transform
from designsim.check import DesignChecker
from designsim.data import C2SIndex, ImageListDataset
from designsim.demo import DemoOutput
from designsim.embed import embed_dataset
from designsim.examples import ExampleQuery, example_record, make_examples, sample_queries
from designsim.index import GalleryIndex
from designsim.model import build_model

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


@pytest.fixture(scope="module")
def checker(c2s_root):
    torch.manual_seed(0)
    model = build_model("tiny", out_dim=32, hidden_dim=0, pretrained=False).eval()
    index = C2SIndex(c2s_root)
    _, items = index.retrieval_sets("test")
    transform = eval_transform(64)
    emb = embed_dataset(model, ImageListDataset(index, items, transform), batch_size=4, device="cpu")
    gallery = GalleryIndex(emb.vectors.shape[1])
    gallery.add(emb.vectors, emb.ids, emb.paths)
    return DesignChecker(model, gallery, transform, k=3, device="cpu")


def test_sample_queries_distinct_items_and_reproducible(c2s_root):
    query, _ = C2SIndex(c2s_root).retrieval_sets("test")
    a = sample_queries(query, c2s_root, n=3, seed=1)
    b = sample_queries(query, c2s_root, n=3, seed=1)
    assert [q.path for q in a] == [q.path for q in b]
    assert len({q.item_id for q in a}) == 3
    assert all(q.path.exists() and q.stem.startswith(q.item_id) for q in a)
    assert len(sample_queries(query, c2s_root, n=1000)) == len({item for _, item in query})


def _output(ids: list[str]) -> DemoOutput:
    summary = {"level": "high", "similarity": 0.9, "matches": [{"item_id": i, "similarity": 0.9} for i in ids]}
    return DemoOutput(summary, [], None, None)


def test_example_record_rank_of_true_item():
    q = ExampleQuery(Path("a.jpg"), item_id="id_2")
    rec = example_record(q, _output(["id_1", "id_2", "id_3"]))
    assert rec["top1_correct"] is False and rec["rank_of_true_item"] == 2
    rec = example_record(q, _output(["id_2"]))
    assert rec["top1_correct"] is True and rec["rank_of_true_item"] == 1
    rec = example_record(q, _output([]))
    assert rec["top1_correct"] is False and rec["rank_of_true_item"] is None
    assert "true_item" not in example_record(ExampleQuery(Path("b.jpg")), _output(["id_1"]))


def test_make_examples_writes_figures_and_json(checker, c2s_root, tmp_path):
    pytest.importorskip("matplotlib")
    query, _ = C2SIndex(c2s_root).retrieval_sets("test")
    queries = sample_queries(query, c2s_root, n=2)
    records = make_examples(checker, queries, tmp_path, image_root=c2s_root)
    assert len(records) == 2
    for rec in records:
        assert (tmp_path / rec["figure"]).stat().st_size > 0
        assert rec["true_item"] and len(rec["matches"]) == 3
    saved = json.loads((tmp_path / "examples.json").read_text())
    assert [r["figure"] for r in saved] == [r["figure"] for r in records]


def test_make_examples_without_explanation(checker, c2s_root, tmp_path):
    pytest.importorskip("matplotlib")
    query, _ = C2SIndex(c2s_root).retrieval_sets("test")
    q = ExampleQuery(c2s_root / query[0][0])
    records = make_examples(checker, [q], tmp_path, image_root=c2s_root, explain=False)
    assert "top1_correct" not in records[0]
    assert (tmp_path / records[0]["figure"]).exists()


def test_make_examples_script_synthetic(tmp_path):
    pytest.importorskip("matplotlib")
    spec = importlib.util.spec_from_file_location("make_examples", SCRIPTS / "make_examples.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.main(["--synthetic", "--n", "2", "--out-dir", str(tmp_path)]) == 0
    assert len(json.loads((tmp_path / "examples.json").read_text())) == 2
