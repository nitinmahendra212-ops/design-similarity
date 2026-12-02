import json

import numpy as np
import pytest

from designsim.compare import (
    category_of,
    compare_rankings,
    first_hit_ranks,
    load_results,
    plot_recall_curves,
    results_table,
    run_label,
)


def _result(exp, backbone, r1, loss=None):
    d = {"experiment": exp, "backbone": backbone, "metrics": {"recall@1": r1, "recall@10": r1 + 0.2, "recall@20": r1 + 0.3, "map@100": r1 / 2}}
    if loss:
        d["loss"] = loss
    return d


@pytest.fixture
def results_dir(tmp_path):
    (tmp_path / "baseline_dinov2_vits14.json").write_text(json.dumps(_result("frozen_baseline", "dinov2_vits14", 0.2)))
    (tmp_path / "finetune_dinov2_vits14_infonce.json").write_text(json.dumps(_result("finetune", "dinov2_vits14", 0.4, "infonce")))
    (tmp_path / "other.json").write_text(json.dumps({"experiment": "logo_detection"}))
    return tmp_path


def test_load_and_table(results_dir):
    results = load_results(results_dir.glob("*.json"))
    assert len(results) == 2
    assert run_label(results[0]) == "DINOv2 ViT-S/14, frozen"
    assert run_label(results[1]) == "DINOv2 ViT-S/14 + head, fine-tuned (infonce)"
    table = results_table(results)
    assert table.splitlines()[0] == "| Model | Recall@1 | Recall@10 | Recall@20 | mAP@100 |"
    assert "**0.400**" in table and "| 0.200 |" in table


def test_plot(results_dir, tmp_path):
    pytest.importorskip("matplotlib")
    out = plot_recall_curves(load_results(results_dir.glob("*.json")), tmp_path / "curves.png")
    assert out.stat().st_size > 0


def test_category_of():
    assert category_of("img/CLOTHING/Blouse/id_00000001/comsumer_01.jpg") == "Blouse"
    assert category_of("x.jpg") == "other"


def test_first_hit_ranks():
    g = np.eye(3, dtype=np.float32)
    q = np.array([[1, 0, 0], [0.1, 0.9, 0.0], [0, 0.6, 0.4]], dtype=np.float32)
    ranks = first_hit_ranks(q, ["a", "c", "c"], g, ["a", "b", "c"], depth=2)
    assert ranks.tolist() == [1, 0, 2]


def test_compare_rankings():
    a = np.array([1, 0, 3, 1, 0])
    b = np.array([1, 1, 1, 0, 0])
    cats = ["Dress", "Dress", "Top", "Top", "Top"]
    out = compare_rankings(a, b, cats, ks=(1, 5))
    assert out["fixed"] == 2 and out["broken"] == 1 and out["both_hit"] == 1 and out["both_miss"] == 1
    assert out["overall"]["a_recall@1"] == 0.4 and out["overall"]["b_recall@1"] == 0.6
    assert out["overall"]["a_recall@5"] == 0.6
    assert out["per_category"]["Dress"]["b_recall@1"] == 1.0
    with pytest.raises(ValueError):
        compare_rankings(a, b[:2], cats)
