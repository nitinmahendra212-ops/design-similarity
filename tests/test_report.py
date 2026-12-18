import importlib.util
import json
from pathlib import Path

import pytest

from designsim.report import (
    END_MARKER,
    MISSING,
    START_MARKER,
    calibration_section,
    comparison_section,
    detection_eval_table,
    detector_table,
    examples_section,
    load_results,
    results_markdown,
    retrieval_rows,
    update_readme,
)

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def _write(root: Path, name: str, data) -> None:
    root.mkdir(parents=True, exist_ok=True)
    (root / name).write_text(json.dumps(data))


@pytest.fixture
def results_dir(tmp_path) -> Path:
    root = tmp_path / "results"
    metrics = {"recall@1": 0.25, "recall@5": 0.4, "recall@10": 0.5, "recall@20": 0.6, "map@100": 0.3}
    _write(root, "baseline_dinov2_vits14.json",
           {"experiment": "frozen_baseline", "backbone": "dinov2_vits14", "dataset": "deepfashion_c2s",
            "metrics": metrics})
    _write(root, "baseline_tiny.json",
           {"experiment": "frozen_baseline", "backbone": "tiny", "dataset": "synthetic", "metrics": metrics})
    _write(root, "finetune_dinov2_vits14_infonce.json",
           {"experiment": "finetune", "backbone": "dinov2_vits14", "loss": "infonce", "dataset": "deepfashion_c2s",
            "metrics": {**metrics, "recall@1": 0.45}})
    _write(root, "compare_dinov2_vits14.json", {
        "experiment": "compare_frozen_finetuned", "backbone": "dinov2_vits14", "dataset": "deepfashion_c2s",
        "split": "test", "flip_k": 1, "fixed": 1200, "broken": 150,
        "overall": {"queries": 5000, "a_recall@1": 0.25, "b_recall@1": 0.45, "a_recall@10": 0.5, "b_recall@10": 0.7},
        "per_category": {
            "Dresses": {"queries": 900, "a_recall@1": 0.3, "b_recall@1": 0.6},
            "Skirts": {"queries": 300, "a_recall@1": 0.3, "b_recall@1": 0.35},
        },
    })
    _write(root, "logo_detection_clothes_single.json", {
        "experiment": "logo_detection", "dataset": "logodet3k", "config": {"name": "clothes_single", "model": "yolo11m.pt"},
        "test": {"map50": 0.81, "map50_95": 0.55, "precision": 0.8, "recall": 0.7, "speed_ms": {"inference": 4.2}},
    })
    _write(root, "logo_eval_clothes_single.json", {
        "experiment": "logo_eval", "name": "clothes_single",
        "by_size": {"small": {"map50": 0.4}, "medium": {"map50": 0.8}, "large": {"map50": None}},
        "image_level": {"detection_rate": 0.9, "false_alarm_rate": None},
    })
    _write(root / "examples", "examples.json", [
        {"figure": "a.png", "level": "high", "similarity": 0.93, "top1_correct": True},
        {"figure": "b.png", "level": "low", "similarity": 0.41, "top1_correct": False},
    ])
    (root / "notes.json").write_text("not json")
    return root


def test_load_results_groups_by_experiment(results_dir):
    groups = load_results(results_dir)
    assert len(groups["frozen_baseline"]) == 2
    assert {"finetune", "compare_frozen_finetuned", "logo_detection", "logo_eval", "examples"} <= set(groups)
    assert groups["finetune"][0]["_file"] == "finetune_dinov2_vits14_infonce.json"


def test_retrieval_rows_expected_first_and_synthetic_skipped(results_dir):
    rows = retrieval_rows(load_results(results_dir))
    assert len(rows) == 4                     # synthetic tiny run is left out
    assert rows[0][0] == "DINOv2 ViT-S/14, frozen" and rows[0][1] == 0.25
    assert rows[1][1:] == [None] * 4          # CLIP not run yet
    assert rows[2][1] == 0.45 and rows[3][1] is None


def test_retrieval_rows_extra_runs_appended():
    groups = {"finetune": [{"experiment": "finetune", "backbone": "clip_vit_b32", "loss": "triplet",
                            "metrics": {"recall@1": 0.2}}]}
    rows = retrieval_rows(groups)
    assert len(rows) == 5 and rows[-1][0].startswith("CLIP ViT-B/32 + head") and rows[-1][1] == 0.2


def test_comparison_section_sorted_by_gain(results_dir):
    text = comparison_section(load_results(results_dir))
    assert "fixes 1,200 queries at Recall@1 and breaks 150" in text
    lines = [line for line in text.splitlines() if line.startswith("| ")][1:]
    assert lines[0].startswith("| all | 5000") and lines[1].startswith("| Dresses")
    assert comparison_section({}) is None


def test_detector_tables(results_dir):
    groups = load_results(results_dir)
    det = detector_table(groups)
    assert "| YOLO11s, LogoDet-3K Clothes, per brand | " + " | ".join([MISSING] * 5) + " |" in det
    assert "| YOLO11m, LogoDet-3K Clothes, single class | 0.810 | 0.550 | 0.800 | 0.700 | 4.200 |" in det
    ev = detection_eval_table(groups)
    assert f"| clothes_single | 0.400 | 0.800 | {MISSING} | 0.900 | {MISSING} |" in ev
    assert detection_eval_table({}).count(MISSING) == 5


def test_examples_section(results_dir):
    text = examples_section(load_results(results_dir), "results/examples")
    assert "1 of 2 sampled queries" in text
    assert "![high, cos 0.930, correct](results/examples/a.png)" in text
    assert examples_section({}) is None


def test_results_markdown_placeholder_only_without_real_runs(results_dir):
    assert "to be filled in" in results_markdown({})
    text = results_markdown(load_results(results_dir), plot="results/recall_at_k.png")
    assert "to be filled in" not in text and "![Recall@K](results/recall_at_k.png)" in text


def test_update_readme(tmp_path):
    readme = tmp_path / "README.md"
    readme.write_text(f"## Results\n\n{START_MARKER}\nold\n{END_MARKER}\n\n## Status\n")
    assert update_readme(readme, "new")
    assert f"{START_MARKER}\nnew\n{END_MARKER}" in readme.read_text()
    assert not update_readme(readme, "new")
    readme.write_text("no markers")
    with pytest.raises(ValueError):
        update_readme(readme, "new")


def test_make_report_script(results_dir, tmp_path):
    pytest.importorskip("matplotlib")
    readme = tmp_path / "README.md"
    readme.write_text(f"{START_MARKER}\n{END_MARKER}\n")
    spec = importlib.util.spec_from_file_location("make_report", SCRIPTS / "make_report.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    plot = results_dir / "recall_at_k.png"
    assert module.main(["--results-dir", str(results_dir), "--readme", str(readme), "--plot", str(plot)]) == 0
    text = readme.read_text()
    assert plot.exists() and "![Recall@K](results/recall_at_k.png)" in text
    assert "(results/examples/a.png)" in text


def test_calibration_section():
    run = {
        "experiment": "calibration", "backbone": "dinov2_vits14", "fine_tuned": True, "dataset": "deepfashion_c2s",
        "thresholds": {"high": 0.81, "medium": None},
        "levels": {"test": {"high": {"queries": 10, "share": 0.25, "precision": 0.9},
                            "medium": {"queries": 0, "share": 0.0, "precision": None}}},
    }
    text = calibration_section({"calibration": [run]})
    assert "fine-tuned | high | 0.810 | 0.250 | 0.900 |" in text
    assert f"| medium | {MISSING} | 0.000 | {MISSING} |" in text
    assert text in results_markdown({"calibration": [run]})
    assert calibration_section({"calibration": [{**run, "dataset": "synthetic"}]}) is None
