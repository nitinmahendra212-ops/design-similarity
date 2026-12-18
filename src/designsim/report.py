"""README results section built from the JSON files in ``results/``.

Reads whichever result files exist (retrieval baselines and fine-tuning runs,
the frozen vs fine-tuned comparison, threshold calibration, logo detection training and evaluation,
and the example outputs) and renders Markdown tables, with ``–`` for runs that
have not been done yet. ``update_readme`` swaps the text between the
``<!-- results:start -->`` and ``<!-- results:end -->`` markers.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from designsim.compare import BACKBONE_LABELS, run_label

START_MARKER = "<!-- results:start -->"
END_MARKER = "<!-- results:end -->"
MISSING = "–"

# Rows that always appear in the retrieval table, filled in when the run exists.
EXPECTED_RETRIEVAL = (
    ("frozen_baseline", "dinov2_vits14", None),
    ("frozen_baseline", "clip_vit_b32", None),
    ("finetune", "dinov2_vits14", "infonce"),
    ("finetune", "dinov2_vits14", "triplet"),
)
EXPECTED_DETECTORS = (("clothes_brands", "per brand"), ("clothes_single", "single class"))
RETRIEVAL_COLUMNS = ("recall@1", "recall@10", "recall@20", "map@100")


def load_results(results_dir: str | Path) -> dict[str, list[dict[str, Any]]]:
    """Result files grouped by their ``experiment`` field; each dict gets a ``_file`` key."""
    groups: dict[str, list[dict[str, Any]]] = {}
    root = Path(results_dir)
    for path in sorted(root.glob("*.json")):
        try:
            data = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        if isinstance(data, dict) and "experiment" in data:
            data["_file"] = path.name
            groups.setdefault(data["experiment"], []).append(data)
    examples = root / "examples" / "examples.json"
    if examples.exists():
        try:
            groups["examples"] = json.loads(examples.read_text())
        except json.JSONDecodeError:
            pass
    return groups


def fmt(value: Any, digits: int = 3) -> str:
    """Format a table cell; ``None`` becomes the missing marker."""
    if value is None:
        return MISSING
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def table(header: Sequence[str], rows: Sequence[Sequence[Any]], digits: int = 3) -> str:
    """Markdown table; the first cell of each row is a label, the rest go through ``fmt``."""
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for row in rows:
        lines.append("| " + " | ".join([str(row[0])] + [fmt(v, digits) for v in row[1:]]) + " |")
    return "\n".join(lines)


def _real(runs: Sequence[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    return [r for r in runs if r.get("dataset") != "synthetic"]


def retrieval_rows(groups: Mapping[str, Sequence[Mapping[str, Any]]]) -> list[list[Any]]:
    """Expected runs first (blank until done), then any other real-data runs."""
    runs = _real([*groups.get("frozen_baseline", []), *groups.get("finetune", [])])

    def key(r: Mapping[str, Any]) -> tuple[Any, ...]:
        return r.get("experiment"), r.get("backbone"), r.get("loss") if r.get("experiment") == "finetune" else None

    by_key = {key(r): r for r in runs}   # later files win
    rows = []
    for exp in EXPECTED_RETRIEVAL:
        run = by_key.pop(exp, None)
        label = run_label({"experiment": exp[0], "backbone": exp[1], "loss": exp[2]})
        rows.append([label, *((run or {}).get("metrics", {}).get(c) for c in RETRIEVAL_COLUMNS)])
    for run in by_key.values():
        rows.append([run_label(run), *(run.get("metrics", {}).get(c) for c in RETRIEVAL_COLUMNS)])
    return rows


def retrieval_table(groups: Mapping[str, Sequence[Mapping[str, Any]]]) -> str:
    """Retrieval results in the README format."""
    return table(["Model", "Recall@1", "Recall@10", "Recall@20", "mAP@100"], retrieval_rows(groups))


def comparison_section(groups: Mapping[str, Sequence[Mapping[str, Any]]], top: int = 8) -> str | None:
    """Frozen vs fine-tuned on the same queries: overall, per category and query flips."""
    runs = _real(groups.get("compare_frozen_finetuned", []))
    if not runs:
        return None
    r = runs[-1]
    overall = r.get("overall", {})
    k = r.get("flip_k", 1)
    parts = [
        f"Frozen vs fine-tuned {BACKBONE_LABELS.get(r.get('backbone', ''), r.get('backbone', '?'))} on "
        f"{overall.get('queries', 0):,} {r.get('split', 'test')} queries: the fine-tuned model fixes "
        f"{r.get('fixed', 0):,} queries at Recall@{k} and breaks {r.get('broken', 0):,}.",
    ]
    cats = sorted(
        r.get("per_category", {}).items(),
        key=lambda kv: kv[1].get("b_recall@1", 0) - kv[1].get("a_recall@1", 0),
        reverse=True,
    )
    rows = [["all", overall.get("queries"), overall.get("a_recall@1"), overall.get("b_recall@1"),
             overall.get("a_recall@10"), overall.get("b_recall@10")]]
    for name, m in cats[:top]:
        rows.append([name, m.get("queries"), m.get("a_recall@1"), m.get("b_recall@1"),
                     m.get("a_recall@10"), m.get("b_recall@10")])
    header = ["Category", "Queries", "R@1 frozen", "R@1 tuned", "R@10 frozen", "R@10 tuned"]
    parts.append(table(header, rows))
    return "\n\n".join(parts)


def _model_label(run: Mapping[str, Any] | None, default: str = "YOLO11s") -> str:
    weights = Path(str((run or {}).get("config", {}).get("model") or "")).stem
    return "YOLO" + weights[len("yolo"):] if weights.startswith("yolo") else default


def detector_table(groups: Mapping[str, Sequence[Mapping[str, Any]]]) -> str:
    """Detector training runs scored on the test split."""
    runs = {r.get("config", {}).get("name"): r for r in _real(groups.get("logo_detection", []))}
    rows = []
    for name, label in EXPECTED_DETECTORS:
        run = runs.pop(name, None)
        test = (run or {}).get("test") or {}
        model = _model_label(run)
        rows.append([f"{model}, LogoDet-3K Clothes, {label}", test.get("map50"), test.get("map50_95"),
                     test.get("precision"), test.get("recall"), (test.get("speed_ms") or {}).get("inference")])
    for name, run in runs.items():
        test = run.get("test") or {}
        rows.append([str(name), test.get("map50"), test.get("map50_95"), test.get("precision"),
                     test.get("recall"), (test.get("speed_ms") or {}).get("inference")])
    header = ["Logo detector", "mAP@0.5", "mAP@0.5:0.95", "Precision", "Recall", "Inference ms/img"]
    return table(header, rows)


def detection_eval_table(groups: Mapping[str, Sequence[Mapping[str, Any]]]) -> str:
    """AP by logo size and image-level rates from ``eval_logo_detector.py``."""
    runs = groups.get("logo_eval", [])
    rows = []
    for r in runs:
        size = r.get("by_size", {})
        level = r.get("image_level", {})
        rows.append([r.get("name", r["_file"]), *(size.get(s, {}).get("map50") for s in ("small", "medium", "large")),
                     level.get("detection_rate"), level.get("false_alarm_rate")])
    if not rows:
        rows = [["clothes_single", None, None, None, None, None]]
    header = ["Detector, test split", "AP@0.5 small", "AP@0.5 medium", "AP@0.5 large", "Images flagged (with logo)",
              "False alarms (no logo)"]
    return table(header, rows)


def calibration_section(groups: Mapping[str, Sequence[Mapping[str, Any]]]) -> str | None:
    """Calibrated similarity levels and their top-1 precision on the test split."""
    rows = []
    for r in _real(groups.get("calibration", [])):
        name = BACKBONE_LABELS.get(r.get("backbone", ""), r.get("backbone", "?"))
        name += ", fine-tuned" if r.get("fine_tuned") else ", frozen"
        for level, stats in r.get("levels", {}).get("test", {}).items():
            threshold = r.get("thresholds", {}).get(level)
            rows.append([name, level, threshold, stats.get("share"), stats.get("precision")])
    if not rows:
        return None
    header = ["Model", "Level", "Min. cosine", "Share of queries", "Top match correct"]
    return "Similarity levels, thresholds picked on val and scored on test:\n\n" + table(header, rows)


def examples_section(groups: Mapping[str, Any], image_dir: str = "results/examples", limit: int = 6) -> str | None:
    """Example figures with their verdicts, or None when there are none."""
    records = groups.get("examples") or []
    if not records:
        return None
    lines = ["Example outputs (`scripts/make_examples.py`): query with logo boxes, top matches, Grad-CAM for the "
             "top match."]
    correct = [r for r in records if "top1_correct" in r]
    if correct:
        hits = sum(bool(r["top1_correct"]) for r in correct)
        lines.append(f"Top match is the right garment in {hits} of {len(correct)} sampled queries.")
    for r in records[:limit]:
        verdict = f"{r.get('level', '?')}, cos {r.get('similarity', 0):.3f}"
        if "top1_correct" in r:
            verdict += ", correct" if r["top1_correct"] else ", wrong"
        lines.append(f"![{verdict}]({image_dir}/{r['figure']})")
    return "\n\n".join(lines)


def results_markdown(groups: Mapping[str, Any], plot: str | None = None, image_dir: str = "results/examples") -> str:
    """The README results section; ``plot`` is the recall@K figure path relative to the README."""
    parts = ["Consumer-to-shop retrieval, test split (consumer photos as queries, shop photos as gallery):",
             retrieval_table(groups)]
    if plot:
        parts.append(f"![Recall@K]({plot})")
    comparison = comparison_section(groups)
    if comparison:
        parts.append(comparison)
    calibration = calibration_section(groups)
    if calibration:
        parts.append(calibration)
    parts += ["Logo detection, LogoDet-3K Clothes test split:", detector_table(groups),
              "Detection by logo size (relative to the image area) and at image level, at the review threshold:", detection_eval_table(groups)]
    examples = examples_section(groups, image_dir)
    if examples:
        parts.append(examples)
    has_real = any(_real(v) for k, v in groups.items() if k != "examples" and isinstance(v, list))
    if not has_real:
        parts.append("Numbers to be filled in from `results/` after the GPU runs.")
    return "\n\n".join(parts)


def update_readme(readme: str | Path, section: str) -> bool:
    """Replace the marked results block in ``readme``. Returns True if the file changed."""
    path = Path(readme)
    text = path.read_text()
    pattern = re.compile(re.escape(START_MARKER) + r".*?" + re.escape(END_MARKER), re.S)
    if not pattern.search(text):
        raise ValueError(f"{path} has no {START_MARKER} ... {END_MARKER} block")
    new = pattern.sub(lambda _: f"{START_MARKER}\n{section.strip()}\n{END_MARKER}", text, count=1)
    if new == text:
        return False
    path.write_text(new)
    return True
