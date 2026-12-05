"""Example outputs of the design check for the README.

For a handful of query photos this saves one figure each (the photo with logo
boxes, the top gallery matches with their similarity, and the Grad-CAM pair
for the top match) plus a JSON with the check results. When the query comes
from the consumer-to-shop split its true item id is known, so the figure and
the JSON also say whether the top match is the right garment.
"""

from __future__ import annotations

import json
import random
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image

from designsim.check import DesignChecker
from designsim.demo import DemoOutput, run_check


@dataclass
class ExampleQuery:
    """A photo to run the check on; ``item_id`` is the true item when known."""

    path: Path
    item_id: str | None = None
    name: str | None = None

    @property
    def stem(self) -> str:
        return self.name or self.path.stem


def sample_queries(
    query: Sequence[tuple[str, str]], root: str | Path, n: int = 6, seed: int = 0
) -> list[ExampleQuery]:
    """Pick ``n`` consumer photos from different items of a retrieval split, reproducibly."""
    by_item: dict[str, str] = {}
    for rel, item in query:
        by_item.setdefault(item, rel)
    items = sorted(by_item)
    random.Random(seed).shuffle(items)
    out = []
    for item in items[:n]:
        rel = by_item[item]
        name = f"{item}_{Path(rel).stem}"
        out.append(ExampleQuery(Path(root) / rel, item, name))
    return out


def example_record(query: ExampleQuery, output: DemoOutput) -> dict[str, Any]:
    """JSON-friendly summary of one example, with the rank of the true item when it is known."""
    record: dict[str, Any] = {"query": str(query.path), **output.summary}
    item_ids = [m["item_id"] for m in output.summary.get("matches", [])]
    if query.item_id is not None:
        record["true_item"] = query.item_id
        record["top1_correct"] = bool(item_ids) and item_ids[0] == query.item_id
        record["rank_of_true_item"] = item_ids.index(query.item_id) + 1 if query.item_id in item_ids else None
    return record


def save_example_figure(output: DemoOutput, path: str | Path, title: str, n_matches: int = 4) -> Path:
    """Photo with logo boxes, top matches, and the Grad-CAM pair for the top match on a second row."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cols = 1 + max(1, min(n_matches, len(output.matches)))
    rows = 2 if output.explanation is not None else 1
    fig, axes = plt.subplots(rows, cols, figsize=(2.6 * cols, 2.8 * rows), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    axes[0, 0].imshow(output.annotated)
    axes[0, 0].set_title("query", fontsize=9)
    for ax, (thumb, caption) in zip(axes[0, 1:], output.matches[:n_matches], strict=False):
        ax.imshow(thumb)
        ax.set_title(caption, fontsize=8)
    if output.explanation is not None:
        span = fig.add_subplot(rows, 1, 2)
        span.imshow(output.explanation)
        span.set_title("Grad-CAM, query and top match", fontsize=9)
        span.axis("off")
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=110)
    plt.close(fig)
    return out


def make_examples(
    checker: DesignChecker,
    queries: Sequence[ExampleQuery],
    out_dir: str | Path,
    image_root: str | Path | None = None,
    explain: bool = True,
    method: str = "gradcam",
) -> list[dict[str, Any]]:
    """Run the check on every query, save ``<stem>.png`` per query and ``examples.json`` in ``out_dir``."""
    out = Path(out_dir)
    records = []
    for q in queries:
        image = Image.open(q.path).convert("RGB")
        output = run_check(image, checker, image_root, explain=explain, method=method)
        record = example_record(q, output)
        title = f"{output.summary['verdict']} (top cos {output.summary['similarity']:.3f})"
        if q.item_id is not None:
            title += ", top match correct" if record["top1_correct"] else ", top match wrong"
        record["figure"] = save_example_figure(output, out / f"{q.stem}.png", title).name
        records.append(record)
    out.mkdir(parents=True, exist_ok=True)
    (out / "examples.json").write_text(json.dumps(records, indent=2) + "\n")
    return records
