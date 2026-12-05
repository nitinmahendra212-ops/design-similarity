"""Compare retrieval runs: summary tables from result files, and per-query
comparisons between two embedding models on the same queries.

Aggregate Recall@K hides where a fine-tuned model helps. The per-query view
records the rank of the first correct shop image for each consumer photo, then
breaks recall down by garment category and counts queries that one model gets
right and the other misses.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from designsim.index import GalleryIndex

BACKBONE_LABELS = {
    "dinov2_vits14": "DINOv2 ViT-S/14",
    "dinov2_vitb14": "DINOv2 ViT-B/14",
    "clip_vit_b32": "CLIP ViT-B/32",
    "clip_vit_b16": "CLIP ViT-B/16",
    "tiny": "Tiny CNN",
}


def load_results(paths: Iterable[Path | str]) -> list[dict[str, Any]]:
    """Read result JSONs written by the eval and training scripts, skipping other experiments."""
    out = []
    for p in sorted(Path(x) for x in paths):
        data = json.loads(Path(p).read_text())
        if data.get("experiment") in ("frozen_baseline", "finetune"):
            data["_file"] = Path(p).name
            out.append(data)
    return out


def run_label(result: Mapping[str, Any]) -> str:
    """Human-readable model name for a result file, as used in the README tables."""
    backbone = BACKBONE_LABELS.get(result.get("backbone", ""), result.get("backbone", "?"))
    if result.get("experiment") == "finetune":
        return f"{backbone} + head, fine-tuned ({result.get('loss', '?')})"
    return f"{backbone}, frozen"


def results_table(results: Sequence[Mapping[str, Any]], ks: Sequence[int] = (1, 10, 20), map_k: int = 100) -> str:
    """Markdown table in the README's format, best value per column in bold."""
    cols = [f"recall@{k}" for k in ks] + [f"map@{map_k}"]
    header = "| Model | " + " | ".join(c.replace("recall", "Recall").replace("map", "mAP") for c in cols) + " |"
    lines = [header, "|---" * (len(cols) + 1) + "|"]
    best = {c: max((r["metrics"].get(c, float("nan")) for r in results), default=float("nan")) for c in cols}
    for r in results:
        cells = []
        for c in cols:
            v = r["metrics"].get(c)
            if v is None:
                cells.append("–")
            else:
                cells.append(f"**{v:.3f}**" if np.isclose(v, best[c]) and len(results) > 1 else f"{v:.3f}")
        lines.append(f"| {run_label(r)} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def plot_recall_curves(results: Sequence[Mapping[str, Any]], path: Path | str) -> Path:
    """Recall@K against K (log scale) for each retrieval result; returns the saved path."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 4))
    for r in results:
        ks = sorted(int(k.split("@")[1]) for k in r["metrics"] if k.startswith("recall@"))
        ax.plot(ks, [r["metrics"][f"recall@{k}"] for k in ks], marker="o", label=run_label(r))
    ax.set_xscale("log")
    ax.set_xlabel("K")
    ax.set_ylabel("Recall@K")
    ax.set_ylim(0, 1)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    ax.set_title("Consumer-to-shop retrieval")
    fig.tight_layout()
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=120)
    plt.close(fig)
    return out


def category_of(path: str) -> str:
    """``img/CLOTHING/Blouse/id_.../x.jpg`` -> ``Blouse``; unknown layouts give ``other``."""
    parts = Path(path).parts
    for i, part in enumerate(parts):
        if part.startswith("id_") and i > 0:
            return parts[i - 1]
    return "other"


def first_hit_ranks(
    query_vectors: np.ndarray,
    query_ids: Sequence[str],
    gallery_vectors: np.ndarray,
    gallery_ids: Sequence[str],
    depth: int = 50,
    batch_size: int = 2048,
) -> np.ndarray:
    """1-based rank of the first gallery image with the query's item id; 0 if not in the top ``depth``."""
    index = GalleryIndex(gallery_vectors.shape[1])
    index.add(gallery_vectors, list(gallery_ids))
    ranks = np.zeros(len(query_ids), dtype=np.int32)
    for start in range(0, len(query_ids), batch_size):
        found = index.search(query_vectors[start : start + batch_size], k=min(depth, len(gallery_ids))).ids
        for j, row in enumerate(found):
            target = query_ids[start + j]
            for pos, gid in enumerate(row):
                if gid == target:
                    ranks[start + j] = pos + 1
                    break
    return ranks


def _hit(ranks: np.ndarray, k: int) -> np.ndarray:
    return (ranks > 0) & (ranks <= k)


def compare_rankings(
    ranks_a: np.ndarray,
    ranks_b: np.ndarray,
    categories: Sequence[str],
    ks: Sequence[int] = (1, 10),
    min_queries: int = 1,
) -> dict[str, Any]:
    """Recall@K of model A and B overall and per category, plus queries fixed or broken by B at the first K."""
    if not (len(ranks_a) == len(ranks_b) == len(categories)):
        raise ValueError("ranks and categories must have the same length")
    cats = np.asarray(categories)
    k0 = ks[0]
    hit_a, hit_b = _hit(ranks_a, k0), _hit(ranks_b, k0)

    def recalls(mask: np.ndarray) -> dict[str, float]:
        out: dict[str, float] = {"queries": int(mask.sum())}
        for k in ks:
            out[f"a_recall@{k}"] = round(float(_hit(ranks_a[mask], k).mean()), 4) if mask.any() else 0.0
            out[f"b_recall@{k}"] = round(float(_hit(ranks_b[mask], k).mean()), 4) if mask.any() else 0.0
        return out

    per_cat = {}
    for c in sorted(set(cats.tolist())):
        mask = cats == c
        if mask.sum() >= min_queries:
            per_cat[c] = recalls(mask)
    return {
        "overall": recalls(np.ones(len(cats), dtype=bool)),
        "fixed": int((~hit_a & hit_b).sum()),
        "broken": int((hit_a & ~hit_b).sum()),
        "both_hit": int((hit_a & hit_b).sum()),
        "both_miss": int((~hit_a & ~hit_b).sum()),
        "flip_k": k0,
        "per_category": per_cat,
    }
