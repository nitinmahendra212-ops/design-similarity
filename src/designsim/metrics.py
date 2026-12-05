"""Retrieval metrics for consumer-to-shop search.

A query is a consumer photo; a gallery image is relevant when it shows the same
item id. ``Recall@K`` is the DeepFashion definition (top-K accuracy): a query
counts as a hit if any relevant image is in its top K. ``mAP@K`` averages
precision at each relevant position within the top K, normalised by
``min(#relevant, K)``; the full-ranking mAP is ``map_k=len(gallery)``, which is
rarely worth the memory on the full gallery.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence

import numpy as np

from designsim.index import GalleryIndex


def recall_at_k(ranked: Sequence[Sequence[str]], query_ids: Sequence[str], k: int) -> float:
    """Share of queries whose item appears in the top k of its ranked list."""
    if not query_ids:
        return 0.0
    hits = [q in list(r[:k]) for r, q in zip(ranked, query_ids, strict=True)]
    return float(np.mean(hits))


def average_precision(ranked: Sequence[str], target: str, n_relevant: int, k: int | None = None) -> float:
    """Average precision for one query given the number of relevant gallery images."""
    top = ranked if k is None else ranked[:k]
    denom = n_relevant if k is None else min(n_relevant, k)
    if denom <= 0:
        return 0.0
    hits = 0
    score = 0.0
    for i, r in enumerate(top):
        if r == target:
            hits += 1
            score += hits / (i + 1)
    return score / denom


def mean_average_precision(
    ranked: Sequence[Sequence[str]],
    query_ids: Sequence[str],
    gallery_ids: Sequence[str],
    k: int | None = None,
) -> float:
    """mAP over queries that have at least one relevant gallery image."""
    counts = Counter(gallery_ids)
    aps = [average_precision(r, q, counts[q], k) for r, q in zip(ranked, query_ids, strict=True) if counts[q] > 0]
    return float(np.mean(aps)) if aps else 0.0


def evaluate_retrieval(
    query_vectors: np.ndarray,
    query_ids: Sequence[str],
    gallery_vectors: np.ndarray,
    gallery_ids: Sequence[str],
    ks: Sequence[int] = (1, 5, 10, 20, 50),
    map_k: int = 100,
    batch_size: int = 2048,
) -> dict[str, float]:
    """Build an exact index over the gallery and report Recall@K and mAP@map_k."""
    index = GalleryIndex(gallery_vectors.shape[1])
    index.add(gallery_vectors, list(gallery_ids))
    depth = max(max(ks), map_k)
    ranked: list[list[str]] = []
    for start in range(0, len(query_ids), batch_size):
        ranked.extend(index.search(query_vectors[start : start + batch_size], k=depth).ids)

    qids = list(query_ids)
    covered = set(gallery_ids)
    out: dict[str, float] = {f"recall@{k}": recall_at_k(ranked, qids, k) for k in ks}
    out[f"map@{map_k}"] = mean_average_precision(ranked, qids, list(gallery_ids), k=map_k)
    out["queries"] = float(len(qids))
    out["gallery"] = float(len(gallery_ids))
    out["queries_with_match"] = float(sum(q in covered for q in qids))
    return out
