"""Calibrate the similarity levels used by ``check_design`` on labelled queries.

The top-1 similarity of each query is paired with whether that hit is the same
item, and the ``high`` / ``medium`` cut-offs are the lowest scores that keep a
target precision.

On the benchmark every query has its item in the gallery. Real reference photos
often do not, and then the best match is wrong however similar it looks.
``absent_share`` simulates this by removing the items of a random share of the
queries from the gallery before searching, which pushes the thresholds up.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np

from designsim.check import similarity_level, threshold_for_precision
from designsim.embed import Embeddings
from designsim.index import GalleryIndex

LEVELS = ("high", "medium", "low")


def top1_matches(
    query: Embeddings, gallery: Embeddings, absent_share: float = 0.0, seed: int = 0
) -> tuple[np.ndarray, np.ndarray]:
    """Top-1 similarity per query and whether that hit shows the same item."""
    if not 0.0 <= absent_share < 1.0:
        raise ValueError("absent_share must be in [0, 1)")
    items = sorted(set(query.ids))
    n_absent = round(absent_share * len(items))
    absent = {items[i] for i in np.random.default_rng(seed).permutation(len(items))[:n_absent]}
    keep = [i for i, item in enumerate(gallery.ids) if item not in absent]
    if not query.ids or not keep:
        return np.zeros(0, dtype=np.float32), np.zeros(0, dtype=bool)
    index = GalleryIndex(gallery.vectors.shape[1])
    index.add(gallery.vectors[keep], [gallery.ids[i] for i in keep])
    res = index.search(query.vectors, k=1)
    is_match = np.array([ids[0] == q for ids, q in zip(res.ids, query.ids, strict=True)], dtype=bool)
    return res.scores[:, 0], is_match


def pick_thresholds(
    scores: Sequence[float],
    is_match: Sequence[bool],
    high_precision: float = 0.9,
    medium_precision: float = 0.6,
    min_support: int = 20,
) -> dict[str, float | None]:
    """Score cut-offs for the two levels; None when the target precision is never reached."""
    if high_precision < medium_precision:
        raise ValueError("high_precision must be >= medium_precision")
    return {
        "high": threshold_for_precision(scores, is_match, high_precision, min_support),
        "medium": threshold_for_precision(scores, is_match, medium_precision, min_support),
    }


def level_stats(
    scores: Sequence[float], is_match: Sequence[bool], thresholds: Mapping[str, float | None]
) -> dict[str, dict[str, float | int | None]]:
    """Queries, share of all queries and top-1 precision within each level."""
    high, medium = (np.inf if thresholds[k] is None else thresholds[k] for k in ("high", "medium"))
    levels = np.array([similarity_level(s, high, medium) for s in scores], dtype=object)
    y = np.asarray(is_match, dtype=bool)
    out: dict[str, dict[str, float | int | None]] = {}
    for level in LEVELS:
        mask = levels == level
        n = int(mask.sum())
        out[level] = {
            "queries": n,
            "share": n / len(y) if len(y) else 0.0,
            "precision": float(y[mask].mean()) if n else None,
        }
    return out
