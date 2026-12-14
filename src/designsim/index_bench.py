"""Speed/accuracy trade-off of the FAISS index types.

The exact ``flat`` index is the reference: for each approximate index we report
how many of the exact top-k neighbours it recovers (``recall@k`` vs exact),
build time and mean query latency. Useful when deciding whether a catalogue is
big enough to justify IVF or HNSW over brute force.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass

import numpy as np

from designsim.index import GalleryIndex


@dataclass
class IndexBenchResult:
    """One index configuration's build cost, query latency and agreement with exact search."""

    kind: str
    params: dict[str, int]
    build_s: float
    query_ms: float
    recall_vs_exact: float

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def neighbour_recall(approx: np.ndarray, exact: np.ndarray) -> float:
    """Mean fraction of each row of ``exact`` neighbour indices found in the matching row of ``approx``."""
    if approx.shape[0] != exact.shape[0]:
        raise ValueError("approx and exact have different numbers of queries")
    if exact.size == 0:
        return 0.0
    hits = [len(set(a[a >= 0].tolist()) & set(e[e >= 0].tolist())) / max(1, int((e >= 0).sum())) for a, e in zip(approx, exact, strict=True)]
    return float(np.mean(hits))


def _run(
    kind: str, params: dict[str, int], gallery: np.ndarray, queries: np.ndarray, k: int, batch_size: int
) -> tuple[np.ndarray, float, float]:
    index_kw = {key: v for key, v in params.items() if key in ("nlist", "hnsw_m")}
    if "nlist" in index_kw:
        index_kw["nlist"] = min(index_kw["nlist"], len(gallery))  # IVF needs at least nlist training vectors
    index = GalleryIndex(gallery.shape[1], kind=kind, **index_kw)
    t0 = time.perf_counter()
    index.add(gallery, [str(i) for i in range(len(gallery))])
    build_s = time.perf_counter() - t0

    nprobe = params.get("nprobe", 16)
    if kind == "hnsw" and "ef_search" in params:
        index.index.hnsw.efSearch = params["ef_search"]
    rows = []
    t0 = time.perf_counter()
    for start in range(0, len(queries), batch_size):
        rows.append(index.search(queries[start : start + batch_size], k=k, nprobe=nprobe).indices)
    query_ms = 1000 * (time.perf_counter() - t0) / max(1, len(queries))
    return np.concatenate(rows), build_s, query_ms


def benchmark_indexes(
    gallery: np.ndarray,
    queries: np.ndarray,
    configs: Sequence[tuple[str, dict[str, int]]],
    k: int = 10,
    batch_size: int = 256,
) -> list[IndexBenchResult]:
    """Time each ``(kind, params)`` config and compare its top-k against exact search.

    ``params`` may hold ``nlist``/``hnsw_m`` (index construction), ``nprobe``
    (IVF) and ``ef_search`` (HNSW). The exact ``flat`` run is always first.
    """
    gallery = np.ascontiguousarray(gallery, dtype=np.float32)
    queries = np.ascontiguousarray(queries, dtype=np.float32)
    k = min(k, len(gallery))
    exact, build_s, query_ms = _run("flat", {}, gallery, queries, k, batch_size)
    results = [IndexBenchResult("flat", {}, build_s, query_ms, 1.0)]
    for kind, params in configs:
        if kind == "flat":
            continue
        found, build_s, query_ms = _run(kind, dict(params), gallery, queries, k, batch_size)
        results.append(IndexBenchResult(kind, dict(params), build_s, query_ms, neighbour_recall(found, exact)))
    return results


DEFAULT_CONFIGS: list[tuple[str, dict[str, int]]] = [
    ("ivf", {"nlist": 256, "nprobe": 4}),
    ("ivf", {"nlist": 256, "nprobe": 16}),
    ("ivf", {"nlist": 256, "nprobe": 64}),
    ("hnsw", {"hnsw_m": 32, "ef_search": 16}),
    ("hnsw", {"hnsw_m": 32, "ef_search": 64}),
    ("hnsw", {"hnsw_m": 32, "ef_search": 256}),
]
