"""FAISS gallery index over L2-normalised embeddings.

``flat`` (exact inner product) is the default: the DeepFashion shop gallery is
~22k images, which exact search handles in milliseconds. ``ivf`` and ``hnsw``
are there for larger catalogues.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import faiss
import numpy as np


@dataclass
class SearchResult:
    """Top-k gallery hits for a batch of queries."""

    scores: np.ndarray  # (Q, k) cosine similarities
    indices: np.ndarray  # (Q, k) gallery row indices, -1 where fewer than k results
    ids: list[list[str]]  # item ids per query


class GalleryIndex:
    """FAISS inner-product index over L2-normalised embeddings, with item ids and paths per row."""

    def __init__(self, dim: int, kind: str = "flat", nlist: int = 256, hnsw_m: int = 32) -> None:
        self.dim = dim
        self.kind = kind
        if kind == "flat":
            self.index: faiss.Index = faiss.IndexFlatIP(dim)
        elif kind == "ivf":
            quantizer = faiss.IndexFlatIP(dim)
            self.index = faiss.IndexIVFFlat(quantizer, dim, nlist, faiss.METRIC_INNER_PRODUCT)
        elif kind == "hnsw":
            self.index = faiss.IndexHNSWFlat(dim, hnsw_m, faiss.METRIC_INNER_PRODUCT)
        else:
            raise ValueError(f"unknown index kind {kind!r}")
        self.ids: list[str] = []
        self.paths: list[str] = []

    def __len__(self) -> int:
        return int(self.index.ntotal)

    @staticmethod
    def _prep(x: np.ndarray) -> np.ndarray:
        x = np.ascontiguousarray(x, dtype=np.float32)
        if x.ndim == 1:
            x = x[None, :]
        return x

    def add(self, vectors: np.ndarray, ids: list[str], paths: list[str] | None = None) -> None:
        x = self._prep(vectors)
        if x.shape[0] != len(ids):
            raise ValueError("vectors and ids have different lengths")
        if x.shape[1] != self.dim:
            raise ValueError(f"expected dim {self.dim}, got {x.shape[1]}")
        if not self.index.is_trained:
            nlist = getattr(self.index, "nlist", 1)
            if x.shape[0] < nlist:
                raise ValueError(f"need at least {nlist} vectors to train an IVF index")
            self.index.train(x)
        self.index.add(x)
        self.ids.extend(ids)
        self.paths.extend(paths if paths is not None else [""] * len(ids))

    def search(self, queries: np.ndarray, k: int = 20, nprobe: int = 16) -> SearchResult:
        q = self._prep(queries)
        if q.shape[1] != self.dim:
            raise ValueError(f"expected query dim {self.dim}, got {q.shape[1]}")
        if len(self) == 0:
            n = q.shape[0]
            return SearchResult(
                scores=np.empty((n, 0), np.float32), indices=np.empty((n, 0), np.int64), ids=[[] for _ in range(n)]
            )
        if self.kind == "ivf":
            self.index.nprobe = nprobe
        if k < 1:
            raise ValueError("k must be at least 1")
        k_eff = min(k, len(self))
        scores, idx = self.index.search(q, k_eff)
        ids = [[self.ids[j] for j in row if j >= 0] for row in idx]
        return SearchResult(scores=scores, indices=idx, ids=ids)

    def save(self, path: Path | str) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(p.with_suffix(".index")))
        meta = {"dim": self.dim, "kind": self.kind, "ids": self.ids, "paths": self.paths}
        p.with_suffix(".json").write_text(json.dumps(meta))

    @classmethod
    def load(cls, path: Path | str) -> GalleryIndex:
        p = Path(path)
        meta = json.loads(p.with_suffix(".json").read_text())
        obj = cls.__new__(cls)
        obj.dim = meta["dim"]
        obj.kind = meta["kind"]
        obj.index = faiss.read_index(str(p.with_suffix(".index")))
        obj.ids = meta["ids"]
        obj.paths = meta["paths"]
        return obj
