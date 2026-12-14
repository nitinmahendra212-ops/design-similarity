"""Compare exact and approximate FAISS indexes on a gallery's embeddings.

    python scripts/bench_index.py --gallery models/gallery            # gallery from build_gallery.py
    python scripts/bench_index.py --synthetic --n-gallery 50000       # clustered random vectors

Queries are gallery vectors with a little Gaussian noise (a stand-in for a new
photo of a known design). Reports recall of the exact top-k, build time and
per-query latency for flat, IVF and HNSW, and writes ``results/index_bench.json``.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import faiss  # noqa: E402
import numpy as np  # noqa: E402

from designsim.index import GalleryIndex  # noqa: E402
from designsim.index_bench import DEFAULT_CONFIGS, benchmark_indexes  # noqa: E402


def _unit(x: np.ndarray) -> np.ndarray:
    return (x / np.linalg.norm(x, axis=1, keepdims=True)).astype(np.float32)


def synthetic_gallery(n: int, dim: int, n_clusters: int, seed: int) -> np.ndarray:
    """Clustered unit vectors, closer to real embedding structure than uniform noise."""
    rng = np.random.default_rng(seed)
    centres = rng.normal(size=(n_clusters, dim))
    return _unit(centres[rng.integers(0, n_clusters, n)] + 0.35 * rng.normal(size=(n, dim)))


def load_gallery_vectors(path: str) -> np.ndarray:
    index = GalleryIndex.load(path)
    if index.kind != "flat":
        raise SystemExit("--gallery must be a flat index (build_gallery.py --kind flat)")
    return index.index.reconstruct_n(0, len(index))


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--gallery", help="saved flat GalleryIndex path (without suffix)")
    src.add_argument("--synthetic", action="store_true")
    p.add_argument("--n-gallery", type=int, default=50_000)
    p.add_argument("--dim", type=int, default=384)
    p.add_argument("--n-queries", type=int, default=1000)
    p.add_argument("--noise", type=float, default=0.05)
    p.add_argument("--k", type=int, default=10)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="results/index_bench.json")
    args = p.parse_args(argv)

    start = time.perf_counter()
    if args.synthetic:
        gallery = synthetic_gallery(args.n_gallery, args.dim, n_clusters=max(8, args.n_gallery // 50), seed=args.seed)
    else:
        gallery = load_gallery_vectors(args.gallery)
    rng = np.random.default_rng(args.seed + 1)
    picks = rng.choice(len(gallery), size=min(args.n_queries, len(gallery)), replace=False)
    queries = _unit(gallery[picks] + args.noise * rng.normal(size=(len(picks), gallery.shape[1])))

    results = benchmark_indexes(gallery, queries, DEFAULT_CONFIGS, k=args.k)
    for r in results:
        params = " ".join(f"{k}={v}" for k, v in r.params.items())
        print(f"{r.kind:5s} {params:28s} recall@{args.k}={r.recall_vs_exact:.3f}  build={r.build_s:.2f}s  query={r.query_ms:.3f}ms")

    summary = {
        "source": "synthetic" if args.synthetic else args.gallery,
        "gallery": len(gallery),
        "dim": int(gallery.shape[1]),
        "queries": len(queries),
        "k": args.k,
        "noise": args.noise,
        "results": [r.to_dict() for r in results],
        "run_time_s": round(time.perf_counter() - start, 1),
        "hardware": {
            "platform": platform.platform(),
            "python": platform.python_version(),
            "cpus": os.cpu_count(),
            "faiss_threads": faiss.omp_get_max_threads(),
        },
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2))
    print(f"-> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
