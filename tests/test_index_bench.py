import json
import sys
from pathlib import Path

import numpy as np
import pytest

from designsim.index_bench import benchmark_indexes, neighbour_recall

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import bench_index  # noqa: E402


def test_neighbour_recall():
    exact = np.array([[0, 1, 2], [3, 4, 5]])
    approx = np.array([[2, 1, 9], [3, 4, 5]])
    assert neighbour_recall(approx, exact) == pytest.approx((2 / 3 + 1) / 2)
    # -1 padding from FAISS is ignored
    assert neighbour_recall(np.array([[0, -1]]), np.array([[0, -1]])) == 1.0
    with pytest.raises(ValueError):
        neighbour_recall(exact[:1], exact)


def test_benchmark_flat_first_and_exhaustive_ivf_is_exact():
    gallery = bench_index.synthetic_gallery(400, 16, n_clusters=8, seed=0)
    queries = gallery[:20]
    configs = [("ivf", {"nlist": 8, "nprobe": 8}), ("hnsw", {"hnsw_m": 16, "ef_search": 64}), ("flat", {})]
    res = benchmark_indexes(gallery, queries, configs, k=5)
    assert [r.kind for r in res] == ["flat", "ivf", "hnsw"]
    assert res[0].recall_vs_exact == 1.0
    assert res[1].recall_vs_exact == pytest.approx(1.0)  # probing every list is exhaustive
    assert 0.0 <= res[2].recall_vs_exact <= 1.0
    assert all(r.query_ms >= 0 and r.build_s >= 0 for r in res)


def test_nlist_capped_on_small_gallery():
    gallery = bench_index.synthetic_gallery(20, 8, n_clusters=4, seed=1)
    res = benchmark_indexes(gallery, gallery[:3], [("ivf", {"nlist": 256, "nprobe": 256})], k=3)
    assert res[1].recall_vs_exact == pytest.approx(1.0)


def test_script_writes_summary(tmp_path):
    out = tmp_path / "bench.json"
    assert bench_index.main(["--synthetic", "--n-gallery", "600", "--dim", "16", "--n-queries", "30", "--out", str(out)]) == 0
    summary = json.loads(out.read_text())
    assert summary["gallery"] == 600 and summary["queries"] == 30
    assert summary["results"][0]["kind"] == "flat" and len(summary["results"]) == 7
