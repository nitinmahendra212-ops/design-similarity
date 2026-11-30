import numpy as np

from designsim.metrics import average_precision, evaluate_retrieval, mean_average_precision, recall_at_k


def test_recall_at_k():
    ranked = [["a", "b", "c"], ["x", "y", "b"], ["c", "a", "b"]]
    queries = ["b", "b", "z"]
    assert recall_at_k(ranked, queries, 1) == 0.0
    assert recall_at_k(ranked, queries, 2) == 1 / 3
    assert recall_at_k(ranked, queries, 3) == 2 / 3
    assert recall_at_k([], [], 5) == 0.0


def test_average_precision():
    # relevant at positions 1 and 3 out of 2 relevant: (1/1 + 2/3) / 2
    assert abs(average_precision(["a", "x", "a"], "a", 2) - (1 + 2 / 3) / 2) < 1e-9
    # truncated at k=1: only the first hit counts, normalised by min(2, 1)
    assert average_precision(["a", "x", "a"], "a", 2, k=1) == 1.0
    assert average_precision(["x"], "a", 0) == 0.0


def test_map_skips_queries_without_relevant_items():
    ranked = [["a", "b"], ["b", "a"]]
    assert mean_average_precision(ranked, ["a", "zzz"], ["a", "b"]) == 1.0


def test_evaluate_retrieval_perfect_and_random():
    rng = np.random.default_rng(0)
    g = rng.normal(size=(50, 8)).astype(np.float32)
    g /= np.linalg.norm(g, axis=1, keepdims=True)
    ids = [str(i) for i in range(50)]
    perfect = evaluate_retrieval(g, ids, g, ids, ks=(1, 5), map_k=10)
    assert perfect["recall@1"] == 1.0 and perfect["map@10"] == 1.0

    q = rng.normal(size=(50, 8)).astype(np.float32)
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    noisy = evaluate_retrieval(q, ids, g, ids, ks=(1, 5), map_k=10)
    assert noisy["recall@1"] < perfect["recall@1"]
    assert noisy["recall@1"] <= noisy["recall@5"]
    assert noisy["queries_with_match"] == 50
