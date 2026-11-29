import numpy as np

from designsim.data import C2SIndex


def test_layout_and_splits(c2s_root):
    index = C2SIndex(c2s_root)
    assert len(index.pairs) == 20
    assert {p.split for p in index.pairs} == {"train", "test"}
    query, gallery = index.retrieval_sets("test")
    assert len(query) == 10 and len(gallery) == 5
    for path, _ in query + gallery:
        assert (c2s_root / path).exists()
        assert path in index.bboxes


def test_bbox_crop_recovers_garment(c2s_root):
    """With bboxes, a consumer crop is much closer to its shop image than to another item's."""
    index = C2SIndex(c2s_root)
    query, gallery = index.retrieval_sets("test")
    shops = {item: np.asarray(index.load(p).resize((32, 32)), dtype=np.float32) for p, item in gallery}
    correct = 0
    for path, item in query:
        q = np.asarray(index.load(path).resize((32, 32)), dtype=np.float32)
        dists = {k: float(np.abs(q - v).mean()) for k, v in shops.items()}
        correct += min(dists, key=dists.get) == item
    assert correct >= len(query) // 2
