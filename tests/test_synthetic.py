import numpy as np
import pytest

from designsim.data import C2SIndex
from designsim.synthetic import make_synthetic_c2s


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


def test_val_fraction(tmp_path):
    index = C2SIndex(make_synthetic_c2s(tmp_path, n_items=8, test_fraction=0.25, val_fraction=0.5))
    assert [len({p.item_id for p in index.split(s)}) for s in ("train", "val", "test")] == [2, 4, 2]
    with pytest.raises(ValueError):
        make_synthetic_c2s(tmp_path / "bad", n_items=4, test_fraction=0.75, val_fraction=0.5)
