import numpy as np
import pytest

from designsim.index import GalleryIndex


def _unit(x):
    return (x / np.linalg.norm(x, axis=1, keepdims=True)).astype(np.float32)


@pytest.fixture
def gallery():
    rng = np.random.default_rng(0)
    return _unit(rng.normal(size=(300, 16)))


@pytest.mark.parametrize("kind", ["flat", "hnsw", "ivf"])
def test_self_query_returns_itself(gallery, kind):
    index = GalleryIndex(16, kind=kind, nlist=8)
    ids = [f"id_{i}" for i in range(len(gallery))]
    index.add(gallery, ids)
    res = index.search(gallery[:5], k=3, nprobe=8)
    assert res.indices[:, 0].tolist() == [0, 1, 2, 3, 4]
    assert res.ids[0][0] == "id_0"
    assert np.allclose(res.scores[:, 0], 1.0, atol=1e-4)


def test_k_larger_than_gallery():
    index = GalleryIndex(4)
    index.add(_unit(np.eye(4)[:2]), ["a", "b"])
    res = index.search(np.array([1, 0, 0, 0], np.float32), k=10)
    assert res.ids == [["a", "b"]]


def test_add_validates(gallery):
    index = GalleryIndex(16)
    with pytest.raises(ValueError):
        index.add(gallery[:3], ["a"])
    with pytest.raises(ValueError):
        GalleryIndex(8).add(gallery[:1], ["a"])
    with pytest.raises(ValueError):
        GalleryIndex(16, kind="lsh")


def test_save_load(tmp_path, gallery):
    index = GalleryIndex(16)
    index.add(gallery[:10], [str(i) for i in range(10)], [f"img/{i}.jpg" for i in range(10)])
    index.save(tmp_path / "gallery")
    loaded = GalleryIndex.load(tmp_path / "gallery")
    assert len(loaded) == 10 and loaded.paths[3] == "img/3.jpg"
    assert loaded.search(gallery[3], k=1).ids == [["3"]]


def test_search_empty_index_returns_no_hits():
    res = GalleryIndex(8).search(np.ones((3, 8), np.float32), k=5)
    assert res.ids == [[], [], []]
    assert res.scores.shape == (3, 0) and res.indices.shape == (3, 0)


def test_search_validates_query_dim_and_k(gallery):
    index = GalleryIndex(16)
    index.add(gallery[:4], list("abcd"))
    with pytest.raises(ValueError, match="query dim"):
        index.search(gallery[:1, :8])
    with pytest.raises(ValueError, match="k must be"):
        index.search(gallery[:1], k=0)
