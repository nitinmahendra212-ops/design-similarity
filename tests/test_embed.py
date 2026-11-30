import numpy as np
import pytest
import torch

from designsim.augment import eval_transform
from designsim.data import C2SIndex, ImageListDataset
from designsim.embed import build_backbone, embed_batches, embed_dataset


def test_tiny_backbone_shapes():
    model = build_backbone("tiny")
    out = model(torch.randn(2, 3, 64, 64))
    assert out.shape == (2, model.dim)


def test_unknown_backbone():
    with pytest.raises(ValueError):
        build_backbone("resnet9000")


def test_embed_batches_normalised():
    torch.manual_seed(0)
    model = build_backbone("tiny")
    batches = [(torch.randn(3, 3, 32, 32), ["a", "b", "c"]), (torch.randn(2, 3, 32, 32), ["d", "e"])]
    emb = embed_batches(model, batches, device="cpu")
    assert emb.vectors.shape == (5, model.dim)
    assert emb.vectors.dtype == np.float32
    assert np.allclose(np.linalg.norm(emb.vectors, axis=1), 1.0, atol=1e-5)
    assert emb.ids == ["a", "b", "c", "d", "e"]


def test_embed_empty():
    emb = embed_batches(build_backbone("tiny"), [], device="cpu")
    assert emb.vectors.shape == (0, 64)


def test_embed_dataset_keeps_paths(c2s_root):
    index = C2SIndex(c2s_root)
    query, _ = index.retrieval_sets("test")
    ds = ImageListDataset(index, query, eval_transform(64))
    emb = embed_dataset(build_backbone("tiny"), ds, batch_size=4, device="cpu")
    assert len(emb.ids) == len(query)
    assert emb.paths == [p for p, _ in query]
