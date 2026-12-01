import torch
from torch import nn

from designsim.model import (
    EmbeddingModel,
    ProjectionHead,
    build_model,
    load_model,
    save_model,
    set_trainable_blocks,
    transformer_blocks,
)


class FakeVit(nn.Module):
    """Mimics the DINOv2 wrapper: ``.model.blocks`` plus a stem."""

    def __init__(self) -> None:
        super().__init__()
        self.model = nn.Module()
        self.model.stem = nn.Linear(4, 8)
        self.model.blocks = nn.ModuleList([nn.Linear(8, 8) for _ in range(4)])
        self.dim = 8

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.model.stem(x)
        for b in self.model.blocks:
            h = b(h)
        return h


def test_head_outputs_unit_vectors():
    head = ProjectionHead(16, out_dim=8, hidden_dim=32)
    out = head(torch.randn(5, 16))
    assert out.shape == (5, 8)
    torch.testing.assert_close(out.norm(dim=1), torch.ones(5))
    assert ProjectionHead(16, 8, hidden_dim=0)(torch.randn(2, 16)).shape == (2, 8)


def test_set_trainable_blocks():
    vit = FakeVit()
    assert len(transformer_blocks(vit)) == 4
    assert set_trainable_blocks(vit, 0) == 0
    n = set_trainable_blocks(vit, 2)
    assert n == 2 * (8 * 8 + 8)
    assert not vit.model.stem.weight.requires_grad
    assert vit.model.blocks[-1].weight.requires_grad and not vit.model.blocks[0].weight.requires_grad
    assert set_trainable_blocks(vit, -1) == sum(p.numel() for p in vit.parameters())


def test_param_groups_skip_frozen_backbone():
    vit = FakeVit()
    set_trainable_blocks(vit, 0)
    model = EmbeddingModel(vit, ProjectionHead(8, 4, 16))
    groups = model.param_groups(lr_head=1e-3, lr_backbone=1e-5)
    assert len(groups) == 1 and groups[0]["lr"] == 1e-3
    set_trainable_blocks(vit, 1)
    groups = model.param_groups(lr_head=1e-3, lr_backbone=1e-5)
    assert [g["lr"] for g in groups] == [1e-3, 1e-5]
    assert sum(p.numel() for p in groups[1]["params"]) == 8 * 8 + 8


def test_build_save_load_roundtrip(tmp_path):
    model = build_model("tiny", out_dim=16, hidden_dim=32, trainable_blocks=-1).eval()
    x = torch.randn(3, 3, 32, 32)
    path = save_model(model, tmp_path / "m.pt", "tiny", {"epoch": 3})
    loaded = load_model(path)
    torch.testing.assert_close(model(x), loaded(x))
    assert torch.load(path, weights_only=False)["epoch"] == 3
