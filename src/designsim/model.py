"""Backbone + projection head used for metric learning.

The backbone (DINOv2 / CLIP / tiny) produces a generic image feature; the head
maps it to a smaller embedding trained so that a customer photo lands next to
the shop photo of the same item. Typical setup: freeze the backbone for the
first epoch so the randomly initialised head does not wreck pretrained
features, then unfreeze the last few transformer blocks with a lower learning
rate.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from designsim.embed import build_backbone


class ProjectionHead(nn.Module):
    """``Linear -> BatchNorm -> GELU -> Linear``, output L2-normalised.

    With ``hidden_dim=0`` it is a single linear layer.
    """

    def __init__(self, in_dim: int, out_dim: int = 256, hidden_dim: int = 1024, dropout: float = 0.0) -> None:
        super().__init__()
        if hidden_dim > 0:
            self.net: nn.Module = nn.Sequential(
                nn.Linear(in_dim, hidden_dim),
                nn.BatchNorm1d(hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, out_dim),
            )
        else:
            self.net = nn.Linear(in_dim, out_dim)
        self.in_dim = in_dim
        self.out_dim = out_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.net(x), dim=-1)


def transformer_blocks(backbone: nn.Module) -> list[nn.Module]:
    """The backbone's sequential blocks, last one last. Falls back to top-level children."""
    inner = getattr(backbone, "model", backbone)
    for path in ("blocks", "visual.transformer.resblocks", "features"):
        obj: Any = inner
        try:
            for attr in path.split("."):
                obj = getattr(obj, attr)
        except AttributeError:
            continue
        if isinstance(obj, (nn.ModuleList, nn.Sequential)):
            return list(obj)
    return list(inner.children())


def set_trainable_blocks(backbone: nn.Module, n_last: int) -> int:
    """Freeze the backbone except its last ``n_last`` blocks (-1 = train everything).

    Returns the number of trainable backbone parameters.
    """
    for p in backbone.parameters():
        p.requires_grad = n_last < 0
    if n_last > 0:
        for block in transformer_blocks(backbone)[-n_last:]:
            for p in block.parameters():
                p.requires_grad = True
    return sum(p.numel() for p in backbone.parameters() if p.requires_grad)


class EmbeddingModel(nn.Module):
    """Backbone followed by a projection head; outputs L2-normalised embeddings."""

    def __init__(self, backbone: nn.Module, head: ProjectionHead) -> None:
        super().__init__()
        self.backbone = backbone
        self.head = head
        self.dim = head.out_dim
        self.backbone_name: str | None = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.backbone(x).float())

    def param_groups(self, lr_head: float, lr_backbone: float, weight_decay: float = 0.05) -> list[dict[str, Any]]:
        """Optimizer groups: head and backbone get separate learning rates."""
        groups = [{"params": [p for p in self.head.parameters() if p.requires_grad], "lr": lr_head}]
        backbone_params = list(self._trainable(self.backbone))
        if backbone_params:
            groups.append({"params": backbone_params, "lr": lr_backbone})
        for g in groups:
            g["weight_decay"] = weight_decay
            g["initial_lr"] = g["lr"]
        return groups

    @staticmethod
    def _trainable(module: nn.Module) -> Iterator[nn.Parameter]:
        return (p for p in module.parameters() if p.requires_grad)


def build_model(
    backbone_name: str,
    out_dim: int = 256,
    hidden_dim: int = 1024,
    trainable_blocks: int = 0,
    pretrained: bool = True,
) -> EmbeddingModel:
    """Backbone by name plus a projection head, with all but the last ``trainable_blocks`` frozen."""
    backbone = build_backbone(backbone_name, pretrained=pretrained)
    set_trainable_blocks(backbone, trainable_blocks)
    head = ProjectionHead(int(backbone.dim), out_dim, hidden_dim)
    model = EmbeddingModel(backbone, head)
    model.backbone_name = backbone_name
    return model


def save_model(model: EmbeddingModel, path: Path | str, backbone_name: str, extra: dict[str, Any] | None = None) -> Path:
    """Save weights and the settings needed to rebuild the model."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "backbone": backbone_name,
            "out_dim": model.head.out_dim,
            "hidden_dim": _hidden_dim(model.head),
            "state_dict": model.state_dict(),
            **(extra or {}),
        },
        out,
    )
    return out


def load_model(path: Path | str, map_location: str | torch.device = "cpu") -> EmbeddingModel:
    """Rebuild a model saved with ``save_model``."""
    ckpt = torch.load(path, map_location=map_location, weights_only=False)
    model = build_model(ckpt["backbone"], ckpt["out_dim"], ckpt["hidden_dim"], pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    model.backbone_name = ckpt["backbone"]
    return model.eval()


def _hidden_dim(head: ProjectionHead) -> int:
    first = head.net[0] if isinstance(head.net, nn.Sequential) else None
    return int(first.out_features) if isinstance(first, nn.Linear) else 0
