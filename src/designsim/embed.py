"""Backbones and embedding extraction.

Supported backbones:

- ``dinov2_vits14`` / ``dinov2_vitb14``: loaded from torch.hub (facebookresearch/dinov2),
  CLS token output.
- ``clip_vit_b32`` / ``clip_vit_b16``: OpenAI CLIP image tower via ``open_clip``.
- ``tiny``: a small randomly initialised CNN, used in tests and smoke runs.

Every backbone exposes ``dim`` and expects images normalised with the mean/std
in :data:`BACKBONE_NORM`. Embeddings are L2-normalised so inner product is
cosine similarity.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader

from designsim.augment import CLIP_MEAN, CLIP_STD, IMAGENET_MEAN, IMAGENET_STD

BACKBONE_NORM: dict[str, tuple[tuple[float, ...], tuple[float, ...]]] = {
    "dinov2_vits14": (IMAGENET_MEAN, IMAGENET_STD),
    "dinov2_vitb14": (IMAGENET_MEAN, IMAGENET_STD),
    "clip_vit_b32": (CLIP_MEAN, CLIP_STD),
    "clip_vit_b16": (CLIP_MEAN, CLIP_STD),
    "tiny": (IMAGENET_MEAN, IMAGENET_STD),
}

_DINO_DIMS = {"dinov2_vits14": 384, "dinov2_vitb14": 768}
_CLIP_ARCH = {"clip_vit_b32": "ViT-B-32", "clip_vit_b16": "ViT-B-16"}


class TinyBackbone(nn.Module):
    """Four conv blocks + global average pool. Fast on CPU, no downloads."""

    def __init__(self, dim: int = 64) -> None:
        super().__init__()
        chans = [3, 16, 32, 64, dim]
        layers: list[nn.Module] = []
        for c_in, c_out in zip(chans[:-1], chans[1:], strict=True):
            layers += [nn.Conv2d(c_in, c_out, 3, stride=2, padding=1), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True)]
        self.features = nn.Sequential(*layers)
        self.dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.features(x).mean(dim=(2, 3))


class _ClipImage(nn.Module):
    def __init__(self, model: nn.Module, dim: int) -> None:
        super().__init__()
        self.model = model
        self.dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model.encode_image(x)


class _Dino(nn.Module):
    def __init__(self, model: nn.Module, dim: int) -> None:
        super().__init__()
        self.model = model
        self.dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)  # CLS token after the final norm


def build_backbone(name: str, pretrained: bool = True) -> nn.Module:
    """Return a backbone module with a ``dim`` attribute."""
    if name == "tiny":
        return TinyBackbone()
    if name in _DINO_DIMS:
        model = torch.hub.load("facebookresearch/dinov2", name, pretrained=pretrained)
        return _Dino(model, _DINO_DIMS[name])
    if name in _CLIP_ARCH:
        import open_clip  # optional dependency, only needed for CLIP

        model, _, _ = open_clip.create_model_and_transforms(_CLIP_ARCH[name], pretrained="openai" if pretrained else None)
        return _ClipImage(model, int(model.visual.output_dim))
    raise ValueError(f"unknown backbone {name!r}; choose from {sorted(BACKBONE_NORM)}")


def default_device() -> torch.device:
    """cuda if available, then mps, else cpu."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


@dataclass
class Embeddings:
    """Embedded images with their item ids and (optionally) paths, aligned by row."""

    vectors: np.ndarray  # (N, D) float32, L2-normalised
    ids: list[str]  # item id per row
    paths: list[str] | None = None


@torch.no_grad()
def embed_batches(
    model: nn.Module,
    batches: Iterable[tuple[torch.Tensor, Iterable[str]]],
    device: torch.device | str | None = None,
    amp: bool = True,
) -> Embeddings:
    """Run ``model`` over ``(images, ids)`` batches and stack normalised embeddings."""
    dev = torch.device(device) if device is not None else default_device()
    model = model.to(dev).eval()
    use_amp = amp and dev.type == "cuda"
    vecs: list[np.ndarray] = []
    ids: list[str] = []
    for images, batch_ids in batches:
        with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=use_amp):
            out = model(images.to(dev, non_blocking=True))
        vecs.append(F.normalize(out.float(), dim=-1).cpu().numpy())
        ids.extend(str(i) for i in batch_ids)
    dim = int(getattr(model, "dim", vecs[0].shape[1] if vecs else 0))
    vectors = np.concatenate(vecs).astype(np.float32) if vecs else np.zeros((0, dim), np.float32)
    return Embeddings(vectors=vectors, ids=ids)


def embed_dataset(
    model: nn.Module,
    dataset: torch.utils.data.Dataset,
    batch_size: int = 64,
    num_workers: int = 0,
    device: torch.device | str | None = None,
) -> Embeddings:
    """Embed an :class:`~designsim.data.ImageListDataset`, keeping its paths."""
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=torch.cuda.is_available())
    emb = embed_batches(model, loader, device=device)
    items = getattr(dataset, "items", None)
    if items is not None:
        emb.paths = [p for p, _ in items]
    return emb
