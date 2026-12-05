"""Image transforms.

Training augmentations push shop images towards what a customer's phone photo
looks like: off-centre framing, perspective from not shooting straight on,
indoor white balance, blur and JPEG artefacts from messaging apps. Evaluation
uses a plain resize + centre crop so results are reproducible.
"""

from __future__ import annotations

import io
import random

import torch
from PIL import Image
from torchvision.transforms import v2

# ImageNet statistics; DINOv2 uses the same, CLIP has its own (see CLIP_MEAN/STD).
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)


class RandomJpeg:
    """Re-encode a PIL image as JPEG at a random quality (messaging-app compression)."""

    def __init__(self, quality: tuple[int, int] = (40, 95), p: float = 0.5) -> None:
        self.quality = quality
        self.p = p

    def __call__(self, img: Image.Image) -> Image.Image:
        if self.p <= 0 or random.random() >= self.p:
            return img
        buf = io.BytesIO()
        img.convert("RGB").save(buf, format="JPEG", quality=random.randint(*self.quality))
        buf.seek(0)
        return Image.open(buf).convert("RGB")


def _norm(mean: tuple[float, ...], std: tuple[float, ...]) -> list[v2.Transform]:
    return [v2.ToDtype(torch.float32, scale=True), v2.Normalize(mean, std)]


def phone_photo_transform(
    size: int = 224,
    strength: float = 1.0,
    mean: tuple[float, ...] = IMAGENET_MEAN,
    std: tuple[float, ...] = IMAGENET_STD,
) -> v2.Compose:
    """Training transform. ``strength`` in [0, 1] scales every augmentation."""
    s = max(0.0, min(1.0, strength))
    return v2.Compose(
        [
            RandomJpeg(p=0.5 * s),
            v2.ToImage(),
            v2.RandomResizedCrop(size, scale=(1.0 - 0.6 * s, 1.0), ratio=(0.75, 1.33), antialias=True),
            v2.RandomHorizontalFlip(),
            v2.RandomPerspective(distortion_scale=0.3 * s, p=0.5 * s),
            v2.RandomApply([v2.ColorJitter(0.4 * s, 0.4 * s, 0.3 * s, 0.05 * s)], p=0.8),
            v2.RandomGrayscale(p=0.05 * s),
            v2.RandomApply([v2.GaussianBlur(kernel_size=5, sigma=(0.1, 1.5))], p=0.3 * s),
            *_norm(mean, std),
        ]
    )


def eval_transform(
    size: int = 224,
    mean: tuple[float, ...] = IMAGENET_MEAN,
    std: tuple[float, ...] = IMAGENET_STD,
) -> v2.Compose:
    """Resize the short side, centre crop to ``size`` and normalise; used for queries and the gallery."""
    return v2.Compose(
        [
            v2.ToImage(),
            v2.Resize(int(size * 256 / 224), antialias=True),
            v2.CenterCrop(size),
            *_norm(mean, std),
        ]
    )


def denormalize(x: torch.Tensor, mean: tuple[float, ...] = IMAGENET_MEAN, std: tuple[float, ...] = IMAGENET_STD) -> torch.Tensor:
    """Undo normalisation for plotting; works on (C, H, W) or (N, C, H, W)."""
    m = torch.tensor(mean, dtype=x.dtype).view(-1, 1, 1)
    s = torch.tensor(std, dtype=x.dtype).view(-1, 1, 1)
    return (x * s + m).clamp(0, 1)
