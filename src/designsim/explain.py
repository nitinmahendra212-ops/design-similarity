"""Grad-CAM for embedding similarity: which regions of a photo drive a match.

For classification Grad-CAM backpropagates a class logit. For retrieval the
scalar of interest is the cosine similarity between the query embedding and
the matched gallery embedding, so that is what gets backpropagated into the
query image's feature map (and, swapping roles, into the match's). Weights per
channel are the spatially averaged gradients; the map is
``relu(sum_c w_c * A_c)``, normalised to [0, 1].

``method="hirescam"`` multiplies gradients and activations element-wise
before summing over channels instead of averaging the gradients first. Plain
Grad-CAM can light up regions the embedding never looked at (a channel's
weight applies to its activation everywhere); HiResCAM only highlights
locations that actually change the similarity, at the cost of noisier maps.

Which layer:

- CNNs: the last conv stage, feature map ``(B, C, H, W)``.
- ViTs (DINOv2, CLIP): the *input* to the last block's attention
  (``norm1`` / ``ln_1``). The output of the last block cannot be used: only
  the CLS token is kept after it, and patch tokens there no longer feed into
  it, so their gradients are zero. Tokens ``(B, T, D)`` are reshaped to a
  ``g x g`` grid after dropping the CLS (and any register) tokens.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch import nn

from designsim.model import transformer_blocks


def default_target_layer(model: nn.Module) -> nn.Module:
    """Last conv stage for CNNs, pre-attention norm of the last block for ViTs."""
    backbone = getattr(model, "backbone", model)
    last = transformer_blocks(backbone)[-1]
    for name in ("norm1", "ln_1"):
        if hasattr(last, name):
            return getattr(last, name)
    # CNN stages (TinyBackbone ends in conv -> bn -> relu): the stage output is the feature map
    return last


def tokens_to_map(act: torch.Tensor, batch: int) -> torch.Tensor:
    """Bring an activation to ``(B, C, H, W)``.

    4-D conv features are returned as is. Token sequences may be ``(B, T, D)``
    or sequence-first ``(T, B, D)``; prefix tokens are dropped so the rest form
    a square grid.
    """
    if act.dim() == 4:
        return act
    if act.dim() != 3:
        raise ValueError(f"unsupported activation shape {tuple(act.shape)}")
    if act.shape[0] != batch and act.shape[1] == batch:
        act = act.transpose(0, 1)
    n_tokens = act.shape[1]
    grid = math.isqrt(n_tokens)
    if grid == 0:
        raise ValueError("no spatial tokens")
    patches = act[:, n_tokens - grid * grid :, :]
    return patches.transpose(1, 2).reshape(act.shape[0], act.shape[2], grid, grid)


class SimilarityGradCAM:
    """Grad-CAM heatmaps for ``cos(model(query), target_embedding)``."""

    def __init__(
        self,
        model: nn.Module,
        target_layer: nn.Module | None = None,
        device: torch.device | str = "cpu",
        method: str = "gradcam",
    ) -> None:
        if method not in ("gradcam", "hirescam"):
            raise ValueError(f"unknown method {method!r}")
        self.method = method
        self.model = model.to(device).eval()
        self.device = torch.device(device)
        self.layer = target_layer if target_layer is not None else default_target_layer(model)

    @torch.no_grad()
    def embed(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.model(x.to(self.device)).float(), dim=-1)

    def heatmap(self, query: torch.Tensor, target: torch.Tensor) -> tuple[np.ndarray, float]:
        """Heatmap over ``query`` (a ``(3, H, W)`` tensor) for its similarity to ``target``.

        ``target`` is an embedding ``(D,)``. Returns the map at input resolution
        (``H x W``, values in [0, 1]) and the similarity.
        """
        x = query.unsqueeze(0).to(self.device).requires_grad_(True)
        target = F.normalize(target.to(self.device).float().reshape(1, -1), dim=-1)
        with torch.enable_grad():
            activations: dict[str, torch.Tensor] = {}

            def keep(_m: nn.Module, _i: Any, output: Any) -> Any:
                out = output[0] if isinstance(output, tuple) else output
                out.retain_grad()
                activations["a"] = out
                return None

            handle = self.layer.register_forward_hook(keep)
            try:
                emb = F.normalize(self.model(x).float(), dim=-1)
            finally:
                handle.remove()
            if "a" not in activations:
                raise RuntimeError("target layer was not called during the forward pass")
            sim = (emb * target).sum()
            self.model.zero_grad(set_to_none=True)
            sim.backward()
        act = activations["a"]
        if act.grad is None:
            raise RuntimeError("no gradient reached the target layer")
        a = tokens_to_map(act.detach(), 1)
        g = tokens_to_map(act.grad.detach(), 1)
        weights = g.mean(dim=(2, 3), keepdim=True) if self.method == "gradcam" else g
        cam = F.relu((weights * a).sum(dim=1, keepdim=True))
        cam = F.interpolate(cam, size=query.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
        cam = cam - cam.min()
        peak = cam.max()
        cam = cam / peak if peak > 0 else cam
        return cam.cpu().numpy().astype(np.float32), float(sim.detach())

    def pair(self, query: torch.Tensor, match: torch.Tensor) -> tuple[np.ndarray, np.ndarray, float]:
        """Heatmaps for both sides of a match: what in the query looks like the match and vice versa."""
        q_map, sim = self.heatmap(query, self.embed(match.unsqueeze(0))[0])
        m_map, _ = self.heatmap(match, self.embed(query.unsqueeze(0))[0])
        return q_map, m_map, sim


def center_crop_like_eval(image: Image.Image, size: int) -> Image.Image:
    """Resize + center crop matching :func:`designsim.augment.eval_transform`, for overlays."""
    short = int(size * 256 / 224)
    w, h = image.size
    scale = short / min(w, h)
    resized = image.convert("RGB").resize((max(size, round(w * scale)), max(size, round(h * scale))), Image.BILINEAR)
    left = (resized.width - size) // 2
    top = (resized.height - size) // 2
    return resized.crop((left, top, left + size, top + size))


def overlay(
    image: Image.Image, cam: np.ndarray, alpha: float = 0.45, colormap: Callable[[np.ndarray], np.ndarray] | None = None
) -> Image.Image:
    """Blend a [0, 1] heatmap onto ``image`` (resized to the map's size if needed)."""
    if colormap is None:
        from matplotlib import colormaps

        colormap = colormaps["jet"]
    h, w = cam.shape
    base = np.asarray(image.convert("RGB").resize((w, h), Image.BILINEAR), dtype=np.float32) / 255.0
    heat = np.asarray(colormap(np.clip(cam, 0.0, 1.0)), dtype=np.float32)[..., :3]
    mixed = (1 - alpha) * base + alpha * heat
    return Image.fromarray((np.clip(mixed, 0, 1) * 255).astype(np.uint8))


def resolve_image(path: str | Path, root: str | Path | None = None) -> Path:
    """Gallery paths are stored relative to the dataset root or images folder."""
    p = Path(path)
    if p.is_absolute() or root is None:
        return p
    return Path(root) / p


@dataclass
class MatchExplanation:
    """Grad-CAM overlays for a query and one of its matches."""

    item_id: str
    similarity: float
    query_overlay: Image.Image
    match_overlay: Image.Image
    match_image: Image.Image


def explain_matches(
    checker: Any,
    image: Image.Image | str | Path,
    image_root: str | Path | None = None,
    n: int = 3,
    method: str = "gradcam",
    alpha: float = 0.45,
) -> list[MatchExplanation]:
    """Heatmaps for the top ``n`` gallery matches of ``image`` found by a :class:`~designsim.check.DesignChecker`."""
    query = image.convert("RGB") if isinstance(image, Image.Image) else Image.open(image).convert("RGB")
    cam = SimilarityGradCAM(checker.model, device=checker.device, method=method)
    q = checker.transform(query)
    size = int(q.shape[-1])
    query_crop = center_crop_like_eval(query, size)
    out = []
    for match in checker.find_matches(query)[:n]:
        match_img = Image.open(resolve_image(match.path, image_root)).convert("RGB")
        q_map, m_map, sim = cam.pair(q, checker.transform(match_img))
        match_crop = center_crop_like_eval(match_img, size)
        out.append(
            MatchExplanation(
                item_id=match.item_id,
                similarity=round(sim, 4),
                query_overlay=overlay(query_crop, q_map, alpha),
                match_overlay=overlay(match_crop, m_map, alpha),
                match_image=match_crop,
            )
        )
    return out


def save_explanation_grid(explanations: list[MatchExplanation], path: str | Path, title: str | None = None) -> Path:
    """One row per match: query heatmap, match heatmap, match photo."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = max(1, len(explanations))
    fig, axes = plt.subplots(rows, 3, figsize=(9, 3 * rows), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for row, ex in zip(axes, explanations, strict=False):
        row[0].imshow(ex.query_overlay)
        row[0].set_title("query", fontsize=9)
        row[1].imshow(ex.match_overlay)
        row[1].set_title(f"{ex.item_id}  cos {ex.similarity:.3f}", fontsize=9)
        row[2].imshow(ex.match_image)
        row[2].set_title("match", fontsize=9)
    if title:
        fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=120)
    plt.close(fig)
    return out
