"""Metric learning losses for consumer-to-shop retrieval.

Both losses take L2-normalised embeddings and integer item labels. A batch from
:class:`~designsim.data.PairDataset` gives B consumer and B shop embeddings;
the same item can appear more than once in a batch (several consumer photos
per shop photo), so positives and negatives are always defined by label rather
than by position.

- :class:`InfoNCELoss`: consumer -> shop and shop -> consumer cross-entropy
  over cosine similarities with a temperature (CLIP-style). Every other item in
  the batch is a negative, weighted by how hard it is through the softmax. With
  several positives per row the target is spread over all of them.
- :class:`BatchHardTripletLoss`: for each anchor, the furthest positive and the
  closest negative in the batch (Hermans et al., 2017). Soft-margin or hinge.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


def same_label(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """(len(a), len(b)) boolean mask of matching labels."""
    return a[:, None] == b[None, :]


class InfoNCELoss(nn.Module):
    """Cross-entropy over cosine similarities of consumer/shop pairs, other batch items as negatives."""

    def __init__(self, temperature: float = 0.05, learnable: bool = False, symmetric: bool = True) -> None:
        super().__init__()
        log_t = torch.log(torch.tensor(float(temperature)))
        self.log_temperature = nn.Parameter(log_t) if learnable else nn.Parameter(log_t, requires_grad=False)
        self.symmetric = symmetric

    @property
    def temperature(self) -> float:
        return float(self.log_temperature.detach().exp())

    def _one_way(self, logits: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        log_prob = logits.log_softmax(dim=1)
        target = pos.float() / pos.sum(dim=1, keepdim=True).clamp(min=1)
        has_pos = pos.any(dim=1)
        loss = -(target * log_prob).sum(dim=1)
        return loss[has_pos].mean() if has_pos.any() else logits.sum() * 0.0

    def forward(
        self,
        queries: torch.Tensor,
        gallery: torch.Tensor,
        q_labels: torch.Tensor,
        g_labels: torch.Tensor | None = None,
    ) -> torch.Tensor:
        g_labels = q_labels if g_labels is None else g_labels
        # clamp keeps the temperature in a sane range when it is learned
        scale = 1.0 / self.log_temperature.exp().clamp(min=1e-3)
        logits = queries @ gallery.T * scale
        pos = same_label(q_labels, g_labels)
        loss = self._one_way(logits, pos)
        if self.symmetric:
            loss = 0.5 * (loss + self._one_way(logits.T, pos.T))
        return loss


class BatchHardTripletLoss(nn.Module):
    """Batch-hard triplet loss over all embeddings in the batch.

    ``margin=None`` uses the soft-margin version ``log(1 + exp(d_ap - d_an))``,
    which needs no margin tuning.
    """

    def __init__(self, margin: float | None = 0.2) -> None:
        super().__init__()
        self.margin = margin

    def forward(self, embeddings: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        dist = torch.cdist(embeddings, embeddings).clamp(min=0)
        pos = same_label(labels, labels)
        eye = torch.eye(len(labels), dtype=torch.bool, device=labels.device)
        pos_off = pos & ~eye
        neg = ~pos
        valid = pos_off.any(dim=1) & neg.any(dim=1)
        if not valid.any():
            return embeddings.sum() * 0.0
        hardest_pos = dist.masked_fill(~pos_off, float("-inf")).max(dim=1).values
        hardest_neg = dist.masked_fill(~neg, float("inf")).min(dim=1).values
        gap = hardest_pos[valid] - hardest_neg[valid]
        if self.margin is None:
            return F.softplus(gap).mean()
        return F.relu(gap + self.margin).mean()


def build_loss(name: str, **kwargs: float) -> nn.Module:
    """``infonce`` or ``triplet`` loss by name."""
    if name == "infonce":
        return InfoNCELoss(**kwargs)  # type: ignore[arg-type]
    if name == "triplet":
        return BatchHardTripletLoss(**kwargs)  # type: ignore[arg-type]
    raise ValueError(f"unknown loss {name!r}; choose 'infonce' or 'triplet'")


def pair_loss(loss: nn.Module, consumer: torch.Tensor, shop: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Apply either loss to a (consumer, shop, label) batch."""
    if isinstance(loss, BatchHardTripletLoss):
        return loss(torch.cat([consumer, shop]), torch.cat([labels, labels]))
    return loss(consumer, shop, labels)


@torch.no_grad()
def batch_stats(consumer: torch.Tensor, shop: torch.Tensor, labels: torch.Tensor) -> dict[str, float]:
    """Mean positive and hardest-negative cosine and in-batch top-1 accuracy, for logging."""
    sim = consumer @ shop.T
    pos = same_label(labels, labels)
    pos_sim = sim[pos].mean()
    hard_neg = sim.masked_fill(pos, float("-inf")).max(dim=1).values
    hard_neg = hard_neg[torch.isfinite(hard_neg)]
    top1 = pos[torch.arange(len(labels)), sim.argmax(dim=1)].float().mean()
    return {
        "pos_sim": float(pos_sim),
        "hard_neg_sim": float(hard_neg.mean()) if len(hard_neg) else float("nan"),
        "batch_top1": float(top1),
    }
