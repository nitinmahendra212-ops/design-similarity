"""Fine-tuning loop for the retrieval embedding.

- AdamW with separate learning rates for the head and the unfrozen backbone blocks
- linear warmup then cosine decay, stepped per batch
- the backbone stays frozen for ``freeze_epochs`` so the new head settles first
- mixed precision on CUDA (bf16 when supported, otherwise fp16 with a grad scaler)
- ``last.pt`` (full training state, for resuming) and ``best.pt`` (model only,
  best validation Recall@1) in ``out_dir``
"""

from __future__ import annotations

import json
import math
import random
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from designsim.augment import eval_transform, phone_photo_transform
from designsim.data import C2SIndex, ImageListDataset, PairDataset
from designsim.embed import BACKBONE_NORM, default_device, embed_dataset
from designsim.losses import batch_stats, build_loss, pair_loss
from designsim.metrics import evaluate_retrieval
from designsim.model import EmbeddingModel, build_model, save_model, set_trainable_blocks


@dataclass
class TrainConfig:
    """Model, loss, optimiser and data settings for a fine-tuning run."""

    backbone: str = "dinov2_vits14"
    out_dim: int = 256
    hidden_dim: int = 1024
    trainable_blocks: int = 4
    loss: str = "infonce"
    temperature: float = 0.05
    margin: float | None = 0.2
    epochs: int = 10
    freeze_epochs: int = 1
    batch_size: int = 128
    lr_head: float = 1e-3
    lr_backbone: float = 2e-5
    weight_decay: float = 0.05
    warmup_steps: int = 200
    grad_clip: float = 1.0
    image_size: int = 224
    aug_strength: float = 1.0
    workers: int = 4
    amp: bool = True
    seed: int = 0
    train_split: str = "train"
    eval_split: str = "val"
    eval_every: int = 1
    max_steps_per_epoch: int | None = None
    pretrained: bool = True
    use_bboxes: bool = True
    out_dir: str = "models/finetune"


@dataclass
class TrainResult:
    """Best epoch, its validation metrics and the per-epoch history."""

    best_epoch: int
    best_metrics: dict[str, float]
    history: list[dict[str, Any]] = field(default_factory=list)
    seconds: float = 0.0
    checkpoint: str = ""


def seed_everything(seed: int) -> None:
    """Seed Python, numpy and torch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def cosine_with_warmup(warmup: int, total: int) -> Callable[[int], float]:
    """LR multiplier: linear 0 -> 1 over ``warmup`` steps, then cosine down to 0 at ``total``."""

    def fn(step: int) -> float:
        if step < warmup:
            return (step + 1) / max(1, warmup)
        progress = (step - warmup) / max(1, total - warmup)
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))

    return fn


def _loss_kwargs(cfg: TrainConfig) -> dict[str, Any]:
    if cfg.loss == "infonce":
        return {"temperature": cfg.temperature}
    return {"margin": cfg.margin}


class Trainer:
    """Training loop with warmup, cosine decay, mixed precision and resumable checkpoints."""

    def __init__(self, cfg: TrainConfig, index: C2SIndex, device: torch.device | str | None = None) -> None:
        self.cfg = cfg
        self.index = index
        self.device = torch.device(device) if device is not None else default_device()
        seed_everything(cfg.seed)

        mean, std = BACKBONE_NORM[cfg.backbone]
        self.train_ds = PairDataset(index, cfg.train_split, phone_photo_transform(cfg.image_size, cfg.aug_strength, mean, std))
        self.eval_tf = eval_transform(cfg.image_size, mean, std)
        self.loader = DataLoader(
            self.train_ds,
            batch_size=cfg.batch_size,
            shuffle=True,
            drop_last=len(self.train_ds) > cfg.batch_size,
            num_workers=cfg.workers,
            pin_memory=self.device.type == "cuda",
            persistent_workers=cfg.workers > 0,
        )

        self.model: EmbeddingModel = build_model(
            cfg.backbone, cfg.out_dim, cfg.hidden_dim, cfg.trainable_blocks, cfg.pretrained
        ).to(self.device)
        self.loss_fn = build_loss(cfg.loss, **_loss_kwargs(cfg)).to(self.device)
        # groups are built with the target set of trainable blocks; frozen epochs just
        # switch requires_grad off, and AdamW skips parameters without gradients
        self.optimizer = torch.optim.AdamW(self.model.param_groups(cfg.lr_head, cfg.lr_backbone, cfg.weight_decay))
        steps_per_epoch = len(self.loader)
        if cfg.max_steps_per_epoch is not None:
            steps_per_epoch = min(steps_per_epoch, cfg.max_steps_per_epoch)
        self.total_steps = max(1, steps_per_epoch * cfg.epochs)
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(
            self.optimizer, cosine_with_warmup(min(cfg.warmup_steps, self.total_steps // 5), self.total_steps)
        )
        use_cuda_amp = cfg.amp and self.device.type == "cuda"
        self.amp_dtype = torch.bfloat16 if use_cuda_amp and torch.cuda.is_bf16_supported() else torch.float16
        self.use_amp = use_cuda_amp
        self.scaler = torch.amp.GradScaler("cuda", enabled=use_cuda_amp and self.amp_dtype == torch.float16)

        self.out_dir = Path(cfg.out_dir)
        self.start_epoch = 0
        self.best_score = -1.0
        self.best_epoch = -1
        self.best_metrics: dict[str, float] = {}
        self.history: list[dict[str, Any]] = []

    # -- state ---------------------------------------------------------------

    def _set_backbone_frozen(self, frozen: bool) -> None:
        set_trainable_blocks(self.model.backbone, 0 if frozen else self.cfg.trainable_blocks)

    def state_dict(self, epoch: int) -> dict[str, Any]:
        return {
            "epoch": epoch,
            "config": asdict(self.cfg),
            "model": self.model.state_dict(),
            "loss": self.loss_fn.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "scheduler": self.scheduler.state_dict(),
            "scaler": self.scaler.state_dict(),
            "best_score": self.best_score,
            "best_epoch": self.best_epoch,
            "best_metrics": self.best_metrics,
            "history": self.history,
        }

    def resume(self, path: Path | str) -> None:
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(ckpt["model"])
        self.loss_fn.load_state_dict(ckpt["loss"])
        self.optimizer.load_state_dict(ckpt["optimizer"])
        self.scheduler.load_state_dict(ckpt["scheduler"])
        self.scaler.load_state_dict(ckpt["scaler"])
        self.start_epoch = int(ckpt["epoch"]) + 1
        self.best_score = float(ckpt["best_score"])
        self.best_epoch = int(ckpt["best_epoch"])
        self.best_metrics = dict(ckpt["best_metrics"])
        self.history = list(ckpt["history"])

    # -- loop ----------------------------------------------------------------

    def train_epoch(self, epoch: int) -> dict[str, float]:
        self.model.train()
        self._set_backbone_frozen(epoch < self.cfg.freeze_epochs)
        totals: dict[str, float] = {"loss": 0.0, "pos_sim": 0.0, "hard_neg_sim": 0.0, "batch_top1": 0.0}
        steps = 0
        for consumer, shop, labels in self.loader:
            if self.cfg.max_steps_per_epoch is not None and steps >= self.cfg.max_steps_per_epoch:
                break
            consumer = consumer.to(self.device, non_blocking=True)
            shop = shop.to(self.device, non_blocking=True)
            labels = labels.to(self.device)
            with torch.autocast(self.device.type, dtype=self.amp_dtype, enabled=self.use_amp):
                emb = self.model(torch.cat([consumer, shop]))
            emb = emb.float()
            c_emb, s_emb = emb[: len(labels)], emb[len(labels) :]
            loss = pair_loss(self.loss_fn, c_emb, s_emb, labels)

            self.optimizer.zero_grad(set_to_none=True)
            self.scaler.scale(loss).backward()
            if self.cfg.grad_clip > 0:
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.grad_clip)
            self.scaler.step(self.optimizer)
            self.scaler.update()
            self.scheduler.step()

            totals["loss"] += float(loss.detach())
            for k, v in batch_stats(c_emb.detach(), s_emb.detach(), labels).items():
                totals[k] += v
            steps += 1
        return {k: v / max(steps, 1) for k, v in totals.items()} | {"steps": float(steps)}

    @torch.no_grad()
    def evaluate(self, split: str | None = None) -> dict[str, float]:
        split = split or self.cfg.eval_split
        query, gallery = self.index.retrieval_sets(split)
        bs, workers = self.cfg.batch_size, self.cfg.workers
        q = embed_dataset(self.model, ImageListDataset(self.index, query, self.eval_tf), bs, workers, self.device)
        g = embed_dataset(self.model, ImageListDataset(self.index, gallery, self.eval_tf), bs, workers, self.device)
        return evaluate_retrieval(q.vectors, q.ids, g.vectors, g.ids)

    def fit(self, log: Callable[[str], None] = print) -> TrainResult:
        start = time.perf_counter()
        self.out_dir.mkdir(parents=True, exist_ok=True)
        for epoch in range(self.start_epoch, self.cfg.epochs):
            t0 = time.perf_counter()
            stats = self.train_epoch(epoch)
            row: dict[str, Any] = {"epoch": epoch, **{k: round(v, 4) for k, v in stats.items()}}
            row["lr_head"] = self.optimizer.param_groups[0]["lr"]
            last_epoch = epoch == self.cfg.epochs - 1
            if (epoch + 1) % self.cfg.eval_every == 0 or last_epoch:
                metrics = self.evaluate()
                row.update({f"val_{k}": round(v, 4) for k, v in metrics.items() if k.startswith(("recall", "map"))})
                if metrics["recall@1"] > self.best_score:
                    self.best_score, self.best_epoch, self.best_metrics = metrics["recall@1"], epoch, metrics
                    save_model(self.model, self.out_dir / "best.pt", self.cfg.backbone, {"epoch": epoch, "config": asdict(self.cfg)})
            row["seconds"] = round(time.perf_counter() - t0, 1)
            self.history.append(row)
            torch.save(self.state_dict(epoch), self.out_dir / "last.pt")
            log(json.dumps(row))
        return TrainResult(
            best_epoch=self.best_epoch,
            best_metrics=self.best_metrics,
            history=self.history,
            seconds=round(time.perf_counter() - start, 1),
            checkpoint=str(self.out_dir / "best.pt"),
        )


def train(cfg: TrainConfig, root: Path | str, resume: Path | str | None = None, device: str | None = None) -> TrainResult:
    """Build a trainer for ``root``, optionally resume, and fit."""
    index = C2SIndex(root, use_bboxes=cfg.use_bboxes)
    trainer = Trainer(cfg, index, device)
    if resume is not None:
        trainer.resume(resume)
    return trainer.fit()

