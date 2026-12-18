"""``check_design``: one call that runs both checks on a reference photo.

Returns the closest gallery items with cosine similarity, any detected logos,
and a coarse similarity level, for a person to review. The default thresholds
are starting points: run ``scripts/calibrate_thresholds.py`` and pass the file
it writes as ``calibration`` before relying on the levels.

Typical use::

    checker = DesignChecker.from_files("models/finetune/best.pt", "models/gallery",
                                       detector_weights="models/logos_single.pt")
    result = checker.check("photo.jpg")
    result.to_dict()
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch import nn

from designsim.augment import eval_transform
from designsim.embed import BACKBONE_NORM, build_backbone, default_device
from designsim.index import GalleryIndex
from designsim.logos.yolo import load_detector, to_numpy
from designsim.model import load_model

ImageInput = Image.Image | Path | str


@dataclass
class Match:
    """One gallery hit for a query photo."""

    item_id: str
    path: str
    similarity: float


@dataclass
class Logo:
    """One detected logo box."""

    box: tuple[float, float, float, float]  # x1, y1, x2, y2 in pixels
    confidence: float
    label: str


@dataclass
class DesignCheck:
    """Result of ``check_design``: best similarity, its level, matches, logos and reasons for review."""

    similarity: float  # best match, cosine
    level: str  # "high", "medium" or "low"
    matches: list[Match] = field(default_factory=list)
    logos: list[Logo] = field(default_factory=list)
    reasons: list[str] = field(default_factory=list)

    @property
    def needs_review(self) -> bool:
        return bool(self.reasons)

    def to_dict(self) -> dict[str, Any]:
        out = asdict(self)
        out["needs_review"] = self.needs_review
        return out


def similarity_level(score: float, high: float, medium: float) -> str:
    """``high``, ``medium`` or ``low`` for a cosine similarity and the two thresholds."""
    if score >= high:
        return "high"
    if score >= medium:
        return "medium"
    return "low"


def threshold_for_precision(
    scores: Sequence[float], is_match: Sequence[bool], precision: float = 0.9, min_support: int = 1
) -> float | None:
    """Lowest score threshold whose precision on labelled pairs is at least ``precision``.

    ``scores`` are top-1 similarities and ``is_match`` says whether that top
    hit was the same item. Cut-offs kept by fewer than ``min_support`` pairs are
    ignored. Returns None when no threshold reaches the target.
    """
    s = np.asarray(scores, dtype=np.float64)
    y = np.asarray(is_match, dtype=bool)
    if len(s) == 0:
        return None
    order = np.argsort(-s, kind="stable")
    s, y = s[order], y[order]
    kept = np.arange(1, len(y) + 1)
    prec = np.cumsum(y) / kept
    # only cut between distinct scores, so ties fall on the same side
    last_of_value = np.r_[s[1:] != s[:-1], True]
    ok = np.flatnonzero((prec >= precision) & last_of_value & (kept >= min_support))
    return float(s[ok[-1]]) if len(ok) else None


def load_thresholds(path: Path | str, backbone: str | None = None, fine_tuned: bool | None = None) -> dict[str, float]:
    """Read ``high`` and ``medium`` from a calibration file.

    A level whose target was not reached is returned as infinity, so it is never
    assigned. Cosine scales differ between models, so a file made with another
    backbone, or with the frozen instead of the fine-tuned model, is rejected.
    """
    data: dict[str, Any] = json.loads(Path(path).read_text())
    for key, expected in (("backbone", backbone), ("fine_tuned", fine_tuned)):
        if expected is not None and data.get(key) != expected:
            raise ValueError(f"{path} was calibrated with {key}={data.get(key)}, the checker uses {key}={expected}")
    return {k: float("inf") if data["thresholds"][k] is None else float(data["thresholds"][k]) for k in ("high", "medium")}


class DesignChecker:
    """Embedding model, gallery index and optional logo detector, loaded once and reused per photo."""

    def __init__(
        self,
        model: nn.Module,
        gallery: GalleryIndex,
        transform: Any,
        detector: Any = None,
        k: int = 5,
        high: float = 0.85,
        medium: float = 0.7,
        logo_conf: float = 0.35,
        device: torch.device | str | None = None,
    ) -> None:
        if high < medium:
            raise ValueError("high threshold must be >= medium threshold")
        self.device = torch.device(device) if device is not None else default_device()
        self.model = model.to(self.device).eval()
        self.gallery = gallery
        self.transform = transform
        self.detector = detector
        self.k = k
        self.high = high
        self.medium = medium
        self.logo_conf = logo_conf

    @classmethod
    def from_files(
        cls,
        checkpoint: Path | str | None,
        gallery_path: Path | str,
        backbone: str | None = None,
        detector_weights: Path | str | None = None,
        image_size: int = 224,
        calibration: Path | str | None = None,
        **kwargs: Any,
    ) -> DesignChecker:
        """Load a fine-tuned ``checkpoint``, or a frozen ``backbone`` by name when no checkpoint is given.

        The gallery must have been embedded with the same model. ``calibration`` is a
        file from ``scripts/calibrate_thresholds.py``; explicit ``high`` / ``medium``
        arguments take precedence over it.
        """
        if checkpoint is not None:
            model = load_model(checkpoint)
            backbone = model.backbone_name
        elif backbone is not None:
            model = build_backbone(backbone)
        else:
            raise ValueError("pass a checkpoint or a backbone name")
        if calibration is not None:
            kwargs = {**load_thresholds(calibration, backbone, checkpoint is not None), **kwargs}
        mean, std = BACKBONE_NORM[backbone]
        detector = load_detector(detector_weights) if detector_weights else None
        return cls(model, GalleryIndex.load(gallery_path), eval_transform(image_size, mean, std), detector, **kwargs)

    @staticmethod
    def _load(image: ImageInput) -> Image.Image:
        return image.convert("RGB") if isinstance(image, Image.Image) else Image.open(image).convert("RGB")

    @torch.no_grad()
    def embed(self, image: Image.Image) -> np.ndarray:
        x = self.transform(image).unsqueeze(0).to(self.device)
        return F.normalize(self.model(x).float(), dim=-1).cpu().numpy()[0]

    def find_matches(self, image: Image.Image) -> list[Match]:
        res = self.gallery.search(self.embed(image), k=self.k)
        return [
            Match(item_id=self.gallery.ids[j], path=self.gallery.paths[j], similarity=round(float(s), 4))
            for s, j in zip(res.scores[0], res.indices[0], strict=True)
            if j >= 0
        ]

    def detect_logos(self, image: Image.Image) -> list[Logo]:
        if self.detector is None:
            return []
        result = self.detector.predict(image, conf=self.logo_conf, verbose=False)[0]
        names = getattr(result, "names", None) or {}
        boxes = result.boxes
        xyxy = to_numpy(boxes.xyxy).reshape(-1, 4)
        conf = to_numpy(boxes.conf).reshape(-1)
        cls = to_numpy(boxes.cls).reshape(-1).astype(int)
        logos = [
            Logo(box=tuple(round(float(v), 1) for v in b), confidence=round(float(c), 3), label=str(names.get(int(k), "logo")))
            for b, c, k in zip(xyxy, conf, cls, strict=True)
        ]
        return sorted(logos, key=lambda lg: -lg.confidence)

    def check(self, image: ImageInput) -> DesignCheck:
        img = self._load(image)
        matches = self.find_matches(img)
        logos = self.detect_logos(img)
        best = matches[0].similarity if matches else 0.0
        level = similarity_level(best, self.high, self.medium)
        reasons = []
        if level != "low":
            reasons.append(f"{level} similarity to item {matches[0].item_id} ({best:.2f})")
        if logos:
            labels = sorted({lg.label for lg in logos})
            reasons.append(f"{len(logos)} logo(s) detected: {', '.join(labels)}")
        return DesignCheck(similarity=round(best, 4), level=level, matches=matches, logos=logos, reasons=reasons)


def check_design(image: ImageInput, checker: DesignChecker) -> DesignCheck:
    """Similarity score, closest gallery items and detected logos for one image."""
    return checker.check(image)

