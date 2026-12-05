"""Detection metrics computed from YOLO label and prediction files.

Ultralytics reports mAP during validation, but only overall and per class. For
the design check two other views matter, so this module recomputes the
metrics from plain files:

- AP by box size: logos on garments are often small, and a detector that is
  good on large logo crops can still miss the small chest print that matters.
  Sizes are relative to the image (box area / image area), so the bins do not
  depend on the resolution the images were stored at: small < 1%, medium
  1-10%, large >= 10%.
- image-level detection: is any logo flagged on an image that has one, and how
  often is one flagged on an image that has none. That is what a reviewer sees.

AP follows COCO: greedy matching by descending confidence, a prediction is a
true positive if it overlaps an unmatched ground-truth box of the same class
with IoU >= threshold, and precision is interpolated at 101 recall points.
mAP@0.5:0.95 averages over IoU thresholds 0.50, 0.55, ..., 0.95 and classes.
On random boxes it agrees with pycocotools to within 1e-3 (tie-breaking
between equal-IoU matches differs slightly).
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

IOU_THRESHOLDS = np.round(np.arange(0.5, 0.96, 0.05), 2)
SIZE_BINS: dict[str, tuple[float, float]] = {"small": (0.0, 0.01), "medium": (0.01, 0.1), "large": (0.1, float("inf"))}


@dataclass
class ImageBoxes:
    """Boxes for one image in normalised ``x1, y1, x2, y2`` (0-1)."""

    image: str
    gt_boxes: np.ndarray = field(default_factory=lambda: np.zeros((0, 4)))
    gt_classes: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=int))
    pred_boxes: np.ndarray = field(default_factory=lambda: np.zeros((0, 4)))
    pred_classes: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=int))
    pred_scores: np.ndarray = field(default_factory=lambda: np.zeros(0))


def cxcywh_to_xyxy(boxes: np.ndarray) -> np.ndarray:
    """Convert ``(cx, cy, w, h)`` boxes to ``(x1, y1, x2, y2)``."""
    boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    half = boxes[:, 2:] / 2
    return np.concatenate([boxes[:, :2] - half, boxes[:, :2] + half], axis=1)


def box_area(boxes: np.ndarray) -> np.ndarray:
    """Area of ``(x1, y1, x2, y2)`` boxes; inverted boxes count as 0."""
    boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    return np.clip(boxes[:, 2] - boxes[:, 0], 0, None) * np.clip(boxes[:, 3] - boxes[:, 1], 0, None)


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pairwise IoU between ``(N, 4)`` and ``(M, 4)`` xyxy boxes."""
    a = np.asarray(a, dtype=np.float64).reshape(-1, 4)
    b = np.asarray(b, dtype=np.float64).reshape(-1, 4)
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    wh = np.clip(rb - lt, 0, None)
    inter = wh[..., 0] * wh[..., 1]
    union = box_area(a)[:, None] + box_area(b)[None, :] - inter
    return np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)


def match_image(
    pred_boxes: np.ndarray,
    pred_scores: np.ndarray,
    gt_boxes: np.ndarray,
    iou_thr: float,
    gt_ignore: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Greedy COCO matching for one image and one class.

    Returns ``(tp, matched_ignored)`` per prediction, in input order.
    Ignored ground truth (outside the size bin being scored) can absorb a
    prediction, which is then left out of the AP instead of counted as a false
    positive; a prediction only falls back to an ignored box when no regular
    box is available.
    """
    n_pred, n_gt = len(pred_scores), len(gt_boxes)
    tp = np.zeros(n_pred, dtype=bool)
    hit_ignored = np.zeros(n_pred, dtype=bool)
    if n_pred == 0 or n_gt == 0:
        return tp, hit_ignored
    ignore = np.zeros(n_gt, dtype=bool) if gt_ignore is None else np.asarray(gt_ignore, dtype=bool)
    ious = iou_matrix(pred_boxes, gt_boxes)
    taken = np.zeros(n_gt, dtype=bool)
    for p in np.argsort(-np.asarray(pred_scores), kind="stable"):
        best, best_iou, best_ignored = -1, 0.0, True
        for g in range(n_gt):
            if taken[g] or ious[p, g] < iou_thr:
                continue
            # prefer a regular box over an ignored one, then the higher IoU
            if best >= 0 and not best_ignored and ignore[g]:
                continue
            if best >= 0 and best_ignored == ignore[g] and ious[p, g] <= best_iou:
                continue
            best, best_iou, best_ignored = g, float(ious[p, g]), bool(ignore[g])
        if best >= 0:
            taken[best] = True
            tp[p] = not best_ignored
            hit_ignored[p] = best_ignored
    return tp, hit_ignored


def average_precision(tp: np.ndarray, scores: np.ndarray, n_gt: int) -> float:
    """COCO 101-point interpolated AP. NaN when there is no ground truth."""
    if n_gt == 0:
        return float("nan")
    if len(tp) == 0:
        return 0.0
    order = np.argsort(-np.asarray(scores), kind="stable")
    hits = np.asarray(tp, dtype=np.float64)[order]
    ctp = np.cumsum(hits)
    recall = ctp / n_gt
    precision = ctp / np.arange(1, len(hits) + 1)
    precision = np.maximum.accumulate(precision[::-1])[::-1]
    points = np.linspace(0, 1, 101)
    idx = np.searchsorted(recall, points, side="left")
    sampled = np.where(idx < len(precision), precision[np.minimum(idx, len(precision) - 1)], 0.0)
    return float(sampled.mean())


def _class_ap(
    images: Sequence[ImageBoxes], cls: int, iou_thr: float, size_bin: tuple[float, float] | None
) -> float:
    tps, scores = [], []
    n_gt = 0
    lo, hi = size_bin if size_bin is not None else (0.0, float("inf"))
    for im in images:
        gmask = im.gt_classes == cls
        pmask = im.pred_classes == cls
        gt = im.gt_boxes[gmask]
        garea = box_area(gt)
        ignore = (garea < lo) | (garea >= hi)
        n_gt += int((~ignore).sum())
        if not pmask.any():
            continue
        pboxes, pscores = im.pred_boxes[pmask], im.pred_scores[pmask]
        tp, hit_ignored = match_image(pboxes, pscores, gt, iou_thr, ignore)
        parea = box_area(pboxes)
        # unmatched predictions outside the bin are not counted against it
        keep = ~hit_ignored & (tp | ((parea >= lo) & (parea < hi)))
        tps.append(tp[keep])
        scores.append(pscores[keep])
    if not tps:
        return average_precision(np.zeros(0, dtype=bool), np.zeros(0), n_gt)
    return average_precision(np.concatenate(tps), np.concatenate(scores), n_gt)


def _nanmean(values: Iterable[float]) -> float | None:
    arr = np.asarray(list(values), dtype=np.float64)
    arr = arr[~np.isnan(arr)]
    return round(float(arr.mean()), 4) if len(arr) else None


def evaluate_detections(
    images: Sequence[ImageBoxes],
    class_names: Mapping[int, str] | None = None,
    conf: float = 0.25,
    size_bins: Mapping[str, tuple[float, float]] = SIZE_BINS,
    top: int = 10,
) -> dict[str, Any]:
    """mAP@0.5, mAP@0.5:0.95, AP by size and image-level rates at confidence ``conf``."""
    classes = sorted(
        {int(c) for im in images for c in im.gt_classes} | {int(c) for im in images for c in im.pred_classes}
    )
    gt_classes = sorted({int(c) for im in images for c in im.gt_classes})
    ap = {c: [_class_ap(images, c, float(t), None) for t in IOU_THRESHOLDS] for c in gt_classes}
    out: dict[str, Any] = {
        "images": len(images),
        "gt_boxes": int(sum(len(im.gt_boxes) for im in images)),
        "classes": len(gt_classes),
        "map50": _nanmean(v[0] for v in ap.values()) or 0.0,
        "map50_95": _nanmean(np.mean(v) for v in ap.values()) or 0.0,
    }
    by_size: dict[str, Any] = {}
    for name, rng in size_bins.items():
        n = sum(int(((box_area(im.gt_boxes) >= rng[0]) & (box_area(im.gt_boxes) < rng[1])).sum()) for im in images)
        by_size[name] = {
            "gt_boxes": n,
            "map50": _nanmean(_class_ap(images, c, 0.5, rng) for c in gt_classes),
            "map50_95": _nanmean(
                np.nanmean([_class_ap(images, c, float(t), rng) for t in IOU_THRESHOLDS]) if n else np.nan
                for c in gt_classes
            ),
        }
    out["by_size"] = by_size

    with_logo = [im for im in images if len(im.gt_boxes)]
    without = [im for im in images if not len(im.gt_boxes)]
    flagged = lambda im: bool((im.pred_scores >= conf).any())  # noqa: E731
    out["image_level"] = {
        "conf": conf,
        "images_with_logo": len(with_logo),
        "images_without_logo": len(without),
        "detection_rate": round(float(np.mean([flagged(im) for im in with_logo])), 4) if with_logo else None,
        "false_alarm_rate": round(float(np.mean([flagged(im) for im in without])), 4) if without else None,
    }
    if len(gt_classes) > 1:
        names = class_names or {}
        per_class = sorted(((names.get(c, str(c)), round(float(ap[c][0]), 4)) for c in gt_classes), key=lambda t: (-t[1], t[0]))
        out["best_classes_ap50"] = per_class[:top]
        out["worst_classes_ap50"] = per_class[-top:][::-1]
    out["classes_with_predictions_only"] = len(set(classes) - set(gt_classes))
    return out


def _read_rows(path: Path, n_cols: int) -> np.ndarray:
    if not path.exists() or not path.read_text().strip():
        return np.zeros((0, n_cols))
    rows = np.loadtxt(path, ndmin=2)
    if rows.shape[1] < n_cols:
        raise ValueError(f"{path}: expected {n_cols} columns, got {rows.shape[1]}")
    return rows[:, :n_cols]


def load_yolo_split(label_dir: Path | str, pred_dir: Path | str) -> list[ImageBoxes]:
    """Pair ground-truth labels (``cls cx cy w h``) with predictions (``cls cx cy w h conf``).

    Every label file is one image, including empty ones (images without a
    logo). Prediction files are what ``YOLO.predict(save_txt=True,
    save_conf=True)`` writes; a missing file means no detections.
    """
    label_dir, pred_dir = Path(label_dir), Path(pred_dir)
    images = []
    for label in sorted(label_dir.glob("*.txt")):
        gt = _read_rows(label, 5)
        pred = _read_rows(pred_dir / label.name, 6)
        images.append(
            ImageBoxes(
                image=label.stem,
                gt_boxes=cxcywh_to_xyxy(gt[:, 1:5]),
                gt_classes=gt[:, 0].astype(int),
                pred_boxes=cxcywh_to_xyxy(pred[:, 1:5]),
                pred_classes=pred[:, 0].astype(int),
                pred_scores=pred[:, 5],
            )
        )
    return images
