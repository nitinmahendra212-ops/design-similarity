"""YOLO logo detector training and evaluation (ultralytics).

``ultralytics`` is imported lazily so the rest of the package and the tests do
not depend on it; install it with ``pip install -r requirements-detect.txt``.

Defaults that differ from ultralytics' COCO settings:

- ``fliplr=0``: logos are mostly text or asymmetric marks, and a mirrored logo
  is a different (often invalid) logo, so horizontal flips teach the wrong thing
- ``scale=0.7`` and ``degrees=5``: logos on clothing are small and slightly
  rotated relative to the camera, more so than in product shots
- ``patience=15`` early stopping on validation mAP@0.5:0.95
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

DEFAULT_MODEL = "yolo11s.pt"


@dataclass
class YoloConfig:
    """Training settings for the logo detector; defaults are tuned for logos on clothing."""

    data: str = "data/logodet_yolo/data.yaml"
    model: str = DEFAULT_MODEL
    epochs: int = 50
    imgsz: int = 640
    batch: int = 32
    patience: int = 15
    optimizer: str = "auto"
    lr0: float = 0.01
    cos_lr: bool = True
    fliplr: float = 0.0
    scale: float = 0.7
    degrees: float = 5.0
    mosaic: float = 1.0
    close_mosaic: int = 10
    cache: bool = False
    workers: int = 4
    device: str | None = None
    amp: bool = True
    seed: int = 0
    project: str = "runs/logos"
    name: str = "train"
    plots: bool = True
    resume: bool = False  # with model=<run>/weights/last.pt, continue an interrupted run

    def train_kwargs(self) -> dict[str, Any]:
        kwargs = asdict(self)
        kwargs.pop("model")
        # ultralytics nests relative project dirs under its own runs dir
        kwargs["project"] = str(Path(self.project).resolve())
        kwargs["exist_ok"] = True
        if kwargs["device"] is None:
            kwargs.pop("device")
        return kwargs


def detection_summary(metrics: Any, top: int = 10) -> dict[str, Any]:
    """Pull the numbers worth keeping out of an ultralytics ``DetMetrics``.

    Includes overall mAP@0.5, mAP@0.5:0.95, precision and recall, per-image
    speed, and when there are several classes the best and worst classes by
    mAP@0.5:0.95 (classes absent from the split are left out).
    """
    box = metrics.box
    out: dict[str, Any] = {
        "map50": round(float(box.map50), 4),
        "map50_95": round(float(box.map), 4),
        "precision": round(float(box.mp), 4),
        "recall": round(float(box.mr), 4),
        "speed_ms": {k: round(float(v), 2) for k, v in dict(getattr(metrics, "speed", {}) or {}).items()},
    }
    names = getattr(metrics, "names", None) or {}
    class_idx = list(getattr(box, "ap_class_index", []))
    if len(names) > 1 and class_idx:
        per_class = sorted(
            ((names[int(c)], round(float(box.maps[int(c)]), 4)) for c in class_idx), key=lambda t: (-t[1], t[0])
        )
        out["classes_evaluated"] = len(per_class)
        out["best_classes"] = per_class[:top]
        out["worst_classes"] = per_class[-top:][::-1]
    return out


def _yolo_class() -> Any:
    try:
        from ultralytics import YOLO
    except ImportError as e:  # pragma: no cover - depends on the environment
        raise ImportError("logo detection needs ultralytics: pip install -r requirements-detect.txt") from e
    return YOLO


def train_detector(cfg: YoloConfig, yolo_cls: Any = None, test_split: str = "test") -> dict[str, Any]:
    """Train, then evaluate the best checkpoint on ``test_split``. Returns a summary dict."""
    yolo = yolo_cls or _yolo_class()
    model = yolo(cfg.model)
    val_metrics = model.train(**cfg.train_kwargs())
    best = Path(getattr(model.trainer, "best", "") or "")
    eval_model = yolo(str(best)) if best.is_file() else model
    test_metrics = eval_model.val(
        data=cfg.data,
        split=test_split,
        imgsz=cfg.imgsz,
        batch=cfg.batch,
        plots=False,
        **({"device": cfg.device} if cfg.device else {}),
    )
    return {
        "weights": str(best) if best.is_file() else None,
        "run_dir": str(getattr(model.trainer, "save_dir", "")),
        "epochs_run": int(getattr(model.trainer, "epoch", cfg.epochs - 1)) + 1,
        "val": detection_summary(val_metrics) if val_metrics is not None else None,
        "test_split": test_split,
        "test": detection_summary(test_metrics),
    }


IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def load_detector(weights: Path | str, yolo_cls: Any = None) -> Any:
    """Load YOLO weights (``yolo_cls`` lets tests pass a fake)."""
    return (yolo_cls or _yolo_class())(str(weights))


def predict_to_dir(
    model: Any,
    images: Sequence[Path],
    out_dir: Path | str,
    conf: float = 0.001,
    imgsz: int = 640,
    batch: int = 32,
    device: str | None = None,
) -> Path:
    """Write ``cls cx cy w h conf`` per detection (normalised) to ``<out_dir>/<stem>.txt``.

    A low ``conf`` keeps the whole precision-recall curve for mAP; thresholds
    are applied afterwards. Images without detections get an empty file.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    kwargs: dict[str, Any] = {"conf": conf, "imgsz": imgsz, "verbose": False}
    if device:
        kwargs["device"] = device
    for start in range(0, len(images), batch):
        chunk = [str(p) for p in images[start : start + batch]]
        for path, result in zip(chunk, model.predict(chunk, **kwargs), strict=True):
            boxes = result.boxes
            cls = to_numpy(boxes.cls).reshape(-1)
            xywhn = to_numpy(boxes.xywhn).reshape(-1, 4)
            scores = to_numpy(boxes.conf).reshape(-1)
            lines = [f"{int(c)} {x:.6f} {y:.6f} {w:.6f} {h:.6f} {s:.5f}" for c, (x, y, w, h), s in zip(cls, xywhn, scores, strict=True)]
            (out / f"{Path(path).stem}.txt").write_text("".join(line + "\n" for line in lines))
    return out


def list_images(folder: Path | str) -> list[Path]:
    """Image files under ``folder``, recursively and sorted."""
    return sorted(p for p in Path(folder).rglob("*") if p.suffix.lower() in IMAGE_SUFFIXES)


def to_numpy(x: Any) -> np.ndarray:
    """Tensor or array-like to a float64 numpy array."""
    if hasattr(x, "detach"):
        x = x.detach().cpu().numpy()
    return np.asarray(x, dtype=np.float64)
