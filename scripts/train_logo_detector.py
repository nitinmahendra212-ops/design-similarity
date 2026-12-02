"""Train a YOLO logo detector on a converted LogoDet-3K dataset.

    python scripts/convert_logodet.py --categories Clothes --out data/logos_clothes
    python scripts/train_logo_detector.py --data data/logos_clothes/data.yaml --model yolo11s.pt
    python scripts/train_logo_detector.py --model runs/logos/train/weights/last.pt --resume true
    python scripts/train_logo_detector.py --synthetic        # CPU smoke run

Evaluates the best checkpoint on the test split and writes
results/logo_detection_<run name>.json. Needs requirements-detect.txt.
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import tempfile
import time
from dataclasses import asdict, fields
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from designsim.logos.convert import convert_logodet  # noqa: E402
from designsim.logos.yolo import YoloConfig, train_detector  # noqa: E402
from designsim.synthetic import make_synthetic_logodet  # noqa: E402


def hardware() -> dict[str, object]:
    info: dict[str, object] = {"platform": platform.platform(), "python": platform.python_version()}
    try:
        import torch

        info["torch"] = torch.__version__
        if torch.cuda.is_available():
            info["gpu"] = torch.cuda.get_device_name(0)
    except ImportError:
        pass
    return info


def parse_args(argv: list[str] | None) -> tuple[argparse.Namespace, YoloConfig]:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default=None)
    p.add_argument("--synthetic", action="store_true")
    defaults = YoloConfig()
    for f in fields(YoloConfig):
        value = getattr(defaults, f.name)
        flag = "--" + f.name.replace("_", "-")
        if isinstance(value, bool):
            p.add_argument(flag, type=lambda s: s.lower() in ("1", "true", "yes"), default=value)
        elif value is None:
            p.add_argument(flag, default=None)
        else:
            p.add_argument(flag, type=type(value), default=value)
    args = p.parse_args(argv)
    return args, YoloConfig(**{f.name: getattr(args, f.name) for f in fields(YoloConfig)})


def main(argv: list[str] | None = None) -> int:
    args, cfg = parse_args(argv)
    start = time.perf_counter()
    if args.synthetic:
        tmp = Path(tempfile.mkdtemp())
        convert_logodet(make_synthetic_logodet(tmp / "src", images_per_brand=4), tmp / "yolo", single_class=True)
        cfg.data, cfg.model, cfg.epochs, cfg.imgsz, cfg.batch = str(tmp / "yolo" / "data.yaml"), "yolo11n.yaml", 1, 64, 4
        cfg.workers, cfg.device, cfg.amp, cfg.plots, cfg.project = 0, "cpu", False, False, str(tmp / "runs")

    dataset_info = None
    classes_file = Path(cfg.data).parent / "classes.json"
    if classes_file.exists():
        info = json.loads(classes_file.read_text())
        dataset_info = {k: info[k] for k in ("categories", "single_class", "classes", "splits") if k in info}

    result = train_detector(cfg)
    summary = {
        "experiment": "logo_detection",
        "dataset": "synthetic" if args.synthetic else "logodet3k",
        "dataset_info": dataset_info,
        "config": asdict(cfg),
        **result,
        "total_seconds": round(time.perf_counter() - start, 1),
        "hardware": hardware(),
    }
    text = json.dumps(summary, indent=2)
    print(text)
    out = Path(args.out or f"results/logo_detection_{cfg.name}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text + "\n")
    print(f"wrote {out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
