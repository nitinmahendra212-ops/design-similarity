"""Fine-tune a backbone + projection head on DeepFashion consumer-to-shop.

    python scripts/train.py --backbone dinov2_vits14 --loss infonce --epochs 10
    python scripts/train.py --backbone dinov2_vits14 --resume models/finetune/last.pt
    python scripts/train.py --synthetic --backbone tiny --epochs 2       # smoke run on CPU

Selects the best epoch on the val split, then scores that checkpoint on the
test split and writes results/finetune_<backbone>_<loss>.json.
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

import torch  # noqa: E402

from designsim.data import C2SIndex  # noqa: E402
from designsim.embed import BACKBONE_NORM  # noqa: E402
from designsim.model import load_model  # noqa: E402
from designsim.synthetic import make_synthetic_c2s  # noqa: E402
from designsim.train import TrainConfig, Trainer  # noqa: E402


def hardware() -> dict[str, object]:
    info: dict[str, object] = {"platform": platform.platform(), "python": platform.python_version(), "torch": torch.__version__}
    if torch.cuda.is_available():
        info["gpu"] = torch.cuda.get_device_name(0)
    return info


def parse_args(argv: list[str] | None) -> tuple[argparse.Namespace, TrainConfig]:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", default="data/deepfashion_c2s")
    p.add_argument("--resume", default=None)
    p.add_argument("--out", default=None)
    p.add_argument("--device", default=None)
    p.add_argument("--synthetic", action="store_true")
    defaults = TrainConfig()
    for f in fields(TrainConfig):
        flag = "--" + f.name.replace("_", "-")
        value = getattr(defaults, f.name)
        if isinstance(value, bool):
            p.add_argument(flag, type=lambda s: s.lower() in ("1", "true", "yes"), default=value)
        elif f.name == "backbone":
            p.add_argument(flag, default=value, choices=sorted(BACKBONE_NORM))
        elif value is None or f.name == "margin":
            p.add_argument(flag, type=lambda s: None if s.lower() == "none" else float(s) if "." in s else int(s), default=value)
        else:
            p.add_argument(flag, type=type(value), default=value)
    args = p.parse_args(argv)
    cfg = TrainConfig(**{f.name: getattr(args, f.name) for f in fields(TrainConfig)})
    return args, cfg


def main(argv: list[str] | None = None) -> int:
    args, cfg = parse_args(argv)
    start = time.perf_counter()
    root = Path(args.root)
    if args.synthetic:
        root = make_synthetic_c2s(Path(tempfile.mkdtemp()) / "c2s", n_items=24, consumers_per_item=3)
        cfg.image_size, cfg.workers, cfg.eval_split, cfg.pretrained = min(cfg.image_size, 64), 0, "test", False

    index = C2SIndex(root, use_bboxes=cfg.use_bboxes)
    trainer = Trainer(cfg, index, args.device)
    if args.resume:
        trainer.resume(args.resume)
    result = trainer.fit()

    # score the best checkpoint on the held-out split
    trainer.model.load_state_dict(load_model(result.checkpoint).state_dict())
    test_split = "test"
    test_metrics = trainer.evaluate(test_split)

    summary = {
        "experiment": "finetune",
        "backbone": cfg.backbone,
        "loss": cfg.loss,
        "dataset": "synthetic" if args.synthetic else "deepfashion_c2s",
        "train_pairs": len(trainer.train_ds),
        "config": asdict(cfg),
        "best_epoch": result.best_epoch,
        "val_metrics": result.best_metrics,
        "test_split": test_split,
        "metrics": test_metrics,
        "history": result.history,
        "train_seconds": result.seconds,
        "total_seconds": round(time.perf_counter() - start, 1),
        "device": str(trainer.device),
        "hardware": hardware(),
    }
    text = json.dumps(summary, indent=2)
    print(text)
    out = Path(args.out or f"results/finetune_{cfg.backbone}_{cfg.loss}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text + "\n")
    print(f"wrote {out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
