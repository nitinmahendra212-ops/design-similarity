"""Calibrate the high / medium similarity thresholds of check_design.

    python scripts/calibrate_thresholds.py --checkpoint models/finetune/best.pt
    python scripts/calibrate_thresholds.py --backbone dinov2_vits14 --absent-share 0
    python scripts/calibrate_thresholds.py --synthetic        # smoke run, no downloads

Picks the thresholds on the val split and reports how they hold up on the test
split. Writes results/calibration_<backbone>[_frozen].json, which
scripts/check_design.py and scripts/demo.py accept as --calibration.
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch  # noqa: E402

from designsim.augment import eval_transform  # noqa: E402
from designsim.calibrate import level_stats, pick_thresholds, top1_matches  # noqa: E402
from designsim.data import C2SIndex, ImageListDataset  # noqa: E402
from designsim.embed import BACKBONE_NORM, build_backbone, default_device, embed_dataset  # noqa: E402
from designsim.model import load_model  # noqa: E402
from designsim.synthetic import make_synthetic_c2s  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", default="data/deepfashion_c2s")
    p.add_argument("--checkpoint", default=None, help="fine-tuned model; omit to use a frozen --backbone")
    p.add_argument("--backbone", default="dinov2_vits14", choices=sorted(BACKBONE_NORM))
    p.add_argument("--high-precision", type=float, default=0.9)
    p.add_argument("--medium-precision", type=float, default=0.6)
    p.add_argument("--absent-share", type=float, default=0.5, help="share of query items removed from the gallery")
    p.add_argument("--min-support", type=int, default=20, help="fewest queries a threshold may rest on")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--size", type=int, default=224)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--out", default=None)
    p.add_argument("--synthetic", action="store_true")
    args = p.parse_args(argv)

    start = time.perf_counter()
    root = Path(args.root)
    if args.synthetic:
        root = make_synthetic_c2s(Path(tempfile.mkdtemp()) / "c2s", n_items=40, val_fraction=0.5)
        args.size, args.workers, args.min_support = min(args.size, 64), 0, 1
        if args.checkpoint is None:
            args.backbone = "tiny"

    if args.checkpoint:
        model = load_model(args.checkpoint)
        backbone = model.backbone_name
    else:
        model, backbone = build_backbone(args.backbone), args.backbone
    index = C2SIndex(root)
    transform = eval_transform(args.size, *BACKBONE_NORM[backbone])
    device = default_device()

    top1 = {}
    for split in ("val", "test"):
        sets = index.retrieval_sets(split)
        if not all(sets):
            p.error(f"no {split} pairs in {root}")
        query, gallery = (
            embed_dataset(model, ImageListDataset(index, items, transform), args.batch_size, args.workers, device)
            for items in sets
        )
        top1[split] = top1_matches(query, gallery, args.absent_share, args.seed)

    thresholds = pick_thresholds(*top1["val"], args.high_precision, args.medium_precision, args.min_support)
    summary = {
        "experiment": "calibration",
        "backbone": backbone,
        "fine_tuned": args.checkpoint is not None,
        "dataset": "synthetic" if args.synthetic else "deepfashion_c2s",
        "config": {
            "high_precision": args.high_precision,
            "medium_precision": args.medium_precision,
            "absent_share": args.absent_share,
            "min_support": args.min_support,
            "seed": args.seed,
            "image_size": args.size,
        },
        "thresholds": thresholds,
        "levels": {split: level_stats(*pair, thresholds) for split, pair in top1.items()},
        "total_seconds": round(time.perf_counter() - start, 1),
        "hardware": {
            "platform": platform.platform(),
            "torch": torch.__version__,
            "device": torch.cuda.get_device_name(0) if device.type == "cuda" else str(device),
        },
    }
    text = json.dumps(summary, indent=2)
    print(text)
    suffix = "" if args.checkpoint else "_frozen"
    out = Path(args.out or f"results/calibration_{backbone}{suffix}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text + "\n")
    print(f"wrote {out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
