"""Frozen-backbone retrieval baseline on DeepFashion consumer-to-shop.

    python scripts/eval_baseline.py --backbone dinov2_vits14
    python scripts/eval_baseline.py --backbone clip_vit_b32 --split test
    python scripts/eval_baseline.py --synthetic --backbone tiny     # smoke run, no downloads

Embeds the split's consumer photos (queries) and shop photos (gallery), runs
exact cosine search and writes results/baseline_<backbone>.json.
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
from designsim.data import C2SIndex, ImageListDataset  # noqa: E402
from designsim.embed import BACKBONE_NORM, build_backbone, default_device, embed_dataset  # noqa: E402
from designsim.metrics import evaluate_retrieval  # noqa: E402
from designsim.synthetic import make_synthetic_c2s  # noqa: E402


def hardware() -> dict[str, object]:
    info: dict[str, object] = {"platform": platform.platform(), "python": platform.python_version(), "torch": torch.__version__}
    if torch.cuda.is_available():
        info["gpu"] = torch.cuda.get_device_name(0)
    return info


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", default="data/deepfashion_c2s")
    p.add_argument("--backbone", default="dinov2_vits14", choices=sorted(BACKBONE_NORM))
    p.add_argument("--split", default="test")
    p.add_argument("--size", type=int, default=224)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--no-bbox", action="store_true", help="use full images instead of garment crops")
    p.add_argument("--out", default=None)
    p.add_argument("--synthetic", action="store_true")
    args = p.parse_args(argv)

    start = time.perf_counter()
    root = Path(args.root)
    if args.synthetic:
        root = make_synthetic_c2s(Path(tempfile.mkdtemp()) / "c2s", n_items=20)
        args.size = min(args.size, 64)
        args.workers = 0

    index = C2SIndex(root, use_bboxes=not args.no_bbox)
    query, gallery = index.retrieval_sets(args.split)
    mean, std = BACKBONE_NORM[args.backbone]
    tf = eval_transform(args.size, mean, std)
    device = default_device()
    model = build_backbone(args.backbone)

    t0 = time.perf_counter()
    q = embed_dataset(model, ImageListDataset(index, query, tf), args.batch_size, args.workers, device)
    g = embed_dataset(model, ImageListDataset(index, gallery, tf), args.batch_size, args.workers, device)
    embed_s = time.perf_counter() - t0

    metrics = evaluate_retrieval(q.vectors, q.ids, g.vectors, g.ids)
    summary = {
        "experiment": "frozen_baseline",
        "backbone": args.backbone,
        "dataset": "synthetic" if args.synthetic else "deepfashion_c2s",
        "split": args.split,
        "config": {"image_size": args.size, "bbox_crop": not args.no_bbox, "embedding_dim": int(q.vectors.shape[1])},
        "metrics": metrics,
        "embed_seconds": round(embed_s, 1),
        "total_seconds": round(time.perf_counter() - start, 1),
        "device": str(device),
        "hardware": hardware(),
    }
    text = json.dumps(summary, indent=2)
    print(text)
    out = Path(args.out or f"results/baseline_{args.backbone}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text + "\n")
    print(f"wrote {out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
