"""Evaluate a trained logo detector: mAP, AP by logo size and image-level rates.

    python scripts/eval_logo_detector.py --weights runs/logos/clothes_single/weights/best.pt \
        --data data/logos_clothes_single/data.yaml --name clothes_single
    python scripts/eval_logo_detector.py ... --negatives data/no_logo_photos --max-negatives 500
    python scripts/eval_logo_detector.py --pred-dir preds/ --data ...   # score existing predictions

Predicts on the ``--split`` images at a low confidence, writes one YOLO text
file per image, and scores them against the split's labels (see
designsim.logos.evaluate). LogoDet-3K has no images without logos, so the false
alarm rate is only reported when ``--negatives`` points at a folder of photos
without logos (for example plain garments). Writes results/logo_eval_<name>.json.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from designsim.logos.evaluate import evaluate_detections, load_yolo_split  # noqa: E402
from designsim.logos.yolo import list_images, load_detector, predict_to_dir  # noqa: E402


def read_data_yaml(path: Path) -> tuple[Path, list[str]]:
    """Dataset root and class names from the converter's data.yaml (JSON-quoted values)."""
    text = path.read_text()
    root_match = re.search(r"^path:\s*(.+)$", text, re.M)
    names_match = re.search(r"^names:\s*(\[.*\])$", text, re.M)
    root = Path(json.loads(root_match.group(1))) if root_match else path.parent
    names = json.loads(names_match.group(1)) if names_match else []
    return root, names


def main(argv: list[str] | None = None, yolo_cls: object = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--weights", default=None)
    p.add_argument("--data", required=True, help="data.yaml written by convert_logodet.py")
    p.add_argument("--split", default="test")
    p.add_argument("--pred-dir", default=None, help="existing predictions; skips running the model")
    p.add_argument("--negatives", default=None, help="folder of images without logos")
    p.add_argument("--max-negatives", type=int, default=500)
    p.add_argument("--conf", type=float, default=0.25, help="threshold for the image-level rates")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--device", default=None)
    p.add_argument("--name", default="logos")
    p.add_argument("--out", default=None)
    args = p.parse_args(argv)

    start = time.perf_counter()
    root, names = read_data_yaml(Path(args.data))
    label_dir = root / "labels" / args.split
    work = Path(args.pred_dir) if args.pred_dir else Path("runs/logo_eval") / args.name
    neg_images = list_images(args.negatives)[: args.max_negatives] if args.negatives else []
    neg_labels = work / "negative_labels"

    if args.pred_dir is None:
        if not args.weights:
            p.error("--weights is required unless --pred-dir is given")
        model = load_detector(args.weights, yolo_cls)
        common = dict(imgsz=args.imgsz, batch=args.batch, device=args.device)
        predict_to_dir(model, list_images(root / "images" / args.split), work / "pred", **common)
        if neg_images:
            predict_to_dir(model, neg_images, work / "negative_pred", **common)
    pred_seconds = time.perf_counter() - start

    images = load_yolo_split(label_dir, work / "pred")
    if neg_images:
        neg_labels.mkdir(parents=True, exist_ok=True)
        for img in neg_images:
            (neg_labels / f"{img.stem}.txt").write_text("")
        images += load_yolo_split(neg_labels, work / "negative_pred")

    metrics = evaluate_detections(images, dict(enumerate(names)), conf=args.conf)
    summary = {
        "experiment": "logo_eval",
        "name": args.name,
        "weights": args.weights,
        "data": args.data,
        "split": args.split,
        "classes": len(names),
        "negatives": len(neg_images),
        **metrics,
        "seconds": {"predict": round(pred_seconds, 1), "total": round(time.perf_counter() - start, 1)},
    }
    text = json.dumps(summary, indent=2)
    print(text)
    out = Path(args.out or f"results/logo_eval_{args.name}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text + "\n")
    print(f"wrote {out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
