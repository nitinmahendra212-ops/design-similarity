"""Save example design-check outputs (figure + JSON) for the README.

    python scripts/make_examples.py --checkpoint models/finetune/best.pt --gallery models/gallery \
        --root data/deepfashion_c2s --detector runs/logos/clothes_single/weights/best.pt --n 6
    python scripts/make_examples.py photo1.jpg photo2.jpg --checkpoint ... --gallery ... --root data/deepfashion_c2s
    python scripts/make_examples.py --synthetic        # untrained tiny model on generated images

Without image arguments, --n consumer photos of distinct items are sampled from
--split, so each figure also shows whether the top match is the right garment.
Writes results/examples/<name>.png and results/examples/examples.json.
"""

from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch  # noqa: E402

from designsim.augment import eval_transform  # noqa: E402
from designsim.check import DesignChecker  # noqa: E402
from designsim.data import C2SIndex, ImageListDataset  # noqa: E402
from designsim.embed import embed_dataset  # noqa: E402
from designsim.examples import ExampleQuery, make_examples, sample_queries  # noqa: E402
from designsim.index import GalleryIndex  # noqa: E402
from designsim.model import build_model  # noqa: E402
from designsim.synthetic import make_synthetic_c2s  # noqa: E402


def synthetic_checker(root: Path) -> DesignChecker:
    make_synthetic_c2s(root, n_items=12)
    index = C2SIndex(root)
    _, items = index.retrieval_sets("test")
    torch.manual_seed(0)
    model = build_model("tiny", out_dim=32, hidden_dim=0, pretrained=False).eval()
    transform = eval_transform(128)
    emb = embed_dataset(model, ImageListDataset(index, items, transform), batch_size=8, device="cpu")
    gallery = GalleryIndex(emb.vectors.shape[1])
    gallery.add(emb.vectors, emb.ids, emb.paths)
    return DesignChecker(model, gallery, transform, device="cpu")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("images", nargs="*", help="photos to check; default: sample from --split")
    p.add_argument("--root", default="data/deepfashion_c2s", help="dataset root, also used to open gallery images")
    p.add_argument("--split", default="test")
    p.add_argument("--n", type=int, default=6)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--gallery", default="models/gallery")
    p.add_argument("--checkpoint", default=None)
    p.add_argument("--backbone", default=None, help="frozen backbone when no checkpoint is given")
    p.add_argument("--detector", default=None, help="YOLO weights for logo detection")
    p.add_argument("--method", default="gradcam", choices=["gradcam", "hirescam"])
    p.add_argument("--no-explain", action="store_true")
    p.add_argument("--out-dir", default="results/examples")
    p.add_argument("--synthetic", action="store_true")
    args = p.parse_args(argv)

    root = Path(args.root)
    if args.synthetic:
        root = Path(tempfile.mkdtemp()) / "c2s"
        checker = synthetic_checker(root)
    else:
        checker = DesignChecker.from_files(
            args.checkpoint, args.gallery, backbone=args.backbone, detector_weights=args.detector
        )

    if args.images:
        queries = [ExampleQuery(Path(x)) for x in args.images]
    else:
        query, _ = C2SIndex(root).retrieval_sets(args.split)
        queries = sample_queries(query, root, n=args.n, seed=args.seed)

    records = make_examples(checker, queries, args.out_dir, image_root=root, explain=not args.no_explain,
                            method=args.method)
    for r in records:
        correct = "" if "top1_correct" not in r else ("  correct" if r["top1_correct"] else "  wrong")
        print(f"{r['figure']}: {r['level']} {r['similarity']:.3f}{correct}")
    print(f"wrote {len(records)} examples to {args.out_dir}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
