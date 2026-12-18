"""Gradio demo for the design check.

    pip install -r requirements-demo.txt
    python scripts/demo.py --checkpoint models/finetune/best.pt --gallery models/gallery \
        --image-root data/deepfashion_c2s --detector runs/logos/clothes_single/weights/best.pt
    python scripts/demo.py --synthetic          # tiny untrained model on generated images, for a quick look

On Colab add --share to get a public link.
"""

from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from designsim.augment import eval_transform  # noqa: E402
from designsim.check import DesignChecker  # noqa: E402
from designsim.data import C2SIndex, ImageListDataset  # noqa: E402
from designsim.demo import build_demo  # noqa: E402
from designsim.embed import embed_dataset  # noqa: E402
from designsim.index import GalleryIndex  # noqa: E402
from designsim.model import build_model  # noqa: E402
from designsim.synthetic import make_synthetic_c2s  # noqa: E402


def synthetic_checker(root: Path) -> DesignChecker:
    make_synthetic_c2s(root, n_items=12)
    index = C2SIndex(root)
    _, items = index.retrieval_sets("test")
    model = build_model("tiny", out_dim=32, hidden_dim=0, pretrained=False).eval()
    transform = eval_transform(128)
    emb = embed_dataset(model, ImageListDataset(index, items, transform), batch_size=8, device="cpu")
    gallery = GalleryIndex(emb.vectors.shape[1])
    gallery.add(emb.vectors, emb.ids, emb.paths)
    return DesignChecker(model, gallery, transform, device="cpu")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--gallery", default=None)
    p.add_argument("--image-root", default=None, help="folder gallery paths are relative to")
    p.add_argument("--checkpoint", default=None)
    p.add_argument("--backbone", default=None, help="frozen backbone when no checkpoint is given")
    p.add_argument("--detector", default=None, help="YOLO weights for logo detection")
    p.add_argument("--calibration", default=None, help="thresholds from scripts/calibrate_thresholds.py")
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--image-size", type=int, default=224)
    p.add_argument("--method", choices=["gradcam", "hirescam"], default="gradcam")
    p.add_argument("--synthetic", action="store_true")
    p.add_argument("--share", action="store_true")
    p.add_argument("--port", type=int, default=7860)
    p.add_argument("--no-launch", action="store_true", help="build the app and exit (for tests)")
    args = p.parse_args(argv)

    if args.synthetic:
        root = Path(tempfile.mkdtemp()) / "c2s"
        checker, image_root = synthetic_checker(root), root
    else:
        if args.gallery is None:
            p.error("pass --gallery or --synthetic")
        checker = DesignChecker.from_files(
            args.checkpoint, args.gallery, backbone=args.backbone, detector_weights=args.detector,
            image_size=args.image_size, k=args.k, calibration=args.calibration,
        )
        image_root = args.image_root
    demo = build_demo(checker, image_root, method=args.method)
    if not args.no_launch:
        demo.launch(share=args.share, server_port=args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
