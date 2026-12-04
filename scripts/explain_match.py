"""Grad-CAM heatmaps for a photo's closest gallery matches.

    python scripts/explain_match.py photo.jpg --checkpoint models/finetune/best.pt \
        --gallery models/gallery --image-root data/deepfashion_c2s --out results/explain/photo.png
    python scripts/explain_match.py photo.jpg --backbone dinov2_vits14 --gallery models/gallery_frozen \
        --image-root data/deepfashion_c2s --method hirescam

Each row shows the query with the regions that raise its similarity to one
match, the same for the match, and the match photo. --image-root is the folder
the gallery paths are relative to (--root or --images-dir of build_gallery.py).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from designsim.check import DesignChecker  # noqa: E402
from designsim.explain import explain_matches, save_explanation_grid  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("image")
    p.add_argument("--gallery", required=True)
    p.add_argument("--image-root", default=None, help="folder gallery paths are relative to")
    p.add_argument("--checkpoint", default=None)
    p.add_argument("--backbone", default=None, help="frozen backbone when no checkpoint is given")
    p.add_argument("--n", type=int, default=3, help="number of matches to explain")
    p.add_argument("--method", choices=["gradcam", "hirescam"], default="gradcam")
    p.add_argument("--image-size", type=int, default=224)
    p.add_argument("--device", default=None)
    p.add_argument("--out", default=None, help="PNG path (default: results/explain/<image name>.png)")
    args = p.parse_args(argv)

    checker = DesignChecker.from_files(
        args.checkpoint, args.gallery, backbone=args.backbone, image_size=args.image_size, k=args.n, device=args.device
    )
    explanations = explain_matches(checker, args.image, args.image_root, n=args.n, method=args.method)
    out = args.out or f"results/explain/{Path(args.image).stem}.png"
    save_explanation_grid(explanations, out, title=f"{Path(args.image).name} ({args.method})")
    for ex in explanations:
        print(f"{ex.item_id}  cos {ex.similarity:.4f}")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
