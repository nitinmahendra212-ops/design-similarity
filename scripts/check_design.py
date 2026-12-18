"""Run the design check on one or more photos and print the result as JSON.

    python scripts/check_design.py photo.jpg --checkpoint models/finetune/best.pt --gallery models/gallery \
        --detector runs/logos/clothes_single/weights/best.pt
    python scripts/check_design.py photo.jpg --backbone dinov2_vits14 --gallery models/gallery_frozen

The gallery must be built with the same model (scripts/build_gallery.py).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from designsim.check import DesignChecker  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("images", nargs="+")
    p.add_argument("--gallery", required=True)
    p.add_argument("--checkpoint", default=None)
    p.add_argument("--backbone", default=None, help="frozen backbone when no checkpoint is given")
    p.add_argument("--detector", default=None, help="YOLO weights for logo detection")
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--calibration", default=None, help="thresholds from scripts/calibrate_thresholds.py")
    p.add_argument("--high", type=float, default=None, help="overrides the calibrated or default threshold")
    p.add_argument("--medium", type=float, default=None)
    p.add_argument("--logo-conf", type=float, default=0.35)
    p.add_argument("--image-size", type=int, default=224)
    args = p.parse_args(argv)

    overrides = {k: v for k, v in (("high", args.high), ("medium", args.medium)) if v is not None}
    checker = DesignChecker.from_files(
        args.checkpoint, args.gallery, backbone=args.backbone, detector_weights=args.detector,
        image_size=args.image_size, k=args.k, logo_conf=args.logo_conf, calibration=args.calibration, **overrides,
    )
    results = {path: checker.check(path).to_dict() for path in args.images}
    print(json.dumps(results if len(results) > 1 else next(iter(results.values())), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
