"""Convert LogoDet-3K to the YOLO dataset layout.

    python scripts/convert_logodet.py --root data/LogoDet-3K --out data/logodet_yolo
    python scripts/convert_logodet.py --categories Clothes Sports --single-class --out data/logos_fashion

Images are symlinked by default (use --copy on filesystems without symlinks).
Prints the split summary as JSON.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from designsim.logos.convert import convert_logodet  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", default="data/LogoDet-3K")
    p.add_argument("--out", default="data/logodet_yolo")
    p.add_argument("--categories", nargs="*", default=None, help="top-level folders to keep, e.g. Clothes")
    p.add_argument("--single-class", action="store_true", help="one 'logo' class instead of one per brand")
    p.add_argument("--val", type=float, default=0.1)
    p.add_argument("--test", type=float, default=0.1)
    p.add_argument("--copy", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)
    summary = convert_logodet(
        args.root, args.out, args.categories, args.single_class, args.val, args.test, link=not args.copy, seed=args.seed
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
