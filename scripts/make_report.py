"""Rebuild the README results section from results/*.json.

    python scripts/make_report.py            # updates README.md and results/recall_at_k.png
    python scripts/make_report.py --print    # print the Markdown instead

Runs that have no result file yet show as "–". Example figures are picked up
from results/examples/ (scripts/make_examples.py).
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from designsim.compare import plot_recall_curves  # noqa: E402
from designsim.report import load_results, results_markdown, update_readme  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results-dir", default="results")
    p.add_argument("--readme", default="README.md")
    p.add_argument("--plot", default="results/recall_at_k.png")
    p.add_argument("--print", dest="print_only", action="store_true")
    args = p.parse_args(argv)

    groups = load_results(args.results_dir)
    readme_dir = Path(args.readme).resolve().parent

    def rel(path: Path) -> str:
        return Path(os.path.relpath(path.resolve(), readme_dir)).as_posix()

    retrieval = [r for k in ("frozen_baseline", "finetune") for r in groups.get(k, []) if r.get("dataset") != "synthetic"]
    plot = None
    if retrieval:
        try:
            plot = rel(plot_recall_curves(retrieval, args.plot))
        except ImportError:
            print("matplotlib not installed, skipping the plot", file=sys.stderr)
    section = results_markdown(groups, plot, image_dir=rel(Path(args.results_dir) / "examples"))

    if args.print_only:
        print(section)
        return 0
    changed = update_readme(args.readme, section)
    n_files = sum(len(v) for k, v in groups.items() if k != "examples")
    print(f"{n_files} result files, README {'updated' if changed else 'unchanged'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
