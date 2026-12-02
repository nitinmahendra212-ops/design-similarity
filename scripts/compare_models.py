"""Fine-tuned model vs its frozen backbone on the same consumer-to-shop queries.

    python scripts/compare_models.py --checkpoint models/finetune/best.pt
    python scripts/compare_models.py --table-only          # just the table + plot from results/*.json
    python scripts/compare_models.py --synthetic           # smoke run, CPU, no downloads

Embeds the split's queries and gallery with both models, then reports overall
and per-category Recall@1/10, the number of queries the fine-tuned model fixes
or breaks at Recall@1, and a sample of each for inspection. Writes
results/compare_<backbone>.json, and from all result files in --results-dir a
markdown table (printed) and results/recall_at_k.png.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from designsim.augment import eval_transform  # noqa: E402
from designsim.compare import (  # noqa: E402
    category_of,
    compare_rankings,
    first_hit_ranks,
    load_results,
    plot_recall_curves,
    results_table,
)
from designsim.data import C2SIndex, ImageListDataset  # noqa: E402
from designsim.embed import BACKBONE_NORM, build_backbone, default_device, embed_dataset  # noqa: E402
from designsim.model import build_model, load_model, save_model  # noqa: E402
from designsim.synthetic import make_synthetic_c2s  # noqa: E402


def write_summary_figures(results_dir: Path, plot_path: Path) -> None:
    results = load_results(results_dir.glob("*.json"))
    if not results:
        print(f"no result files in {results_dir}")
        return
    print(results_table(results))
    try:
        print(f"wrote {plot_recall_curves(results, plot_path)}", file=sys.stderr)
    except ImportError:
        print("matplotlib not installed, skipping the plot", file=sys.stderr)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", default="data/deepfashion_c2s")
    p.add_argument("--checkpoint", default="models/finetune/best.pt")
    p.add_argument("--split", default="test")
    p.add_argument("--size", type=int, default=224)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--no-bbox", action="store_true")
    p.add_argument("--examples", type=int, default=20, help="fixed/broken query paths to keep")
    p.add_argument("--results-dir", default="results")
    p.add_argument("--out", default=None)
    p.add_argument("--plot", default="results/recall_at_k.png")
    p.add_argument("--table-only", action="store_true")
    p.add_argument("--synthetic", action="store_true")
    args = p.parse_args(argv)

    if args.table_only:
        write_summary_figures(Path(args.results_dir), Path(args.plot))
        return 0

    start = time.perf_counter()
    root, checkpoint = Path(args.root), Path(args.checkpoint)
    if args.synthetic:
        tmp = Path(tempfile.mkdtemp())
        root = make_synthetic_c2s(tmp / "c2s", n_items=16)
        torch.manual_seed(0)
        checkpoint = save_model(build_model("tiny", out_dim=32, hidden_dim=64, pretrained=False), tmp / "best.pt", "tiny")
        args.size, args.workers = 64, 0

    tuned = load_model(checkpoint)
    backbone_name = torch.load(checkpoint, map_location="cpu", weights_only=False)["backbone"]
    frozen = tuned.backbone if args.synthetic else build_backbone(backbone_name)

    index = C2SIndex(root, use_bboxes=not args.no_bbox)
    query, gallery = index.retrieval_sets(args.split)
    mean, std = BACKBONE_NORM[backbone_name]
    tf = eval_transform(args.size, mean, std)
    device = default_device()
    q_ds, g_ds = ImageListDataset(index, query, tf), ImageListDataset(index, gallery, tf)

    ranks = {}
    for name, model in (("frozen", frozen), ("finetuned", tuned)):
        q = embed_dataset(model, q_ds, args.batch_size, args.workers, device)
        g = embed_dataset(model, g_ds, args.batch_size, args.workers, device)
        ranks[name] = first_hit_ranks(q.vectors, q.ids, g.vectors, g.ids, depth=50)
        print(f"{name}: recall@1 {np.mean(ranks[name] == 1):.4f}", file=sys.stderr)

    paths = [p for p, _ in query]
    cmp = compare_rankings(ranks["frozen"], ranks["finetuned"], [category_of(p) for p in paths], ks=(1, 10), min_queries=20)
    hit_a, hit_b = ranks["frozen"] == 1, ranks["finetuned"] == 1
    summary = {
        "experiment": "compare_frozen_finetuned",
        "backbone": backbone_name,
        "checkpoint": str(checkpoint),
        "dataset": "synthetic" if args.synthetic else "deepfashion_c2s",
        "split": args.split,
        "model_a": "frozen",
        "model_b": "finetuned",
        **cmp,
        "examples": {
            "fixed": [paths[i] for i in np.flatnonzero(~hit_a & hit_b)[: args.examples]],
            "broken": [paths[i] for i in np.flatnonzero(hit_a & ~hit_b)[: args.examples]],
        },
        "total_seconds": round(time.perf_counter() - start, 1),
        "device": str(device),
    }
    text = json.dumps(summary, indent=2)
    print(text)
    out = Path(args.out or f"{args.results_dir}/compare_{backbone_name}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text + "\n")
    print(f"wrote {out}", file=sys.stderr)
    if not args.synthetic:
        write_summary_figures(Path(args.results_dir), Path(args.plot))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
