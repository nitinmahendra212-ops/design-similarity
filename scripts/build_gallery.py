"""Embed a set of reference images into a FAISS gallery for check_design.

    python scripts/build_gallery.py --checkpoint models/finetune/best.pt --root data/deepfashion_c2s
    python scripts/build_gallery.py --backbone dinov2_vits14 --images-dir data/catalogue --out models/catalogue
    python scripts/build_gallery.py --synthetic --backbone tiny --out /tmp/gallery     # smoke run

With ``--root`` the gallery is the DeepFashion shop images of ``--splits``
(cropped to the garment box), with item ids from the partition file. With
``--images-dir`` every image under the folder is added and its parent folder
name is the item id, so ``<dir>/<item>/<n>.jpg`` groups several photos of one
design. Writes ``<out>.index`` and ``<out>.json``.
"""

from __future__ import annotations

import argparse
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from PIL import Image  # noqa: E402
from torch.utils.data import Dataset  # noqa: E402

from designsim.augment import eval_transform  # noqa: E402
from designsim.data import C2SIndex, ImageListDataset  # noqa: E402
from designsim.embed import BACKBONE_NORM, build_backbone, embed_dataset  # noqa: E402
from designsim.index import GalleryIndex  # noqa: E402
from designsim.logos.yolo import list_images  # noqa: E402
from designsim.model import build_model, load_model, save_model  # noqa: E402
from designsim.synthetic import make_synthetic_c2s  # noqa: E402


class FolderDataset(Dataset):
    def __init__(self, folder: Path, transform: object) -> None:
        self.folder = folder
        self.paths = list_images(folder)
        self.items = [(str(p.relative_to(folder)), p.parent.name if p.parent != folder else p.stem) for p in self.paths]
        self.transform = transform

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i: int) -> tuple[object, str]:
        return self.transform(Image.open(self.paths[i]).convert("RGB")), self.items[i][1]


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = p.add_mutually_exclusive_group()
    src.add_argument("--root", default=None, help="DeepFashion consumer-to-shop root")
    src.add_argument("--images-dir", default=None)
    src.add_argument("--synthetic", action="store_true")
    p.add_argument("--splits", nargs="+", default=["train", "val", "test"])
    p.add_argument("--checkpoint", default=None, help="fine-tuned model; omit to use a frozen --backbone")
    p.add_argument("--backbone", default="dinov2_vits14")
    p.add_argument("--image-size", type=int, default=224)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--kind", default="flat", choices=["flat", "ivf", "hnsw"])
    p.add_argument("--out", default="models/gallery")
    args = p.parse_args(argv)

    start = time.perf_counter()
    if args.synthetic:
        tmp = Path(tempfile.mkdtemp())
        args.root = str(make_synthetic_c2s(tmp / "c2s", n_items=8))
        if args.checkpoint is None and args.backbone == "tiny":
            # a checkpoint exercises the same loading path check_design uses
            args.checkpoint = str(save_model(build_model("tiny", out_dim=32, hidden_dim=0, pretrained=False), tmp / "tiny.pt", "tiny"))
    if args.root is None and args.images_dir is None:
        p.error("pass --root, --images-dir or --synthetic")

    if args.checkpoint:
        model = load_model(args.checkpoint)
        backbone = model.backbone_name
    else:
        model, backbone = build_backbone(args.backbone), args.backbone
    mean, std = BACKBONE_NORM[backbone]
    transform = eval_transform(args.image_size, mean, std)

    if args.images_dir:
        dataset: Dataset = FolderDataset(Path(args.images_dir), transform)
    else:
        index = C2SIndex(args.root)
        items: dict[str, str] = {}
        for split in args.splits:
            items.update(dict(index.retrieval_sets(split)[1]))
        dataset = ImageListDataset(index, sorted(items.items()), transform)

    emb = embed_dataset(model, dataset, batch_size=args.batch_size)
    gallery = GalleryIndex(emb.vectors.shape[1], kind=args.kind)
    gallery.add(emb.vectors, emb.ids, emb.paths)
    gallery.save(args.out)
    print(f"{len(gallery)} images, {len(set(emb.ids))} items, dim {gallery.dim}, {time.perf_counter() - start:.0f}s -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
