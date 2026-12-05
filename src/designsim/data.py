"""DeepFashion Consumer-to-Shop Clothes Retrieval data.

Expected layout (as extracted from the official release)::

    data/deepfashion_c2s/
        img/CLOTHING/Blouse/id_00000001/comsumer_01.jpg   (sic, the release spells it "comsumer")
        img/CLOTHING/Blouse/id_00000001/shop_01.jpg
        Eval/list_eval_partition.txt
        Anno/list_bbox_consumer2shop.txt                  (optional)

``list_eval_partition.txt`` starts with a row count and a header line, then one
consumer/shop pair per line: ``consumer_path shop_path item_id split``.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset

DEFAULT_ROOT = Path("data/deepfashion_c2s")
PARTITION_FILE = Path("Eval/list_eval_partition.txt")
BBOX_FILE = Path("Anno/list_bbox_consumer2shop.txt")

Transform = Callable[[Image.Image], torch.Tensor]
BBox = tuple[int, int, int, int]


@dataclass(frozen=True)
class Pair:
    """A consumer photo and a shop photo of the same item, as listed in the partition file."""

    consumer: str
    shop: str
    item_id: str
    split: str


def _data_lines(path: Path) -> Iterable[list[str]]:
    with open(path) as f:
        lines = f.read().splitlines()
    # line 0: count, line 1: header
    for line in lines[2:]:
        parts = line.split()
        if parts:
            yield parts


def read_partition(path: Path | str) -> list[Pair]:
    """Parse ``Eval/list_eval_partition.txt`` into pairs."""
    return [Pair(c, s, item, split) for c, s, item, split in _data_lines(Path(path))]


def read_bboxes(path: Path | str) -> dict[str, BBox]:
    """image path -> (x1, y1, x2, y2). Columns: name, clothes_type, source_type, pose_type, x1, y1, x2, y2."""
    out: dict[str, BBox] = {}
    for parts in _data_lines(Path(path)):
        x1, y1, x2, y2 = (int(v) for v in parts[-4:])
        out[parts[0]] = (x1, y1, x2, y2)
    return out


def item_labels(pairs: Iterable[Pair]) -> dict[str, int]:
    """Stable integer label per item id."""
    return {item: i for i, item in enumerate(sorted({p.item_id for p in pairs}))}


class C2SIndex:
    """Parsed annotation files plus helpers to build train pairs and retrieval sets."""

    def __init__(self, root: Path | str = DEFAULT_ROOT, use_bboxes: bool = True) -> None:
        self.root = Path(root)
        self.pairs = read_partition(self.root / PARTITION_FILE)
        bbox_path = self.root / BBOX_FILE
        self.bboxes: dict[str, BBox] = read_bboxes(bbox_path) if use_bboxes and bbox_path.exists() else {}

    def split(self, name: str) -> list[Pair]:
        return [p for p in self.pairs if p.split == name]

    def retrieval_sets(self, split: str = "test") -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
        """Unique (path, item_id) lists for consumer queries and the shop gallery of a split."""
        query: dict[str, str] = {}
        gallery: dict[str, str] = {}
        for p in self.split(split):
            query.setdefault(p.consumer, p.item_id)
            gallery.setdefault(p.shop, p.item_id)
        return sorted(query.items()), sorted(gallery.items())

    def load(self, rel_path: str) -> Image.Image:
        img = Image.open(self.root / rel_path).convert("RGB")
        box = self.bboxes.get(rel_path)
        if box is not None:
            x1, y1, x2, y2 = box
            if x2 > x1 and y2 > y1:
                img = img.crop((x1, y1, x2, y2))
        return img


class PairDataset(Dataset):
    """(consumer image, shop image, item label) triples for metric learning."""

    def __init__(self, index: C2SIndex, split: str, transform: Transform, labels: dict[str, int] | None = None) -> None:
        self.index = index
        self.pairs = index.split(split)
        self.labels = labels if labels is not None else item_labels(self.pairs)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, torch.Tensor, int]:
        p = self.pairs[i]
        return (
            self.transform(self.index.load(p.consumer)),
            self.transform(self.index.load(p.shop)),
            self.labels[p.item_id],
        )


class ImageListDataset(Dataset):
    """Single images with their item id, used for embedding extraction."""

    def __init__(self, index: C2SIndex, items: list[tuple[str, str]], transform: Transform) -> None:
        self.index = index
        self.items = items
        self.transform = transform

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, str]:
        path, item_id = self.items[i]
        return self.transform(self.index.load(path)), item_id
