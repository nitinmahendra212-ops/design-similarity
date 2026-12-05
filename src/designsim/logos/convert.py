"""Convert LogoDet-3K (Pascal VOC XML per image) to the YOLO layout.

LogoDet-3K as extracted::

    LogoDet-3K/<Category>/<Brand>/<n>.jpg
    LogoDet-3K/<Category>/<Brand>/<n>.xml

Output::

    <out>/images/{train,val,test}/<file>.jpg     symlinks (or copies)
    <out>/labels/{train,val,test}/<file>.txt     "class cx cy w h", normalised
    <out>/data.yaml                              for ultralytics
    <out>/classes.json                           class names and per-split counts

The split is made per brand, so every brand with at least three images shows
up in train, val and test. ``single_class=True`` maps every box to one ``logo``
class, which is what the design check needs (is there a logo, and where);
per-brand classes are kept for the full benchmark.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image

SPLITS = ("train", "val", "test")
VOCBox = tuple[str, float, float, float, float]  # name, x1, y1, x2, y2


@dataclass
class LogoImage:
    """A LogoDet-3K image with its size and VOC boxes."""

    path: Path
    category: str
    brand: str
    width: int
    height: int
    boxes: list[VOCBox] = field(default_factory=list)


def parse_voc(xml_path: Path | str) -> tuple[int, int, list[VOCBox]]:
    """Image size and boxes from a VOC annotation. Size is 0 when the file omits it."""
    root = ET.parse(xml_path).getroot()
    size = root.find("size")
    w = int(float(size.findtext("width", "0"))) if size is not None else 0
    h = int(float(size.findtext("height", "0"))) if size is not None else 0
    boxes: list[VOCBox] = []
    for obj in root.iter("object"):
        bb = obj.find("bndbox")
        if bb is None:
            continue
        coords = [float(bb.findtext(k, "nan")) for k in ("xmin", "ymin", "xmax", "ymax")]
        if any(np.isnan(coords)):
            continue
        boxes.append((obj.findtext("name", "").strip(), *coords))
    return w, h, boxes


def scan_logodet(root: Path | str, categories: Sequence[str] | None = None) -> list[LogoImage]:
    """Find every annotated image under ``root``, optionally limited to some top-level categories."""
    root = Path(root)
    wanted = {c.lower() for c in categories} if categories else None
    images: list[LogoImage] = []
    for xml_path in sorted(root.glob("*/*/*.xml")):
        category, brand = xml_path.parent.parent.name, xml_path.parent.name
        if wanted is not None and category.lower() not in wanted:
            continue
        img_path = next((p for p in (xml_path.with_suffix(s) for s in (".jpg", ".jpeg", ".png", ".JPG")) if p.exists()), None)
        if img_path is None:
            continue
        w, h, boxes = parse_voc(xml_path)
        if w <= 0 or h <= 0:
            with Image.open(img_path) as im:
                w, h = im.size
        images.append(LogoImage(img_path, category, brand, w, h, boxes))
    return images


def voc_to_yolo(box: Sequence[float], width: int, height: int) -> tuple[float, float, float, float] | None:
    """(x1, y1, x2, y2) in pixels -> normalised (cx, cy, w, h), clipped to the image; None if degenerate."""
    x1, y1, x2, y2 = box
    x1, x2 = sorted((min(max(x1, 0.0), width), min(max(x2, 0.0), width)))
    y1, y2 = sorted((min(max(y1, 0.0), height), min(max(y2, 0.0), height)))
    if x2 - x1 < 1 or y2 - y1 < 1:
        return None
    return ((x1 + x2) / 2 / width, (y1 + y2) / 2 / height, (x2 - x1) / width, (y2 - y1) / height)


def split_by_brand(
    images: Sequence[LogoImage], val_fraction: float = 0.1, test_fraction: float = 0.1, seed: int = 0
) -> dict[str, list[LogoImage]]:
    """Shuffle each brand's images and cut them into train/val/test.

    Brands with fewer than three images go to train only.
    """
    rng = np.random.default_rng(seed)
    by_brand: dict[tuple[str, str], list[LogoImage]] = defaultdict(list)
    for img in images:
        by_brand[(img.category, img.brand)].append(img)
    out: dict[str, list[LogoImage]] = {s: [] for s in SPLITS}
    for key in sorted(by_brand):
        group = by_brand[key]
        order = rng.permutation(len(group))
        n = len(group)
        if n < 3:
            out["train"].extend(group[i] for i in order)
            continue
        n_val = max(1, int(round(n * val_fraction)))
        n_test = max(1, int(round(n * test_fraction)))
        out["val"].extend(group[i] for i in order[:n_val])
        out["test"].extend(group[i] for i in order[n_val : n_val + n_test])
        out["train"].extend(group[i] for i in order[n_val + n_test :])
    return out


def class_names(images: Iterable[LogoImage], single_class: bool = False) -> list[str]:
    """Sorted brand names, or a single ``logo`` class."""
    if single_class:
        return ["logo"]
    return sorted({img.brand for img in images})


def _safe(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", s).strip("_") or "x"


def _place(src: Path, dst: Path, link: bool) -> None:
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    if link:
        os.symlink(src.resolve(), dst)
    else:
        shutil.copy2(src, dst)


def write_data_yaml(out: Path, names: Sequence[str]) -> Path:
    # YAML accepts JSON strings, which handles brand names with quotes or colons
    """Write the ultralytics ``data.yaml`` for the converted dataset."""
    lines = [
        f"path: {json.dumps(str(out.resolve()))}",
        *(f"{s}: images/{s}" for s in SPLITS),
        f"nc: {len(names)}",
        "names: [" + ", ".join(json.dumps(n) for n in names) + "]",
    ]
    path = out / "data.yaml"
    path.write_text("\n".join(lines) + "\n")
    return path


def convert_logodet(
    root: Path | str,
    out: Path | str,
    categories: Sequence[str] | None = None,
    single_class: bool = False,
    val_fraction: float = 0.1,
    test_fraction: float = 0.1,
    link: bool = True,
    seed: int = 0,
) -> dict[str, object]:
    """Write the YOLO dataset and return a summary (images, boxes and skipped boxes per split)."""
    out = Path(out)
    images = scan_logodet(root, categories)
    if not images:
        raise FileNotFoundError(f"no annotated images found under {root}")
    names = class_names(images, single_class)
    class_id = {n: i for i, n in enumerate(names)}
    splits = split_by_brand(images, val_fraction, test_fraction, seed)

    stats: dict[str, dict[str, int]] = {}
    for split, items in splits.items():
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)
        counts: Counter[str] = Counter()
        for img in items:
            stem = "_".join(_safe(p) for p in (img.category, img.brand, img.path.stem))
            rows = []
            for _name, *box in img.boxes:
                yolo = voc_to_yolo(box, img.width, img.height)
                if yolo is None:
                    counts["skipped_boxes"] += 1
                    continue
                # LogoDet-3K object names occasionally differ from the folder name; the folder is reliable
                cls = 0 if single_class else class_id[img.brand]
                rows.append(f"{cls} " + " ".join(f"{v:.6f}" for v in yolo))
            _place(img.path, out / "images" / split / f"{stem}{img.path.suffix.lower()}", link)
            (out / "labels" / split / f"{stem}.txt").write_text("\n".join(rows) + ("\n" if rows else ""))
            counts["images"] += 1
            counts["boxes"] += len(rows)
        stats[split] = dict(counts)

    write_data_yaml(out, names)
    summary = {
        "source": str(root),
        "categories": sorted({img.category for img in images}),
        "single_class": single_class,
        "classes": len(names),
        "splits": stats,
    }
    (out / "classes.json").write_text(json.dumps({**summary, "names": names}, indent=2) + "\n")
    return summary
