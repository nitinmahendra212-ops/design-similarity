"""Tiny synthetic consumer-to-shop dataset written in the DeepFashion layout.

Each item is a procedurally drawn "garment": a base colour, a stripe pattern and
a motif. The shop image is a clean centred render; consumer images are the same
design placed off-centre on a cluttered background with lighting changes and
noise. Small enough for unit tests, but a good embedding still has to beat
chance on it.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter

from designsim.data import BBOX_FILE, PARTITION_FILE

SIZE = 64


def _design(rng: np.random.Generator) -> dict:
    return {
        "base": tuple(int(c) for c in rng.integers(30, 225, 3)),
        "stripe": tuple(int(c) for c in rng.integers(0, 255, 3)),
        "period": int(rng.integers(4, 12)),
        "vertical": bool(rng.random() < 0.5),
        "motif": int(rng.integers(0, 3)),
        "motif_colour": tuple(int(c) for c in rng.integers(0, 255, 3)),
    }


def render_garment(design: dict, size: int = SIZE) -> Image.Image:
    """Draw a garment from a design dict (base colour, stripes, motif)."""
    img = Image.new("RGB", (size, size), design["base"])
    draw = ImageDraw.Draw(img)
    p = design["period"]
    for k in range(0, size, p):
        box = (k, 0, k + p // 2, size) if design["vertical"] else (0, k, size, k + p // 2)
        draw.rectangle(box, fill=design["stripe"])
    c, r = size // 2, size // 5
    if design["motif"] == 0:
        draw.ellipse((c - r, c - r, c + r, c + r), fill=design["motif_colour"])
    elif design["motif"] == 1:
        draw.rectangle((c - r, c - r, c + r, c + r), fill=design["motif_colour"])
    else:
        draw.polygon([(c, c - r), (c + r, c + r), (c - r, c + r)], fill=design["motif_colour"])
    return img


def consumer_view(garment: Image.Image, rng: np.random.Generator, canvas: int = 96) -> tuple[Image.Image, tuple[int, int, int, int]]:
    """Place the garment on a noisy background with a lighting change. Returns image and bbox."""
    bg = rng.integers(0, 255, (canvas, canvas, 3), dtype=np.uint8)
    img = Image.fromarray(bg).filter(ImageFilter.GaussianBlur(3))
    scale = rng.uniform(0.8, 1.1)
    side = int(garment.width * scale)
    g = garment.resize((side, side)).rotate(float(rng.uniform(-12, 12)), expand=False, fillcolor=(128, 128, 128))
    g = ImageEnhance.Brightness(g).enhance(float(rng.uniform(0.7, 1.3)))
    x = int(rng.integers(0, canvas - side + 1))
    y = int(rng.integers(0, canvas - side + 1))
    img.paste(g, (x, y))
    arr = np.asarray(img).astype(np.int16) + rng.normal(0, 8, (canvas, canvas, 3)).astype(np.int16)
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)), (x, y, x + side, y + side)


def make_synthetic_c2s(
    root: Path | str,
    n_items: int = 12,
    consumers_per_item: int = 2,
    test_fraction: float = 0.5,
    seed: int = 0,
    val_fraction: float = 0.0,
) -> Path:
    """Write images plus ``Eval/list_eval_partition.txt`` and ``Anno/list_bbox_consumer2shop.txt``."""
    root = Path(root)
    rng = np.random.default_rng(seed)
    n_test = int(round(n_items * test_fraction))
    n_val = int(round(n_items * val_fraction))
    splits = ["train"] * max(n_items - n_test - n_val, 0) + ["val"] * n_val + ["test"] * n_test
    if len(splits) != n_items:
        raise ValueError("test_fraction + val_fraction must not exceed 1")
    pair_lines: list[str] = []
    bbox_lines: list[str] = []
    for i in range(n_items):
        item_id = f"id_{i + 1:08d}"
        split = splits[i]
        folder = Path("img/CLOTHING/Synthetic") / item_id
        (root / folder).mkdir(parents=True, exist_ok=True)
        garment = render_garment(_design(rng))
        shop_rel = (folder / "shop_01.jpg").as_posix()
        garment.save(root / shop_rel, quality=95)
        bbox_lines.append(f"{shop_rel} 1 1 1 0 0 {SIZE} {SIZE}")
        for j in range(consumers_per_item):
            img, box = consumer_view(garment, rng)
            rel = (folder / f"comsumer_{j + 1:02d}.jpg").as_posix()
            img.save(root / rel, quality=90)
            bbox_lines.append(f"{rel} 1 2 1 {box[0]} {box[1]} {box[2]} {box[3]}")
            pair_lines.append(f"{rel} {shop_rel} {item_id} {split}")

    (root / PARTITION_FILE).parent.mkdir(parents=True, exist_ok=True)
    (root / PARTITION_FILE).write_text(
        f"{len(pair_lines)}\nimage_pair_name_1 image_pair_name_2 item_id evaluation_status\n" + "\n".join(pair_lines) + "\n"
    )
    (root / BBOX_FILE).parent.mkdir(parents=True, exist_ok=True)
    (root / BBOX_FILE).write_text(
        f"{len(bbox_lines)}\nimage_name clothes_type source_type pose_type x_1 y_1 x_2 y_2\n" + "\n".join(bbox_lines) + "\n"
    )
    return root


def make_synthetic_logodet(
    root: Path | str,
    brands: dict[str, list[str]] | None = None,
    images_per_brand: int = 5,
    size: int = 96,
    seed: int = 0,
) -> Path:
    """Write a LogoDet-3K style tree: ``<Category>/<Brand>/<n>.jpg`` plus VOC ``<n>.xml``.

    Each brand's "logo" is a fixed coloured shape pasted once or twice per image
    on a garment background. Some files omit the image size, as a few real ones do.
    """
    root = Path(root)
    rng = np.random.default_rng(seed)
    brands = brands or {"Clothes": ["Acme", "Brand Two"], "Food": ["Snacko"]}
    for category, names in brands.items():
        for brand in names:
            colour = tuple(int(c) for c in rng.integers(0, 255, 3))
            shape = int(rng.integers(0, 2))
            folder = root / category / brand
            folder.mkdir(parents=True, exist_ok=True)
            for n in range(1, images_per_brand + 1):
                img = render_garment(_design(rng), size)
                draw = ImageDraw.Draw(img)
                objects = []
                for _ in range(int(rng.integers(1, 3))):
                    side = int(rng.integers(12, 28))
                    x, y = (int(v) for v in rng.integers(0, size - side, 2))
                    box = (x, y, x + side, y + side)
                    (draw.ellipse if shape == 0 else draw.rectangle)(box, fill=colour, outline=(0, 0, 0))
                    objects.append(
                        f"<object><name>{brand}</name><bndbox><xmin>{box[0]}</xmin><ymin>{box[1]}</ymin>"
                        f"<xmax>{box[2]}</xmax><ymax>{box[3]}</ymax></bndbox></object>"
                    )
                img.save(folder / f"{n}.jpg", quality=92)
                size_tag = "" if n == 1 else f"<size><width>{size}</width><height>{size}</height><depth>3</depth></size>"
                (folder / f"{n}.xml").write_text(
                    f"<annotation><filename>{n}.jpg</filename>{size_tag}{''.join(objects)}</annotation>\n"
                )
    return root
