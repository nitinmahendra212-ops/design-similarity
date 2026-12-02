import json

import pytest

from designsim.logos.convert import (
    class_names,
    convert_logodet,
    parse_voc,
    scan_logodet,
    split_by_brand,
    voc_to_yolo,
)
from designsim.synthetic import make_synthetic_logodet


@pytest.fixture(scope="module")
def logodet(tmp_path_factory):
    return make_synthetic_logodet(tmp_path_factory.mktemp("logodet"), images_per_brand=6)


def test_parse_voc(tmp_path):
    xml = tmp_path / "a.xml"
    xml.write_text(
        "<annotation><size><width>100</width><height>50</height></size>"
        "<object><name> Nike </name><bndbox><xmin>10</xmin><ymin>5</ymin><xmax>30</xmax><ymax>25</ymax></bndbox></object>"
        "<object><name>broken</name></object></annotation>"
    )
    assert parse_voc(xml) == (100, 50, [("Nike", 10.0, 5.0, 30.0, 25.0)])


def test_voc_to_yolo():
    assert voc_to_yolo((10, 5, 30, 25), 100, 50) == pytest.approx((0.2, 0.3, 0.2, 0.4))
    # clipped to the image, swapped corners are fixed
    assert voc_to_yolo((90, 40, 120, 60), 100, 50) == pytest.approx((0.95, 0.9, 0.1, 0.2))
    assert voc_to_yolo((30, 25, 10, 5), 100, 50) == pytest.approx((0.2, 0.3, 0.2, 0.4))
    assert voc_to_yolo((10, 10, 10.5, 20), 100, 50) is None


def test_scan_reads_size_from_image_when_missing(logodet):
    images = scan_logodet(logodet)
    assert len(images) == 18
    assert all(img.width == 96 and img.height == 96 for img in images)
    assert {img.brand for img in scan_logodet(logodet, ["clothes"])} == {"Acme", "Brand Two"}


def test_split_by_brand_keeps_every_brand_in_each_split(logodet):
    splits = split_by_brand(scan_logodet(logodet), 0.2, 0.2, seed=1)
    for name in ("train", "val", "test"):
        assert {img.brand for img in splits[name]} == {"Acme", "Brand Two", "Snacko"}
    assert sum(len(v) for v in splits.values()) == 18
    paths = [img.path for v in splits.values() for img in v]
    assert len(paths) == len(set(paths))


def test_class_names(logodet):
    images = scan_logodet(logodet)
    assert class_names(images) == ["Acme", "Brand Two", "Snacko"]
    assert class_names(images, single_class=True) == ["logo"]


@pytest.mark.parametrize("single", [False, True])
def test_convert_writes_yolo_layout(logodet, tmp_path, single):
    out = tmp_path / "yolo"
    summary = convert_logodet(logodet, out, categories=["Clothes"], single_class=single, link=not single)
    assert summary["classes"] == (1 if single else 2)
    n_images = sum(s["images"] for s in summary["splits"].values())
    assert n_images == 12
    labels = list((out / "labels").rglob("*.txt"))
    images = list((out / "images").rglob("*.jpg"))
    assert len(labels) == len(images) == 12
    assert all(" " not in p.name for p in images)
    rows = [line.split() for p in labels for line in p.read_text().splitlines()]
    assert rows and all(len(r) == 5 for r in rows)
    classes = {int(r[0]) for r in rows}
    assert classes == ({0} if single else {0, 1})
    assert all(0.0 <= float(v) <= 1.0 for r in rows for v in r[1:])
    yaml = (out / "data.yaml").read_text()
    assert "train: images/train" in yaml and f"nc: {summary['classes']}" in yaml
    assert json.loads((out / "classes.json").read_text())["names"]


def test_convert_empty(tmp_path):
    with pytest.raises(FileNotFoundError):
        convert_logodet(tmp_path, tmp_path / "out")
