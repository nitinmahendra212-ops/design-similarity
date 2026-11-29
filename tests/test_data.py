from pathlib import Path

import torch
from PIL import Image
from torchvision.transforms import v2

from designsim.data import C2SIndex, ImageListDataset, PairDataset, read_bboxes, read_partition

PARTITION = """4
image_pair_name_1 image_pair_name_2 item_id evaluation_status
img/A/id_1/comsumer_01.jpg img/A/id_1/shop_01.jpg id_1 train
img/A/id_1/comsumer_02.jpg img/A/id_1/shop_01.jpg id_1 train
img/A/id_2/comsumer_01.jpg img/A/id_2/shop_01.jpg id_2 test
img/A/id_3/comsumer_01.jpg img/A/id_3/shop_01.jpg id_3 test
"""


def _write_root(root: Path) -> None:
    (root / "Eval").mkdir(parents=True)
    (root / "Anno").mkdir()
    (root / "Eval/list_eval_partition.txt").write_text(PARTITION)
    paths = sorted({tok for line in PARTITION.splitlines()[2:] for tok in line.split()[:2]})
    bbox_lines = [f"{p} 1 1 1 2 2 30 30" for p in paths]
    (root / "Anno/list_bbox_consumer2shop.txt").write_text(
        f"{len(paths)}\nimage_name clothes_type source_type pose_type x_1 y_1 x_2 y_2\n" + "\n".join(bbox_lines)
    )
    for p in paths:
        (root / p).parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (48, 40), (200, 10, 10)).save(root / p)


def test_read_partition_and_bboxes(tmp_path):
    _write_root(tmp_path)
    pairs = read_partition(tmp_path / "Eval/list_eval_partition.txt")
    assert len(pairs) == 4
    assert pairs[0].item_id == "id_1" and pairs[0].split == "train"
    boxes = read_bboxes(tmp_path / "Anno/list_bbox_consumer2shop.txt")
    assert boxes["img/A/id_1/shop_01.jpg"] == (2, 2, 30, 30)


def test_retrieval_sets_are_unique(tmp_path):
    _write_root(tmp_path)
    index = C2SIndex(tmp_path)
    query, gallery = index.retrieval_sets("test")
    assert [i for _, i in query] == ["id_2", "id_3"]
    assert len(gallery) == 2
    q_train, g_train = index.retrieval_sets("train")
    assert len(q_train) == 2 and len(g_train) == 1


def test_load_crops_to_bbox(tmp_path):
    _write_root(tmp_path)
    assert C2SIndex(tmp_path).load("img/A/id_1/shop_01.jpg").size == (28, 28)
    assert C2SIndex(tmp_path, use_bboxes=False).load("img/A/id_1/shop_01.jpg").size == (48, 40)


def test_datasets_return_tensors(tmp_path):
    _write_root(tmp_path)
    index = C2SIndex(tmp_path)
    tf = v2.Compose([v2.ToImage(), v2.Resize((16, 16)), v2.ToDtype(torch.float32, scale=True)])
    pairs = PairDataset(index, "train", tf)
    a, b, label = pairs[1]
    assert a.shape == b.shape == (3, 16, 16)
    assert label == 0
    q, _ = index.retrieval_sets("test")
    img, item = ImageListDataset(index, q, tf)[0]
    assert img.shape == (3, 16, 16) and item == "id_2"
