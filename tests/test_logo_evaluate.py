import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from designsim.logos.convert import convert_logodet
from designsim.logos.evaluate import (
    ImageBoxes,
    average_precision,
    cxcywh_to_xyxy,
    evaluate_detections,
    iou_matrix,
    load_yolo_split,
    match_image,
)
from designsim.synthetic import make_synthetic_logodet


def _load_script(name):
    path = Path(__file__).resolve().parents[1] / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _im(name, gt=(), gt_cls=None, pred=(), pred_cls=None, scores=()):
    gt = np.asarray(gt, dtype=float).reshape(-1, 4)
    pred = np.asarray(pred, dtype=float).reshape(-1, 4)
    return ImageBoxes(
        image=name,
        gt_boxes=gt,
        gt_classes=np.asarray(gt_cls if gt_cls is not None else [0] * len(gt), dtype=int),
        pred_boxes=pred,
        pred_classes=np.asarray(pred_cls if pred_cls is not None else [0] * len(pred), dtype=int),
        pred_scores=np.asarray(scores, dtype=float),
    )


BOX = [0.1, 0.1, 0.5, 0.5]


def test_iou_matrix():
    ious = iou_matrix(np.array([BOX, [0.3, 0.1, 0.7, 0.5]]), np.array([BOX, [0.8, 0.8, 0.9, 0.9]]))
    assert ious[0, 0] == pytest.approx(1.0)
    assert ious[1, 0] == pytest.approx(0.08 / 0.24)
    assert ious[0, 1] == 0.0


def test_cxcywh_to_xyxy():
    assert cxcywh_to_xyxy([[0.5, 0.5, 0.2, 0.4]])[0].tolist() == pytest.approx([0.4, 0.3, 0.6, 0.7])


def test_perfect_predictions():
    images = [_im("a", [BOX], pred=[BOX], scores=[0.9]), _im("b", [[0.6, 0.6, 0.9, 0.9]], pred=[[0.6, 0.6, 0.9, 0.9]], scores=[0.8])]
    out = evaluate_detections(images)
    assert out["map50"] == 1.0 and out["map50_95"] == 1.0


def test_confident_false_positive_halves_ap():
    images = [_im("a", [BOX], pred=[BOX, [0.6, 0.6, 0.9, 0.9]], scores=[0.8, 0.9])]
    assert evaluate_detections(images)["map50"] == pytest.approx(0.5)


def test_duplicates_and_wrong_class_are_false_positives():
    tp, _ = match_image(np.array([BOX, BOX]), np.array([0.9, 0.95]), np.array([BOX]), 0.5)
    assert tp.tolist() == [False, True]
    images = [_im("a", [BOX], gt_cls=[0], pred=[BOX], pred_cls=[1], scores=[0.9])]
    out = evaluate_detections(images)
    assert out["map50"] == 0.0 and out["classes_with_predictions_only"] == 1


def test_iou_threshold_sweep():
    # IoU 0.72: counted at 0.50 ... 0.70, missed at 0.75 ... 0.95
    pred = [0.1, 0.1, 0.5, 0.5 * 0.72 + 0.1 * 0.28]
    assert iou_matrix(np.array([pred]), np.array([BOX]))[0, 0] == pytest.approx(0.72)
    out = evaluate_detections([_im("a", [BOX], pred=[pred], scores=[0.9])])
    assert out["map50"] == 1.0
    assert out["map50_95"] == pytest.approx(0.5)


def test_average_precision_edge_cases():
    assert np.isnan(average_precision(np.zeros(0, dtype=bool), np.zeros(0), 0))
    assert average_precision(np.zeros(0, dtype=bool), np.zeros(0), 3) == 0.0
    assert average_precision(np.array([True, False]), np.array([0.9, 0.1]), 2) == pytest.approx(51 / 101)


def test_ap_by_size():
    small = [0.1, 0.1, 0.15, 0.15]  # 0.25% of the image
    large = [0.0, 0.0, 0.8, 0.8]
    images = [_im("a", [small, large], pred=[small], scores=[0.9])]
    by_size = evaluate_detections(images)["by_size"]
    assert by_size["small"]["map50"] == 1.0 and by_size["small"]["gt_boxes"] == 1
    assert by_size["large"]["map50"] == 0.0
    assert by_size["medium"]["map50"] is None and by_size["medium"]["gt_boxes"] == 0


def test_prediction_on_box_outside_bin_is_not_penalised():
    small = [0.1, 0.1, 0.15, 0.15]
    large = [0.0, 0.0, 0.8, 0.8]
    images = [_im("a", [small, large], pred=[large, small], scores=[0.95, 0.9])]
    assert evaluate_detections(images)["by_size"]["small"]["map50"] == 1.0


def test_image_level_rates():
    images = [
        _im("hit", [BOX], pred=[BOX], scores=[0.6]),
        _im("weak", [BOX], pred=[BOX], scores=[0.1]),
        _im("clean", pred=[BOX], scores=[0.5]),
        _im("clean2"),
    ]
    lvl = evaluate_detections(images, conf=0.25)["image_level"]
    assert lvl["detection_rate"] == 0.5 and lvl["false_alarm_rate"] == 0.5
    assert lvl["images_with_logo"] == 2 and lvl["images_without_logo"] == 2


def test_per_class_ranking():
    images = [
        _im("a", [BOX], gt_cls=[0], pred=[BOX], pred_cls=[0], scores=[0.9]),
        _im("b", [BOX], gt_cls=[1]),
    ]
    out = evaluate_detections(images, class_names={0: "acme", 1: "zed"})
    assert out["best_classes_ap50"][0] == ("acme", 1.0)
    assert out["worst_classes_ap50"][0] == ("zed", 0.0)
    assert out["map50"] == 0.5


def test_load_yolo_split(tmp_path):
    labels, preds = tmp_path / "labels", tmp_path / "preds"
    labels.mkdir()
    preds.mkdir()
    (labels / "a.txt").write_text("0 0.3 0.3 0.4 0.4\n")
    (labels / "b.txt").write_text("")
    (labels / "c.txt").write_text("0 0.5 0.5 0.2 0.2\n")
    (preds / "a.txt").write_text("0 0.3 0.3 0.4 0.4 0.87\n0 0.8 0.8 0.1 0.1 0.2\n")
    (preds / "b.txt").write_text("0 0.5 0.5 0.1 0.1 0.4\n")
    images = load_yolo_split(labels, preds)
    assert [im.image for im in images] == ["a", "b", "c"]
    assert images[0].gt_boxes[0].tolist() == pytest.approx(BOX)
    assert images[0].pred_scores.tolist() == [0.87, 0.2]
    assert len(images[1].gt_boxes) == 0 and len(images[2].pred_boxes) == 0
    out = evaluate_detections(images)
    assert out["images"] == 3 and out["gt_boxes"] == 2
    assert out["map50"] == pytest.approx(0.5, abs=0.01)
    (preds / "a.txt").write_text("0 0.3 0.3\n")
    with pytest.raises(ValueError):
        load_yolo_split(labels, preds)


class _Boxes:
    def __init__(self, rows):
        rows = np.asarray(rows, dtype=float).reshape(-1, 5)
        self.cls, self.xywhn, self.conf = rows[:, 0], rows[:, 1:5], np.full(len(rows), 0.9)


class OracleYOLO:
    """Predicts exactly the ground-truth boxes; nothing on images without a label file."""

    def __init__(self, weights):
        self.weights = weights
        self.kwargs = None

    def predict(self, paths, **kwargs):
        self.kwargs = kwargs
        out = []
        for p in paths:
            label = Path(p).parent.parent.parent / "labels" / Path(p).parent.name / f"{Path(p).stem}.txt"
            rows = np.loadtxt(label, ndmin=2) if label.exists() and label.read_text().strip() else np.zeros((0, 5))
            out.append(SimpleNamespace(boxes=_Boxes(rows)))
        return out


def test_eval_script_with_oracle_detector(tmp_path, monkeypatch):
    src = make_synthetic_logodet(tmp_path / "src", images_per_brand=4)
    convert_logodet(src, tmp_path / "yolo", single_class=True)
    negatives = tmp_path / "neg"
    negatives.mkdir()
    Image.new("RGB", (32, 32)).save(negatives / "plain.jpg")
    monkeypatch.chdir(tmp_path)
    script = _load_script("eval_logo_detector")
    out = tmp_path / "eval.json"
    args = ["--weights", "best.pt", "--data", str(tmp_path / "yolo" / "data.yaml"), "--negatives", str(negatives),
            "--name", "t", "--out", str(out)]
    assert script.main(args, yolo_cls=OracleYOLO) == 0
    summary = json.loads(out.read_text())
    assert summary["map50"] == 1.0 and summary["map50_95"] == 1.0
    assert summary["negatives"] == 1
    assert summary["image_level"]["detection_rate"] == 1.0
    assert summary["image_level"]["false_alarm_rate"] == 0.0
    # scoring saved predictions again gives the same numbers
    again = tmp_path / "again.json"
    assert script.main(["--pred-dir", str(tmp_path / "runs/logo_eval/t"), "--data", str(tmp_path / "yolo" / "data.yaml"),
                        "--out", str(again)]) == 0
    assert json.loads(again.read_text())["map50"] == 1.0
