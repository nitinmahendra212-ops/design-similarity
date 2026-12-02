from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from designsim.logos.convert import convert_logodet
from designsim.logos.yolo import YoloConfig, detection_summary, train_detector
from designsim.synthetic import make_synthetic_logodet


def _metrics(n_classes=3):
    box = SimpleNamespace(
        map50=0.8, map=0.55, mp=0.7, mr=0.6,
        maps=np.array([0.9, 0.2, 0.55][:n_classes]), ap_class_index=np.arange(n_classes),
    )
    names = {0: "Acme", 1: "Brand Two", 2: "Snacko"}
    return SimpleNamespace(box=box, names={k: v for k, v in names.items() if k < n_classes}, speed={"inference": 3.14159})


def test_train_kwargs():
    kw = YoloConfig(project="runs/x").train_kwargs()
    assert "model" not in kw and "device" not in kw
    assert Path(kw["project"]).is_absolute()
    assert kw["fliplr"] == 0.0 and kw["exist_ok"] is True
    assert YoloConfig(device="0").train_kwargs()["device"] == "0"


def test_detection_summary():
    s = detection_summary(_metrics(), top=2)
    assert s["map50"] == 0.8 and s["map50_95"] == 0.55
    assert s["speed_ms"] == {"inference": 3.14}
    assert s["best_classes"] == [("Acme", 0.9), ("Snacko", 0.55)]
    assert s["worst_classes"] == [("Brand Two", 0.2), ("Snacko", 0.55)]
    assert "best_classes" not in detection_summary(_metrics(1))


class FakeYOLO:
    calls: list = []

    def __init__(self, weights):
        self.weights = weights
        self.trainer = None

    def train(self, **kwargs):
        FakeYOLO.calls.append(("train", self.weights, kwargs))
        run = Path(kwargs["project"]) / kwargs["name"]
        (run / "weights").mkdir(parents=True, exist_ok=True)
        (run / "weights" / "best.pt").write_bytes(b"x")
        self.trainer = SimpleNamespace(best=run / "weights" / "best.pt", save_dir=run, epoch=kwargs["epochs"] - 1)
        return _metrics()

    def val(self, **kwargs):
        FakeYOLO.calls.append(("val", self.weights, kwargs))
        return _metrics()


def test_train_detector_evaluates_best_on_test(tmp_path):
    FakeYOLO.calls = []
    cfg = YoloConfig(data="d.yaml", model="m.pt", epochs=3, project=str(tmp_path / "runs"))
    out = train_detector(cfg, yolo_cls=FakeYOLO)
    (kind, weights, kw), (vkind, vweights, vkw) = FakeYOLO.calls
    assert kind == "train" and weights == "m.pt" and kw["epochs"] == 3
    assert vkind == "val" and vweights.endswith("best.pt") and vkw["split"] == "test"
    assert out["epochs_run"] == 3 and out["test"]["map50"] == 0.8 and out["weights"].endswith("best.pt")


def test_ultralytics_smoke(tmp_path):
    pytest.importorskip("ultralytics")
    src = make_synthetic_logodet(tmp_path / "src", images_per_brand=4)
    convert_logodet(src, tmp_path / "yolo", single_class=True)
    cfg = YoloConfig(
        data=str(tmp_path / "yolo" / "data.yaml"), model="yolo11n.yaml", epochs=1, imgsz=64, batch=4,
        workers=0, device="cpu", amp=False, plots=False, project=str(tmp_path / "runs"),
    )
    out = train_detector(cfg)
    assert 0.0 <= out["test"]["map50"] <= 1.0
    assert out["weights"] and Path(out["weights"]).exists()
