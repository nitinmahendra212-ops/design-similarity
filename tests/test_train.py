import pytest
import torch

from designsim.data import C2SIndex
from designsim.model import load_model
from designsim.train import TrainConfig, Trainer, cosine_with_warmup


def _cfg(tmp_path, **kw):
    base = dict(
        backbone="tiny",
        out_dim=16,
        hidden_dim=32,
        trainable_blocks=-1,
        epochs=2,
        freeze_epochs=1,
        batch_size=8,
        lr_head=1e-2,
        lr_backbone=1e-3,
        warmup_steps=2,
        image_size=32,
        workers=0,
        eval_split="test",
        pretrained=False,
        out_dir=str(tmp_path / "run"),
    )
    base.update(kw)
    return TrainConfig(**base)


def test_cosine_with_warmup_shape():
    fn = cosine_with_warmup(warmup=4, total=20)
    assert fn(0) == pytest.approx(0.25)
    assert fn(3) == pytest.approx(1.0)
    assert fn(4) == pytest.approx(1.0)
    assert fn(12) == pytest.approx(0.5)
    assert fn(20) == pytest.approx(0.0, abs=1e-9)
    assert fn(50) == pytest.approx(0.0, abs=1e-9)


@pytest.mark.parametrize("loss", ["infonce", "triplet"])
def test_fit_writes_checkpoints_and_history(c2s_root, tmp_path, loss):
    cfg = _cfg(tmp_path, loss=loss)
    trainer = Trainer(cfg, C2SIndex(c2s_root), device="cpu")
    result = trainer.fit(log=lambda _: None)
    assert [h["epoch"] for h in result.history] == [0, 1]
    assert all(torch.isfinite(torch.tensor(h["loss"])) for h in result.history)
    assert "val_recall@1" in result.history[-1]
    assert 0.0 <= result.best_metrics["recall@1"] <= 1.0
    model = load_model(result.checkpoint)
    assert model(torch.randn(2, 3, 32, 32)).shape == (2, 16)
    assert (tmp_path / "run" / "last.pt").exists()


def test_backbone_frozen_during_warm_epochs(c2s_root, tmp_path):
    trainer = Trainer(_cfg(tmp_path, epochs=2, freeze_epochs=1), C2SIndex(c2s_root), device="cpu")
    before = {k: v.clone() for k, v in trainer.model.backbone.state_dict().items() if v.dtype.is_floating_point}
    head_before = trainer.model.head.net[0].weight.clone()
    trainer.train_epoch(0)
    after = trainer.model.backbone.state_dict()
    conv_weights = [k for k in before if k.endswith("weight") and "features.0" in k]
    assert conv_weights and all(torch.equal(before[k], after[k]) for k in conv_weights)
    assert not torch.equal(head_before, trainer.model.head.net[0].weight)
    trainer.train_epoch(1)
    assert not all(torch.equal(before[k], trainer.model.backbone.state_dict()[k]) for k in conv_weights)


def test_resume_continues_from_last_epoch(c2s_root, tmp_path):
    cfg = _cfg(tmp_path, epochs=1, freeze_epochs=0)
    Trainer(cfg, C2SIndex(c2s_root), device="cpu").fit(log=lambda _: None)
    cfg2 = _cfg(tmp_path, epochs=2, freeze_epochs=0)
    resumed = Trainer(cfg2, C2SIndex(c2s_root), device="cpu")
    resumed.resume(tmp_path / "run" / "last.pt")
    assert resumed.start_epoch == 1
    result = resumed.fit(log=lambda _: None)
    assert [h["epoch"] for h in result.history] == [0, 1]


def test_training_improves_over_random_init(tmp_path):
    from designsim.synthetic import make_synthetic_c2s

    root = make_synthetic_c2s(tmp_path / "c2s", n_items=24, consumers_per_item=3, test_fraction=0.0, seed=3)
    cfg = _cfg(tmp_path, epochs=8, freeze_epochs=0, eval_split="train", eval_every=8, batch_size=24, warmup_steps=1)
    trainer = Trainer(cfg, C2SIndex(root), device="cpu")
    before = trainer.evaluate("train")["recall@1"]
    result = trainer.fit(log=lambda _: None)
    assert result.best_metrics["recall@1"] > before
