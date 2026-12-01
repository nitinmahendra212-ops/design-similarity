import math

import pytest
import torch
import torch.nn.functional as F

from designsim.losses import BatchHardTripletLoss, InfoNCELoss, batch_stats, build_loss, pair_loss


def _unit(x):
    return F.normalize(torch.as_tensor(x, dtype=torch.float32), dim=-1)


def test_infonce_matches_cross_entropy_for_unique_labels():
    torch.manual_seed(0)
    q, g = _unit(torch.randn(6, 8)), _unit(torch.randn(6, 8))
    labels = torch.arange(6)
    loss = InfoNCELoss(temperature=0.1, symmetric=False)(q, g, labels)
    expected = F.cross_entropy(q @ g.T / 0.1, labels)
    torch.testing.assert_close(loss, expected, rtol=1e-4, atol=1e-5)


def test_infonce_spreads_target_over_duplicate_items():
    q = _unit([[1.0, 0.0], [1.0, 0.0]])
    g = _unit([[1.0, 0.0], [1.0, 0.0]])
    labels = torch.tensor([3, 3])
    # both gallery entries are positives: the target is 0.5/0.5, so the loss is the
    # entropy of that target (log 2) rather than the large value a one-hot target would give
    loss = InfoNCELoss(temperature=0.1)(q, g, labels)
    assert loss.item() == pytest.approx(math.log(2), abs=1e-6)


def test_infonce_lower_when_aligned():
    torch.manual_seed(1)
    g = _unit(torch.randn(8, 16))
    labels = torch.arange(8)
    aligned = InfoNCELoss()(g + 0.01 * torch.randn_like(g), g, labels)
    shuffled = InfoNCELoss()(g[torch.randperm(8)], g, labels)
    assert aligned < shuffled


def test_learnable_temperature_gets_gradient():
    loss_fn = InfoNCELoss(temperature=0.07, learnable=True)
    q, g = _unit(torch.randn(4, 8)), _unit(torch.randn(4, 8))
    loss_fn(q, g, torch.arange(4)).backward()
    assert loss_fn.log_temperature.grad is not None
    assert loss_fn.temperature == pytest.approx(0.07, rel=1e-5)


def test_batch_hard_picks_hardest_pairs():
    # labels 0,0,1,1 on a line: anchor 0 at x=0, its positive at x=3, nearest negative at x=1
    emb = torch.tensor([[0.0], [3.0], [1.0], [5.0]])
    labels = torch.tensor([0, 0, 1, 1])
    loss = BatchHardTripletLoss(margin=0.5)(emb, labels)
    # anchor0: 3-1, anchor1: 3-2, anchor2: 4-1, anchor3: 4-2  -> +0.5 each, all positive
    assert loss.item() == pytest.approx((2.5 + 1.5 + 3.5 + 2.5) / 4)
    soft = BatchHardTripletLoss(margin=None)(emb, labels)
    assert soft.item() == pytest.approx(sum(math.log1p(math.exp(v)) for v in (2, 1, 3, 2)) / 4, rel=1e-5)


def test_triplet_zero_when_separated_and_safe_without_positives():
    emb = torch.tensor([[0.0], [0.1], [10.0], [10.1]], requires_grad=True)
    assert BatchHardTripletLoss(0.2)(emb, torch.tensor([0, 0, 1, 1])).item() == 0.0
    loss = BatchHardTripletLoss(0.2)(emb, torch.tensor([0, 1, 2, 3]))
    loss.backward()
    assert loss.item() == 0.0


def test_pair_loss_dispatch_and_stats():
    torch.manual_seed(2)
    c, s = _unit(torch.randn(4, 8)), _unit(torch.randn(4, 8))
    labels = torch.tensor([0, 1, 2, 2])
    for name in ("infonce", "triplet"):
        assert torch.isfinite(pair_loss(build_loss(name), c, s, labels))
    with pytest.raises(ValueError):
        build_loss("arcface")
    stats = batch_stats(s, s, torch.arange(4))
    assert stats["batch_top1"] == 1.0
    assert stats["pos_sim"] == pytest.approx(1.0, abs=1e-5)
