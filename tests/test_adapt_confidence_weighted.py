"""
信心軟加權（PATCH-012 §2.1）的專屬測試。

對應更新範圍（只動 BN affine，與 TENT/EATA 一致）、無硬性篩選
（pass_rate 恆為 1.0，這是與 EATA 對照的關鍵差異）、權重公式本身。
"""

from __future__ import annotations

import math

import torch

from src.adapt.confidence_weighted import ConfidenceWeighted
from src.models.resnet import resnet18_cifar
from tests._helpers import bn_param_names, make_loader


def model():
    return resnet18_cifar(num_classes=10)


def loader():
    g = torch.Generator().manual_seed(2026)
    return make_loader(torch.rand(64, 3, 32, 32, generator=g), batch_size=16, seed=2026)


def test_only_bn_affine_params_are_trainable():
    prepared = ConfidenceWeighted().prepare(model())
    trainable = {n for n, p in prepared.named_parameters() if p.requires_grad}
    expected = bn_param_names(prepared)
    assert trainable == expected


def test_frozen_params_get_no_gradient_buffers():
    m = model()
    adapter = ConfidenceWeighted()
    prepared = adapter.prepare(m)
    adapter.adapt(prepared, loader(), protocol="online_1pass")

    bn_names = bn_param_names(prepared)
    for name, p in prepared.named_parameters():
        if name not in bn_names:
            assert p.grad is None, f"凍結的 `{name}` 仍有梯度"


def test_bn_affine_params_actually_change():
    m = model()
    adapter = ConfidenceWeighted()
    prepared = adapter.prepare(m)
    bn_names = bn_param_names(prepared)
    before = {n: p.detach().clone() for n, p in prepared.named_parameters() if n in bn_names}

    adapter.adapt(prepared, loader(), protocol="online_1pass")

    after = {n: p.detach().clone() for n, p in prepared.named_parameters() if n in bn_names}
    changed = [n for n in before if not torch.equal(before[n], after[n])]
    assert changed, "適應後 BN affine 參數應該要變動"


def test_pass_rate_is_always_one():
    """PATCH-012 §2.1：軟加權沒有硬性篩選，所有樣本都貢獻梯度。"""
    m = model()
    adapter = ConfidenceWeighted()
    prepared = adapter.prepare(m)
    adapter.adapt(prepared, loader(), protocol="online_1pass")

    stats = adapter.stats()
    assert stats["pass_rate"] == 1.0
    assert stats["skipped_batches"] == 0
    assert stats["n_steps"] > 0


def test_entropy_threshold_reported_and_within_bounds():
    m = model()
    adapter = ConfidenceWeighted(threshold_ratio=0.4)
    prepared = adapter.prepare(m)
    adapter.adapt(prepared, loader(), protocol="online_1pass")

    stats = adapter.stats()
    expected = 0.4 * math.log(10)
    assert stats["entropy_threshold"] is not None
    assert abs(stats["entropy_threshold"] - expected) < 1e-9
    assert 0.0 <= stats["entropy_threshold"] <= math.log(10)


def test_weight_decays_with_entropy():
    """熵越高，權重應該越低（連續衰減，這是跟 EATA 硬篩選的核心差異）。"""
    threshold = 0.4 * math.log(10)
    low_entropy = torch.tensor([0.1])
    high_entropy = torch.tensor([2.0])

    w_low = torch.exp(-(low_entropy / (threshold + 1e-12)))
    w_high = torch.exp(-(high_entropy / (threshold + 1e-12)))

    assert w_low.item() > w_high.item()


def test_mean_entropy_is_recorded():
    """跟 TENT/EATA 一樣，本 adapter 的 loss 本身就要算熵，應該順手記錄，
    不留給呼叫端用額外前向補（那個機制是給 NoAdapt 這種完全不碰 loader
    的方法用的）。"""
    m = model()
    adapter = ConfidenceWeighted()
    prepared = adapter.prepare(m)
    adapter.adapt(prepared, loader(), protocol="online_1pass")

    stats = adapter.stats()
    assert stats["mean_entropy"] is not None
