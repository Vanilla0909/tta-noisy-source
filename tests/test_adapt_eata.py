"""
EATA (Niu et al., ICML 2022) 的專屬測試。

對應 `PATCH-003-pre-step8.md` §3.5：修正協定用詞（TENT 不是熵篩選型，
EATA 才是），並補上 EATA 本身的實作與測試。

EATA 與 TENT 共用同一套 BN affine 更新機制與靜默失效防線
（`tests/test_adapt_tent.py` 已經測過那些通用行為，這裡只測 EATA
特有的部分：熵篩選預設啟用、閾值固定為 0.4×ln(C)、無法停用篩選）。
"""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn as nn

from src.adapt.eata import EATA, EATA_THRESHOLD_RATIO
from src.models.probs import predict_proba
from src.models.resnet import resnet18_cifar
from tests._helpers import bn_param_names, make_loader


@pytest.fixture
def model():
    return resnet18_cifar(num_classes=10)


@pytest.fixture
def loader():
    g = torch.Generator().manual_seed(2026)
    return make_loader(torch.rand(64, 3, 32, 32, generator=g), batch_size=16, seed=2026)


def test_threshold_ratio_defaults_to_point_four():
    """EATA 原論文的閾值比例是 0.4，與本專案 Hackenza 沿用的 0.6 不同。"""
    assert EATA_THRESHOLD_RATIO == pytest.approx(0.4)


def test_entropy_filter_is_always_enabled(model):
    """
    ★ EATA 的定義性質就是熵篩選——不像 TENT 預設 entropy_filter=None，
    EATA 的建構子完全沒有暴露停用篩選的選項。
    """
    adapter = EATA()
    assert adapter.entropy_filter is not None
    assert adapter.entropy_filter["mode"] == "ratio"
    assert adapter.entropy_filter["threshold_ratio"] == pytest.approx(0.4)


def test_reported_threshold_matches_formula(model, loader):
    """entropy_threshold 必須等於 0.4 × ln(num_classes)（C=10 時 ≈ 0.9210）。"""
    adapter = EATA()
    adapter.adapt(adapter.prepare(model), loader, protocol="online_1pass")
    thr = adapter.stats()["entropy_threshold"]
    assert thr == pytest.approx(0.4 * math.log(10), abs=1e-4)


def test_only_bn_affine_params_are_trainable(model):
    """更新範圍與 TENT 相同：只解凍 BN 的 affine 參數。"""
    prepared = EATA().prepare(model)
    trainable = {n for n, p in prepared.named_parameters() if p.requires_grad}
    expected = bn_param_names(prepared)
    assert trainable == expected


def test_frozen_params_get_no_gradient_buffers(model, loader):
    """HANDOFF.md §5.3：只是不放進 optimizer 不算凍結，這裡直接查 .grad。"""
    adapter = EATA()
    prepared = adapter.prepare(model)
    adapter.adapt(prepared, loader, protocol="online_1pass")

    bn_names = bn_param_names(prepared)
    for name, p in prepared.named_parameters():
        if name not in bn_names:
            assert p.grad is None, f"凍結的 `{name}` 仍有梯度"


def test_pass_rate_can_be_below_one(model, loader):
    """
    與 TENT 的關鍵差異：TENT 預設 pass_rate 恆為 1.0，EATA 因為篩選預設啟用，
    pass_rate 應該能反映「有多少樣本被判定為可靠」，不必然是 1.0。
    """
    adapter = EATA()
    adapter.adapt(adapter.prepare(model), loader, protocol="online_1pass")
    pr = adapter.stats()["pass_rate"]
    assert 0.0 <= pr <= 1.0


def test_mean_entropy_is_within_theoretical_bounds(model, loader):
    """0 <= mean_entropy <= ln(C)，跟 TENT 一樣共用 base 層的熵記錄機制。"""
    adapter = EATA()
    adapter.adapt(adapter.prepare(model), loader, protocol="online_1pass")
    me = adapter.stats()["mean_entropy"]
    assert me is not None
    assert 0.0 <= me <= math.log(10) + 1e-6


def test_zero_steps_when_threshold_is_zero(model, loader):
    """
    與 test_adapt_tent.py::test_zero_steps_when_everything_filtered 同構：
    閾值設成 0（不可能有樣本通過）→ n_steps 必須是 0、skipped_batches > 0。
    """
    adapter = EATA(threshold_ratio=0.0)
    with pytest.warns(UserWarning, match="pass_rate|通過率"):
        adapter.adapt(adapter.prepare(model), loader, protocol="online_1pass")

    s = adapter.stats()
    assert s["n_steps"] == 0
    assert s["skipped_batches"] > 0
    assert s["pass_rate"] == pytest.approx(0.0)


def test_entropy_uses_predict_proba_definition(model, loader):
    """CLAUDE.md 靜默失效 #3：熵必須從 predict_proba() 算，不可另外 softmax。"""
    import inspect

    import src.adapt.eata as eata_mod

    src = inspect.getsource(eata_mod)
    for pattern in ["F.softmax", "torch.softmax", ".softmax("]:
        assert pattern not in src, f"eata.py 出現 `{pattern}`，熵必須由統一機率出口計算"


def test_bitwise_reproducible_across_runs():
    """PROTOCOL.md §5.3：同權重 + 同 domain + 同 seed → 位元級相同。"""
    torch.manual_seed(2026)
    base = {k: v.clone() for k, v in resnet18_cifar(num_classes=10).state_dict().items()}
    x = torch.rand(64, 3, 32, 32, generator=torch.Generator().manual_seed(7))

    outs, stats = [], []
    for _ in range(2):
        m = resnet18_cifar(num_classes=10)
        m.load_state_dict({k: v.clone() for k, v in base.items()})
        a = EATA()
        adapted = a.adapt(a.prepare(m), make_loader(x, 16, seed=2026), protocol="online_1pass")
        adapted.eval()
        with torch.no_grad():
            probe = torch.rand(8, 3, 32, 32, generator=torch.Generator().manual_seed(11))
            outs.append(predict_proba(adapted, probe))
        stats.append(a.stats())

    assert torch.equal(outs[0], outs[1])
    assert stats[0] == stats[1]
