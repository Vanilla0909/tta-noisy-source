"""
TENT (Wang et al., ICLR 2021) 的專屬測試。

對應 PROTOCOL.md §4.3.1（TTAB 參考數字）、§7.2（更新範圍）、
CLAUDE.md「三個最容易靜默失效的地方 #1」。

TENT 的定義性質：
- 只更新 BN 的 affine 參數（weight / bias），其餘全部凍結
- BN 使用 **batch 統計量**（不是 running stats）
- 目標函式是預測熵的最小化
- 原論文**不做樣本篩選** —— 熵過濾是 EATA / SAR 才有的東西

最後一點很重要：本檔的靜默失效測試（test_zero_steps_when_everything_filtered）
測的是 base 層提供的、預設關閉的可選過濾器，不是 TENT 本身的行為。
理由見該測試的 docstring。
"""

from __future__ import annotations

import math
import warnings

import pytest
import torch
import torch.nn as nn

from src.adapt.tent import Tent
from src.models.probs import predict_proba
from src.models.resnet import resnet18_cifar
from tests._helpers import bn_param_names, make_loader, snapshot_state


@pytest.fixture
def model():
    return resnet18_cifar(num_classes=10)


@pytest.fixture
def loader():
    g = torch.Generator().manual_seed(2026)
    return make_loader(torch.rand(64, 3, 32, 32, generator=g), batch_size=16, seed=2026)


# ---------------------------------------------------------------------------
# 更新範圍
# ---------------------------------------------------------------------------


def test_only_bn_affine_params_are_trainable(model):
    prepared = Tent().prepare(model)
    trainable = {n for n, p in prepared.named_parameters() if p.requires_grad}
    expected = bn_param_names(prepared)

    assert trainable == expected, (
        f"TENT 只該更新 BN 的 affine 參數。\n多出來的：{sorted(trainable - expected)[:5]}"
        f"\n少掉的：{sorted(expected - trainable)[:5]}"
    )


def test_conv_and_fc_are_frozen(model):
    prepared = Tent().prepare(model)
    assert not prepared.conv1.weight.requires_grad
    assert not prepared.fc.weight.requires_grad
    assert not prepared.fc.bias.requires_grad


def test_frozen_params_get_no_gradient_buffers(model, loader):
    """
    HANDOFF.md §5.3：「只是不放進 optimizer」不算凍結，backward 仍會算全網路梯度。

    這裡直接檢查 .grad 是否為 None —— 這是唯一能證明反向圖真的被截斷的方式。
    """
    adapter = Tent()
    prepared = adapter.prepare(model)
    adapter.adapt(prepared, loader, protocol="online_1pass")

    bn_names = bn_param_names(prepared)
    for name, p in prepared.named_parameters():
        if name not in bn_names:
            assert p.grad is None, f"凍結的 `{name}` 仍有梯度，requires_grad 沒關乾淨"


def test_bn_affine_params_actually_change(model, loader):
    """反向確認：BN 的 affine 參數必須真的被更新，否則 TENT 等於沒跑。"""
    adapter = Tent()
    prepared = adapter.prepare(model)
    bn_names = bn_param_names(prepared)
    before = {n: p.detach().clone() for n, p in prepared.named_parameters() if n in bn_names}

    adapter.adapt(prepared, loader, protocol="online_1pass")

    changed = [
        n for n, p in prepared.named_parameters()
        if n in bn_names and not torch.equal(before[n], p.detach())
    ]
    assert changed, "TENT 之後沒有任何 BN affine 參數改變，梯度可能沒回傳到"


def test_non_bn_weights_unchanged(model, loader):
    before = {n: p.detach().clone() for n, p in model.named_parameters()}
    adapter = Tent()
    prepared = adapter.prepare(model)
    adapter.adapt(prepared, loader, protocol="online_1pass")

    bn_names = bn_param_names(prepared)
    for n, p in prepared.named_parameters():
        if n not in bn_names:
            assert torch.equal(before[n], p.detach()), f"非 BN 參數 `{n}` 被改動了"


# ---------------------------------------------------------------------------
# batch 統計量
# ---------------------------------------------------------------------------


def test_bn_uses_batch_statistics_during_adaptation(model, loader):
    """
    TENT 的核心之一：適應期的正規化用 **batch 統計量**，不是 source 的 running stats。

    ⚠️ **這個測試取代了原本斷言 `track_running_stats == False` 的版本。**
    原版把官方 TENT 的實作細節誤當成必要條件，照著寫會產生真正的 bug：

    官方 TENT 在 configure_model() 裡把 running_mean/var 設成 None，
    這同時達成兩件事 ——（a）train 模式用 batch 統計量、（b）eval 模式也用 batch 統計量。
    但它讓 state_dict 少了那些鍵，`load_state_dict(base_state)` 的 episodic 重置
    會爆掉或靜默失效（見 test_adapt_base.test_prepare_does_not_change_state_dict_keys）。

    若改成「保留 buffer + track_running_stats=False」，(a) 成立但 (b) 不成立：
    eval 模式下 PyTorch 會回頭去用**未更新的 source running stats**，
    等於 TENT 的適應成果在預測時被丟掉一半，TTAB 的 TENT > BN-Adapt 排序不可能重現。

    本專案的做法是保留 buffer 且 track_running_stats=True：
    train 模式仍用 batch 統計量（與官方 TENT 完全一致），
    eval 模式則用適應過程累積的 target 統計量。詳見 src/adapt/tent.py 檔頭。
    """
    prepared = Tent().prepare(model)

    for name, m in prepared.named_modules():
        if isinstance(m, nn.BatchNorm2d):
            assert m.running_mean is not None and m.running_var is not None, (
                f"`{name}` 的 running stats 被設成 None，會破壞 episodic 重置"
            )

    # 直接驗證行為：train 模式下的輸出必須隨 batch 組成改變（= 用了 batch 統計量）
    prepared.train()
    g = torch.Generator().manual_seed(3)
    a = torch.rand(16, 3, 32, 32, generator=g)
    b = torch.rand(16, 3, 32, 32, generator=g) * 0.2 + 0.7   # 明顯不同的分佈

    with torch.no_grad():
        out_a_alone = prepared(a)
        out_a_with_b = prepared(torch.cat([a, b]))[:16]

    assert not torch.allclose(out_a_alone, out_a_with_b, atol=1e-4), (
        "同一批影像在不同 batch 組成下輸出相同，代表 BN 沒有使用 batch 統計量"
    )


def test_running_stats_absorb_target_distribution(model, loader):
    """
    ⚠️ **這個測試取代了原本的 `test_running_stats_are_not_mutated`。**

    原版斷言「BN-Adapt 更新 buffer、TENT 只更新 affine」是我先前的誤判。
    實際上 TENT 用測試 batch 的統計量做正規化，這件事本身就是一種 BN 適應 ——
    **TENT 在數學上包含 BN-Adapt**，這正是 TTAB 觀察到
    TENT（CIFAR-100-C 49.9% 錯誤）優於 BN-Adapt（56.5%）的原因之一。

    本實作讓 running stats 在適應期一併吸收目標分佈，好處是預測階段
    不依賴 eval 當下的 batch 組成，滿足 PROTOCOL.md §5.3 的位元級決定論。

    論文中必須揭露：TENT 與 BN-Adapt 不是正交的元件，
    TENT 的增益有一部分來自統計量對齊。
    """
    from tests._helpers import assert_states_differ, snapshot_bn_stats

    adapter = Tent()
    prepared = adapter.prepare(model)
    before = snapshot_bn_stats(prepared)
    adapter.adapt(prepared, loader, protocol="online_1pass")
    after = snapshot_bn_stats(prepared)

    assert_states_differ(before, after, msg="TENT 適應後 BN running stats：")


def test_bn_adapt_and_tent_differ_in_trainable_params(model):
    """
    既然 TENT 涵蓋 BN-Adapt，兩者的區別必須落在**梯度**上，而不是統計量上。

    這是主表能把「統計量對齊」與「梯度更新」分開歸因的唯一依據
    （NEXT_PHASE_PLAN.md §1.9）。
    """
    from src.adapt.bn_adapt import BNAdapt

    bn = BNAdapt()
    tent = Tent()
    n_bn = bn.param_info(bn.prepare(resnet18_cifar(num_classes=10)))["trainable_params"]
    n_tent = tent.param_info(tent.prepare(resnet18_cifar(num_classes=10)))["trainable_params"]

    assert n_bn == 0, "BN-Adapt 是零梯度方法"
    assert n_tent > 0, "TENT 必須有可訓練的 BN affine 參數"


def test_model_is_in_train_mode_during_adapt(model, loader):
    """BN 要用 batch 統計量，模組必須處於 train 模式。"""
    adapter = Tent()
    prepared = adapter.prepare(model)
    seen = []

    bn = next(m for m in prepared.modules() if isinstance(m, nn.BatchNorm2d))
    handle = bn.register_forward_pre_hook(lambda m, _i: seen.append(m.training))
    adapter.adapt(prepared, loader, protocol="online_1pass")
    handle.remove()

    assert seen and all(seen), "adapt 期間 BN 不在 train 模式，會用到 running stats"


# ---------------------------------------------------------------------------
# 熵最小化
# ---------------------------------------------------------------------------


def test_entropy_decreases_after_adaptation(model, loader):
    """
    TENT 的目標函式就是熵。跑完之後平均熵必須下降，否則優化方向是反的。

    ⚠️ 前後兩次量測都在 **train 模式**下進行，這是刻意的。
    train 模式的 BN 一律使用當前 batch 的統計量，所以 before / after 的
    正規化方式完全相同，差異只來自被更新的 BN affine 參數 ——
    也就是 TENT 真正在做的那件事。

    若在 eval 模式下比較，適應期累積的 running stats 會一起變動，
    兩次量測的正規化基準不同，測到的就不只是熵最小化的效果了。

    ⚠️ 這同時是 NEXT_PHASE_PLAN.md §2.6 提醒的現象來源：
    降低熵 = 提高信心 → TTA 之後 ACC 上升但 **ECE 幾乎必然變差**。
    那是預期的取捨，不是 bug。
    """
    from tests._helpers import entropy_of

    probe = torch.rand(32, 3, 32, 32, generator=torch.Generator().manual_seed(11))

    adapter = Tent()
    prepared = adapter.prepare(model)

    prepared.train()
    with torch.no_grad():
        before = entropy_of(predict_proba(prepared, probe)).mean().item()

    adapter.adapt(prepared, loader, protocol="offline_2ep")

    prepared.train()
    with torch.no_grad():
        after = entropy_of(predict_proba(prepared, probe)).mean().item()

    assert after < before, f"適應後平均熵 {after:.6f} 沒有低於適應前 {before:.6f}"


def test_entropy_trace_is_recorded(model, loader):
    """
    每個 batch 的平均熵要留下軌跡（NEXT_PHASE_PLAN.md §1.4a 的 mean_entropy）。

    這是 pass_rate 之外的第二個診斷訊號：pass_rate 告訴你「有多少樣本參與」，
    entropy_trace 告訴你「參與之後有沒有真的往下走」。
    兩者都正常，適應才算真的發生了。
    """
    adapter = Tent()
    adapter.adapt(adapter.prepare(model), loader, protocol="offline_2ep")

    assert len(adapter.entropy_trace) == 8, "64 張 / bs16 × 2 遍 = 8 個 batch"
    assert all(e > 0 for e in adapter.entropy_trace), "熵必須為正"


def test_entropy_uses_predict_proba_definition(model, loader):
    """
    CLAUDE.md 靜默失效 #3 / PROTOCOL.md §6.1：
    ACC / ECE / 熵 全部從 predict_proba() 算，不可各自 softmax。

    NEXT_PHASE_PLAN.md §1.5 記載過這個坑：adapt() 用平均 logits、
    forward() 用平均 softmax，導致「適應時最佳化的熵，跟最終輸出的機率
    不是同一個東西」，ECE 因此無法解讀。

    這裡檢查 tent.py 的原始碼裡沒有繞過 predict_proba 的直接 softmax。
    有點粗暴，但這個坑造成的損害夠大，值得一個結構性的防線。
    """
    import inspect

    import src.adapt.tent as tent_mod

    src = inspect.getsource(tent_mod)
    for pattern in ["F.softmax", "torch.softmax", ".softmax("]:
        assert pattern not in src, (
            f"tent.py 出現 `{pattern}`。熵必須由統一的機率出口計算，"
            "不可在 adapter 內另外 softmax（PROTOCOL.md §6.1）。"
        )


# ---------------------------------------------------------------------------
# ★ 靜默失效（CLAUDE.md 三個最容易靜默失效的地方 #1）
# ---------------------------------------------------------------------------


def test_tent_does_not_filter_by_default(model, loader):
    """
    ★ TENT 原論文對**所有**樣本做熵最小化，沒有樣本篩選。

    熵過濾是 EATA / SAR 引入的。若我們自己給 TENT 加上過濾器，
    跑出來的就不是 TENT，PROTOCOL.md §4.3.1 拿 TTAB 的 TENT 數字
    （CIFAR-10-C 26.9% / 21.7% 錯誤）做驗證就失去意義。

    所以預設必須關閉過濾，pass_rate 恆為 1.0。
    """
    adapter = Tent()
    assert adapter.entropy_filter is None, "TENT 預設不得啟用熵過濾"

    prepared = adapter.prepare(model)
    adapter.adapt(prepared, loader, protocol="online_1pass")
    assert adapter.stats()["pass_rate"] == pytest.approx(1.0)
    assert adapter.stats()["skipped_batches"] == 0


def test_zero_steps_when_everything_filtered(model, loader):
    """
    ★★ NEXT_PHASE_PLAN.md §9：「閾值設成 0 時，n_steps 必須為 0 且發出 warning，
    而不是安靜通過。」

    這是整個專案最重要的一個測試。CLAUDE.md 把它列為三個最容易靜默失效的地方之首：

        重度腐蝕（尤其 CIFAR-100）時 mask 可能全空 → continue → 什麼都沒做。
        adapt() 一步梯度都沒走，卻回傳一個看起來完全正常的模型。

    PROTOCOL.md §2.1 進一步指出，這在對稱雜訊下**看得見**（pass_rate 歸零），
    在非對稱雜訊下**看不見**（pass_rate 看起來正常，但放行的是高信心錯誤樣本）。

    過濾器本身由 base 層提供、預設關閉；這裡明確開啟它來測失效偵測。
    """
    adapter = Tent(entropy_filter={"mode": "ratio", "threshold_ratio": 0.0})
    prepared = adapter.prepare(model)

    with pytest.warns(UserWarning, match="pass_rate|通過率"):
        adapter.adapt(prepared, loader, protocol="online_1pass")

    s = adapter.stats()
    assert s["n_steps"] == 0, f"閾值為 0 時不該有任何梯度步，實際 {s['n_steps']}"
    assert s["skipped_batches"] == 4, "4 個 batch 全部應被記為 skipped"
    assert s["pass_rate"] == pytest.approx(0.0)


def test_warning_fires_below_five_percent_pass_rate(model, loader):
    """
    NEXT_PHASE_PLAN.md §1.4(a)：平均通過率 < 5% 要發 warning。

    5% 這個門檻在 §8 的風險表裡也出現過（徵兆：pass_rate < 5%、n_steps 異常低）。
    """
    adapter = Tent(entropy_filter={"mode": "ratio", "threshold_ratio": 1e-6})
    with pytest.warns(UserWarning):
        adapter.adapt(adapter.prepare(model), loader, protocol="online_1pass")
    assert adapter.stats()["pass_rate"] < 0.05


def test_no_warning_when_pass_rate_healthy(model, loader):
    """反向確認 warning 有鑑別度：通過率正常時不該亂叫。"""
    adapter = Tent(entropy_filter={"mode": "ratio", "threshold_ratio": 10.0})
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        adapter.adapt(adapter.prepare(model), loader, protocol="online_1pass")
    assert adapter.stats()["pass_rate"] == pytest.approx(1.0)


def test_min_samples_guard_skips_tiny_batches(model):
    """
    NEXT_PHASE_PLAN.md §1.4(a)：mask.sum() < min_samples 時跳過（建議 8）。

    通過樣本太少時做梯度更新，BN 的 batch 統計量本身就不可靠，
    更新方向純粹是雜訊。跳過並記錄，比硬做一步好。
    """
    g = torch.Generator().manual_seed(2026)
    tiny = make_loader(torch.rand(6, 3, 32, 32, generator=g), batch_size=6, seed=2026)

    adapter = Tent(entropy_filter={"mode": "ratio", "threshold_ratio": 10.0}, min_samples=8)
    adapter.adapt(adapter.prepare(model), tiny, protocol="online_1pass")

    s = adapter.stats()
    assert s["n_steps"] == 0
    assert s["skipped_batches"] == 1


@pytest.mark.parametrize("mode", ["ratio", "quantile"])
def test_both_threshold_modes_implemented(model, loader, mode):
    """
    PROTOCOL.md §9 TODO-2：ratio 與 quantile **兩者都實作**，主表暫用 ratio，
    正式決定延到 Phase 3（需要 asym 結果才能決定）。

    §9 的註記說明了原因：兩種模式在兩種雜訊型態下失效方向相反 ——
    quantile 是 symmetric 的解藥、卻可能是 asymmetric 的毒藥。

    ⚠️ quantile 動態閾值在 §9.6 已被列為「標準工程做法，無宣稱空間」，
    屬基礎建設，**禁止包裝為論文貢獻**（指導手冊 Part 2.2 也重申一次）。
    """
    cfg = (
        {"mode": "ratio", "threshold_ratio": 0.6}
        if mode == "ratio"
        else {"mode": "quantile", "keep_ratio": 0.5}
    )
    adapter = Tent(entropy_filter=cfg)
    adapter.adapt(adapter.prepare(model), loader, protocol="online_1pass")
    assert 0.0 <= adapter.stats()["pass_rate"] <= 1.0


def test_quantile_mode_guarantees_fixed_pass_rate(model, loader):
    """
    quantile 模式的定義性質：不管 C 多大、腐蝕多重，永遠有固定比例的樣本參與更新。

    這正是它能解掉 symmetric 靜默失效的原因（NEXT_PHASE_PLAN.md §1.4(b)）。
    """
    adapter = Tent(entropy_filter={"mode": "quantile", "keep_ratio": 0.5})
    adapter.adapt(adapter.prepare(model), loader, protocol="online_1pass")
    assert adapter.stats()["pass_rate"] == pytest.approx(0.5, abs=0.05)


def test_ratio_threshold_scales_with_num_classes():
    """
    NEXT_PHASE_PLAN.md §1.4：閾值是 0.6 × ln(C)。
    C=10 → 1.382；C=100 → 2.763。

    HANDOFF.md §7.4 特別點名這件事：類別數從 10 變 100，
    信心過濾閾值必須重算。忘了縮放的話 CIFAR-100 會把樣本全篩掉。
    """
    import math

    from src.adapt.base import entropy_threshold

    assert entropy_threshold(0.6, num_classes=10) == pytest.approx(0.6 * math.log(10))
    assert entropy_threshold(0.6, num_classes=100) == pytest.approx(0.6 * math.log(100))


# ---------------------------------------------------------------------------
# PATCH-2.1：pass_rate=1.00 的兩種可能（真的全過 vs 閾值沒生效）
# ---------------------------------------------------------------------------


def test_entropy_threshold_is_actually_applied(model, loader):
    """
    ★ pass_rate=1.00 有兩種可能：真的全部通過，或閾值根本沒生效。
    這個測試把兩者分開。

    把閾值設成 0（不可能有樣本通過）→ n_steps 必須是 0 且 skipped_batches > 0。
    若仍有梯度步，代表閾值沒有被套用到 mask 上。
    """
    adapter = Tent(entropy_filter={"mode": "ratio", "threshold_ratio": 0.0})
    adapter.adapt(adapter.prepare(model), loader, protocol="online_1pass")
    s = adapter.stats()
    assert s["n_steps"] == 0, "閾值設成 0 卻仍有梯度步，代表 mask 沒有真的套用到更新上"
    assert s["skipped_batches"] > 0
    assert s["entropy_threshold"] == pytest.approx(0.0)


def test_reported_threshold_matches_formula():
    """
    entropy_threshold 必須等於 ratio × ln(num_classes)。
    C=100、ratio=0.6 → 2.7631...。寫死在測試裡，避免有人改了公式卻沒改紀錄。
    """
    m = resnet18_cifar(num_classes=100)
    loader100 = make_loader(
        torch.rand(32, 3, 32, 32, generator=torch.Generator().manual_seed(1)),
        batch_size=8, seed=2026,
    )
    adapter = Tent(entropy_filter={"mode": "ratio", "threshold_ratio": 0.6})
    adapter.adapt(adapter.prepare(m), loader100, protocol="online_1pass")

    thr = adapter.stats()["entropy_threshold"]
    assert thr == pytest.approx(0.6 * math.log(100), abs=1e-4)
    assert thr == pytest.approx(2.7631, abs=1e-3)


def test_mean_entropy_is_within_theoretical_bounds(model, loader):
    """0 <= mean_entropy <= ln(C)。超出代表算的不是 Shannon 熵。"""
    adapter = Tent()
    adapter.adapt(adapter.prepare(model), loader, protocol="online_1pass")
    me = adapter.stats()["mean_entropy"]
    assert me is not None, "TENT 一定會處理 batch，mean_entropy 不該是 None"
    assert 0.0 <= me <= math.log(10) + 1e-6


# ---------------------------------------------------------------------------
# 適應輪數
# ---------------------------------------------------------------------------


def test_adapt_steps_are_not_hardcoded_to_hackenza_value():
    """
    PROTOCOL.md §9 TODO-3：CIFAR 上的適應輪數甜蜜點必須重新掃描，
    **不得沿用 Hackenza 的 2**。

    HANDOFF.md §5.6 記錄過 epoch 1→2 進步、2→3 退步，
    但那是 Fashion-MNIST 28×28 單一腐蝕的結論，換到 CIFAR-C 不成立。
    """
    import inspect

    default = inspect.signature(Tent.__init__).parameters.get("steps")
    if default is not None and default.default is not inspect.Parameter.empty:
        assert default.default == 1, (
            "steps 的預設值應為 1（online_1pass 的定義），"
            "不可預設成 Hackenza 的 2；掃描結果出來前不要改。"
        )


# ---------------------------------------------------------------------------
# 決定論
# ---------------------------------------------------------------------------


def test_bitwise_reproducible_across_runs():
    """PROTOCOL.md §5.3：同權重 + 同 domain + 同 seed → 位元級相同。"""
    torch.manual_seed(2026)
    base = snapshot_state(resnet18_cifar(num_classes=10))
    x = torch.rand(64, 3, 32, 32, generator=torch.Generator().manual_seed(7))
    probe = torch.rand(8, 3, 32, 32, generator=torch.Generator().manual_seed(11))

    outs, stats = [], []
    for _ in range(2):
        m = resnet18_cifar(num_classes=10)
        m.load_state_dict({k: v.clone() for k, v in base.items()})
        a = Tent()
        adapted = a.adapt(a.prepare(m), make_loader(x, 16, seed=2026), protocol="online_1pass")
        adapted.eval()
        with torch.no_grad():
            outs.append(predict_proba(adapted, probe))
        stats.append(a.stats())

    assert torch.equal(outs[0], outs[1])
    assert stats[0] == stats[1]
