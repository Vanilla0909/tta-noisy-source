"""
Logit bias correction 的測試 —— PATCH-008 A-2。

這是「決策邊界直接干預」實驗的核心工具，如果這裡的數學算錯，整個
A-2 的判讀（oracle bias 是否能讓 tent 打敗 bn_adapt）就沒有意義。
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from src.adapt.bias_correction import (
    apply_bias_to_logits,
    bias_passes_safety_check,
    clip_bias,
    fit_direction_selective_bias,
    fit_oracle_bias,
    fit_unlabeled_bias,
    select_asymmetric_classes,
    select_oracle_indices,
)

# ---------------------------------------------------------------------------
# fit_oracle_bias
# ---------------------------------------------------------------------------


def test_oracle_bias_corrects_a_systematic_shift():
    """
    構造一個「class 0 的 logit 系統性地比其他類低 5」的偏誤模型輸出，
    擬合出來的 bias 加回 logits 後應該幾乎完全修正這個偏誤。

    ⚠️ 不能直接斷言 `bias[0]` 的絕對值——softmax/CE 對「給所有類別的 bias
    同時加一個常數」不變（gauge freedom），優化器可能收斂到
    `bias=[0.2,-4.6,-4.6,-4.6]` 這種相對關係正確、但 `bias[0]` 本身很小
    的解。真正該檢查的是**相對關係**（bias[0] 明顯高於其他類的平均）與
    **修正後的準確率**。
    """
    torch.manual_seed(0)
    n_per_class, num_classes = 40, 4
    targets = torch.arange(num_classes).repeat_interleave(n_per_class)
    # 每個樣本自己的類別本來有強訊號（8），但 class 0 的自身訊號被系統性
    # 覆寫成 -4——其餘類別的訊號完全不受影響，這樣「調高 bias[0]」有一個
    # 舒適的可行區間（4 到 8 之間）能同時修好 class 0、不誤傷其他類別。
    logits = torch.zeros(len(targets), num_classes)
    logits[torch.arange(len(targets)), targets] = 8.0
    logits[targets == 0, 0] = -4.0

    bias = fit_oracle_bias(logits, targets, num_classes, steps=300, lr=0.3)

    relative_shift = bias[0] - bias[1:].mean()
    assert relative_shift > 3.0, (
        f"bias[0] 相對其他類的偏移只有 {relative_shift:.2f}，應該明顯為正以補償系統性壓低"
    )
    corrected_acc = (apply_bias_to_logits(logits, bias).argmax(dim=1) == targets).float().mean()
    original_acc = (logits.argmax(dim=1) == targets).float().mean()
    assert corrected_acc > original_acc
    assert corrected_acc > 0.9, f"修正後準確率只有 {corrected_acc:.2f}，偏誤應該幾乎被完全修正"


def test_oracle_bias_is_near_zero_when_no_shift_needed():
    torch.manual_seed(1)
    num_classes = 5
    targets = torch.arange(num_classes).repeat_interleave(30)
    logits = torch.zeros(len(targets), num_classes)
    logits[torch.arange(len(targets)), targets] = 5.0  # 已經完美分類

    bias = fit_oracle_bias(logits, targets, num_classes, steps=200, lr=0.3)
    assert bias.abs().max() < 1.0, "已經完美分類的情況下，bias 不該大幅偏移"


def test_oracle_bias_does_not_mutate_input_logits():
    torch.manual_seed(2)
    logits = torch.randn(20, 4)
    targets = torch.randint(0, 4, (20,))
    original = logits.clone()
    fit_oracle_bias(logits, targets, num_classes=4, steps=50)
    assert torch.equal(logits, original)


# ---------------------------------------------------------------------------
# fit_unlabeled_bias
# ---------------------------------------------------------------------------


def test_unlabeled_bias_is_zero_when_predictions_match_prior():
    num_classes = 4
    probs = torch.full((100, num_classes), 1.0 / num_classes)
    bias = fit_unlabeled_bias(probs, num_classes)
    assert torch.allclose(bias, torch.zeros(num_classes), atol=1e-4)


def test_unlabeled_bias_pushes_down_overpredicted_class():
    """
    模型把 60% 的樣本都預測成 class 0（先驗是 25%）——
    bias[0] 應該是負的（往下修，抑制過度預測的類別）。
    """
    num_classes = 4
    probs = torch.zeros(100, num_classes)
    probs[:60, 0] = 1.0
    probs[60:, 1:] = 1.0 / 3
    bias = fit_unlabeled_bias(probs, num_classes)
    assert bias[0] < 0, f"bias[0]={bias[0]:.3f}，過度預測的類別應該被往下修"


def test_unlabeled_bias_uses_custom_prior():
    num_classes = 3
    probs = torch.full((10, num_classes), 1.0 / num_classes)
    skewed_prior = torch.tensor([0.5, 0.25, 0.25])
    bias = fit_unlabeled_bias(probs, num_classes, prior=skewed_prior)
    assert bias[0] > bias[1]  # 先驗給 class 0 更高權重，bias 應該相對更正


# ---------------------------------------------------------------------------
# apply_bias_to_logits
# ---------------------------------------------------------------------------


def test_apply_bias_is_simple_addition():
    logits = torch.tensor([[1.0, 2.0, 3.0]])
    bias = torch.tensor([1.0, -1.0, 0.0])
    out = apply_bias_to_logits(logits, bias)
    assert torch.allclose(out, torch.tensor([[2.0, 1.0, 3.0]]))


def test_apply_bias_can_flip_argmax():
    logits = torch.tensor([[0.0, 1.0]])  # argmax=1
    bias = torch.tensor([5.0, 0.0])
    out = apply_bias_to_logits(logits, bias)
    assert out.argmax(dim=1).item() == 0, "加法偏移必須真的能移動 argmax，這是跟溫度縮放的關鍵差異"


# ---------------------------------------------------------------------------
# select_oracle_indices
# ---------------------------------------------------------------------------


def test_select_oracle_indices_picks_exact_count_per_class():
    targets = torch.arange(5).repeat_interleave(50)  # 50 per class
    idx = select_oracle_indices(targets, num_classes=5, per_class=20, seed=2026)
    assert len(idx) == 100
    picked_labels = targets[idx]
    for c in range(5):
        assert (picked_labels == c).sum().item() == 20


def test_select_oracle_indices_handles_class_with_too_few_samples():
    targets = torch.cat([torch.zeros(3, dtype=torch.long), torch.ones(50, dtype=torch.long)])
    idx = select_oracle_indices(targets, num_classes=2, per_class=20, seed=2026)
    picked_labels = targets[idx]
    assert (picked_labels == 0).sum().item() == 3  # 只有 3 個，全拿
    assert (picked_labels == 1).sum().item() == 20


def test_select_oracle_indices_reproducible_and_seed_sensitive():
    targets = torch.arange(10).repeat_interleave(30)
    a = select_oracle_indices(targets, num_classes=10, per_class=10, seed=2026)
    b = select_oracle_indices(targets, num_classes=10, per_class=10, seed=2026)
    c = select_oracle_indices(targets, num_classes=10, per_class=10, seed=2027)
    assert torch.equal(a, b)
    assert not torch.equal(a, c)


# ---------------------------------------------------------------------------
# select_asymmetric_classes / fit_direction_selective_bias（PATCH-010 §4B）
# ---------------------------------------------------------------------------


def test_select_asymmetric_classes_picks_the_one_way_pair():
    """單向流動（0->1 全部、1->0 完全沒有）應該被選中；對稱的 pair 不該。"""
    pre = np.array([0] * 20 + [1] * 20 + [2] * 20)
    post = np.array([1] * 20 + [1] * 20 + [2] * 20)  # 0->1 單向；1、2 都留在原地
    selected = select_asymmetric_classes(pre, post, num_classes=3, top_k=1)
    assert selected == {0, 1}


def test_select_asymmetric_classes_ignores_symmetric_flow():
    """
    完全對稱互換的 pair，不對稱度必須算成 0——用 3 類時 (0,2)/(1,2) 這兩個
    pair 因為 class 2 從未變動，同樣是 0，會跟 (0,1) 三方打平（selection
    在平手時的順序是實作細節，不該拿來斷言），所以直接檢查數值而不是
    top_k=1 選出哪個 pair。
    """
    pre = np.array([0] * 20 + [1] * 20 + [2] * 20)
    post = np.array([1] * 20 + [0] * 20 + [2] * 20)  # 0<->1 對稱互換
    from src.metrics.prediction_proxy import prediction_transition_matrix, proxy_b_max_flow

    M = prediction_transition_matrix(pre, post, num_classes=3)
    assert proxy_b_max_flow(M) == pytest.approx(0.0, abs=1e-9)


def test_direction_selective_bias_zeroes_out_unselected_classes():
    """沒被選中的類別，bias 必須強制為 0——即使先驗校正公式本身會給它非零值。"""
    num_classes = 4
    # class 3 從未被牽涉進任何預測流動變化（pre==post 恆為 3），標準公式仍可能
    # 因為它的預測比例偏離先驗而給出非零 bias，但方向選擇版必須把它歸零。
    pre = np.array([0] * 30 + [1] * 30 + [3] * 10)
    post = np.array([1] * 30 + [1] * 30 + [3] * 10)  # 0->1 單向；class 2 沒出現過

    probs = torch.zeros(len(post), num_classes)
    probs[torch.arange(len(post)), torch.as_tensor(post)] = 1.0

    bias = fit_direction_selective_bias(probs, pre, post, num_classes, top_k=1)
    assert bias[2] == 0.0
    assert bias[3] == 0.0


def test_clip_bias_respects_max_abs():
    bias = torch.tensor([5.0, -5.0, 0.1, -0.3])
    clipped = clip_bias(bias, max_abs=0.5)
    assert clipped.abs().max() <= 0.5 + 1e-6
    assert torch.equal(clipped[2:], bias[2:])  # 沒超界的值不變


def test_bias_passes_safety_check_true_when_improved():
    prior = torch.tensor([0.5, 0.5])
    probs_before = torch.tensor([[0.9, 0.1]] * 10)  # 預測比例 [0.9, 0.1]，偏離先驗 0.4
    probs_after = torch.tensor([[0.6, 0.4]] * 10)   # 修正後偏離先驗只剩 0.1
    assert bias_passes_safety_check(probs_before, probs_after, prior) is True


def test_bias_passes_safety_check_false_when_worsened():
    prior = torch.tensor([0.5, 0.5])
    probs_before = torch.tensor([[0.6, 0.4]] * 10)  # 偏離 0.1
    probs_after = torch.tensor([[0.9, 0.1]] * 10)   # 偏離 0.4，變更糟
    assert bias_passes_safety_check(probs_before, probs_after, prior) is False
