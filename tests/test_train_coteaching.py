"""
Co-teaching 選樣 + loss 邏輯的測試 —— PATCH-007 §2、PROTOCOL.md §4.4。

核心要驗證的性質：
1. keep_rate 排程在 warmup 內線性下降、之後持平
2. 每個網路依自己的 loss 排序挑出前 k 小的樣本
3. **交叉更新**：net1 的更新 loss 用 net2 挑的樣本算，反過來也一樣——
   這是 co-teaching 對抗自我強化塌縮的核心設計，測反了會抓不出來
   （兩個 loss 數值可能剛好接近，必須直接比對用的是哪組索引）
"""

from __future__ import annotations

import pytest
import torch

from src.train.coteaching import coteaching_batch_step, keep_rate_schedule

# ---------------------------------------------------------------------------
# keep_rate_schedule
# ---------------------------------------------------------------------------


def test_keep_rate_starts_at_one():
    assert keep_rate_schedule(0, noise_rate=0.3, warmup_epochs=10) == pytest.approx(1.0)


def test_keep_rate_reaches_floor_at_warmup_end():
    assert keep_rate_schedule(10, noise_rate=0.3, warmup_epochs=10) == pytest.approx(0.7)


def test_keep_rate_stays_at_floor_after_warmup():
    assert keep_rate_schedule(11, noise_rate=0.3, warmup_epochs=10) == pytest.approx(0.7)
    assert keep_rate_schedule(40, noise_rate=0.3, warmup_epochs=10) == pytest.approx(0.7)


def test_keep_rate_is_linear_at_midpoint():
    # 5/10 = 一半的路，noise_rate=0.3 → 應該掉了一半，keep_rate=1-0.15=0.85
    assert keep_rate_schedule(5, noise_rate=0.3, warmup_epochs=10) == pytest.approx(0.85)


def test_keep_rate_monotonically_decreasing_during_warmup():
    rates = [keep_rate_schedule(e, noise_rate=0.375, warmup_epochs=10) for e in range(11)]
    assert all(rates[i] >= rates[i + 1] for i in range(len(rates) - 1))


# ---------------------------------------------------------------------------
# coteaching_batch_step
# ---------------------------------------------------------------------------


def _make_logits(losses_wanted: list[float], num_classes: int = 4) -> torch.Tensor:
    """
    建構一組 logits，讓每個樣本對「正確類別」的 cross-entropy 大致等於
    losses_wanted[i]——用來控制 per-sample loss 的相對大小，不需要精確到小數點，
    只需要排序關係正確（測試只依賴排序，不依賴絕對數值）。
    """
    n = len(losses_wanted)
    logits = torch.zeros(n, num_classes)
    for i, target_loss in enumerate(losses_wanted):
        # loss 越大 -> 正確類別的 logit 越低（其餘類別維持 0）
        logits[i, 0] = -target_loss * 3.0
    return logits


def test_selects_k_samples_matching_keep_rate():
    n = 10
    targets = torch.zeros(n, dtype=torch.long)
    logits1 = _make_logits([float(i) for i in range(n)])
    logits2 = _make_logits([float(n - 1 - i) for i in range(n)])

    _, _, _, idx1, idx2 = coteaching_batch_step(logits1, logits2, targets, keep_rate=0.6)
    assert len(idx1) == 6
    assert len(idx2) == 6


def test_at_least_one_sample_selected_even_at_low_keep_rate():
    """batch 很小、keep_rate 很低時，round() 可能算出 0——至少要保留 1 個。"""
    n = 4
    targets = torch.zeros(n, dtype=torch.long)
    logits1 = _make_logits([0.0, 1.0, 2.0, 3.0])
    logits2 = _make_logits([3.0, 2.0, 1.0, 0.0])

    _, _, _, idx1, idx2 = coteaching_batch_step(logits1, logits2, targets, keep_rate=0.05)
    assert len(idx1) >= 1
    assert len(idx2) >= 1


def test_each_net_selects_its_own_smallest_loss_samples():
    """idx1 必須是 net1 自己 loss 最小的那些樣本索引，不是 net2 的。"""
    n = 6
    targets = torch.zeros(n, dtype=torch.long)
    # net1 的 loss 遞增：樣本 0 最小 -> idx1 應該挑到低索引
    logits1 = _make_logits([0.0, 1.0, 2.0, 3.0, 4.0, 5.0])
    # net2 的 loss 遞減：樣本 5 最小 -> idx2 應該挑到高索引
    logits2 = _make_logits([5.0, 4.0, 3.0, 2.0, 1.0, 0.0])

    _, _, _, idx1, idx2 = coteaching_batch_step(logits1, logits2, targets, keep_rate=0.5)

    assert set(idx1.tolist()) == {0, 1, 2}
    assert set(idx2.tolist()) == {3, 4, 5}


def test_cross_update_uses_the_other_networks_selection():
    """
    核心性質：net1 的更新 loss 必須用 idx2（net2 挑的）算，不是 idx1。

    構造方式：net1 對「net1 自己挑的樣本」（idx1）跟「net2 挑的樣本」（idx2）
    的 loss 明顯不同，直接比對回傳的 loss1 對得上哪一組，抓得出兩個索引
    被接反的 bug。
    """
    n = 6
    targets = torch.zeros(n, dtype=torch.long)
    logits1 = _make_logits([0.0, 1.0, 2.0, 3.0, 4.0, 5.0])   # net1: idx1={0,1,2}
    logits2 = _make_logits([5.0, 4.0, 3.0, 2.0, 1.0, 0.0])   # net2: idx2={3,4,5}

    import torch.nn.functional as F

    loss1, loss2, _, idx1, idx2 = coteaching_batch_step(logits1, logits2, targets, keep_rate=0.5)

    expected_loss1 = F.cross_entropy(logits1[idx2], targets[idx2])  # net1 用 net2 的選樣
    expected_loss1_wrong = F.cross_entropy(logits1[idx1], targets[idx1])  # 如果接反會等於這個

    assert torch.isclose(loss1, expected_loss1)
    assert not torch.isclose(loss1, expected_loss1_wrong), (
        "loss1 用了 net1 自己的選樣，交叉更新接反了"
    )


def test_per_sample_loss_is_detached_and_full_batch():
    n = 5
    targets = torch.zeros(n, dtype=torch.long)
    logits1 = torch.randn(n, 4, requires_grad=True)
    logits2 = torch.randn(n, 4, requires_grad=True)

    _, _, per_sample_loss1, _, _ = coteaching_batch_step(logits1, logits2, targets, keep_rate=0.7)
    assert per_sample_loss1.shape == (n,)
    assert not per_sample_loss1.requires_grad


def test_keep_rate_one_selects_all_samples():
    n = 8
    targets = torch.zeros(n, dtype=torch.long)
    logits1 = torch.randn(n, 4)
    logits2 = torch.randn(n, 4)
    _, _, _, idx1, idx2 = coteaching_batch_step(logits1, logits2, targets, keep_rate=1.0)
    assert len(idx1) == n
    assert len(idx2) == n
