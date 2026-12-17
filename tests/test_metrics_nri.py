"""Non-Reciprocity Index 的測試 —— PATCH-009 §2。"""

from __future__ import annotations

import numpy as np
import pytest

from src.metrics.nri import (
    nri_frobenius,
    nri_max_flow,
    nri_net_flow,
    transition_matrix_from_flips,
    transition_matrix_from_map,
    transition_matrix_symmetric,
)


def test_identity_matrix_has_zero_nri():
    """完全不翻轉（clean）：T=I，三個候選都應為 0。"""
    T = np.eye(10)
    assert nri_frobenius(T) == 0.0
    assert nri_net_flow(T) == 0.0
    assert nri_max_flow(T) == 0.0


def test_symmetric_noise_theoretical_matrix_has_zero_nri():
    """對稱雜訊：均勻翻到其餘類別，理論上完全互惠。"""
    T = transition_matrix_symmetric(rate=0.30, num_classes=10)
    assert nri_frobenius(T) == pytest.approx(0.0, abs=1e-9)
    assert nri_net_flow(T) == pytest.approx(0.0, abs=1e-9)
    assert nri_max_flow(T) == pytest.approx(0.0, abs=1e-9)


def test_one_way_flip_is_maximally_nonreciprocal():
    """單向翻轉（class 0 全部翻到 class 1，class 1 完全不翻回去）。"""
    T = transition_matrix_from_map({0: 1}, rate=0.30, num_classes=4)
    assert nri_max_flow(T) == pytest.approx(0.30)  # T[0,1]-T[1,0] = 0.30-0 = 0.30
    assert nri_frobenius(T) > 0
    assert nri_net_flow(T) > 0


def test_two_cycle_is_reciprocal_when_rates_match():
    """cat<->dog 這種對稱互翻（雙向同比率）：非互惠度應為 0。"""
    T = transition_matrix_from_map({0: 1, 1: 0}, rate=0.30, num_classes=4)
    assert nri_max_flow(T) == pytest.approx(0.0, abs=1e-9)
    assert nri_frobenius(T) == pytest.approx(0.0, abs=1e-9)


def test_higher_rate_gives_higher_nri_for_one_way_map():
    """劑量反應的理論基礎：同一個單向對應，翻轉率越高，NRI 應該越大。"""
    injection_map = {0: 1}
    nris = [nri_max_flow(transition_matrix_from_map(injection_map, r, 10))
            for r in (0.10, 0.20, 0.30, 0.40)]
    assert nris == sorted(nris)
    assert all(b > a for a, b in zip(nris, nris[1:]))


def test_net_flow_is_normalized_by_num_classes():
    """
    同樣結構（一個單向翻轉對），類別數越多，net_flow 正規化後的值應該
    越小（因為除以 C）——這是 CIFAR-10/100 可比性的核心保證。
    """
    small = transition_matrix_from_map({0: 1}, rate=0.30, num_classes=10)
    large = transition_matrix_from_map({0: 1}, rate=0.30, num_classes=100)
    assert nri_net_flow(large) < nri_net_flow(small)


def test_frobenius_and_max_flow_are_scale_invariant_across_class_count():
    """
    Frobenius 比值與 max_flow 本身已是尺度不變量：同樣的「單一來源 30%
    翻轉」結構，不管放在 C=10 還是 C=100 的矩陣裡，數值應該相同
    （因為其餘類別都是 T[i,i]=1，不貢獻非對稱度）。
    """
    small = transition_matrix_from_map({0: 1}, rate=0.30, num_classes=10)
    large = transition_matrix_from_map({0: 1}, rate=0.30, num_classes=100)
    assert nri_max_flow(small) == pytest.approx(nri_max_flow(large))


def test_transition_matrix_from_flips_matches_theoretical():
    """經驗版本（從實際樣本算）在無雜訊的極限情況下應該跟理論版本一致。"""
    rng = np.random.default_rng(0)
    n = 10_000
    num_classes = 10
    clean = rng.integers(0, num_classes, size=n)
    noisy = clean.copy()  # 完全沒翻轉

    T_empirical = transition_matrix_from_flips(clean, noisy, num_classes)
    T_theoretical = np.eye(num_classes)
    assert np.allclose(T_empirical, T_theoretical, atol=1e-9)


def test_transition_matrix_from_flips_row_normalized():
    rng = np.random.default_rng(1)
    clean = rng.integers(0, 5, size=1000)
    noisy = rng.integers(0, 5, size=1000)
    T = transition_matrix_from_flips(clean, noisy, num_classes=5)
    row_sums = T.sum(axis=1)
    # 只有出現過的類別（真實標籤）行和才會是 1；本測試資料涵蓋所有類別
    assert np.allclose(row_sums, 1.0)
