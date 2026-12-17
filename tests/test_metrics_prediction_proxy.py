"""無標籤診斷代理的測試 —— PATCH-010 §2。"""

from __future__ import annotations

import numpy as np
import pytest

from src.metrics.prediction_proxy import (
    prediction_transition_matrix,
    proxy_a_predicted_ratio_deviation,
    proxy_b_max_flow,
    proxy_b_sum_flow,
)


def test_transition_matrix_identity_when_predictions_unchanged():
    pre = np.array([0, 0, 1, 1, 2, 2])
    post = pre.copy()
    M = prediction_transition_matrix(pre, post, num_classes=3)
    assert np.allclose(M, np.eye(3))


def test_transition_matrix_row_normalized():
    pre = np.array([0, 0, 0, 1, 1])
    post = np.array([1, 1, 0, 1, 0])
    M = prediction_transition_matrix(pre, post, num_classes=2)
    assert np.allclose(M.sum(axis=1), 1.0)


def test_proxy_a_zero_when_predictions_match_prior():
    post = np.array([0, 1, 2, 3] * 25)  # 均勻分佈，100 樣本，4 類
    proxy = proxy_a_predicted_ratio_deviation(post, num_classes=4)
    assert proxy == pytest.approx(0.0, abs=1e-9)


def test_proxy_a_detects_overprediction():
    post = np.array([0] * 70 + [1] * 10 + [2] * 10 + [3] * 10)
    proxy = proxy_a_predicted_ratio_deviation(post, num_classes=4)
    assert proxy == pytest.approx(0.70 - 0.25, abs=1e-9)


def test_proxy_b_zero_for_symmetric_flow():
    """流動對稱（0->1 跟 1->0 一樣多）：不對稱度應為 0。"""
    pre = np.array([0] * 10 + [1] * 10)
    post = np.array([1] * 10 + [0] * 10)  # 全部互換，對稱
    M = prediction_transition_matrix(pre, post, num_classes=2)
    assert proxy_b_max_flow(M) == pytest.approx(0.0, abs=1e-9)
    assert proxy_b_sum_flow(M) == pytest.approx(0.0, abs=1e-9)


def test_proxy_b_detects_one_way_flow():
    """單向流動（0 全部變成 1，1 完全不變成 0）：不對稱度應為最大。"""
    pre = np.array([0] * 10 + [1] * 10)
    post = np.array([1] * 10 + [1] * 10)  # class 0 全部流向 1，class 1 留在原地
    M = prediction_transition_matrix(pre, post, num_classes=2)
    assert proxy_b_max_flow(M) == pytest.approx(1.0)


def test_proxy_b_sum_counts_each_pair_once():
    """sum 版本除以 2，避免同一個不對稱 pair 被算兩次。"""
    pre = np.array([0] * 10 + [1] * 10)
    post = np.array([1] * 10 + [1] * 10)
    M = prediction_transition_matrix(pre, post, num_classes=2)
    # 只有 (0,1) 一對不對稱，max(|M-M^T|) 在該 pair 上下對稱各出現一次
    assert proxy_b_sum_flow(M) == pytest.approx(1.0)
