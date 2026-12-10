"""
無標籤診斷代理 —— PATCH-010 §2。

NRI 需要真標籤才能算（transition matrix 建立在「真實類別 → 標註類別」上），
在真實部署沒有真標籤。這裡用**預測**取代標籤，建構一個結構完全類比的量：

    M[i][j] = P(TTA 後預測為 j | TTA 前預測為 i)

`M` 跟 NRI 用的 transition matrix `T`是同一種物件（都是 C×C、行正規化），
差別只在於 `T` 的列索引是「真實類別」、`M` 的列索引是「適應前的預測」。
兩個候選代理都建立在 `M` 上：

    proxy_A = max(|predicted_ratio_post - prior|)   最簡單，只看邊際分佈
    proxy_B = max(|M - M^T|)                          預測流動的不對稱度
    proxy_B_sum = sum(|M - M^T|) / 2                  總不對稱流動
"""

from __future__ import annotations

import numpy as np


def prediction_transition_matrix(
    pre_preds: np.ndarray, post_preds: np.ndarray, num_classes: int,
) -> np.ndarray:
    """M[i][j] = P(post=j | pre=i)，行正規化。"""
    M = np.zeros((num_classes, num_classes), dtype=np.float64)
    np.add.at(M, (pre_preds, post_preds), 1)
    row_sum = M.sum(axis=1, keepdims=True)
    row_sum[row_sum == 0] = 1
    return M / row_sum


def proxy_a_predicted_ratio_deviation(
    post_preds: np.ndarray, num_classes: int, prior: np.ndarray | None = None,
) -> float:
    """候選 A：TTA 後預測類別比例對先驗的最大偏離。"""
    if prior is None:
        prior = np.full(num_classes, 1.0 / num_classes)
    counts = np.bincount(post_preds, minlength=num_classes).astype(np.float64)
    predicted_ratio = counts / counts.sum()
    return float(np.abs(predicted_ratio - prior).max())


def proxy_b_max_flow(M: np.ndarray) -> float:
    """候選 B：預測流動不對稱度，最大單向流。"""
    return float(np.max(M - M.T))


def proxy_b_sum_flow(M: np.ndarray) -> float:
    """候選 B：預測流動不對稱度，總不對稱流動。"""
    return float(np.abs(M - M.T).sum() / 2)
