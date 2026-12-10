"""
Non-Reciprocity Index (NRI) —— PATCH-009 §2。

把「非互惠」從人工判定的二元標籤變成可測量的量。給定 transition matrix
`T`（`T[i][j] = P(標成 j | 真實為 i)`，行正規化），三個候選定義：

    NRI_frob     = ||T - T^T||_F / ||T||_F        （全域 Frobenius 比值）
    NRI_net_flow = sum(|T - T^T|) / 2 / C          （淨流量，除以類別數 C）
    NRI_max_flow = max(T - T^T)                     （最大單向流）

⚠️ **必須做類別數正規化**——CIFAR-10（C=10）與 CIFAR-100（C=100）的 `T`
尺寸不同，未正規化的量不可跨資料集比較（`docs/PATCH006_SINK_RESULTS.md`
已經記錄過這類坑：raw asymmetry 20.38 vs 0.79 的量級差異主要來自 C
不同，不代表 CIFAR-100N 真的「非互惠 26 倍」）。

`NRI_frob` 與 `NRI_max_flow` 的比值/機率定義本身已經跟 C 無關，不需要
額外除以 C；只有 `NRI_net_flow`（原始總和會隨類別數增加而累加更多
非對稱 pair）需要顯式除以 C。
"""

from __future__ import annotations

import numpy as np


def nri_frobenius(T: np.ndarray) -> float:
    """候選1：Frobenius 非對稱度。分子分母都是 Frobenius norm，比值本身
    已經是尺度不變量，不需要另外除以類別數。"""
    denom = np.linalg.norm(T, ord="fro")
    if denom == 0:
        return 0.0
    return float(np.linalg.norm(T - T.T, ord="fro") / denom)


def nri_net_flow(T: np.ndarray) -> float:
    """候選2：淨流量總和，除以類別數 C 正規化。"""
    C = T.shape[0]
    return float(np.abs(T - T.T).sum() / 2 / C)


def nri_max_flow(T: np.ndarray) -> float:
    """候選3：最大單向流。T 每列機率和為 1，數值本身已在 [0,1]，
    類別數已隱含在 T 的定義裡，不需要額外正規化。"""
    return float(np.max(T - T.T))


NRI_CANDIDATES = {
    "frobenius": nri_frobenius,
    "net_flow": nri_net_flow,
    "max_flow": nri_max_flow,
}


def transition_matrix_from_flips(
    clean: np.ndarray, noisy: np.ndarray, num_classes: int,
) -> np.ndarray:
    """
    從一組 (clean_labels, noisy_labels) 樣本對算出經驗 transition matrix。
    跟 scripts/07_cifar_n_transition_matrix.py 的 transition_matrix() 是
    同一個定義，這裡獨立一份是因為 NRI 屬於 src/metrics/（可重用邏輯），
    07 號腳本屬於一次性分析腳本，兩者職責不同，不強行共用以避免
    腳本↔模組的依賴方向顛倒。
    """
    T = np.zeros((num_classes, num_classes), dtype=np.float64)
    np.add.at(T, (clean, noisy), 1)
    row_sum = T.sum(axis=1, keepdims=True)
    row_sum[row_sum == 0] = 1
    return T / row_sum


def transition_matrix_from_map(
    injection_map: dict[int, int], rate: float, num_classes: int,
) -> np.ndarray:
    """
    從「注入對應 + 每類翻轉率」直接建構**理論** transition matrix，
    不需要實際資料——用於本專案自己建構的合成雜訊（sym/asym/sink/cycle），
    這些雜訊的翻轉規則是已知常數，理論值比從有限樣本重新估計更精確
    （不受隨機抽樣的取整誤差影響）。

    未受影響的類別（不在 injection_map 裡）T[i][i]=1.0（完全不翻）。
    """
    T = np.eye(num_classes, dtype=np.float64)
    for src, tgt in injection_map.items():
        T[src, src] = 1.0 - rate
        T[src, tgt] = rate
    return T


def transition_matrix_symmetric(rate: float, num_classes: int) -> np.ndarray:
    """對稱雜訊的理論 transition matrix：均勻翻到其餘 C-1 類。"""
    off = rate / (num_classes - 1)
    T = np.full((num_classes, num_classes), off, dtype=np.float64)
    np.fill_diagonal(T, 1.0 - rate)
    return T
