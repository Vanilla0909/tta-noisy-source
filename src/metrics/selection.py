"""
篩選機制診斷指標 —— PROTOCOL.md §7.3、定位AC指導手冊.md Part 2.2。

這兩個指標是定位 C 的證據來源：

- **precision@k**：co-teaching 實際保留的前 k 個小 loss 樣本裡，有多少是真乾淨的。
  §10 記載了一次修訂：篩選退化指標由 ROC-AUC 改為 precision@k，
  因為實際機制就是「保留前 k 個小 loss 樣本」，precision@k 直接對應該操作點。
- **熵排序 AUROC**：用熵排序去預測「模型本次是否答對」的能力。列為輔助。

★ **第三種失效模式必須主動檢查。** 非對稱雜訊會產生一批「極低熵、極高信心」的
錯誤樣本群，此時全域 AUROC 可能仍停在 0.65 的中庸水準，完全掩蓋這個群體。
所以除 AUROC 外必須同時報 precision@k，並畫出依答對／答錯分色的熵直方圖 ——
雙峰結構是任何純量指標都看不到的，而畫圖成本為零。
"""

from __future__ import annotations

from typing import Dict, Sequence

import numpy as np
import torch


def _to_numpy(x) -> np.ndarray:
    return x.detach().cpu().numpy() if isinstance(x, torch.Tensor) else np.asarray(x)


# ---------------------------------------------------------------------------
# precision@k
# ---------------------------------------------------------------------------


def precision_at_k(
    losses,
    noisy_idx: Sequence[int],
    k: int | None = None,
    keep_rate: float | None = None,
) -> float:
    """
    取 per-sample loss 最小的 k 個樣本，回傳其中「真乾淨」的比例。

    Args:
        losses: (N,) per-sample loss
        noisy_idx: ground-truth 被改標籤的索引（由 src.data.noise 產生並存檔）
        k: 直接指定保留數量
        keep_rate: 或以比例指定，k = round(keep_rate × N)。兩者只能擇一。

    基準線是「乾淨樣本佔比」：30% 雜訊時 precision@k ≈ 0.7 代表篩選跟亂猜一樣，
    **不代表篩選有效**。報告時務必一起呈現。
    """
    losses = _to_numpy(losses).astype(np.float64)
    n = len(losses)

    if (k is None) == (keep_rate is None):
        raise ValueError("k 與 keep_rate 必須且只能指定其中一個")
    if k is None:
        k = int(round(keep_rate * n))
    k = max(0, min(int(k), n))
    if k == 0:
        return float("nan")

    is_noisy = np.zeros(n, dtype=bool)
    is_noisy[np.asarray(noisy_idx, dtype=np.int64)] = True

    # stable 排序：loss 大量並列時（重度腐蝕後很常見）結果仍然是確定性的
    order = np.argsort(losses, kind="stable")[:k]
    return float((~is_noisy[order]).mean())


# ---------------------------------------------------------------------------
# 熵排序 AUROC
# ---------------------------------------------------------------------------


def _average_ranks(x: np.ndarray) -> np.ndarray:
    """並列取平均名次（等同 scipy.stats.rankdata，但不引入 scipy 相依）。"""
    order = np.argsort(x, kind="stable")
    ranks = np.empty(len(x), dtype=np.float64)
    sorted_x = x[order]
    i = 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and sorted_x[j + 1] == sorted_x[i]:
            j += 1
        ranks[order[i : j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    return ranks


def entropy_auroc(entropy, correct) -> float:
    """
    以「熵越低越可靠」為假設，計算熵排序預測答對與否的 AUROC。

    等價於：隨機取一個答對樣本與一個答錯樣本，前者熵較低的機率（並列算 0.5）。

    - 1.0 = 完美分離
    - 0.5 = 沒有鑑別度
    - 0.0 = 完全倒置（答錯的反而更自信 —— 非對稱雜訊的典型症狀）

    全對或全錯時 AUROC 沒有定義，回傳 nan 而不是硬給一個數字。
    """
    e = _to_numpy(entropy).astype(np.float64)
    c = _to_numpy(correct).astype(bool)

    n_pos, n_neg = int(c.sum()), int((~c).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")

    score = -e                      # 熵越低 → 分數越高 → 越像「答對」
    ranks = _average_ranks(score)
    return float((ranks[c].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


# ---------------------------------------------------------------------------
# 綜合報告：把 AUROC 掩蓋的東西攤開
# ---------------------------------------------------------------------------


def selection_report(entropy, correct, k: int = 500) -> Dict[str, float]:
    """
    同時回報 AUROC 與 precision@k，讓「局部雙峰」無所遁形。

    `precision_at_k` 這裡的意思是：**熵最低的前 k 個樣本，其正確率是多少**。
    若它明顯低於 overall_accuracy，代表有一群高信心的錯誤樣本 ——
    那正是熵閾值會大量放行、而 pass_rate 看起來完全正常的那一群。
    """
    e = _to_numpy(entropy).astype(np.float64)
    c = _to_numpy(correct).astype(bool)
    n = len(e)
    k = max(0, min(int(k), n))

    order = np.argsort(e, kind="stable")[:k]
    return {
        "auroc": entropy_auroc(e, c),
        "precision_at_k": float(c[order].mean()) if k > 0 else float("nan"),
        "overall_accuracy": float(c.mean()),
        "n_selected": k,
        "mean_entropy": float(e.mean()),
        "mean_entropy_selected": float(e[order].mean()) if k > 0 else float("nan"),
    }


def entropy_histogram_data(entropy, correct, n_bins: int = 30) -> Dict[str, list]:
    """
    依答對／答錯分色的熵直方圖資料（PROTOCOL.md §7.3 的必做診斷）。

    雙峰結構是純量指標看不到的，直方圖是最直接的證據，而且成本為零。
    這裡只回傳資料，畫圖交給 04_make_tables.py。
    """
    e = _to_numpy(entropy).astype(np.float64)
    c = _to_numpy(correct).astype(bool)

    lo, hi = float(e.min()), float(e.max())
    if hi <= lo:
        hi = lo + 1e-9
    edges = np.linspace(lo, hi, n_bins + 1)

    return {
        "bin_edges": edges.tolist(),
        "counts_correct": np.histogram(e[c], bins=edges)[0].tolist(),
        "counts_incorrect": np.histogram(e[~c], bins=edges)[0].tolist(),
    }


def entropy_of(probs: torch.Tensor) -> torch.Tensor:
    """Shannon 熵（nats）。與 src.adapt.base 共用同一個定義。"""
    p = probs.clamp_min(1e-12)
    return -(p * p.log()).sum(dim=1)
