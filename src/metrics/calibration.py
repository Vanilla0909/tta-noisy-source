"""
校準指標 —— PROTOCOL.md §6。

| 指標 | 定義 |
|---|---|
| ECE | 15-bin **等寬**分箱，top-1 信心（Guo et al. 2017） |
| AdaECE | **等樣本數**分箱 |
| NLL / Brier | 免分箱的 proper scoring rule |

所有函式只吃**機率**（§6.1：唯一來源是 predict_proba）。傳 logits 進來會被
明確拒絕 —— 那是很容易犯而且不會報錯的錯，只會得到一個看起來像那麼回事的數字。

⚠️ 預期現象（NEXT_PHASE_PLAN.md §2.6）：熵最小化的本質就是提高信心，
所以 TTA 之後 ACC 上升、**ECE 幾乎必然變差**。那是真實的取捨，不是 bug。
"""

from __future__ import annotations

from typing import List

import torch

from src.protocol import ECE_N_BINS


def _validate(probs: torch.Tensor, labels: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    if probs.ndim != 2:
        raise ValueError(f"probs 必須是 (N, C)，收到 shape {tuple(probs.shape)}")
    if len(probs) != len(labels):
        raise ValueError(f"probs 有 {len(probs)} 筆、labels 有 {len(labels)} 筆，長度不一致")
    if torch.any(probs < 0):
        raise ValueError("probs 含負值 —— 這看起來是 logits，不是機率（PROTOCOL.md §6.1）")
    row_sum = probs.sum(dim=1)
    if not torch.allclose(row_sum, torch.ones_like(row_sum), atol=1e-3):
        raise ValueError(
            "probs 每列的和不為 1 —— 這看起來是 logits，不是機率。"
            "ACC / ECE / 熵一律由 predict_proba() 產生（PROTOCOL.md §6.1）。"
        )
    return probs.double(), labels.long()


def accuracy(probs: torch.Tensor, labels: torch.Tensor) -> float:
    probs, labels = _validate(probs, labels)
    return float(probs.argmax(dim=1).eq(labels).double().mean())


def ece(probs: torch.Tensor, labels: torch.Tensor, n_bins: int = ECE_N_BINS) -> float:
    """等寬分箱的 Expected Calibration Error。"""
    probs, labels = _validate(probs, labels)
    conf, pred = probs.max(dim=1)
    correct = pred.eq(labels).double()

    edges = torch.linspace(0, 1, n_bins + 1, dtype=torch.float64, device=probs.device)
    total = torch.zeros((), dtype=torch.float64, device=probs.device)
    for i in range(n_bins):
        m = (conf > edges[i]) & (conf <= edges[i + 1])
        if m.any():
            total += m.double().mean() * (correct[m].mean() - conf[m].mean()).abs()
    return float(total)


def _equal_count_chunks(n: int, n_bins: int) -> List[torch.Tensor]:
    """把 0..n-1 切成 n_bins 個筆數相差不超過 1 的區段（等同 np.array_split）。"""
    base, extra = divmod(n, n_bins)
    chunks, start = [], 0
    for i in range(n_bins):
        size = base + (1 if i < extra else 0)
        if size > 0:
            chunks.append(torch.arange(start, start + size))
        start += size
    return chunks


def adaece(probs: torch.Tensor, labels: torch.Tensor, n_bins: int = ECE_N_BINS) -> float:
    """
    等樣本數分箱的 ECE。

    信心高度集中時（TTA 之後很常見），等寬分箱會把幾乎所有樣本塞進同一個箱，
    箱內的平均信心與平均正確率互相抵銷，miscalibration 被掩蓋。
    等樣本數分箱把那個箱切開，結構就露出來了。
    """
    probs, labels = _validate(probs, labels)
    conf, pred = probs.max(dim=1)
    correct = pred.eq(labels).double()

    order = torch.argsort(conf, stable=True)
    conf, correct = conf[order], correct[order]

    n = len(conf)
    total = torch.zeros((), dtype=torch.float64, device=probs.device)
    for chunk in _equal_count_chunks(n, n_bins):
        total += (len(chunk) / n) * (correct[chunk].mean() - conf[chunk].mean()).abs()
    return float(total)


def adaece_bin_counts(probs: torch.Tensor, n_bins: int = ECE_N_BINS) -> List[int]:
    """回傳 AdaECE 各箱的樣本數，供測試直接驗證分箱方式。"""
    return [len(c) for c in _equal_count_chunks(len(probs), n_bins)]


def nll(probs: torch.Tensor, labels: torch.Tensor) -> float:
    """
    負對數似然。必須 clamp —— TTA 之後機率會被推到極端，
    log(0) 會產生 inf 並往下傳染成整批 nan。
    """
    probs, labels = _validate(probs, labels)
    p = probs.gather(1, labels.view(-1, 1)).squeeze(1)
    return float(-p.clamp_min(1e-12).log().mean())


def brier(probs: torch.Tensor, labels: torch.Tensor) -> float:
    """多類 Brier score：完美預測 = 0，完全押錯的 one-hot = 2。"""
    probs, labels = _validate(probs, labels)
    onehot = torch.zeros_like(probs)
    onehot.scatter_(1, labels.view(-1, 1), 1.0)
    return float(((probs - onehot) ** 2).sum(dim=1).mean())


def all_metrics(probs: torch.Tensor, labels: torch.Tensor) -> dict:
    """一次算完主表要的四個指標。"""
    return {
        "acc": accuracy(probs, labels),
        "ece": ece(probs, labels),
        "adaece": adaece(probs, labels),
        "nll": nll(probs, labels),
        "brier": brier(probs, labels),
    }
