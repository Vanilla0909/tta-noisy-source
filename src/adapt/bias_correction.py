"""
Logit bias correction —— PATCH-008 A-2：決策邊界的直接干預。

目前的機制論證鏈全部建立在**相關性**上（觀察反轉 → 推論是邊界位移 →
用逐類別分解/EATA 驗證預測）。這個模組提供**直接干預**：若假說正確
（非互惠雜訊讓 TENT 把決策邊界往目標類別推），那麼手動把邊界推回去，
反轉應該消失。

⚠️ 溫度縮放做不到這件事——它是單調變換，不改變 argmax，不會移動邊界。
這裡用的是**逐類別加法 logit 偏移**，會真的移動決策邊界。

兩種估計方式，互為對照：
- `fit_oracle_bias`：用少量目標域有標籤樣本擬合，**上界**，回答「邊界被
  修正後效應是否消失」，不是實用方法
- `fit_unlabeled_bias`：純粹用預測類別比例對先驗的偏離估計，**不需要
  任何標籤**，回答「這是不是一個可實用的緩解手段」
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from src.metrics.prediction_proxy import prediction_transition_matrix


def fit_oracle_bias(
    logits: torch.Tensor,
    targets: torch.Tensor,
    num_classes: int,
    steps: int = 300,
    lr: float = 0.5,
) -> torch.Tensor:
    """
    在少量有標籤樣本（oracle）上，用梯度下降擬合一個 `(num_classes,)`
    加法 logit 偏移，最小化這批樣本的 cross-entropy。模型本身完全凍結，
    只優化這個偏移向量——這保證偏移只是在「移動邊界」，不是在重新訓練分類器。
    """
    bias = torch.zeros(num_classes, requires_grad=True)
    opt = torch.optim.Adam([bias], lr=lr)
    for _ in range(steps):
        opt.zero_grad()
        loss = F.cross_entropy(logits + bias, targets)
        loss.backward()
        opt.step()
    return bias.detach()


def fit_unlabeled_bias(
    probs: torch.Tensor,
    num_classes: int,
    prior: torch.Tensor | None = None,
) -> torch.Tensor:
    """
    無標籤先驗校正：`b_c = log(prior_c / predicted_ratio_c)`。

    若模型預測某類的比例遠高於已知先驗（CIFAR 測試集類別均勻，
    prior=1/C），就把該類的 logit 往下修，符合直覺的「往回推」。
    """
    if prior is None:
        prior = torch.full((num_classes,), 1.0 / num_classes)
    predicted_ratio = probs.mean(dim=0).clamp_min(1e-6)
    return (prior.clamp_min(1e-6).log() - predicted_ratio.log())


def apply_bias_to_logits(logits: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    return logits + bias


def select_asymmetric_classes(pre_preds, post_preds, num_classes: int, top_k: int) -> set[int]:
    """
    PATCH-010 §4B：找出「預測流動最不對稱」的前 top_k 個方向對牽涉到的類別。

    Label shift 改變的是**邊際分佈**，但類別間的預測流動仍大致對稱；
    boundary shift 是**成對且有方向**的（質量特定從 A 流向 B，B 不流向
    A）。用 `M - M^T`（跟 §2 的無標籤代理同一個矩陣）挑出真正不對稱的
    方向，只對這些類別做先驗校正，其餘類別不動——即使先驗估錯，
    沒被選到的類別也不會被誤修。
    """
    M = prediction_transition_matrix(pre_preds, post_preds, num_classes)
    flow_asym = np.abs(M - M.T)
    np.fill_diagonal(flow_asym, 0)

    pairs = []
    for i in range(num_classes):
        for j in range(i + 1, num_classes):
            pairs.append((flow_asym[i, j], i, j))
    pairs.sort(key=lambda t: -t[0])

    classes: set[int] = set()
    for _, i, j in pairs[:top_k]:
        classes.add(i)
        classes.add(j)
    return classes


def fit_direction_selective_bias(
    probs: torch.Tensor,
    pre_preds,
    post_preds,
    num_classes: int,
    top_k: int = 5,
    prior: torch.Tensor | None = None,
) -> torch.Tensor:
    """
    PATCH-010 §4B：方向選擇版 unlabeled bias——只對 `select_asymmetric_classes`
    選出的類別套用標準公式的偏移，其餘類別的 bias 強制為 0。
    """
    full_bias = fit_unlabeled_bias(probs, num_classes, prior)
    selected = select_asymmetric_classes(pre_preds, post_preds, num_classes, top_k)
    mask = torch.zeros(num_classes)
    for c in selected:
        mask[c] = 1.0
    return full_bias * mask


def clip_bias(bias: torch.Tensor, max_abs: float = 0.5) -> torch.Tensor:
    """PATCH-010 §4C：安全上界，避免先驗誤差被過度放大成過大的偏移。"""
    return bias.clamp(-max_abs, max_abs)


def bias_passes_safety_check(
    probs_before: torch.Tensor, probs_after: torch.Tensor, prior: torch.Tensor,
) -> bool:
    """
    PATCH-010 §4C：修正後若預測比例反而更偏離先驗，代表這次修正方向錯了
    （通常是先驗本身估錯），回傳 False 時呼叫端應該退回不修正。
    """
    ratio_before = probs_before.mean(dim=0)
    ratio_after = probs_after.mean(dim=0)
    dev_before = (ratio_before - prior).abs().max()
    dev_after = (ratio_after - prior).abs().max()
    return bool(dev_after <= dev_before + 1e-6)


def select_oracle_indices(
    targets: torch.Tensor, num_classes: int, per_class: int, seed: int,
) -> torch.Tensor:
    """每類固定抽 `per_class` 個索引（可重現），供 oracle bias 使用。"""
    g = torch.Generator().manual_seed(seed)
    picked = []
    for c in range(num_classes):
        idx = (targets == c).nonzero(as_tuple=True)[0]
        if len(idx) == 0:
            continue
        k = min(per_class, len(idx))
        perm = torch.randperm(len(idx), generator=g)[:k]
        picked.append(idx[perm])
    return torch.cat(picked) if picked else torch.empty(0, dtype=torch.long)
