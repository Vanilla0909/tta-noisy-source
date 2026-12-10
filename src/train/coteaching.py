"""
Co-teaching（標準雙網路版本，Han et al., NeurIPS 2018）—— PATCH-007 §2、
PROTOCOL.md §4.4（「co-teaching 改用標準雙網路版本，非三分支互選」）。

核心機制：兩個獨立初始化的網路各自算 per-sample loss，**用對方挑出的
small-loss 樣本**來更新自己——不是用自己的排名更新自己（那樣等於自我強化，
篩選會塌縮）。`keep_rate` 隨訓練線性下降到 `1 − noise_rate`，讓網路先看過
大部分資料再收緊篩選，避免初期把有用的難樣本也篩掉。

只提供批次層級的選樣 + loss 計算（`coteaching_batch_step`）與 keep_rate
排程（`keep_rate_schedule`），完整的 epoch 迴圈、checkpoint、precision@k
記錄留在呼叫端的訓練腳本（跟 `scripts/01_train_source.py` 的分工一致：
src/ 放可重用邏輯，scripts/ 放跑起來的骨架）。
"""

from __future__ import annotations

from typing import Tuple

import torch
import torch.nn.functional as F


def keep_rate_schedule(epoch: int, noise_rate: float, warmup_epochs: int = 10) -> float:
    """
    keep_rate 從 1.0 線性降到 `1 − noise_rate`，在 `warmup_epochs` 個 epoch 內完成
    （PATCH-007 §2：「keep_rate 從 1.0 線性降到 1 − noise_rate，前 10 epoch 完成」）。

    `epoch` 從 1 起算，與 scripts/01_train_source.py 的慣例一致。
    第 `warmup_epochs` 個 epoch（含）之後固定在 `1 − noise_rate`。
    """
    frac = min(max(epoch, 0) / warmup_epochs, 1.0)
    return 1.0 - frac * noise_rate


def coteaching_batch_step(
    logits1: torch.Tensor,
    logits2: torch.Tensor,
    targets: torch.Tensor,
    keep_rate: float,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    單一 batch 的 co-teaching 選樣 + loss。

    Returns:
        loss1: net1 該次更新用的 loss（純量，用 net2 挑出的 small-loss 樣本算）
        loss2: net2 該次更新用的 loss（純量，用 net1 挑出的 small-loss 樣本算）
        per_sample_loss1: net1 對整個 batch 的 per-sample loss（(B,)，未篩選，
            供 precision@k 診斷用——要看「net1 這一步實際挑中的樣本」用
            idx1 去索引這個張量）
        idx1: net1 依自己的 loss 排序挑出的 small-loss 樣本索引（用來更新 net2）
        idx2: net2 依自己的 loss 排序挑出的 small-loss 樣本索引（用來更新 net1）
    """
    per_sample_loss1 = F.cross_entropy(logits1, targets, reduction="none")
    per_sample_loss2 = F.cross_entropy(logits2, targets, reduction="none")

    n = targets.shape[0]
    k = max(1, int(round(keep_rate * n)))
    k = min(k, n)

    idx1 = torch.argsort(per_sample_loss1)[:k]
    idx2 = torch.argsort(per_sample_loss2)[:k]

    # ★ 交叉更新：net1 用 net2 挑的樣本、net2 用 net1 挑的樣本——
    # 這是 co-teaching 對抗「自我篩選會塌縮成自我強化」的核心設計，顛倒過來
    # 就退化成兩個獨立的 self-training，會踩 PROTOCOL.md 記載過的同類坑
    # （單一模型的 small-loss self-selection 沒有糾錯能力）。
    loss1 = F.cross_entropy(logits1[idx2], targets[idx2])
    loss2 = F.cross_entropy(logits2[idx1], targets[idx1])

    return loss1, loss2, per_sample_loss1.detach(), idx1.detach(), idx2.detach()
