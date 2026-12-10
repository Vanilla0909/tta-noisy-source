"""
唯一的機率出口。

PROTOCOL.md §6.1 / CLAUDE.md 靜默失效 #3：
**ACC / ECE / 熵 一律由 predict_proba() 產生，不可各自 softmax。**

NEXT_PHASE_PLAN.md §1.5 記載過這個坑的實際後果：adapt() 用平均 logits、
forward() 用平均 softmax，於是「適應時最佳化的熵，跟最終輸出的機率不是同一個東西」，
ECE 因此無法解讀。主線骨幹改成單一 ResNet-18 之後 logit/prob 平均的爭議消失了，
但「單一出口」這條規則仍然必要 —— 它讓每個 adapter 的熵定義不可能不一致。

⚠️ 這裡刻意**不加** `torch.no_grad()`。TENT 需要對熵求梯度，
所以是否要梯度由呼叫端決定。
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def predict_proba(model: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """
    回傳 (N, C) 的**機率**（非負、每列和為 1）。

    不是 logits、也不是 log-probability。下游一律吃這個。
    """
    logits = model(x)
    return F.softmax(logits, dim=1)


def predict_logits(model: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """需要 logits 的極少數場合（例如訓練期的 cross_entropy）走這裡。"""
    return model(x)


@torch.no_grad()
def predict_proba_dataset(
    model: nn.Module,
    x: torch.Tensor,
    batch_size: int = 256,
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    """對整份資料分批推論，回傳 CPU 上的機率矩陣。評測路徑統一走這裡。"""
    model.eval()
    out = []
    for i in range(0, len(x), batch_size):
        batch = x[i : i + batch_size].to(device, non_blocking=True)
        out.append(predict_proba(model, batch).cpu())
    return torch.cat(out, dim=0)
