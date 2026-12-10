"""
信心軟加權 —— PATCH-012 §2.1，RSF/CMAL 核心思想的簡化版。

跟 TENT 的唯一差異：不是對整個 batch 的熵做等權重平均，而是用預測熵
動態調節每個樣本的梯度權重——熵越高（越不可靠）權重越低，是**連續衰減**，
不是 EATA 那種硬性篩選（通過即等權重、未通過權重直接為 0）。

⚠️ 這與 EATA 的差別要講清楚：EATA 是硬閾值（通過即等權重），本 adapter
是軟加權（連續衰減），沒有樣本被完全排除在梯度之外——`pass_rate` 因此
恆為 1.0，這正是與 EATA 對照時的關鍵差異點，不是 bug。

⚠️ 這是本專案自建的簡化版本，**不是** RSF 或 CMAL 的完整復現——只取
「用信心動態調節梯度權重」這個核心機制，不宣稱重現原論文的其餘設計
（例如 RSF 的 UDA 來源資料存取）。PATCH-012 §8 明確要求只能宣稱
「其核心機制的簡化版」。
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn

from src.adapt.base import Adapter, entropy_from_probs, entropy_threshold
from src.models.probs import predict_proba

#: 沿用 EATA 原論文的閾值比例（0.4×ln(C)）作為權重衰減的參考尺度，方便
#: 直接對照「硬篩選 vs 軟加權」哪個機制在起作用——兩者用同一個尺度。
CONF_WEIGHTED_THRESHOLD_RATIO = 0.4

#: 避免除以零 / exp 溢位。
_EPS = 1e-12


class ConfidenceWeighted(Adapter):
    """TENT 的信心軟加權版：`w = exp(-entropy/threshold)`，梯度按 w 加權平均。"""

    # PATCH-012 §4：EATA 正名連帶決定新方法直接用「新名」命名，不製造
    # 需要事後映射的舊名——`tent_conf_weighted` = TENT + 熵軟加權。
    name = "tent_conf_weighted"
    citation = "Simplified from RSF/CMAL-style confidence-weighted TTA (PATCH-012 §2.1, core idea only)"

    def __init__(
        self,
        lr: float = 1e-3,
        steps: int = 1,
        threshold_ratio: float = CONF_WEIGHTED_THRESHOLD_RATIO,
        min_samples: int = 8,
    ):
        super().__init__(min_samples=min_samples, entropy_filter=None)
        self.lr = lr
        self.steps = steps
        self.threshold_ratio = threshold_ratio
        self.entropy_trace: list[float] = []

    def _configure(self, model: nn.Module) -> None:
        # 更新範圍與 TENT/EATA 完全相同：只解凍 BN 的 affine 參數，
        # 確保放大倍率等下游分析可以公平比較。
        model.requires_grad_(False)

        params = []
        for m in model.modules():
            if isinstance(m, nn.modules.batchnorm._BatchNorm):
                m.track_running_stats = True
                if m.weight is not None:
                    m.weight.requires_grad_(True)
                    params.append(m.weight)
                if m.bias is not None:
                    m.bias.requires_grad_(True)
                    params.append(m.bias)

        self.optimizer = torch.optim.Adam(params, lr=self.lr)
        self.entropy_trace = []

    def _before_adapt(self, model: nn.Module) -> None:
        model.train()

    def _process_batch(self, model: nn.Module, x: torch.Tensor) -> None:
        device = next(model.parameters()).device
        x = x.to(device)

        for _ in range(self.steps):
            probs = predict_proba(model, x)
            entropy = entropy_from_probs(probs)

            # 沒有硬性篩選——所有樣本都貢獻梯度，只是權重不同。
            self._pass_rates.append(1.0)
            self.entropy_trace.append(float(entropy.detach().mean()))
            self._record_entropy(entropy)

            thr = entropy_threshold(self.threshold_ratio, num_classes=probs.shape[1])
            self._entropy_threshold_value = float(thr)

            weight = torch.exp(-(entropy.detach() / (thr + _EPS)))
            loss = (weight * entropy).sum() / (weight.sum() + _EPS)

            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            self.optimizer.step()
            self._n_steps += 1

        self.optimizer.zero_grad(set_to_none=True)
