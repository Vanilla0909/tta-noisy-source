"""
EATA (Niu et al., ICML 2022) —— 熵篩選型的測試時適應。

PATCH-3.5：`定位AC指導手冊.md` 的核心宣稱把 TENT / EATA / SAR 一律描述成
「依賴熵篩選可靠樣本」，這對 TENT 是錯的——TENT 對整個 batch 做熵最小化，
不做樣本篩選（見 `src/adapt/tent.py` 檔頭）。EATA 才是真正的「熵篩選型」：
用熵閾值 `0.4×ln(C)` 篩掉不可靠樣本後，只在通過篩選的樣本上做熵最小化。

**只實作熵篩選這個機制本身**，不實作 Fisher 資訊正則化（原論文用來對抗
持續適應下的災難性遺忘）——本專案是 **episodic**（每個 domain 從同一份
base model 重置，見 `src/adapt/base.py` 的 `_restore_requires_grad`），
不面對跨 domain 的持續適應，Fisher 正則化要解決的問題本專案不存在。

更新範圍與 TENT 相同（只動 BN affine），機制上兩者的差別**只在**
`entropy_filter` 是否啟用、以及閾值比例（EATA 0.4 vs 本專案 Hackenza
沿用的 0.6，兩者都與 EATA 原論文的動機一致但數值不同，比較時需註明）。
因此這裡直接沿用 `Adapter` 基底的熵過濾機制，不重造輪子。
"""

from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn as nn

from src.adapt.base import Adapter, entropy_from_probs
from src.models.probs import predict_proba

#: EATA 原論文的熵篩選閾值比例：E0 = 0.4 × ln(C)。
#: 與本專案 Hackenza 階段沿用的 0.6 不同——比較兩者時必須註明，不可混用。
EATA_THRESHOLD_RATIO = 0.4


class EATA(Adapter):
    """熵篩選 + 熵最小化：只在低熵（可靠）樣本上做 TENT 式的 BN affine 更新。"""

    name = "eata"
    citation = "Niu et al., ICML 2022 (Efficient Test-Time Model Adaptation without Forgetting)"

    def __init__(
        self,
        lr: float = 1e-3,
        steps: int = 1,
        threshold_ratio: float = EATA_THRESHOLD_RATIO,
        min_samples: int = 8,
    ):
        """
        Args:
            threshold_ratio: 熵篩選閾值比例，預設 0.4（EATA 原論文）。
                **不可傳 None 停用篩選**——沒有篩選就不是 EATA，是 TENT。
        """
        super().__init__(
            min_samples=min_samples,
            entropy_filter={"mode": "ratio", "threshold_ratio": threshold_ratio},
        )
        self.lr = lr
        self.steps = steps
        self.entropy_trace: list[float] = []

    def _configure(self, model: nn.Module) -> None:
        # 更新範圍與 TENT 完全相同：只解凍 BN 的 affine 參數。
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

            mask = self._apply_entropy_filter(entropy, num_classes=probs.shape[1])
            n_pass = int(mask.sum())
            self._pass_rates.append(n_pass / len(mask))
            self.entropy_trace.append(float(entropy.detach().mean()))
            self._record_entropy(entropy)

            # 與 TENT 共用同一條靜默失效防線：通過樣本太少就跳過，並計入
            # skipped_batches——CLAUDE.md 第一號靜默失效正是「這裡沒篩選記錄」。
            if n_pass < self.min_samples:
                self._skipped += 1
                self.optimizer.zero_grad(set_to_none=True)
                continue

            loss = entropy[mask].mean()
            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            self.optimizer.step()
            self._n_steps += 1

        self.optimizer.zero_grad(set_to_none=True)
