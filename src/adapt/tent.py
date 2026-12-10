"""
TENT (Wang et al., ICLR 2021) —— 測試時熵最小化。

定義性質：
- 只更新 BN 的 affine 參數（weight / bias），其餘全部凍結
- 正規化使用**測試 batch 的統計量**（不是 source 的 running stats）
- 目標函式是預測熵的最小化
- **原論文不做樣本篩選** —— 熵過濾是 EATA / SAR 才引入的

最後一點很重要：若我們自己給 TENT 加上過濾器，跑出來的就不是 TENT，
PROTOCOL.md §4.3.1 拿 TTAB 的 TENT 數字（CIFAR-100-C 54.6 / 49.9% 錯誤）
做實作驗證就失去意義。所以 `entropy_filter` 預設是 None。

---

**BN 統計量的處理（這是一個需要明講的實作決定）**

官方 TENT 在 `configure_model()` 裡把 `running_mean` / `running_var` 設成 `None`，
強制 BN 永遠使用 batch 統計量；預測也在 train 模式下、與適應同一次前向產生。

本專案不這樣做，原因有兩個，都與協定有關：

1. **把 buffer 設成 None 會讓 state_dict 少鍵。** PROTOCOL.md §5.2 要求
   episodic（每個 domain 從同一份 base model 重置），NEXT_PHASE_PLAN.md §1.7
   的重置手段是 `model.load_state_dict(base_state)` —— 少鍵會讓它在
   strict=True 下爆掉，或在 strict=False 下**靜默地沒還原**。75 個 domain 只要
   有一個沒重置乾淨，後面全部被污染。
2. **PROTOCOL.md §5.3 要求位元級決定論。** 若預測沿用適應時的 train 模式前向，
   結果會依賴 eval 當下的 batch 組成。

因此本實作保留 buffer 並維持 `track_running_stats=True`：
- **適應期**：train 模式 → BN 用 batch 統計量正規化（與官方 TENT 完全一致），
  梯度只流向 BN affine
- **預測期**：eval 模式 → 用適應過程中累積到的 running stats

副作用要誠實揭露：**本實作的 TENT 在數學上包含了 BN-Adapt**。
這與 TTAB 觀察到的 `TENT > BN_Adapt` 排序一致（TENT 的增益本來就有一部分
來自 batch 統計量對齊），但論文中必須說明兩者不是正交的元件。
"""

from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn as nn

from src.adapt.base import Adapter, entropy_from_probs
from src.models.probs import predict_proba


class Tent(Adapter):
    """只更新 BN affine 的測試時熵最小化。"""

    name = "tent"
    citation = "Wang et al., ICLR 2021 (Tent: Fully Test-Time Adaptation by Entropy Minimization)"

    def __init__(
        self,
        lr: float = 1e-3,
        steps: int = 1,
        entropy_filter: Optional[Dict] = None,
        min_samples: int = 8,
    ):
        """
        Args:
            steps: 每個 batch 走幾步梯度。預設 1 —— 這就是 online_1pass 的定義。
                ⚠️ PROTOCOL.md §9 TODO-3：CIFAR 上的適應輪數甜蜜點必須重新掃描，
                **不得沿用 Hackenza 的 2**（那是 28×28 單一腐蝕下的結論）。
            entropy_filter: 預設 None（忠於原論文，不篩選）。
                需要做 §9 TODO-2 的閾值消融時才傳入。
        """
        super().__init__(min_samples=min_samples, entropy_filter=entropy_filter)
        self.lr = lr
        self.steps = steps
        self.entropy_trace: list[float] = []

    def _configure(self, model: nn.Module) -> None:
        # 1. 全部凍結。必須明確設 requires_grad_(False)，不能只是「不放進 optimizer」——
        #    後者 backward 仍會計算全網路梯度，效率宣稱就是假的（HANDOFF.md §5.3）。
        model.requires_grad_(False)

        # 2. 只解凍 BN 的 affine 參數
        params = []
        for m in model.modules():
            if isinstance(m, nn.modules.batchnorm._BatchNorm):
                m.track_running_stats = True      # 見檔頭說明，刻意不設 False
                if m.weight is not None:
                    m.weight.requires_grad_(True)
                    params.append(m.weight)
                if m.bias is not None:
                    m.bias.requires_grad_(True)
                    params.append(m.bias)

        self.optimizer = torch.optim.Adam(params, lr=self.lr)
        self.entropy_trace = []

    def _before_adapt(self, model: nn.Module) -> None:
        # train 模式 → BN 用 batch 統計量，這是 TENT 的核心之一
        model.train()

    def _process_batch(self, model: nn.Module, x: torch.Tensor) -> None:
        device = next(model.parameters()).device
        x = x.to(device)

        for _ in range(self.steps):
            # 機率一律從唯一出口取得，熵從機率算 —— 不在這裡另外做一次正規化指數運算
            probs = predict_proba(model, x)
            entropy = entropy_from_probs(probs)

            mask = self._apply_entropy_filter(entropy, num_classes=probs.shape[1])
            n_pass = int(mask.sum())
            self._pass_rates.append(n_pass / len(mask))
            self.entropy_trace.append(float(entropy.detach().mean()))
            self._record_entropy(entropy)

            # 樣本太少就跳過：BN 的 batch 統計量本身不可靠，更新方向純粹是雜訊。
            # ★ 這條分支就是 CLAUDE.md 第一號靜默失效的所在 ——
            #   沒有 skipped_batches 計數的話，這裡 continue 掉整個 domain
            #   也完全看不出來，adapt() 還會回傳一個一切正常的模型。
            if self.entropy_filter is not None and n_pass < self.min_samples:
                self._skipped += 1
                self.optimizer.zero_grad(set_to_none=True)
                continue

            loss = entropy[mask].mean()
            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            self.optimizer.step()
            self._n_steps += 1

        self.optimizer.zero_grad(set_to_none=True)
