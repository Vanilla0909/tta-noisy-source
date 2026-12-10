"""
BN-Adapt (Schneider et al., 2020) —— 前人方法，不是本專案產出。

PROTOCOL.md §7.2 命名決定（2026-08-03）：原本的 `stats_only` 在所有表格、
圖表與論文中**一律標示為 BN-Adapt (Schneider et al., 2020)**。
**不得標示為 `ours (stats_only)`** —— 該做法已由 Schneider et al. 2020 定義，
LeanTTA / TED 等亦屬同一路線，包裝為本專案產出將構成學術誠信問題。

它存在的意義（NEXT_PHASE_PLAN.md §1.9）：把「BN 統計量對齊」與「梯度更新」
兩個貢獻分離開來。沒有它，bn_only / head_only / full 三者的比較裡
都混著統計量對齊這個共同因子，無法歸因。

定義性質：**可訓練參數 0、反向傳播成本 0**，卻可能拿到 full 的八九成效果。
這對「邊緣裝置能不能負擔 TTA」是直球回答。

---

**變體聲明（variant）**

BN-Adapt 有兩種常見實作，數字不同：

- ``per_batch``：每個 batch 直接用該 batch 的統計量正規化，不累積。
  多數 TTA 論文（含 TTAB 的 BN_Adapt）的做法。
- ``accumulate``：在目標資料上前向若干遍讓 running stats 吸收目標分佈，
  再切回 eval 用累積後的統計量預測。**本專案採用這一種**，
  它是 NEXT_PHASE_PLAN.md §1.9 明確寫出的版本，而且預測結果不依賴
  eval 時的 batch 組成，符合 PROTOCOL.md §5.3 的位元級決定論要求。

variant 會寫進結果 JSONL，比對 TTAB 數字（CIFAR-100-C 56.5% 錯誤）時要一併揭露。
"""

from __future__ import annotations

import torch
import torch.nn as nn

from src.adapt.base import Adapter, entropy_from_probs
from src.models.probs import predict_proba


class BNAdapt(Adapter):
    """只重估 BN 統計量，完全不算梯度、不更新任何參數。"""

    name = "bn_adapt"
    citation = "Schneider et al., NeurIPS 2020 (Improving robustness against common corruptions by covariate shift adaptation)"
    variant = "accumulate"

    def _configure(self, model: nn.Module) -> None:
        # 零梯度：全部凍結，且不建 optimizer
        model.requires_grad_(False)
        self.optimizer = None

        self._saved_momentum = {}
        for name, m in model.named_modules():
            if isinstance(m, nn.modules.batchnorm._BatchNorm):
                # track_running_stats 必須維持 True，否則 train() 模式下
                # running stats 不會被更新，adapt() 會靜默地什麼都沒做
                m.track_running_stats = True
                self._saved_momentum[name] = m.momentum

                # momentum=None → PyTorch 改用**累積平均**，權重 1/(n+1)。
                # 必須同時把 num_batches_tracked 歸零，否則從 checkpoint 載入的
                # 模型（n 已經是幾千）會讓目標分佈幾乎推不動 running stats —— 
                # 那是一個不會報錯、只會讓 BN-Adapt 看起來沒效果的靜默失效。
                m.momentum = None
                if m.num_batches_tracked is not None:
                    m.num_batches_tracked.zero_()

    def _before_adapt(self, model: nn.Module) -> None:
        # train() 讓 BN 用 batch 統計量正規化，同時更新 running stats
        model.train()

    @torch.no_grad()
    def _process_batch(self, model: nn.Module, x: torch.Tensor) -> None:
        device = next(model.parameters()).device
        # 用 predict_proba（唯一機率出口）取得這次前向的機率，順手算熵——
        # 不是額外多跑一次前向，只是沒把 model() 已經算出來的 logits 丟掉。
        probs = predict_proba(model, x.to(device))
        self._record_entropy(entropy_from_probs(probs))

        # 沒有樣本篩選，pass_rate 恆為 1.0。這不是沒有意義的欄位 ——
        # 它記錄了「這個方法本來就不篩選」，讓 JSONL 每一列都能被同樣方式解讀。
        self._pass_rates.append(1.0)
        self._n_steps += 1          # 這裡的 step 指前向的 batch 數，不是梯度步

    def _after_adapt(self, model: nn.Module) -> None:
        # 還原 momentum（它不在 state_dict 裡，episodic 重置救不回來）
        for name, m in model.named_modules():
            if isinstance(m, nn.modules.batchnorm._BatchNorm) and name in self._saved_momentum:
                m.momentum = self._saved_momentum[name]
        model.eval()
