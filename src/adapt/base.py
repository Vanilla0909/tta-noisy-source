"""
統一 Adapter 介面 —— 定位AC指導手冊.md Part 3.1、CLAUDE.md。

**所有方法（含外部 baseline）走同一條評測路徑、同一個 predict_proba、同一套 metrics。**
方法之間的差距只能來自方法本身，不能來自評測程式碼寫法不同 ——
這是很多論文比較不可信的真正原因，也是最容易做到、審稿人最買單的嚴謹度。

這個基底類別負責四件所有 adapter 共通的事，子類別只要實作 `_process_batch`：

1. **protocol 驗證**（online_1pass / offline_2ep），拼錯就 fail loud
2. **統計記錄**：pass_rate / n_steps / skipped_batches
   —— CLAUDE.md 靜默失效 #1，少了它們 adapt() 一步梯度都沒走你也看不出來
3. **requires_grad 還原**：不還原的話，跑完 75 個 domain 之後
   誰凍結了什麼已經無從得知（HANDOFF.md §5.3）
4. **熵過濾**（可選，預設關閉）與 <5% 通過率的警告
"""

from __future__ import annotations

import math
import warnings
from abc import ABC, abstractmethod
from typing import Any, Dict, Iterable, Optional

import torch
import torch.nn as nn

from src.protocol import ADAPT_PROTOCOLS

#: protocol → 掃過資料的遍數
PROTOCOL_EPOCHS = {"online_1pass": 1, "offline_2ep": 2}

#: 通過樣本少於這個數就跳過該 batch。樣本太少時 BN 的 batch 統計量本身
#: 就不可靠，更新方向純粹是雜訊（NEXT_PHASE_PLAN.md §1.4a）。
DEFAULT_MIN_SAMPLES = 8

#: 平均通過率低於此值就發警告（NEXT_PHASE_PLAN.md §1.4a、§8 風險表）
PASS_RATE_WARN_THRESHOLD = 0.05


def entropy_threshold(threshold_ratio: float, num_classes: int) -> float:
    """
    熵閾值 = ratio × ln(C)。

    C=10 → 0.6×2.303 = 1.382；C=100 → 0.6×4.605 = **2.763**。

    ⚠️ 主線是 CIFAR-100，這正是 CLAUDE.md 列為第一號靜默失效的地方：
    重度腐蝕下大部分樣本的預測熵都超過 2.763 → mask 全空 → 什麼都沒做。
    """
    return threshold_ratio * math.log(num_classes)


def entropy_from_probs(probs: torch.Tensor) -> torch.Tensor:
    """
    Shannon 熵（nats）。

    刻意從**機率**算，而不是從 logits 再做一次 softmax ——
    PROTOCOL.md §6.1：熵的定義必須與輸出機率的定義一致，
    否則「適應時最佳化的熵」與「最終輸出的機率」不是同一個東西，ECE 無法解讀。
    """
    p = probs.clamp_min(1e-12)
    return -(p * p.log()).sum(dim=1)


def unpack_batch(batch: Any) -> torch.Tensor:
    """TTA 的 loader 只給影像 —— source-free 設定下適應階段看不到標籤。"""
    if isinstance(batch, (list, tuple)):
        return batch[0]
    return batch


class Adapter(ABC):
    """所有 TTA 方法的共同介面。"""

    name: str = "base"
    citation: str = ""

    def __init__(self, min_samples: int = DEFAULT_MIN_SAMPLES, entropy_filter: Optional[Dict] = None):
        self.min_samples = min_samples
        self.entropy_filter = entropy_filter
        self.optimizer: Optional[torch.optim.Optimizer] = None
        self._orig_requires_grad: Optional[Dict[str, bool]] = None
        self.reset_stats()

    # -- 統計 ---------------------------------------------------------------

    def reset_stats(self) -> None:
        """每個 domain 開始前呼叫。忘了清的話 n_steps 會變成累加值。"""
        self._pass_rates: list[float] = []
        self._n_steps = 0
        self._skipped = 0
        self._entropy_sum = 0.0
        self._entropy_n = 0
        self._entropy_threshold_value: Optional[float] = None

    def _record_entropy(self, entropy: torch.Tensor) -> None:
        """
        PATCH-2.1：累積熵，供 `stats()` 回報 `mean_entropy`。

        只在**已經在做的前向**上順手算（tent 的適應步、bn_adapt 的前向），
        不為了這個欄位額外多跑一次前向。`NoAdapt` 完全不呼叫這個方法——
        它連 loader 都不碰，`stats()` 的 `mean_entropy` 因此是 None，
        由呼叫端（`scripts/02_eval_cifar_c.py`）用評測本來就要做的那次
        `predict_proba_dataset` 前向補上，而不是破壞它「前向 0」的宣稱。
        """
        self._entropy_sum += float(entropy.detach().sum())
        self._entropy_n += int(entropy.numel())

    def stats(self) -> Dict[str, Any]:
        """CLAUDE.md 硬性規則 5：這三個欄位絕對不能省。"""
        pr = sum(self._pass_rates) / len(self._pass_rates) if self._pass_rates else 1.0
        mean_entropy = self._entropy_sum / self._entropy_n if self._entropy_n > 0 else None
        return {
            "pass_rate": float(pr),
            "mean_entropy": mean_entropy,
            "entropy_threshold": self._entropy_threshold_value,
            "n_steps": int(self._n_steps),
            "skipped_batches": int(self._skipped),
        }

    def param_info(self, model: nn.Module) -> Dict[str, int]:
        """PROTOCOL.md §4.4：所有表格必須附總參數量與可訓練參數量。"""
        return {
            "total_params": sum(p.numel() for p in model.parameters()),
            "trainable_params": sum(p.numel() for p in model.parameters() if p.requires_grad),
        }

    # -- 生命週期 -----------------------------------------------------------

    def prepare(self, model: nn.Module) -> nn.Module:
        """
        設 requires_grad、建 optimizer、記錄可訓練參數量。

        子類別請覆寫 `_configure`，不要覆寫這個方法 ——
        原始 requires_grad 的快照必須在任何修改之前完成。
        """
        self._orig_requires_grad = {n: p.requires_grad for n, p in model.named_parameters()}
        self.reset_stats()
        self._configure(model)
        return model

    @abstractmethod
    def _configure(self, model: nn.Module) -> None:
        """設定 requires_grad / BN 模式 / optimizer。"""

    def _restore_requires_grad(self, model: nn.Module) -> None:
        if self._orig_requires_grad is None:
            return
        for n, p in model.named_parameters():
            if n in self._orig_requires_grad:
                p.requires_grad_(self._orig_requires_grad[n])

    def adapt(self, model: nn.Module, loader: Iterable, protocol: str = "online_1pass") -> nn.Module:
        """
        在目標域資料上適應。

        Args:
            protocol: `online_1pass`（主線）或 `offline_2ep`（消融）。
                拼錯必須 fail loud —— 若 "offline" 被靜默當成 online 跑，
                結果 JSONL 的 adapt_protocol 欄位就是錯的，而數字看起來完全正常。
        """
        if protocol not in ADAPT_PROTOCOLS:
            raise ValueError(
                f"未知的 adapt_protocol：{protocol!r}。合法值：{list(ADAPT_PROTOCOLS)}"
            )
        epochs = PROTOCOL_EPOCHS[protocol]

        try:
            self._before_adapt(model)
            for _ in range(epochs):
                for batch in loader:
                    x = unpack_batch(batch)
                    self._process_batch(model, x)
            self._after_adapt(model)
        finally:
            self._restore_requires_grad(model)

        self._warn_if_pass_rate_low()
        return model

    # -- 子類別鉤子 ---------------------------------------------------------

    def _before_adapt(self, model: nn.Module) -> None:
        pass

    def _after_adapt(self, model: nn.Module) -> None:
        model.eval()

    @abstractmethod
    def _process_batch(self, model: nn.Module, x: torch.Tensor) -> None:
        """處理一個 batch，並負責更新 _pass_rates / _n_steps / _skipped。"""

    # -- 熵過濾 -------------------------------------------------------------

    def _apply_entropy_filter(self, entropy: torch.Tensor, num_classes: int) -> torch.Tensor:
        """
        回傳 boolean mask。未啟用過濾時全部放行。

        PROTOCOL.md §9 TODO-2：ratio 與 quantile 兩者都實作，主表暫用 ratio，
        正式決定延到 Phase 3（兩種模式在兩種雜訊型態下失效方向相反，
        需要 asym 結果才能決定）。

        ⚠️ quantile 在 §9.6 已列為「標準工程做法，無宣稱空間」，
        屬基礎建設，**禁止包裝為論文貢獻**。
        """
        cfg = self.entropy_filter
        if cfg is None:
            return torch.ones_like(entropy, dtype=torch.bool)

        mode = cfg.get("mode", "ratio")
        if mode == "ratio":
            thr = entropy_threshold(cfg.get("threshold_ratio", 0.6), num_classes)
            self._entropy_threshold_value = float(thr)
            return entropy < thr
        if mode == "quantile":
            keep = cfg.get("keep_ratio", 0.5)
            thr = torch.quantile(entropy.detach().double(), keep).to(entropy.dtype)
            # quantile 閾值逐 batch 變動，不是單一定值，entropy_threshold 故意留 None
            # （REQUIRED_FIELDS 裡唯一允許 None 的欄位，見 schema.py）
            return entropy <= thr
        raise ValueError(f"未知的 entropy_filter mode：{mode!r}（合法值：ratio / quantile）")

    def _warn_if_pass_rate_low(self) -> None:
        if self.entropy_filter is None or not self._pass_rates:
            return
        mean_pass = sum(self._pass_rates) / len(self._pass_rates)
        if mean_pass < PASS_RATE_WARN_THRESHOLD:
            warnings.warn(
                f"[{self.name}] 平均 pass_rate 僅 {mean_pass:.1%}（通過率過低），"
                f"n_steps={self._n_steps}、skipped_batches={self._skipped}。"
                "信心過濾可能過嚴，這批適應近乎無效。考慮改用 quantile 閾值。",
                UserWarning,
                stacklevel=3,
            )
