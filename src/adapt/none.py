"""
不適應的對照組 —— PROTOCOL.md §7.2 的 `none`。

它存在的意義是提供「TTA 到底有沒有用」的基準線。TTAB Table 2 的
Baseline 欄（CIFAR-100-C 68.7% 錯誤 / CIFAR-10-C 44.3%）就是這一列。

可訓練參數 0、梯度 0、前向 0 —— 它連 loader 都不碰。
"""

from __future__ import annotations

import torch
import torch.nn as nn

from src.adapt.base import Adapter


class NoAdapt(Adapter):
    """完全不做任何事，直接用 source model 預測。"""

    name = "none"
    citation = "—（不適應的對照組）"

    def _configure(self, model: nn.Module) -> None:
        # 全部凍結：這樣 param_info 回報的 trainable_params 才是誠實的 0
        model.requires_grad_(False)

    def _before_adapt(self, model: nn.Module) -> None:
        model.eval()

    def _process_batch(self, model: nn.Module, x: torch.Tensor) -> None:
        # 刻意留空。NoAdapt 不掃資料，n_steps 恆為 0。
        raise AssertionError("NoAdapt 不應該處理任何 batch")

    def adapt(self, model: nn.Module, loader, protocol: str = "online_1pass") -> nn.Module:
        """覆寫：連 loader 都不迭代，成本真的是零。"""
        from src.protocol import ADAPT_PROTOCOLS

        if protocol not in ADAPT_PROTOCOLS:
            raise ValueError(
                f"未知的 adapt_protocol：{protocol!r}。合法值：{list(ADAPT_PROTOCOLS)}"
            )
        try:
            model.eval()
        finally:
            self._restore_requires_grad(model)
        return model
