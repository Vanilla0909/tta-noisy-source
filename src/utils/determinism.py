"""
決定論設定 —— PROTOCOL.md §8.2、NEXT_PHASE_PLAN.md §3.3、CLAUDE.md 硬性規則 6。

⚠️ `CUBLAS_WORKSPACE_CONFIG` **必須在 import torch 之前**設定，
否則 `torch.use_deterministic_algorithms(True)` 在 CUDA 上會直接丟例外。
所以每個 scripts/*.py 的第一行都要先設環境變數，才 import 其他東西。
本模組的 set_seed() 只能處理 import torch **之後**的部分。
"""

from __future__ import annotations

import os
import random

import numpy as np
import torch


def ensure_cublas_config() -> None:
    """在 scripts 開頭呼叫（在 import torch 之前）。"""
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    os.environ.setdefault("PYTHONHASHSEED", "2026")


def set_seed(seed: int = 2026, strict: bool = True) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    if strict:
        torch.use_deterministic_algorithms(True, warn_only=True)


def pick_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")
