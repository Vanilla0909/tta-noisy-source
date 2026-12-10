"""
CIFAR-C 載入器 —— PROTOCOL.md §1.2、§5.1、NEXT_PHASE_PLAN.md §3.5。

`.npy` 格式：(50000, 32, 32, 3) uint8。severity s 的切片是
`data[(s-1)*10000 : s*10000]`。樣本順序與原測試集相同，
所以 `labels.npy` 取前 10,000 筆就能對應任何一個 severity。

**`mmap_mode="r"` 不是最佳化，是必要條件。** 每支腐蝕檔 2.9 GB、共 19 支，
Colab 免費版只有 12.7 GB RAM，全載進記憶體會直接 OOM。
"""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import numpy as np
import torch

#: PROTOCOL.md §5.1 主表的標準 15 種。順序固定，做表時依賴它。
CORRUPTIONS_15: Tuple[str, ...] = (
    "gaussian_noise", "shot_noise", "impulse_noise",          # noise
    "defocus_blur", "glass_blur", "motion_blur", "zoom_blur",  # blur
    "snow", "frost", "fog", "brightness",                      # weather
    "contrast", "elastic_transform", "pixelate", "jpeg_compression",  # digital
)

#: held-out 4 種：僅用於泛化檢驗，**不參與任何調參**。
CORRUPTIONS_EXTRA_4: Tuple[str, ...] = (
    "speckle_noise", "gaussian_blur", "spatter", "saturate",
)

#: 腐蝕分類，做「哪類腐蝕適合哪種前處理」的表時會用到。
CORRUPTION_GROUPS = {
    "noise": ("gaussian_noise", "shot_noise", "impulse_noise"),
    "blur": ("defocus_blur", "glass_blur", "motion_blur", "zoom_blur"),
    "weather": ("snow", "frost", "fog", "brightness"),
    "digital": ("contrast", "elastic_transform", "pixelate", "jpeg_compression"),
}


def load_clean_test_set(
    dataset: str = "cifar100",
    root: str | Path = "data/cifar",
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    乾淨測試集 —— 也就是 severity 0（PROTOCOL.md §5.1 的對照組）。

    值域維持 [0,1]，不做 normalization（§1.3）。
    """
    from torchvision.datasets import CIFAR10, CIFAR100

    cls = {"cifar10": CIFAR10, "cifar100": CIFAR100}[dataset]
    ds = cls(root=str(root), train=False, download=True)
    x = torch.from_numpy(ds.data).permute(0, 3, 1, 2).float().div_(255.0)
    y = torch.tensor(ds.targets, dtype=torch.long)
    return x, y


def load_cifar_c(
    root: str | Path,
    corruption: str,
    severity: int,
    dataset: str | None = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    載入單一 (corruption, severity) 的資料。

    Returns:
        x: (N, 3, 32, 32) float32，值域 [0,1]
        y: (N,) int64，乾淨標籤（僅用於計分，模型看不到）
    """
    root = Path(root)

    if severity not in (0, 1, 2, 3, 4, 5):
        raise ValueError(f"severity 必須是 0–5，收到 {severity}（0 = 乾淨測試集）")

    # severity 0 不在 CIFAR-C 的 .npy 裡，改走乾淨測試集。
    # §7.1 的 2×2 因子設計中 (A) 與 (C) 兩格都靠它。
    if severity == 0:
        if dataset is None:
            dataset = "cifar100" if "100" in root.name else "cifar10"
        return load_clean_test_set(dataset=dataset)

    npy = root / f"{corruption}.npy"
    if not npy.exists():
        raise FileNotFoundError(
            f"找不到 {npy}。合法的腐蝕名稱見 CORRUPTIONS_15 / CORRUPTIONS_EXTRA_4。"
        )

    # mmap：只把需要的那個 severity 切片讀進記憶體
    arr = np.load(npy, mmap_mode="r")
    if len(arr) % 5 != 0:
        raise ValueError(f"{npy} 的樣本數 {len(arr)} 不是 5 的倍數，格式不符預期")
    n_per = len(arr) // 5          # 真實資料為 10,000

    lo, hi = (severity - 1) * n_per, severity * n_per
    x = torch.from_numpy(np.ascontiguousarray(arr[lo:hi]))       # (N,32,32,3) uint8
    x = x.permute(0, 3, 1, 2).float().div_(255.0)                # (N,3,32,32) [0,1]

    labels = np.load(root / "labels.npy")[:n_per]
    y = torch.from_numpy(np.ascontiguousarray(labels)).long()
    return x, y


def domain_matrix(corruptions=CORRUPTIONS_15, severities=(1, 2, 3, 4, 5)):
    """產生 (corruption, severity) 的完整矩陣。15×5 = 75 個 domain。"""
    return [(c, s) for c in corruptions for s in severities]
