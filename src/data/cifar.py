"""
乾淨 CIFAR-10/100 載入與訓練期擴增 —— PROTOCOL.md §3、§1.3、§2。

**訓練擴增不可以有 ColorJitter。** CIFAR-C 的 15 種腐蝕裡包含 brightness
與 contrast，用亮度/對比擾動訓練構成腐蝕先驗洩漏，會直接毀掉
「不使用任何腐蝕先驗」這個宣稱定位（§3.2）。

同理，AugMix 操作池裡的 posterize / solarize / equalize 也不得出現在 ours 的
擴增中 —— 那些是 baseline 方法本身的一部分（§3.4），標註「使用腐蝕先驗」後
才可以用在 baseline 上。

**不切驗證集、不挑 best checkpoint**（§2）。用乾淨驗證集挑 checkpoint 等於
引入不該有的乾淨監督訊號，在標籤雜訊文獻的評審標準下會被視為洩漏。
所以 build_train_loader 刻意**不提供** val_split 參數。
"""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import numpy as np
import torch
import torchvision.transforms as T
from torch.utils.data import DataLoader, Dataset

from src.protocol import NUM_CLASSES

#: PROTOCOL.md §3.1 的允許清單。測試會逐項比對，多一個少一個都算違規。
#: ToTensor 是必要的中介 —— RandomErasing 只吃 tensor，必須排在它之後。
ALLOWED_TRAIN_TRANSFORMS = (
    T.RandomCrop,
    T.RandomHorizontalFlip,
    T.RandomAffine,
    T.ToTensor,
    T.RandomErasing,
)


def build_train_transform() -> T.Compose:
    """PROTOCOL.md §3.1 允許清單，數值不可自行調整。"""
    return T.Compose([
        T.RandomCrop(32, padding=4),
        T.RandomHorizontalFlip(),
        T.RandomAffine(degrees=10, translate=(0.08, 0.08), scale=(0.92, 1.08)),
        T.ToTensor(),
        # value=0（預設）—— 若設成 'random' 會填 N(0,1)，跑出 [0,1] 之外，違反 §1.3
        T.RandomErasing(p=0.25, scale=(0.02, 0.12), value=0),
    ])


def build_test_transform() -> T.Compose:
    """測試端不做任何擴增，只把 uint8 轉成 [0,1]。**不做 normalization**。"""
    return T.Compose([T.ToTensor()])


class NoisyLabelDataset(Dataset):
    """
    包住 torchvision 的 CIFAR，把標籤換成雜訊版本。

    同時回傳原始索引，讓訓練端可以用 `noisy_idx` 做 §7.3 的 precision@k 分析。
    """

    def __init__(self, base, labels: np.ndarray, transform=None, indices: np.ndarray | None = None):
        self.base = base
        self.labels = np.asarray(labels, dtype=np.int64)
        self.transform = transform
        self.indices = np.arange(len(base)) if indices is None else np.asarray(indices)

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, i: int):
        real = int(self.indices[i])
        img, _ = self.base[real]           # 丟掉原始（乾淨）標籤，模型不該看到
        if self.transform is not None:
            img = self.transform(img)
        return img, int(self.labels[real]), real


def _seed_worker(worker_id: int) -> None:
    """DataLoader worker 的 RNG 也要固定（NEXT_PHASE_PLAN.md §3.3）。"""
    import random

    seed = torch.initial_seed() % 2 ** 32
    np.random.seed(seed)
    random.seed(seed)


def build_train_loader(
    dataset: str = "cifar100",
    root: str | Path = "data/cifar",
    batch_size: int = 128,
    seed: int = 2026,
    noisy_labels: np.ndarray | None = None,
    subset_indices: np.ndarray | None = None,
    num_workers: int = 0,
    download: bool = True,
) -> DataLoader:
    """
    訓練用 DataLoader。

    Args:
        noisy_labels: 由 src.data.noise 生成、存檔並共用的那一份。
            None 表示使用原始乾淨標籤（clean-50k 等對照組）。
        subset_indices: 用於 clean-20k / clean-30k / clean-35k-balanced 等子集 run。

    ⚠️ **沒有** val_split 參數，這是刻意的（PROTOCOL.md §2）。
    """
    from torchvision.datasets import CIFAR10, CIFAR100

    cls = {"cifar10": CIFAR10, "cifar100": CIFAR100}[dataset]
    base = cls(root=str(root), train=True, download=download)

    labels = np.asarray(base.targets, dtype=np.int64) if noisy_labels is None else noisy_labels
    ds = NoisyLabelDataset(base, labels, build_train_transform(), subset_indices)

    g = torch.Generator().manual_seed(seed)
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=True,
        generator=g,
        num_workers=num_workers,
        worker_init_fn=_seed_worker if num_workers > 0 else None,
        drop_last=False,
        pin_memory=torch.cuda.is_available(),
    )


def build_balanced_subset(labels: np.ndarray, per_class: int, num_classes: int, seed: int) -> np.ndarray:
    """
    每類等量抽樣 —— PROTOCOL.md §7.5.2 的 `clean-35k-balanced`。

    CIFAR-100 每類 350 張、CIFAR-10 每類 3,500 張，皆共 35,000 張。
    用等量抽樣而非「移除被改標籤的樣本」，是為了同時消除
    「資料量減少」與「類別不平衡」兩個變因。
    """
    rng = np.random.default_rng(seed)
    picked = []
    for c in range(num_classes):
        pos = np.flatnonzero(labels == c)
        if len(pos) < per_class:
            raise ValueError(f"類別 {c} 只有 {len(pos)} 張，不足 {per_class} 張")
        picked.append(rng.choice(pos, size=per_class, replace=False))
    return np.sort(np.concatenate(picked))


def build_subset_indices(labels: np.ndarray, total: int, num_classes: int, seed: int) -> np.ndarray:
    """clean-20k / clean-30k 這類收斂錨點的子集（每類等量）。"""
    return build_balanced_subset(labels, total // num_classes, num_classes, seed)


def clean_test_loader(dataset: str = "cifar100", root: str | Path = "data/cifar"):
    from src.data.cifar_c import load_clean_test_set

    return load_clean_test_set(dataset=dataset, root=root)


def num_classes_of(dataset: str) -> int:
    return NUM_CLASSES[dataset]
