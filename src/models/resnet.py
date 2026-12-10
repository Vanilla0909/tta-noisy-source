"""
ResNet-18（32×32 版）—— PROTOCOL.md §4.4 的主線唯一骨幹。

torchvision 的 ResNet-18 是給 224×224 設計的：conv1 是 7×7 stride=2，
後面還接一個 maxpool，兩者合計把輸入降採樣 4 倍。直接用在 32×32 上，
進 layer1 時只剩 8×8，細節被砍光。

標準 CIFAR 版改動只有三處，DivideMix 系列與 TTAB 都是這樣做的：
    1. conv1 → 3×3 stride=1 padding=1
    2. maxpool → Identity
    3. fc → Linear(512, num_classes)

**不要自己另設計。** 骨幹一旦偏離文獻標準，所有橫向比較都會被質疑。
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch
import torch.nn as nn
from torchvision.models import resnet18


def resnet18_cifar(num_classes: int = 10, in_channels: int = 3) -> nn.Module:
    """
    建一個 32×32 版的 ResNet-18。

    Args:
        num_classes: 10（CIFAR-10）或 100（CIFAR-100）。
            PROTOCOL.md §4.4：兩個資料集共用同一個函式，**唯一差異就是這個參數**。
        in_channels: 主線恆為 3。1 只有附錄的 Hackenza 對照會用到。
    """
    model = resnet18(weights=None, num_classes=num_classes)

    # 1. 7×7 stride=2 → 3×3 stride=1（後面接 BN，故不要 bias）
    model.conv1 = nn.Conv2d(
        in_channels, 64, kernel_size=3, stride=1, padding=1, bias=False
    )
    # 2. 移除 maxpool（換成 Identity，不是留著不用）
    model.maxpool = nn.Identity()
    # 3. 分類頭（resnet18(num_classes=...) 已經設好，這裡明確重建以免依賴實作細節）
    model.fc = nn.Linear(512, num_classes)

    # cfg 綁在模型上，存 checkpoint 時一起寫進去（NEXT_PHASE_PLAN.md §1.2）
    # "arch" 供 load_checkpoint() 分派重建函式（PATCH-008 B-2 引入 VGG 後
    # 不能再假設所有 checkpoint 都是 ResNet-18）；舊 checkpoint 沒有這個
    # 欄位，load_checkpoint() 對缺欄位的情況預設回退成 "resnet18"。
    model.cfg = {"num_classes": num_classes, "in_channels": in_channels, "arch": "resnet18"}
    return model


def _vgg11_bn_cifar_lazy(**kwargs) -> nn.Module:
    """延遲 import，避免 resnet.py 在不需要 VGG 的路徑上多背一個依賴。"""
    from src.models.vgg import vgg11_bn_cifar

    return vgg11_bn_cifar(**kwargs)


#: arch 名稱 → 建構函式。PATCH-008 B-2 新增 vgg11_bn，load_checkpoint() 靠這個分派。
_ARCH_BUILDERS = {"resnet18": resnet18_cifar, "vgg11_bn": _vgg11_bn_cifar_lazy}


def save_checkpoint(model: nn.Module, path: str | Path, extra: Dict[str, Any] | None = None) -> None:
    """
    存權重，並把 cfg 綁進去。

    NEXT_PHASE_PLAN.md §1.2：W2 會同時存在 5 run × 3 seed × 40 epoch 的 checkpoint。
    靠檔名記「這份是幾類、哪種雜訊、哪個 seed」，記錯一份就是一整輪實驗白跑，
    **而且不會報錯**。

    `extra` 建議塞：run / noise_type / noise_rate / noise_label_sha1 /
    seed / epoch / git_commit / train_loss。做表格時直接從 checkpoint 讀，不靠檔名。
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    cfg = getattr(model, "cfg", None)
    if cfg is None:
        raise ValueError("模型沒有 cfg 屬性，請用 resnet18_cifar() 建立")
    torch.save({"state_dict": model.state_dict(), "cfg": dict(cfg), "extra": extra or {}}, path)


def load_checkpoint(path: str | Path, map_location: str = "cpu") -> Tuple[nn.Module, Dict[str, Any]]:
    """
    從 checkpoint 還原模型與中繼資料。

    裸 state_dict（沒有 cfg）**明確拒絕**，不猜。主線 ResNet-18 沒有舊檔要相容，
    所以這裡選擇 fail loud —— 猜錯 num_classes 會產生一個能跑但結果全錯的模型。

    PATCH-008 B-2：cfg 的 "arch" 欄位決定用哪個建構函式重建模型。
    舊 checkpoint（PATCH-008 之前存的）沒有 "arch" 欄位，預設回退成
    "resnet18"——主線在 PATCH-008 之前只有這一種架構，回退是安全的。
    """
    ckpt = torch.load(path, map_location=map_location, weights_only=False)

    if not isinstance(ckpt, dict) or "cfg" not in ckpt or "state_dict" not in ckpt:
        raise ValueError(
            f"{path} 不是本專案格式的 checkpoint（缺少 cfg / state_dict）。"
            "請用 save_checkpoint() 產生，不要直接 torch.save(model.state_dict())。"
        )

    cfg = dict(ckpt["cfg"])
    arch = cfg.pop("arch", "resnet18")
    builder = _ARCH_BUILDERS.get(arch)
    if builder is None:
        raise ValueError(f"{path} 的 arch={arch!r} 不是已知架構（合法值：{list(_ARCH_BUILDERS)}）")

    model = builder(**cfg)
    model.load_state_dict(ckpt["state_dict"])
    meta = {"cfg": ckpt["cfg"], "extra": ckpt.get("extra", {})}
    return model, meta


#: PATCH-2.3 的檔名格式：ep{N:03d}_it{I:05d}.pt
_CKPT_NAME_RE = re.compile(r"^ep\d{3}_it\d{5}\.pt$")


def list_checkpoints(run_dir: str | Path) -> List[Path]:
    """
    依 global_step 排序回傳該 run 目錄下的所有 checkpoint（PATCH-3.3）。

    檔名格式是 ep{N:03d}_it{I:05d}.pt（PATCH-2.3）。直接對檔名做字典序排序
    **是正確的**（兩段都補零），但這裡仍額外讀 extra['global_step'] 驗證，
    避免格式再變時靜默錯序——用 map_location="meta" 只重建 tensor 的
    shape/dtype、不搬實際權重，驗證幾十份 checkpoint 的成本可以忽略。

    配對分析、閘門腳本一律走這個函式，不要各自 glob。
    """
    run_dir = Path(run_dir)
    paths = sorted(p for p in run_dir.glob("ep*_it*.pt") if _CKPT_NAME_RE.match(p.name))

    ordered: List[Path] = []
    prev_step = -1
    for p in paths:
        ckpt = torch.load(p, map_location="meta", weights_only=False)
        step = ckpt.get("extra", {}).get("global_step")
        if step is None:
            raise ValueError(
                f"{p} 的 extra 沒有 global_step，無法驗證排序"
                "（是不是 PATCH-2.3 之前存的舊格式 checkpoint？）"
            )
        if step < prev_step:
            raise ValueError(
                f"{p} 的檔名排序與 extra['global_step']（{step}）不一致"
                f"（前一份是 {prev_step}）——命名格式假設可能已經跟實際情況對不上，"
                "不要盲目相信字典序。"
            )
        prev_step = step
        ordered.append(p)
    return ordered


def count_params(model: nn.Module) -> Dict[str, int]:
    """PROTOCOL.md §4.4：所有表格必須附總參數量與可訓練參數量。"""
    return {
        "total_params": sum(p.numel() for p in model.parameters()),
        "trainable_params": sum(p.numel() for p in model.parameters() if p.requires_grad),
    }
