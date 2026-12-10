"""
VGG-11-BN（32×32 版）—— PATCH-008 B-2：架構泛化性檢查，**附錄用，非主線**。

PROTOCOL.md §4.4 的「主線只用 ResNet-18」規定的是主線骨幹，不禁止附錄用
第二個架構做泛化性對照——這正是 PATCH-008 B-2 存在的理由：確認反轉效應
不是 ResNet 殘差結構特有的產物。

torchvision 的 vgg11_bn 是給 224×224 設計的：`features` 5 次 maxpool 把
輸入降 32 倍，224/32=7，剛好對上 `avgpool=AdaptiveAvgPool2d((7,7))` 與
`classifier` 開頭的 `Linear(512*7*7, 4096)`。32×32 輸入經過同樣 5 次
maxpool 會降到 1×1（32/32=1），跟 7×7 的假設對不上——照搬 torchvision
預設會讓 avgpool 把 1×1 硬插值成 7×7，白白放大、且分類頭的 4096 維
在 1×1 空間下没有意義。CIFAR 版 VGG 的標準做法（跟 ResNet-18-CIFAR 的
三處改動同樣屬於文獻慣例）是把 avgpool 改成 `AdaptiveAvgPool2d((1,1))`、
分類頭直接改成 `Linear(512, num_classes)`。
"""

from __future__ import annotations

from typing import Any, Dict

import torch.nn as nn
from torchvision.models import vgg11_bn


def vgg11_bn_cifar(num_classes: int = 10, in_channels: int = 3) -> nn.Module:
    """
    建一個 32×32 版的 VGG-11-BN。

    Args:
        num_classes: 10（CIFAR-10）或 100（CIFAR-100）。
        in_channels: 主線恆為 3。
    """
    model = vgg11_bn(weights=None, num_classes=num_classes)

    if in_channels != 3:
        first_conv = model.features[0]
        model.features[0] = nn.Conv2d(
            in_channels, first_conv.out_channels,
            kernel_size=first_conv.kernel_size, stride=first_conv.stride,
            padding=first_conv.padding, bias=first_conv.bias is not None,
        )

    model.avgpool = nn.AdaptiveAvgPool2d((1, 1))
    model.classifier = nn.Linear(512, num_classes)

    model.cfg: Dict[str, Any] = {
        "num_classes": num_classes, "in_channels": in_channels, "arch": "vgg11_bn",
    }
    return model
