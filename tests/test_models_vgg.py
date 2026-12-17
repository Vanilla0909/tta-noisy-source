"""
VGG-11-BN（32×32 版）的規格測試 —— PATCH-008 B-2：架構泛化性檢查。

torchvision 的 vgg11_bn 是給 224×224 設計的（5 次 maxpool 降 32 倍，
搭配 avgpool=AdaptiveAvgPool2d((7,7)) 與 4096 維分類頭）。32×32 輸入經過
同樣 5 次 maxpool 會降到 1×1，直接沿用會讓 avgpool 把 1×1 硬插值成 7×7、
分類頭在没有空間資訊的情況下背了一堆沒用的參數——CIFAR 版必須把
avgpool 改成 (1,1)、分類頭改成 Linear(512, num_classes)，跟
resnet18_cifar 的三處改動是同一種「文獻標準 CIFAR 化」邏輯。
"""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from src.models.resnet import load_checkpoint, save_checkpoint
from src.models.vgg import vgg11_bn_cifar


def test_avgpool_is_one_by_one():
    model = vgg11_bn_cifar(num_classes=10)
    assert isinstance(model.avgpool, nn.AdaptiveAvgPool2d)
    assert model.avgpool.output_size == (1, 1), (
        "avgpool 必須改成 (1,1)——32×32 經 5 次 maxpool 已降到 1×1，"
        "沿用 torchvision 預設的 (7,7) 會把 1×1 硬插值放大，沒有意義"
    )


@pytest.mark.parametrize("num_classes", [10, 100])
def test_classifier_matches_num_classes(num_classes):
    model = vgg11_bn_cifar(num_classes=num_classes)
    assert isinstance(model.classifier, nn.Linear)
    assert model.classifier.in_features == 512
    assert model.classifier.out_features == num_classes


def test_forward_output_shape():
    model = vgg11_bn_cifar(num_classes=10).eval()
    x = torch.randn(4, 3, 32, 32)
    with torch.no_grad():
        out = model(x)
    assert out.shape == (4, 10)


def test_has_batchnorm_layers():
    """
    BN-Adapt / TENT 都操作 BN 統計量——VGG-11-**BN**（而非 VGG-11）
    是 PATCH-008 B-2 特別選它的理由，沒有 BN 層整個對照實驗不成立。
    """
    model = vgg11_bn_cifar(num_classes=10)
    bn_layers = [m for m in model.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)]
    assert len(bn_layers) > 0, "vgg11_bn_cifar 必須含 BN 層"


def test_cfg_records_arch():
    model = vgg11_bn_cifar(num_classes=10)
    assert model.cfg["arch"] == "vgg11_bn"
    assert model.cfg["num_classes"] == 10


def test_checkpoint_roundtrip_via_generic_load(tmp_path):
    """
    load_checkpoint() 必須靠 cfg["arch"] 正確分派回 vgg11_bn_cifar，
    不能像改動前那樣寫死重建 resnet18_cifar——那樣載入 VGG state_dict
    會直接形狀對不上而報錯，或更糟：cfg 剛好部分相容卻建出錯的架構。
    """
    model = vgg11_bn_cifar(num_classes=10).eval()
    x = torch.randn(2, 3, 32, 32)
    with torch.no_grad():
        expected = model(x)

    path = tmp_path / "vgg_ckpt.pt"
    save_checkpoint(model, path, extra={"arch_test": True})

    loaded, meta = load_checkpoint(path)
    assert meta["cfg"]["arch"] == "vgg11_bn"
    loaded.eval()
    with torch.no_grad():
        actual = loaded(x)
    assert torch.allclose(expected, actual)


def test_resnet_checkpoint_still_loads_without_arch_field(tmp_path):
    """向後相容：PATCH-008 之前存的 checkpoint 沒有 "arch" 欄位，必須還能載入。"""
    from src.models.resnet import resnet18_cifar

    model = resnet18_cifar(num_classes=10)
    path = tmp_path / "old_style_ckpt.pt"
    cfg_without_arch = {"num_classes": 10, "in_channels": 3}
    torch.save({"state_dict": model.state_dict(), "cfg": cfg_without_arch, "extra": {}}, path)

    loaded, meta = load_checkpoint(path)
    assert isinstance(loaded.fc, nn.Linear)  # resnet18 特徵，確認真的建成 resnet


def test_unknown_arch_raises(tmp_path):
    from src.models.resnet import resnet18_cifar

    model = resnet18_cifar(num_classes=10)
    path = tmp_path / "bad_arch_ckpt.pt"
    torch.save({"state_dict": model.state_dict(),
                "cfg": {"num_classes": 10, "in_channels": 3, "arch": "not_a_real_arch"},
                "extra": {}}, path)
    with pytest.raises(ValueError, match="not_a_real_arch"):
        load_checkpoint(path)
