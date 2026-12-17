"""
ResNet-18（32×32 版）的規格測試。

對應：
- PROTOCOL.md §4.4（主線唯一骨幹）
- 定位AC指導手冊.md Part 3.1「ResNet-18 給 32×32 的關鍵改動」
- README_交接索引.md 五件最容易做錯的事 #3
- HANDOFF.md §5.2（BN 狀態跨呼叫污染）→ test_forward_is_pure

torchvision 的 ResNet-18 是給 224×224 設計的，直接用在 32×32 會把影像降採樣
過頭（32→16→8，第一層就砍一半再 maxpool 又砍一半）。標準 CIFAR 版改動只有
三處，DivideMix 系列與 TTAB 都是這樣做的。
"""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from src.models.resnet import resnet18_cifar
from tests._helpers import snapshot_bn_stats, assert_states_equal


# ---------------------------------------------------------------------------
# 架構規格
# ---------------------------------------------------------------------------


def test_conv1_is_three_by_three_stride_one():
    """第一層 7×7 stride=2 → 3×3 stride=1、padding=1、無 bias。"""
    model = resnet18_cifar(num_classes=10)
    conv1 = model.conv1
    assert isinstance(conv1, nn.Conv2d)
    assert conv1.kernel_size == (3, 3), f"conv1 kernel 應為 3×3，實際 {conv1.kernel_size}"
    assert conv1.stride == (1, 1), f"conv1 stride 應為 1，實際 {conv1.stride}"
    assert conv1.padding == (1, 1)
    assert conv1.in_channels == 3
    assert conv1.out_channels == 64
    assert conv1.bias is None, "conv1 後面接 BN，不應有 bias"


def test_maxpool_is_removed():
    """maxpool 必須被換成 Identity，不是留著不用。"""
    model = resnet18_cifar(num_classes=10)
    assert isinstance(model.maxpool, nn.Identity), (
        f"maxpool 應為 nn.Identity，實際是 {type(model.maxpool).__name__}。"
        "留著 maxpool 會讓 32×32 在進 layer1 之前就掉到 8×8。"
    )


@pytest.mark.parametrize("num_classes", [10, 100])
def test_fc_matches_num_classes(num_classes):
    model = resnet18_cifar(num_classes=num_classes)
    assert isinstance(model.fc, nn.Linear)
    assert model.fc.in_features == 512
    assert model.fc.out_features == num_classes


def test_spatial_resolution_entering_layer1_is_32():
    """
    改動是否生效的直接證據：layer1 的輸入必須還是 32×32。

    如果有人把 conv1 或 maxpool 改回去，這裡會看到 8×8。
    這比檢查模組屬性更難被繞過。
    """
    model = resnet18_cifar(num_classes=10).eval()
    captured = {}

    def hook(_module, inputs, _output):
        captured["shape"] = inputs[0].shape

    handle = model.layer1.register_forward_hook(hook)
    with torch.no_grad():
        model(torch.rand(2, 3, 32, 32))
    handle.remove()

    assert captured["shape"][-2:] == (32, 32), (
        f"進 layer1 時的空間尺寸是 {tuple(captured['shape'][-2:])}，應為 (32, 32)"
    )


@pytest.mark.parametrize("num_classes", [10, 100])
@pytest.mark.parametrize("batch_size", [1, 8])
def test_output_shape(num_classes, batch_size):
    model = resnet18_cifar(num_classes=num_classes).eval()
    with torch.no_grad():
        out = model(torch.rand(batch_size, 3, 32, 32))
    assert out.shape == (batch_size, num_classes)


def test_parameter_count_is_in_resnet18_range():
    """
    32×32 版 ResNet-18 約 11.17M（C10）/ 11.22M（C100）參數。

    這個檢查是為了抓「不小心用了 ResNet-34」或「自己另設計了一個小網路」。
    範圍給寬一點，只要量級對就好。
    """
    n10 = sum(p.numel() for p in resnet18_cifar(num_classes=10).parameters())
    n100 = sum(p.numel() for p in resnet18_cifar(num_classes=100).parameters())
    assert 11_000_000 < n10 < 11_400_000, f"C10 參數量 {n10:,} 不在 ResNet-18 的範圍"
    assert n100 > n10, "C100 的分類頭較大，參數量應多於 C10"


def test_no_normalization_layer_at_input():
    """
    PROTOCOL.md §1.3：不做 mean/std normalization。

    如果有人為了「更好」而在模型裡塞了一個 normalize buffer，這裡要抓到。
    模型的第一個子模組必須直接是 conv1。
    """
    model = resnet18_cifar(num_classes=10)
    first = next(iter(model.children()))
    assert isinstance(first, nn.Conv2d), (
        f"模型的第一層是 {type(first).__name__}，應直接是 Conv2d。"
        "影像值域維持 [0,1]，不得在模型內做 normalization。"
    )


# ---------------------------------------------------------------------------
# 純函式性（HANDOFF.md §5.2）
# ---------------------------------------------------------------------------


def test_forward_is_pure_in_eval_mode():
    """同一輸入呼叫兩次，結果必須位元級相同。"""
    model = resnet18_cifar(num_classes=10).eval()
    x = torch.rand(8, 3, 32, 32)
    with torch.no_grad():
        a = model(x)
        b = model(x)
    assert torch.equal(a, b), "eval 模式下 forward 不是純函式，可能有狀態污染"


def test_forward_does_not_mutate_bn_stats_in_eval_mode():
    """
    HANDOFF.md §5.2 的直接對應測試。

    eval 模式下 BN 用的是 running stats，且**不應更新**它們。
    曾經有一版程式碼在這裡出錯，導致每次 forward 都被前一批資料污染。
    """
    model = resnet18_cifar(num_classes=10).eval()
    before = snapshot_bn_stats(model)
    with torch.no_grad():
        model(torch.rand(8, 3, 32, 32))
        model(torch.rand(8, 3, 32, 32))
    after = snapshot_bn_stats(model)
    assert_states_equal(before, after, msg="eval 模式下 BN running stats 被改動了：")


def test_train_mode_does_update_bn_stats():
    """反向確認：train 模式下 BN running stats 應該要動（否則上一個測試沒有鑑別度）。"""
    model = resnet18_cifar(num_classes=10).train()
    before = snapshot_bn_stats(model)
    with torch.no_grad():
        model(torch.rand(8, 3, 32, 32))
    after = snapshot_bn_stats(model)
    changed = [k for k in before if not torch.equal(before[k], after[k])]
    assert changed, "train 模式下 BN running stats 完全沒變，檢查 track_running_stats"


# ---------------------------------------------------------------------------
# checkpoint 綁 cfg（NEXT_PHASE_PLAN.md §1.2）
# ---------------------------------------------------------------------------


def test_checkpoint_carries_cfg(tmp_path):
    """
    NEXT_PHASE_PLAN.md §1.2：權重必須把 cfg 綁進去。

    W2 會同時存在 5 run × 3 seed × 40 epoch 的 checkpoint。
    靠檔名記「這份是幾類、哪種雜訊」，記錯一份就是一整輪實驗白跑，**而且不會報錯**。
    """
    from src.models.resnet import load_checkpoint, save_checkpoint

    model = resnet18_cifar(num_classes=100)
    path = tmp_path / "ep001.pt"
    extra = {
        "run": "ce-noisy-50k",
        "noise_type": "sym",
        "noise_rate": 0.30,
        "noise_label_sha1": "deadbeef",
        "seed": 2026,
        "epoch": 1,
        "git_commit": "abc1234",
    }
    save_checkpoint(model, path, extra=extra)

    restored, meta = load_checkpoint(path, map_location="cpu")
    assert restored.fc.out_features == 100, "cfg 沒有被正確還原，num_classes 跑掉了"
    assert meta["extra"]["noise_label_sha1"] == "deadbeef"
    assert meta["extra"]["epoch"] == 1
    for k, v in model.state_dict().items():
        assert torch.equal(v, restored.state_dict()[k])


def test_checkpoint_without_cfg_is_rejected(tmp_path):
    """
    裸 state_dict 必須被明確拒絕，不可以猜。

    這與 NEXT_PHASE_PLAN.md §1.2 的「相容舊 Hackenza weights」不同 ——
    那是 3 分支模型的過渡需求，主線 ResNet-18 沒有舊檔要相容，
    所以這裡選擇 fail loud。
    """
    from src.models.resnet import load_checkpoint

    path = tmp_path / "bare.pt"
    torch.save(resnet18_cifar(num_classes=10).state_dict(), path)
    with pytest.raises((KeyError, ValueError)):
        load_checkpoint(path, map_location="cpu")


# ---------------------------------------------------------------------------
# list_checkpoints（PATCH-3.3：checkpoint 檔名格式的下游同步）
# ---------------------------------------------------------------------------


def test_list_checkpoints_orders_by_global_step(tmp_path):
    """
    檔名格式 ep{N:03d}_it{I:05d}.pt（PATCH-2.3）字典序恰好等於 global_step 順序，
    但這裡故意用亂序寫入，確認回傳的是排序過的結果，不是目錄掃描的原始順序。
    """
    from src.models.resnet import list_checkpoints, save_checkpoint

    model = resnet18_cifar(num_classes=10)
    # 故意跳著寫（模擬 os 目錄列舉順序不保證的情況）
    for epoch, it, step in [(2, 200, 590), (1, 200, 200), (1, 390, 390), (2, 390, 780)]:
        save_checkpoint(
            model, tmp_path / f"ep{epoch:03d}_it{it:05d}.pt",
            extra={"global_step": step},
        )

    paths = list_checkpoints(tmp_path)
    assert [p.name for p in paths] == [
        "ep001_it00200.pt", "ep001_it00390.pt", "ep002_it00200.pt", "ep002_it00390.pt",
    ]


def test_list_checkpoints_ignores_non_matching_files(tmp_path):
    """history.json 與其他雜項檔案不該被當成 checkpoint。"""
    from src.models.resnet import list_checkpoints, save_checkpoint

    model = resnet18_cifar(num_classes=10)
    save_checkpoint(model, tmp_path / "ep001_it00100.pt", extra={"global_step": 100})
    (tmp_path / "history.json").write_text("{}", encoding="utf-8")
    (tmp_path / "ep001.pt").touch()  # 舊格式檔名，不該被誤認

    paths = list_checkpoints(tmp_path)
    assert [p.name for p in paths] == ["ep001_it00100.pt"]


def test_list_checkpoints_rejects_missing_global_step(tmp_path):
    """沒有 global_step 的 checkpoint（PATCH-2.3 之前存的舊檔）要 fail loud，不能猜順序。"""
    from src.models.resnet import list_checkpoints, save_checkpoint

    model = resnet18_cifar(num_classes=10)
    save_checkpoint(model, tmp_path / "ep001_it00100.pt", extra={})

    with pytest.raises(ValueError, match="global_step"):
        list_checkpoints(tmp_path)


# ---------------------------------------------------------------------------
# 唯一機率出口（CLAUDE.md 三個最容易靜默失效的地方 #3）
# ---------------------------------------------------------------------------


def test_predict_proba_is_the_single_probability_source():
    """
    PROTOCOL.md §6.1 / CLAUDE.md：ACC / ECE / 熵 一律由 predict_proba() 產生。

    合約：回傳的是**機率**（非負、每列和為 1），不是 logits、也不是 log-prob。
    NEXT_PHASE_PLAN.md §1.5 記載過 forward() 在兩種模式下回傳不同語意的東西
    （一邊 logits、一邊 log-prob），下游一律 softmax 就會得到兩種不同的意義。
    """
    from src.models.probs import predict_proba

    model = resnet18_cifar(num_classes=10).eval()
    x = torch.rand(8, 3, 32, 32)
    with torch.no_grad():
        p = predict_proba(model, x)

    assert p.shape == (8, 10)
    assert torch.all(p >= 0), "機率不得為負"
    assert torch.allclose(p.sum(dim=1), torch.ones(8), atol=1e-5), "每列必須和為 1"


def test_predict_proba_is_deterministic():
    from src.models.probs import predict_proba

    model = resnet18_cifar(num_classes=10).eval()
    x = torch.rand(8, 3, 32, 32)
    with torch.no_grad():
        assert torch.equal(predict_proba(model, x), predict_proba(model, x))
