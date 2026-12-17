"""
CIFAR-C 載入器的測試。

對應 PROTOCOL.md §1.2（.npy 格式）、§5.1（腐蝕矩陣含 severity 0）、
NEXT_PHASE_PLAN.md §3.5（mmap 與切片規則）。

⚠️ 一處對 NEXT_PHASE_PLAN.md §9 測試清單的**修正**：

該清單寫的是
    def test_cifar_c_severity_indexing():
        # severity 5 的平均像素變異應該 > severity 1

這個不變量是錯的。它對 noise 類腐蝕成立，但對 `contrast` 完全相反 ——
對比壓縮會讓像素變異數**下降**，severity 5 的變異數遠小於 severity 1。
`fog` 與 `brightness` 在高 severity 時也會因為趨近飽和而降低變異數。

照原清單實作，`contrast` 那一格會紅燈，然後很可能被當成「載入器有 bug」
去改載入器，或者被放寬成沒有鑑別度的檢查。

正確且對所有 15 種腐蝕都成立的不變量是：
    **與乾淨影像的距離隨 severity 遞增。**
下面的 test_severity_monotonically_increases_distance_from_clean 就是這一版。
conftest 的假資料刻意同時放了 gaussian_noise（變異數上升）與 contrast
（變異數下降）兩支，就是為了讓錯誤的不變量無法矇混過關。
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from src.data.cifar_c import CORRUPTIONS_15, load_cifar_c
from tests.conftest import FAKE_N_PER_SEVERITY


# ---------------------------------------------------------------------------
# 基本形狀 / 型別 / 值域
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("corruption", ["gaussian_noise", "contrast"])
@pytest.mark.parametrize("severity", [1, 3, 5])
def test_shape_dtype_and_range(fake_cifar_c_root, corruption, severity):
    """
    PROTOCOL.md §1.2 + §1.3：
    .npy 是 (N, 32, 32, 3) uint8，載入後要變成 (N, 3, 32, 32) float32 且落在 [0,1]。
    """
    x, y = load_cifar_c(fake_cifar_c_root, corruption, severity)

    assert x.shape == (FAKE_N_PER_SEVERITY, 3, 32, 32), f"實際 shape {tuple(x.shape)}"
    assert x.dtype == torch.float32
    assert float(x.min()) >= 0.0 and float(x.max()) <= 1.0
    assert y.shape == (FAKE_N_PER_SEVERITY,)
    assert y.dtype == torch.int64


def test_channel_order_is_nchw_not_nhwc(fake_cifar_c_root):
    """
    permute 漏掉的話 shape 會是 (N,32,32,3)，而 32 和 3 都是合法的 channel 數，
    模型不一定會報錯 —— conv1 的 in_channels=3 會吃到 32，這會報錯；
    但如果有人「順手」把 in_channels 改成 32 去配合它，就變成靜默錯誤。
    """
    x, _ = load_cifar_c(fake_cifar_c_root, "gaussian_noise", 1)
    assert x.shape[1] == 3, "channel 維度不在 dim=1，permute(0,3,1,2) 可能漏了"


def test_uses_mmap_to_avoid_loading_whole_array(fake_cifar_c_root, monkeypatch):
    """
    NEXT_PHASE_PLAN.md §3.5：mmap_mode='r' 很重要。

    真實檔案每支 2.9 GB / 19 支，Colab 免費版 12.7 GB RAM 全載會爆。
    這裡直接攔 np.load 檢查參數，比量測記憶體可靠得多。
    """
    real_load = np.load
    seen = {}

    def spy(path, *args, **kwargs):
        if str(path).endswith(".npy") and "labels" not in str(path):
            seen["mmap_mode"] = kwargs.get("mmap_mode")
        return real_load(path, *args, **kwargs)

    monkeypatch.setattr(np, "load", spy)
    load_cifar_c(fake_cifar_c_root, "gaussian_noise", 3)

    assert seen.get("mmap_mode") == "r", (
        "腐蝕影像的 np.load 沒有用 mmap_mode='r'，大檔會把 RAM 吃爆"
    )


# ---------------------------------------------------------------------------
# severity 切片
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("severity", [1, 2, 3, 4, 5])
def test_severity_slice_offsets(fake_cifar_c_root, severity):
    """
    PROTOCOL.md §1.2：severity s 的切片是 data[(s-1)*n : s*n]。

    直接比對原始檔案的切片，確認沒有差一格（最典型的 off-by-one 是
    把 severity 當 0-indexed，於是 severity 5 讀到越界或讀到 severity 4）。
    """
    raw = np.load(fake_cifar_c_root / "gaussian_noise.npy")
    n = FAKE_N_PER_SEVERITY
    expected = raw[(severity - 1) * n : severity * n]

    x, _ = load_cifar_c(fake_cifar_c_root, "gaussian_noise", severity)
    got = (x.permute(0, 2, 3, 1) * 255.0).round().to(torch.uint8).numpy()

    assert np.array_equal(got, expected), f"severity {severity} 的切片位置不對"


def test_severity_monotonically_increases_distance_from_clean(fake_cifar_c_root):
    """
    ★ 取代 NEXT_PHASE_PLAN.md §9 的「像素變異隨 severity 遞增」。

    正確的不變量：**與乾淨影像的平均絕對距離隨 severity 單調遞增**。
    這對 noise / blur / weather / digital 四大類都成立。
    """
    clean = np.load(fake_cifar_c_root / "_clean_base.npy").astype(np.float64) / 255.0

    for corruption in ["gaussian_noise", "contrast"]:
        distances = []
        for s in range(1, 6):
            x, _ = load_cifar_c(fake_cifar_c_root, corruption, s)
            arr = x.permute(0, 2, 3, 1).numpy().astype(np.float64)
            distances.append(float(np.abs(arr - clean).mean()))

        assert distances == sorted(distances), (
            f"{corruption} 與乾淨影像的距離未隨 severity 遞增：{distances}"
        )
        assert distances[-1] > distances[0] * 1.5, (
            f"{corruption} 的 severity 5 與 severity 1 差距太小：{distances}"
        )


def test_variance_heuristic_would_fail_on_contrast(fake_cifar_c_root):
    """
    這個測試存在的唯一目的，是把上面那段 docstring 的主張變成可執行的證據，
    避免未來有人「好心」把不變量改回變異數版本。

    contrast 腐蝕在 severity 5 時的像素變異數必須**低於** severity 1。
    """
    def variance(s: int) -> float:
        x, _ = load_cifar_c(fake_cifar_c_root, "contrast", s)
        return float(x.var())

    assert variance(5) < variance(1), (
        "假資料的 contrast 腐蝕沒有降低變異數，這個反例失效了，"
        "請檢查 conftest.fake_cifar_c_root 的 contrast 生成邏輯"
    )


@pytest.mark.parametrize("bad", [-1, 6, 99])
def test_invalid_severity_raises(fake_cifar_c_root, bad):
    with pytest.raises(ValueError):
        load_cifar_c(fake_cifar_c_root, "gaussian_noise", bad)


def test_unknown_corruption_raises(fake_cifar_c_root):
    with pytest.raises((ValueError, FileNotFoundError)):
        load_cifar_c(fake_cifar_c_root, "not_a_real_corruption", 1)


# ---------------------------------------------------------------------------
# severity 0：PROTOCOL.md §5.1
# ---------------------------------------------------------------------------


def test_severity_zero_returns_clean_test_set(fake_cifar_c_root, monkeypatch):
    """
    PROTOCOL.md §5.1：主表另加 severity 0（乾淨測試集）作為對照。

    §7.1 的 2×2 因子設計裡 (A) 和 (C) 兩格都靠它，交互作用項
    [(A−D)] − [(A−B) + (A−C)] 少了它就算不出來。

    severity 0 不在 CIFAR-C 的 .npy 裡，載入器必須改走乾淨測試集。
    這裡用假的乾淨測試集驗證分派邏輯，不碰真實資料。
    """
    n = FAKE_N_PER_SEVERITY
    fake_clean = (
        torch.rand(n, 3, 32, 32),
        torch.arange(n, dtype=torch.int64) % 10,
    )
    monkeypatch.setattr(
        "src.data.cifar_c.load_clean_test_set",
        lambda *a, **k: fake_clean,
    )

    x, y = load_cifar_c(fake_cifar_c_root, "clean", 0)
    assert torch.equal(x, fake_clean[0])
    assert torch.equal(y, fake_clean[1])


# ---------------------------------------------------------------------------
# 標籤對齊
# ---------------------------------------------------------------------------


def test_labels_identical_across_severities(fake_cifar_c_root):
    """
    PROTOCOL.md §1.2：樣本順序與原測試集相同，labels.npy 取前 N 筆
    即可對應任一 severity。

    如果哪天載入器改成「每個 severity 取不同的 labels 切片」，
    所有準確率都會變成亂數，而且看起來還是個合理的數字。
    """
    _, y1 = load_cifar_c(fake_cifar_c_root, "gaussian_noise", 1)
    _, y5 = load_cifar_c(fake_cifar_c_root, "gaussian_noise", 5)
    _, yc = load_cifar_c(fake_cifar_c_root, "contrast", 3)
    assert torch.equal(y1, y5)
    assert torch.equal(y1, yc)


def test_loader_is_deterministic(fake_cifar_c_root):
    a, ya = load_cifar_c(fake_cifar_c_root, "gaussian_noise", 5)
    b, yb = load_cifar_c(fake_cifar_c_root, "gaussian_noise", 5)
    assert torch.equal(a, b) and torch.equal(ya, yb)


# ---------------------------------------------------------------------------
# 真實資料（有才跑）—— PATCH-2.4：CIFAR-100-C 現在是主線，覆蓋不能比次線
# CIFAR-10-C 少。fixture 參數化到兩個資料集，各自讀各自的環境變數、各自 skip。
#
# 全部標記 slow：CIFAR-10-C 那輪單獨跑過一次，花了 31 分鐘（mmap 讀 2.9GB npy
# 算距離），不該留在預設的 `pytest tests/` 迴圈裡拖慢日常開發。
# ---------------------------------------------------------------------------

_ENV_VAR = {"cifar10": "CIFAR10_C_ROOT", "cifar100": "CIFAR100_C_ROOT"}
_DEFAULT_ROOT = {"cifar10": "data/cifar/CIFAR-10-C", "cifar100": "data/cifar/CIFAR-100-C"}


@pytest.fixture(params=["cifar10", "cifar100"])
def real_cifar_c_root(request):
    import os
    from pathlib import Path

    dataset = request.param
    env_var = _ENV_VAR[dataset]
    root = Path(os.environ.get(env_var, _DEFAULT_ROOT[dataset]))
    if not (root / "gaussian_noise.npy").exists():
        pytest.skip(f"找不到真實 {dataset.upper()}-C（{root}）。設 {env_var} 環境變數以啟用。")
    return dataset, root


@pytest.mark.slow
def test_real_data_has_expected_layout(real_cifar_c_root):
    """真實檔案：(50000, 32, 32, 3) uint8，每 10,000 張一個 severity——兩個資料集皆同。"""
    _dataset, root = real_cifar_c_root
    arr = np.load(root / "gaussian_noise.npy", mmap_mode="r")
    assert arr.shape == (50_000, 32, 32, 3)
    assert arr.dtype == np.uint8

    x, y = load_cifar_c(root, "gaussian_noise", 5)
    assert x.shape == (10_000, 3, 32, 32)
    assert y.shape == (10_000,)


@pytest.mark.slow
def test_all_fifteen_corruptions_present(real_cifar_c_root):
    _dataset, root = real_cifar_c_root
    missing = [c for c in CORRUPTIONS_15 if not (root / f"{c}.npy").exists()]
    assert not missing, f"缺少腐蝕檔案：{missing}"


@pytest.mark.slow
def test_real_severity_distance_increases(real_cifar_c_root):
    """
    第一週 exit criteria：load_cifar_c('gaussian_noise', 5) 畫出來要確實像重度高斯雜訊。

    這是那一項的自動化版本 —— 用與乾淨測試集的距離取代肉眼判斷。
    乾淨參考集跟著 fixture 的 dataset 走（PATCH-2.4 之前這裡寫死 cifar10，
    CIFAR-100-C 那組會拿 CIFAR-10 的乾淨圖算距離，完全對不上）。
    """
    from src.data.cifar_c import load_clean_test_set

    dataset, root = real_cifar_c_root
    clean, _ = load_clean_test_set(dataset=dataset)
    distances = []
    for s in range(1, 6):
        x, _ = load_cifar_c(root, "gaussian_noise", s)
        distances.append(float((x - clean).abs().mean()))
    assert distances == sorted(distances), f"距離未隨 severity 遞增：{distances}"
