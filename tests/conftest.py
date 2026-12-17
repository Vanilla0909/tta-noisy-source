"""
pytest 共用設定與 fixture。

⚠️ 這個檔案是整個測試套件唯一能安全設定 `CUBLAS_WORKSPACE_CONFIG` 的位置
（PROTOCOL.md §8.2、CLAUDE.md 硬性規則 6）。該環境變數**必須在 import torch
之前**設定，否則 `torch.use_deterministic_algorithms(True)` 在 CUDA 上會直接
丟例外。pytest 保證 conftest.py 先於任何測試模組被 import，所以放這裡。

如果你未來新增 root 層級的 conftest.py 或 pytest plugin，請確認它不會提前
import torch —— 下面的 _assert_torch_not_yet_imported() 就是為了抓這件事。
"""

import os
import sys
import warnings

# ---------------------------------------------------------------------------
# 1. 決定論環境變數（務必在 import torch 之前）
# ---------------------------------------------------------------------------


def _assert_torch_not_yet_imported() -> None:
    """若 torch 已被提前 import，CUBLAS_WORKSPACE_CONFIG 可能已來不及生效。"""
    if "torch" in sys.modules and not os.environ.get("CUBLAS_WORKSPACE_CONFIG"):
        warnings.warn(
            "torch 在 conftest.py 設定 CUBLAS_WORKSPACE_CONFIG 之前就被 import 了。"
            "決定論設定可能無效，請檢查是否有 root conftest.py 或 pytest plugin "
            "提前 import 了 torch。",
            RuntimeWarning,
            stacklevel=2,
        )


_assert_torch_not_yet_imported()

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("PYTHONHASHSEED", "2026")

# ---------------------------------------------------------------------------
# 2. 其餘 import
# ---------------------------------------------------------------------------

import random  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pytest  # noqa: E402

# 讓 `import src.*` 在套件未安裝（pip install -e .）的情況下也能運作。
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch  # noqa: E402

# ---------------------------------------------------------------------------
# 3. 全域常數
# ---------------------------------------------------------------------------

#: PROTOCOL.md §7.4 的主 seed。
SEED = 2026

#: 假資料每個 severity 的樣本數（真實 CIFAR-C 是 10,000）。
FAKE_N_PER_SEVERITY = 40

#: 測試預設在 CPU 上跑。設 TEST_ON_CUDA=1 可額外在 GPU 上驗一次
#: （bit-level 決定論在 GPU 上較脆弱，這是刻意的預設）。
USE_CUDA = os.environ.get("TEST_ON_CUDA", "0") == "1" and torch.cuda.is_available()


# ---------------------------------------------------------------------------
# 4. session 層級的決定論設定
# ---------------------------------------------------------------------------


@pytest.fixture(scope="session", autouse=True)
def _global_determinism():
    """對齊 PROTOCOL.md §8.2 / NEXT_PHASE_PLAN.md §3.3。"""
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)
    yield


@pytest.fixture(autouse=True)
def _reset_seed():
    """每個測試開始前重設所有 RNG，避免測試之間互相污染。"""
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)
    yield


# ---------------------------------------------------------------------------
# 5. 共用 fixture
# ---------------------------------------------------------------------------


@pytest.fixture(params=["cpu"] + (["cuda"] if USE_CUDA else []))
def device(request) -> torch.device:
    return torch.device(request.param)


@pytest.fixture
def cpu() -> torch.device:
    return torch.device("cpu")


@pytest.fixture(scope="session")
def fake_cifar_c_root(tmp_path_factory) -> Path:
    """
    造一個結構與真實 CIFAR-C 完全相同、但很小的假資料集。

    真實檔案是 (50000, 32, 32, 3) uint8，每 10,000 張一個 severity。
    這裡用 (5 * FAKE_N_PER_SEVERITY, 32, 32, 3)，讓載入器邏輯可以在
    沒有那 2.9 GB 檔案的情況下被完整測試（開發機、CI、Windows 都能跑）。

    另外存一份 `_clean_base.npy`（真實資料集沒有這個檔案），
    供「腐蝕強度隨 severity 遞增」的測試當乾淨參考用。
    """
    root = tmp_path_factory.mktemp("fake_cifar_c")
    n = FAKE_N_PER_SEVERITY
    rng = np.random.default_rng(SEED)

    # 乾淨底圖：帶有結構（漸層 + 色塊），不是純雜訊，這樣模糊類腐蝕才有意義。
    base = np.zeros((n, 32, 32, 3), dtype=np.float64)
    grad = np.linspace(40, 210, 32, dtype=np.float64)
    base += grad[None, None, :, None]
    base += rng.integers(-25, 25, size=(n, 1, 1, 3))
    base = np.clip(base, 0, 255)

    # gaussian_noise：加性雜訊，強度隨 severity 遞增（像素變異數會上升）
    gauss = []
    for s in range(1, 6):
        noise = rng.normal(0.0, 6.0 * s, size=base.shape)
        gauss.append(np.clip(base + noise, 0, 255))
    gauss_arr = np.concatenate(gauss, axis=0).astype(np.uint8)

    # contrast：對比壓縮，強度隨 severity 遞增，但像素變異數會**下降**。
    # 這一支是刻意放的反例 —— 它會抓出「用 variance 遞增當 severity 檢查」
    # 這個錯誤的不變量（見 test_data_cifar_c.py 的說明）。
    contrast = []
    for s in range(1, 6):
        factor = 1.0 - 0.18 * s
        mean = base.mean(axis=(1, 2), keepdims=True)
        contrast.append(np.clip((base - mean) * factor + mean, 0, 255))
    contrast_arr = np.concatenate(contrast, axis=0).astype(np.uint8)

    np.save(root / "gaussian_noise.npy", gauss_arr)
    np.save(root / "contrast.npy", contrast_arr)
    np.save(root / "labels.npy", np.tile(np.arange(10, dtype=np.int64), n // 10))
    np.save(root / "_clean_base.npy", base.astype(np.uint8))

    return root


@pytest.fixture
def logits_and_labels(cpu):
    """一組固定的 (logits, labels)，給 metrics 與 adapter 測試共用。"""
    g = torch.Generator(device="cpu").manual_seed(SEED)
    logits = torch.randn(64, 10, generator=g, device=cpu)
    labels = torch.randint(0, 10, (64,), generator=g, device=cpu)
    return logits, labels


@pytest.fixture
def image_batch(cpu):
    """(16, 3, 32, 32) 的 [0,1] 影像批次。"""
    g = torch.Generator(device="cpu").manual_seed(SEED)
    return torch.rand(16, 3, 32, 32, generator=g, device=cpu)
