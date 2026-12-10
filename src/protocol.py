"""
PROTOCOL.md 的機器可讀版本。

這個模組**不做任何決定**，它只是把 `PROTOCOL.md` 裡的常數抄成 Python，
讓程式碼與協定之間有單一的對應點。任何數值要改，先改 `PROTOCOL.md`，
再改這裡，並在 §10 變更紀錄留下理由。

`tests/test_protocol_invariants.py` 會把這些值與協定原文比對。
"""

from __future__ import annotations

# --- §1.0 主／次資料集（PATCH-001，2026-08-03）------------------------------

#: 主線資料集。CIFAR-10 降為次線（附錄、穩健性佐證）。
PRIMARY_DATASET = "cifar100"
SECONDARY_DATASET = "cifar10"
DATASETS = ("cifar10", "cifar100")

NUM_CLASSES = {"cifar10": 10, "cifar100": 100}

# --- §1.3 影像值域 ----------------------------------------------------------

#: 維持 [0,1]，不做 per-channel mean/std normalization。
IMAGE_VALUE_RANGE = (0.0, 1.0)

# --- §2 標籤雜訊 ------------------------------------------------------------

NOISE_RATE = 0.30
NOISE_TYPES = ("clean", "sym", "asym")

#: §2.2.1：CIFAR-100 兩種語意等價；CIFAR-10 採 per-class（整體錯誤率 15%）。
ASYM_RATE_SEMANTICS = {"cifar100": "per_class", "cifar10": "per_class"}

# --- §5.1 腐蝕矩陣 ----------------------------------------------------------

#: 主表：severity 1–5，另加 severity 0（乾淨測試集）作為對照。
SEVERITIES = (0, 1, 2, 3, 4, 5)

# --- §5.2 適應協定 ----------------------------------------------------------

ADAPT_PROTOCOLS = ("online_1pass", "offline_2ep")

# --- §7.2 更新範圍 ----------------------------------------------------------
#: ⚠️ `stats_only` 是 2026-08-03 之前的舊名，已改為 `bn_adapt`
#: 並歸屬 Schneider et al. 2020。不得再出現。
ADAPT_MODES = ("none", "bn_adapt", "bn_only", "head_only", "full")

# --- §6 評估指標 ------------------------------------------------------------

ECE_N_BINS = 15

# --- §7.4 隨機種子 ----------------------------------------------------------

MAIN_SEEDS = (2026, 2027, 2028)

# --- §4.1 等時預算 ----------------------------------------------------------

#: TODO-1：2026-08-08 冷機重測，見 PROTOCOL.md §4.1（取代 08-07 漂移期間
#: 暫填的 36 分鐘保守上限）。GPU 閒置降溫後量測穩定可重現：純訓練
#: 22–25s/epoch、完整管線（含 checkpoint+eval）穩態 40.5–40.7s/epoch，
#: 換算 40 epoch ≈ 27 分鐘。長時間連續訓練下數字可能再往上漂移，
#: 步驟 8 排程建議抓 10–15% 餘裕。
TRAIN_BUDGET_MINUTES = 27

# --- §4.3.1 TTAB 參考數字（實作驗證用，不是目標）----------------------------

TTAB_REFERENCE_ERROR = {
    "cifar100": {
        "none": 68.7, "bn_adapt": 56.5,
        "tent_episodic": 54.6, "tent_online": 49.9,
    },
    "cifar10": {
        "none": 44.3, "bn_adapt": 27.5,
        "tent_episodic": 26.9, "tent_online": 21.7,
    },
}
