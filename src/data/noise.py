"""
標籤雜訊生成 —— PROTOCOL.md §2、§2.2、§2.2.1。

三條不可違反的規則：

1. **不允許翻回原類。** 故 noise_rate=0.30 的實際錯誤率恰為 30%，
   不是 0.3×(1−1/C)。允許翻回原類的實作在 C=10 時只有 27%，
   跟論文數字比對會差 3 個百分點。
2. **一次生成、存檔、所有方法共用同一份。** 不同方法看到不同的錯誤標籤，
   比較就無效了。sha1 是唯一的驗證手段。
3. **noisy_idx 必須一起存。** §7.3 的 precision@k 分析完全靠它，
   少存了就補不回來（除非用同一個 seed 重新生成）。

非對稱雜訊的比率語意（§2.2.1，PATCH-001 定案）：

| 資料集 | 語意 | 整體錯誤率 |
|---|---|---|
| CIFAR-100（主線） | per-class（與 overall 等價） | 30% |
| CIFAR-10（次線） | per-class（文獻慣例） | **15%** |

CIFAR-10 若照「整體 30%」實作，需翻掉受影響 5 類中的 60%，
越過非對稱雜訊 50% 的可辨識性界線 —— 這正是主資料集改為 CIFAR-100 的第一個理由。
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import torch

# ---------------------------------------------------------------------------
# 非對稱翻轉對應
# ---------------------------------------------------------------------------

#: PROTOCOL.md §2.2，Patrini et al. (2017) 慣例。
#: CIFAR-10 索引：0 airplane, 1 automobile, 2 bird, 3 cat, 4 deer,
#:               5 dog, 6 frog, 7 horse, 8 ship, 9 truck
CIFAR10_ASYM_MAP: Dict[int, int] = {
    9: 1,  # truck    -> automobile
    2: 0,  # bird     -> airplane
    4: 7,  # deer     -> horse
    3: 5,  # cat      -> dog
    5: 3,  # dog      -> cat
}

#: PATCH-010 §1：把 CIFAR10_ASYM_MAP 的四個方向對（truck/automobile、
#: bird/airplane、deer/horse、cat/dog）全部改成雙向互翻——涉及的類別對
#: 跟 asym 完全相同，唯一差異是互惠性（cat↔dog 本來就雙向，這裡連
#: truck→automobile / bird→airplane / deer→horse 這三個原本單向的也
#: 補上反方向）。8 個 key，兩兩成對，每一對都是彼此的目標。
CIFAR10_RECIPROCAL_PAIR_MAP: Dict[int, int] = {
    9: 1, 1: 9,  # truck <-> automobile
    2: 0, 0: 2,  # bird <-> airplane
    4: 7, 7: 4,  # deer <-> horse
    3: 5, 5: 3,  # cat <-> dog
}

#: CIFAR-100 的 20 個 superclass，各含 5 個細類（以 torchvision 的細類索引表示）。
CIFAR100_SUPERCLASSES: Tuple[Tuple[int, ...], ...] = (
    (4, 30, 55, 72, 95),    # aquatic mammals
    (1, 32, 67, 73, 91),    # fish
    (54, 62, 70, 82, 92),   # flowers
    (9, 10, 16, 28, 61),    # food containers
    (0, 51, 53, 57, 83),    # fruit and vegetables
    (22, 39, 40, 86, 87),   # household electrical devices
    (5, 20, 25, 84, 94),    # household furniture
    (6, 7, 14, 18, 24),     # insects
    (3, 42, 43, 88, 97),    # large carnivores
    (12, 17, 37, 68, 76),   # large man-made outdoor things
    (23, 33, 49, 60, 71),   # large natural outdoor scenes
    (15, 19, 21, 31, 38),   # large omnivores and herbivores
    (34, 63, 64, 66, 75),   # medium-sized mammals
    (26, 45, 77, 79, 99),   # non-insect invertebrates
    (2, 11, 35, 46, 98),    # people
    (27, 29, 44, 78, 93),   # reptiles
    (36, 50, 65, 74, 80),   # small mammals
    (47, 52, 56, 59, 96),   # trees
    (8, 13, 48, 58, 90),    # vehicles 1
    (41, 69, 81, 85, 89),   # vehicles 2
)


def cifar100_superclass_of(fine_label: int) -> int:
    """回傳細類所屬的 superclass 索引（0–19）。"""
    for sup, members in enumerate(CIFAR100_SUPERCLASSES):
        if fine_label in members:
            return sup
    raise ValueError(f"不是合法的 CIFAR-100 細類索引：{fine_label}")


def cifar100_asym_map() -> Dict[int, int]:
    """
    PROTOCOL.md §2.2：於各 superclass 內循環翻轉至下一個子類。

    結果是 20 個互不相交的 5-cycle，沒有不動點，套用 5 次回到原點。
    100 類全部參與 —— 這就是 CIFAR-100 上「整體 30% = 每類 30%」的原因。
    """
    amap: Dict[int, int] = {}
    for members in CIFAR100_SUPERCLASSES:
        ordered = sorted(members)
        for i, c in enumerate(ordered):
            amap[c] = ordered[(i + 1) % len(ordered)]
    return amap


def make_instance_dependent_asymmetric_noise(
    labels: np.ndarray,
    ambiguity_scores: np.ndarray,
    noise_rate: float,
    dataset: str,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    PATCH-008 A-1：instance-dependent 版本的非對稱雜訊。

    跟 make_asymmetric_noise（class-dependent，variant="cycle"）用**完全相同**
    的翻轉對應與每類翻轉率，**唯一差異**是挑哪些樣本翻——class-dependent
    版本隨機挑，這裡挑每個來源類別**內部**熵最高（最模稜兩可）的前
    `noise_rate` 比例。

    ⚠️ `ambiguity_scores` 必須來自不受這批雜訊影響的參考模型（乾淨 checkpoint），
    用受影響的模型評分等於用了雜訊本身污染過的資訊，選出來的樣本不再是
    「客觀上模稜兩可」，而是「被雜訊搞糊塗」，兩者是不同的實驗。這個函式
    本身不檢查這件事——呼叫端（`scripts/run_patch008_score_ambiguity.py`）
    負責確保評分模型的 `noise_type == "clean"`。

    沒有 `seed` 參數：挑選規則本身是確定性的（熵由高到低排序取前 k 個），
    不含隨機性。3 個訓練 seed 共用同一份標籤（跟 PATCH-007 的 CIFAR-N
    真人標註共用同一份標籤是同樣的道理——雜訊結構本身不隨模型訓練的
    隨機性變動）。

    Returns:
        (y_noisy, noisy_idx)，介面與 make_asymmetric_noise 一致。
    """
    _check_rate(noise_rate)
    amap = _asym_map_for(dataset, "cycle")

    y = np.asarray(labels).copy()
    orig = np.asarray(labels)
    scores = np.asarray(ambiguity_scores)
    if len(scores) != len(orig):
        raise ValueError(
            f"ambiguity_scores 長度（{len(scores)}）與 labels 長度（{len(orig)}）不符"
        )

    chosen = []
    for src in sorted(amap.keys()):
        pos = np.flatnonzero(orig == src)
        k = int(round(noise_rate * len(pos)))
        if k == 0:
            continue
        # 類別內部按熵由高到低排序，取前 k 個——stable 排序確保並列時
        # 選出來的樣本可重現（不受浮點數比較順序影響）。
        order = np.argsort(-scores[pos], kind="stable")
        picked = pos[order[:k]]
        y[picked] = amap[src]
        chosen.append(picked)

    idx = np.sort(np.concatenate(chosen)) if chosen else np.empty(0, dtype=np.int64)
    return y, idx.astype(np.int64)


def cifar100_asym_sink_map() -> Dict[int, int]:
    """
    PATCH-006：每個 superclass 內，4 個子類全部翻向第 5 個（sink），sink 本身不翻。

    與 cifar100_asym_map() 的 5-cycle 對比：
    - 5-cycle：每類既是來源也是目標（互惠）
    - sink：sink 只收不送，其餘只送不收（非互惠）

    sink 的選法：每個 superclass 內索引最小的那一類（確定性、可重現）。

    回傳的 dict **不含 sink 類別本身**（它沒有翻轉目標）。
    這與 cifar100_asym_map() 回傳 100 個 key 的行為不同，呼叫端要注意。
    """
    amap: Dict[int, int] = {}
    for members in CIFAR100_SUPERCLASSES:
        ordered = sorted(members)
        sink = ordered[0]
        for c in ordered[1:]:
            amap[c] = sink
    return amap


#: PATCH-014：CIFAR10_ASYM_MAP 的兩個方向對子集——放大倍率最高（truck→
#: automobile, 3.42x）與最低（bird→airplane, 2.07x）的兩個單向方向，
#: 涵蓋 asym30 已測範圍。刻意不選 cat/dog（那對在 CIFAR10_ASYM_MAP 裡
#: 本來就是雙向互翻，會混入互惠性這個變因，PATCH-014 只想測 per-class
#: 翻轉率，其餘變因需固定為單向）。
CIFAR10_ASYM_2CLASS_MAP: Dict[int, int] = {
    9: 1,  # truck -> automobile
    2: 0,  # bird  -> airplane
}


def cifar10_asym_2class_map() -> Dict[int, int]:
    """
    PATCH-014：只保留 CIFAR10_ASYM_MAP 的兩個單向方向，用來把 per-class
    翻轉率跟整體雜訊率、受影響類別佔比拆開——40% per-class 只影響 2/10
    類，整體錯誤率僅 8%，遠低於本專案已測過的任何條件。
    """
    return dict(CIFAR10_ASYM_2CLASS_MAP)


def cifar10_reciprocal_pair_map() -> Dict[int, int]:
    """
    PATCH-010 §1：CIFAR10_ASYM_MAP 的互惠版本。

    涉及的類別對跟 asym（class-dependent）完全相同，唯一差異是互惠性——
    truck→automobile、bird→airplane、deer→horse 這三個原本單向的翻轉對，
    這裡補上反方向；cat↔dog 本來就雙向，維持不變。這跟 CIFAR-100 sink map
    實驗（PATCH-006）是同一種設計邏輯：只改互惠性，其餘全部固定，
    確保效應的有無只能歸因於互惠性這一個變因。
    """
    return dict(CIFAR10_RECIPROCAL_PAIR_MAP)


def _asym_map_for(dataset: str, variant: str = "cycle") -> Dict[int, int]:
    if variant not in {"cycle", "sink", "reciprocal_pair", "asym_2class"}:
        raise ValueError(
            f"variant 必須是 cycle / sink / reciprocal_pair / asym_2class，收到 {variant}"
        )
    if dataset == "cifar10":
        if variant == "sink":
            raise ValueError("cifar10 沒有定義 sink variant（PATCH-006 僅適用 cifar100）")
        if variant == "reciprocal_pair":
            return cifar10_reciprocal_pair_map()
        if variant == "asym_2class":
            return cifar10_asym_2class_map()
        return dict(CIFAR10_ASYM_MAP)
    if dataset == "cifar100":
        if variant == "reciprocal_pair":
            raise ValueError("reciprocal_pair 僅適用於 cifar10（PATCH-010 §1）")
        if variant == "asym_2class":
            raise ValueError("asym_2class 僅適用於 cifar10（PATCH-014）")
        return cifar100_asym_map() if variant == "cycle" else cifar100_asym_sink_map()
    raise ValueError(f"未知資料集：{dataset}（合法值：cifar10 / cifar100）")


# ---------------------------------------------------------------------------
# 生成
# ---------------------------------------------------------------------------


def _check_rate(noise_rate: float) -> None:
    if not (0.0 <= noise_rate <= 1.0):
        raise ValueError(f"noise_rate 必須落在 [0,1]，收到 {noise_rate}")


def make_symmetric_noise(
    labels: np.ndarray,
    noise_rate: float,
    num_classes: int,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    對稱雜訊：隨機挑 noise_rate 比例的樣本，各自翻到**其餘 C−1 類**之一。

    「其餘」是關鍵 —— 不允許翻回原類，所以實際錯誤率恰為 noise_rate。

    Returns:
        (y_noisy, noisy_idx)，noisy_idx 是被改動樣本的索引（已排序），
        它是 §7.3 precision@k 分析的 ground truth。
    """
    _check_rate(noise_rate)
    rng = np.random.default_rng(seed)
    y = np.asarray(labels).copy()          # 不就地修改呼叫端的陣列
    n = len(y)

    n_flip = int(round(noise_rate * n))
    idx = rng.choice(n, size=n_flip, replace=False)
    idx.sort()

    # 對每個被選中的樣本，從「其餘 C−1 類」均勻抽一個。
    # 做法：先在 0..C-2 抽，再把 >= 原類的往上推一格，等價於排除原類且分佈均勻。
    offsets = rng.integers(0, num_classes - 1, size=n_flip)
    orig = y[idx]
    y[idx] = offsets + (offsets >= orig)

    return y, idx.astype(np.int64)


def make_asymmetric_noise(
    labels: np.ndarray,
    noise_rate: float,
    dataset: str,
    seed: int,
    rate_semantics: str | None = None,
    variant: str = "cycle",
) -> Tuple[np.ndarray, np.ndarray]:
    """
    非對稱雜訊：依固定對應把樣本翻到語意相近的類別。

    Args:
        rate_semantics:
            - ``"per_class"``（預設，PROTOCOL.md §2.2.1）：
              noise_rate 是**每個受影響類別**的翻轉率。
            - ``"overall"``：noise_rate 是整體錯誤率。
              CIFAR-100 上兩者等價；**CIFAR-10 上會導致每類翻 60%，
              越過 50% 可辨識性界線**，僅供對照用，不要用在正式實驗。
        variant:
            - ``"cycle"``（預設，行為不變）：PROTOCOL.md §2.2 的 superclass 內
              5-cycle，每類既是來源也是目標（互惠）。
            - ``"sink"``（PATCH-006，僅 cifar100）：superclass 內 4 個子類全部
              翻向第 5 個 sink，sink 不翻（非互惠）。
            - ``"reciprocal_pair"``（PATCH-010 §1，僅 cifar10）：把
              CIFAR10_ASYM_MAP 的四個方向對全部改成雙向互翻（互惠），
              涉及的類別對跟 asym 完全相同，用於「互惠結構在更高雜訊率
              下是否仍安全」的交叉驗證。
            - ``"asym_2class"``（PATCH-014，僅 cifar10）：只保留
              CIFAR10_ASYM_MAP 的兩個單向方向（truck→automobile、
              bird→airplane），用於把 per-class 翻轉率跟整體雜訊率、
              受影響類別佔比拆開。
    """
    _check_rate(noise_rate)
    amap = _asym_map_for(dataset, variant)
    if rate_semantics is None:
        rate_semantics = "per_class"
    if rate_semantics not in {"per_class", "overall"}:
        raise ValueError(f"rate_semantics 必須是 per_class / overall，收到 {rate_semantics}")

    y = np.asarray(labels).copy()
    n = len(y)

    affected_mask = np.isin(y, list(amap.keys()))
    n_affected = int(affected_mask.sum())
    if n_affected == 0:
        return y, np.empty(0, dtype=np.int64)

    if rate_semantics == "overall":
        # 換算成等效的每類翻轉率，之後走同一條路徑
        per_class_rate = noise_rate * n / n_affected
        if per_class_rate > 1.0:
            raise ValueError(
                f"整體錯誤率 {noise_rate:.0%} 在 {dataset} 上無法達成："
                f"受影響樣本僅 {n_affected}/{n}，需要每類翻 {per_class_rate:.0%}"
            )
    else:
        per_class_rate = noise_rate

    rng = np.random.default_rng(seed)
    orig = np.asarray(labels)          # ★ 必須用原始標籤定位
    chosen = []
    for src in sorted(amap.keys()):                 # 排序確保可重現
        # ⚠️ 這裡不可以用 y —— cat→dog 之後，那些樣本在 y 裡已經是 dog，
        # 處理 dog 類時會被再挑一次翻回 cat，等於把雜訊抵銷掉。
        # CIFAR-10 的 cat↔dog 互翻與 CIFAR-100 的 superclass 循環都會踩到這個坑。
        pos = np.flatnonzero(orig == src)
        k = int(round(per_class_rate * len(pos)))
        if k == 0:
            continue
        picked = rng.choice(pos, size=k, replace=False)
        y[picked] = amap[src]
        chosen.append(picked)

    idx = np.sort(np.concatenate(chosen)) if chosen else np.empty(0, dtype=np.int64)
    return y, idx.astype(np.int64)


# ---------------------------------------------------------------------------
# CIFAR-N 真人標註雜訊（PATCH-007 §1）
# ---------------------------------------------------------------------------

#: Wei et al., "Learning with Noisy Labels Revisited: A Study Using Real-World
#: Human Annotations", ICLR 2022 (arXiv 2110.12088)。CC BY-NC 4.0。
#: https://github.com/UCSC-REAL/cifar-10-100n
CIFAR10N_LABEL_SETS = ("aggre_label", "worse_label", "random_label1", "random_label2", "random_label3")
CIFAR100N_LABEL_SETS = ("noisy_label",)


def load_cifar_n_labels(
    dataset: str,
    label_set: str,
    clean_labels: np.ndarray,
    cifar_n_root: str | Path = "data/cifar/cifar-n",
) -> Tuple[np.ndarray, np.ndarray]:
    """
    載入 CIFAR-N 真人標註標籤，回傳 (y_noisy, noisy_idx)，跟
    make_symmetric_noise / make_asymmetric_noise 同樣的介面，可直接接
    save_noisy_labels() 存檔、走同一套 sha1 驗證路徑。

    ⚠️ 對齊檢查：CIFAR-N 的 .pt 檔內附 clean_label，必須跟呼叫端傳入的
    torchvision clean_labels 逐項相同——如果對不上，代表樣本順序不一致，
    後面算出來的 transition matrix 與訓練標籤全部是錯的（PATCH-007 踩過
    的坑：CIFAR-N 同時提供 .pt 與 _ordered.npy 兩種格式，用錯一種順序
    可能不會報錯，只會靜默地把標籤對到錯的圖片）。
    """
    valid = CIFAR10N_LABEL_SETS if dataset == "cifar10" else CIFAR100N_LABEL_SETS if dataset == "cifar100" else None
    if valid is None:
        raise ValueError(f"未知資料集：{dataset}（合法值：cifar10 / cifar100）")
    if label_set not in valid:
        raise ValueError(f"{dataset} 的 label_set 必須是 {valid} 之一，收到 {label_set}")

    name = {"cifar10": "CIFAR-10_human.pt", "cifar100": "CIFAR-100_human.pt"}[dataset]
    path = Path(cifar_n_root) / name
    if not path.exists():
        raise FileNotFoundError(
            f"找不到 {path}。請先從 https://github.com/UCSC-REAL/cifar-10-100n "
            f"（CC BY-NC 4.0）下載 {name}。"
        )

    human = torch.load(path, map_location="cpu", weights_only=False)
    ref = np.asarray(human["clean_label"], dtype=np.int64)
    clean_labels = np.asarray(clean_labels, dtype=np.int64)
    if not np.array_equal(ref, clean_labels):
        raise ValueError(
            f"{path} 的 clean_label 與傳入的 clean_labels 不一致——樣本順序對不上，"
            "繼續使用會讓標籤對到錯的圖片。"
        )

    y = np.asarray(human[label_set], dtype=np.int64)
    idx = np.flatnonzero(y != clean_labels).astype(np.int64)
    return y, idx


# ---------------------------------------------------------------------------
# 存檔與 sha1
# ---------------------------------------------------------------------------


def labels_sha1(y: np.ndarray) -> str:
    """
    內容定址的 sha1：只取決於標籤內容，不受檔名或時間戳影響。

    PROTOCOL.md §2 要求所有方法共用同一份雜訊標籤，這是唯一的驗證手段。
    """
    return hashlib.sha1(np.ascontiguousarray(y, dtype=np.int64).tobytes()).hexdigest()


def save_noisy_labels(
    path: str | Path,
    y_noisy: np.ndarray,
    noisy_idx: np.ndarray,
    meta: Dict[str, Any] | None = None,
) -> str:
    """存檔並回傳 sha1。meta 會被補上 sha1 與樣本數之後一併寫入。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    sha1 = labels_sha1(y_noisy)
    full_meta = dict(meta or {})
    full_meta.update({"sha1": sha1, "n_samples": int(len(y_noisy)), "n_noisy": int(len(noisy_idx))})

    # 用檔案物件寫，避免 np.savez 自動補上 .npz 副檔名
    with open(path, "wb") as f:
        np.savez(
            f,
            labels=np.ascontiguousarray(y_noisy, dtype=np.int64),
            noisy_idx=np.ascontiguousarray(noisy_idx, dtype=np.int64),
            meta=np.array(json.dumps(full_meta, ensure_ascii=False)),
        )
    return sha1


def load_noisy_labels(path: str | Path) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """回傳 (y_noisy, noisy_idx, meta)。"""
    with np.load(path) as z:
        y = np.asarray(z["labels"], dtype=np.int64)
        idx = np.asarray(z["noisy_idx"], dtype=np.int64)
        meta = json.loads(str(z["meta"]))
    return y, idx, meta


def noisy_label_path(dataset: str, noise_type: str, noise_rate: float, seed: int,
                     root: str | Path = "noisy_labels") -> Path:
    """PROTOCOL.md §2 的檔名慣例：noisy_labels/{c10|c100}_sym30_seed{S}.npy"""
    short = {"cifar10": "c10", "cifar100": "c100"}[dataset]
    return Path(root) / f"{short}_{noise_type}{int(round(noise_rate * 100))}_seed{seed}.npy"
