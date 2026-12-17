"""
標籤雜訊生成的測試。

對應 PROTOCOL.md §2（標籤雜訊規格）、§2.2（非對稱翻轉規則）、
**§2.2.1（非對稱雜訊的可辨識性 —— 主資料集為何是 CIFAR-100）**。

非對稱雜訊的比率語意，兩個資料集不同，這是 PATCH-001 定案的：

| 資料集 | 角色 | asym 語意 | 整體錯誤率 |
|---|---|---|---|
| **CIFAR-100** | **主線** | 無歧義（100 類全部參與，整體 30% = 每類 30%） | 30% |
| CIFAR-10 | 次線 | **per-class**（文獻慣例，Patrini 對應只涉及 5 類） | **15%** |

CIFAR-10 若照「整體 30%」實作，需翻掉受影響 5 類中的 60%，
越過非對稱雜訊 50% 的可辨識性界線 —— 這正是主資料集改為 CIFAR-100 的第一個理由。
CIFAR-10 的 asym 因此與 sym30 **不同率**，僅作定性比較（見 PROTOCOL.md §9 TODO-8）。
"""

from __future__ import annotations

import numpy as np
import pytest

from src.data.noise import (
    CIFAR10_ASYM_MAP,
    CIFAR10_RECIPROCAL_PAIR_MAP,
    cifar100_asym_map,
    cifar100_asym_sink_map,
    cifar100_superclass_of,
    cifar10_asym_2class_map,
    cifar10_reciprocal_pair_map,
    load_cifar_n_labels,
    load_noisy_labels,
    make_asymmetric_noise,
    make_instance_dependent_asymmetric_noise,
    make_symmetric_noise,
    save_noisy_labels,
)

SEED = 2026
N = 50_000


@pytest.fixture
def clean_labels_c10() -> np.ndarray:
    """每類 5,000 張、共 50,000 張，與真實 CIFAR-10 訓練集的類別分佈一致。"""
    return np.repeat(np.arange(10, dtype=np.int64), 5_000)


@pytest.fixture
def clean_labels_c100() -> np.ndarray:
    return np.repeat(np.arange(100, dtype=np.int64), 500)


# ---------------------------------------------------------------------------
# Symmetric：PROTOCOL.md §2
# ---------------------------------------------------------------------------


def test_symmetric_actual_error_rate_equals_nominal(clean_labels_c10):
    """
    PROTOCOL.md §2：「不允許翻回原類。故 noise_rate=0.30 的實際錯誤率恰為 30%，
    非 0.3×(1−1/C)」。

    這是最容易踩的慣例分歧：允許翻回原類的話，C=10 時實際錯誤率只有 27%，
    跟論文數字對比會差 3 個百分點。
    """
    y_noisy, noisy_idx = make_symmetric_noise(
        clean_labels_c10, noise_rate=0.30, num_classes=10, seed=SEED
    )
    actual = float((y_noisy != clean_labels_c10).mean())
    assert actual == pytest.approx(0.30, abs=1e-9), (
        f"實際錯誤率 {actual:.4f}，應恰為 0.30。"
        "若拿到 0.27，代表實作允許了翻回原類。"
    )
    assert len(noisy_idx) == int(round(0.30 * N))


def test_symmetric_never_flips_back_to_original_class(clean_labels_c10):
    """被選中的索引，其標籤一定要真的改變。"""
    y_noisy, noisy_idx = make_symmetric_noise(
        clean_labels_c10, noise_rate=0.30, num_classes=10, seed=SEED
    )
    assert np.all(y_noisy[noisy_idx] != clean_labels_c10[noisy_idx])


def test_symmetric_noisy_idx_is_exactly_the_changed_set(clean_labels_c10):
    """
    noisy_idx 是 ground truth，PROTOCOL.md §7.3 的 precision@k 分析完全靠它。

    如果它跟實際改動的集合不一致，篩選機制退化的分析會直接算錯，
    而且**不會報錯**。
    """
    y_noisy, noisy_idx = make_symmetric_noise(
        clean_labels_c10, noise_rate=0.30, num_classes=10, seed=SEED
    )
    changed = np.flatnonzero(y_noisy != clean_labels_c10)
    assert np.array_equal(np.sort(noisy_idx), changed)


def test_symmetric_target_classes_are_roughly_uniform(clean_labels_c10):
    """
    對稱雜訊：翻到其餘 C−1 類應該大致均勻。

    若某一類明顯偏多，代表實作可能用了有偏的抽樣（例如 (y+k) % C）。
    """
    y_noisy, noisy_idx = make_symmetric_noise(
        clean_labels_c10, noise_rate=0.30, num_classes=10, seed=SEED
    )
    for src in range(10):
        sel = noisy_idx[clean_labels_c10[noisy_idx] == src]
        counts = np.bincount(y_noisy[sel], minlength=10)
        assert counts[src] == 0
        others = np.delete(counts, src)
        expected = others.sum() / 9
        assert others.min() > 0.7 * expected, f"類別 {src} 的翻轉目標分佈不均勻：{counts}"


@pytest.mark.parametrize("num_classes,per_class", [(10, 5_000), (100, 500)])
def test_symmetric_is_reproducible_and_seed_sensitive(num_classes, per_class):
    labels = np.repeat(np.arange(num_classes, dtype=np.int64), per_class)
    a, ia = make_symmetric_noise(labels, 0.30, num_classes, seed=2026)
    b, ib = make_symmetric_noise(labels, 0.30, num_classes, seed=2026)
    c, _ = make_symmetric_noise(labels, 0.30, num_classes, seed=2027)
    assert np.array_equal(a, b) and np.array_equal(ia, ib), "同 seed 必須完全相同"
    assert not np.array_equal(a, c), "不同 seed 應該產生不同結果"


def test_symmetric_does_not_mutate_input(clean_labels_c10):
    original = clean_labels_c10.copy()
    make_symmetric_noise(clean_labels_c10, 0.30, 10, seed=SEED)
    assert np.array_equal(clean_labels_c10, original), "輸入標籤陣列被就地修改了"


# ---------------------------------------------------------------------------
# Asymmetric：PROTOCOL.md §2.2
# ---------------------------------------------------------------------------


def test_cifar10_asym_map_matches_patrini_convention():
    """
    PROTOCOL.md §2.2：truck→automobile、bird→airplane、deer→horse、cat↔dog。

    CIFAR-10 類別索引：
    0 airplane, 1 automobile, 2 bird, 3 cat, 4 deer,
    5 dog, 6 frog, 7 horse, 8 ship, 9 truck
    """
    assert CIFAR10_ASYM_MAP == {9: 1, 2: 0, 4: 7, 3: 5, 5: 3}


def test_cifar10_asym_only_touches_mapped_classes(clean_labels_c10):
    y_noisy, noisy_idx = make_asymmetric_noise(
        clean_labels_c10, noise_rate=0.30, dataset="cifar10", seed=SEED
    )
    flipped_sources = set(np.unique(clean_labels_c10[noisy_idx]).tolist())
    assert flipped_sources <= set(CIFAR10_ASYM_MAP), (
        f"非對稱雜訊動到了不該動的類別：{flipped_sources - set(CIFAR10_ASYM_MAP)}"
    )
    for i in noisy_idx:
        assert y_noisy[i] == CIFAR10_ASYM_MAP[clean_labels_c10[i]]


def test_cifar100_asym_map_is_disjoint_five_cycles():
    """
    PROTOCOL.md §2.2：CIFAR-100 於各 superclass 內循環翻轉至下一個子類。

    不逐一硬編碼 100 個對應（那只是把實作抄一遍），改測結構性質：
    20 個 superclass × 5 個子類的循環 → 是一個沒有不動點的置換，
    且套用 5 次會回到原點。
    """
    amap = cifar100_asym_map()
    assert len(amap) == 100
    assert set(amap.keys()) == set(range(100))
    assert set(amap.values()) == set(range(100)), "必須是置換（每類都恰好被指到一次）"
    assert all(amap[c] != c for c in range(100)), "不得有不動點"

    for c in range(100):
        cur = c
        for _ in range(5):
            cur = amap[cur]
        assert cur == c, f"類別 {c} 套用 5 次沒有回到原點，不是 5-cycle"


def test_cifar100_asym_stays_within_superclass():
    from src.data.noise import cifar100_superclass_of

    amap = cifar100_asym_map()
    for c in range(100):
        assert cifar100_superclass_of(c) == cifar100_superclass_of(amap[c]), (
            f"類別 {c} 被翻到不同 superclass，違反 PROTOCOL.md §2.2"
        )


def test_asym_c100_actual_error_rate_equals_nominal(clean_labels_c100):
    """
    CIFAR-100 的所有 100 類都參與翻轉，所以「整體 30%」與「每類 30%」一致，
    沒有歧義。CIFAR-10 就不是這樣了 —— 見下一個測試。
    """
    y_noisy, _ = make_asymmetric_noise(
        clean_labels_c100, noise_rate=0.30, dataset="cifar100", seed=SEED
    )
    actual = float((y_noisy != clean_labels_c100).mean())
    assert actual == pytest.approx(0.30, abs=1e-3)


def test_asym_is_reproducible(clean_labels_c10):
    a, ia = make_asymmetric_noise(clean_labels_c10, 0.30, "cifar10", seed=2026)
    b, ib = make_asymmetric_noise(clean_labels_c10, 0.30, "cifar10", seed=2026)
    assert np.array_equal(a, b) and np.array_equal(ia, ib)


# ---------------------------------------------------------------------------
# Sink map（PATCH-006：非互惠性假說的樣本外驗證）
# ---------------------------------------------------------------------------


def test_cifar100_sink_map_is_non_reciprocal():
    """sink map 的目標類別不得同時是來源類別——這是本實驗的定義性質。"""
    m = cifar100_asym_sink_map()
    sources, targets = set(m.keys()), set(m.values())
    assert not (sources & targets), "sink map 出現既是來源又是目標的類別"
    assert len(targets) == 20, "應恰有 20 個 sink（每個 superclass 一個）"
    assert len(sources) == 80


def test_cifar100_cycle_map_is_reciprocal():
    """反向確認：現行的 5-cycle map 每類都既是來源也是目標。"""
    m = cifar100_asym_map()
    assert set(m.keys()) == set(m.values()) == set(range(100))


def test_sink_map_stays_within_superclass():
    """與 5-cycle 相同的約束：sink 目標不得跨到別的 superclass。"""
    m = cifar100_asym_sink_map()
    for c, target in m.items():
        assert cifar100_superclass_of(c) == cifar100_superclass_of(target), (
            f"類別 {c} 的 sink 目標 {target} 落在不同 superclass"
        )


def test_sink_selects_lowest_index_per_superclass():
    """sink 的選法：每個 superclass 內索引最小的那一類（確定性、可重現）。"""
    from src.data.noise import CIFAR100_SUPERCLASSES

    m = cifar100_asym_sink_map()
    for members in CIFAR100_SUPERCLASSES:
        expected_sink = min(members)
        for c in members:
            if c != expected_sink:
                assert m[c] == expected_sink


def test_sink_overall_error_rate_is_thirty_percent(clean_labels_c100):
    """每來源類 37.5% × 80/100 = 30% 整體錯誤率，與現行 5-cycle 組同率可對照。"""
    y_noisy, noisy_idx = make_asymmetric_noise(
        clean_labels_c100, noise_rate=0.375, dataset="cifar100", seed=SEED, variant="sink",
    )
    actual = float((y_noisy != clean_labels_c100).mean())
    assert actual == pytest.approx(0.30, abs=1e-2)
    assert len(noisy_idx) == pytest.approx(0.30 * len(clean_labels_c100), abs=len(clean_labels_c100) * 1e-2)


def test_sink_never_flips_the_sink_class_itself(clean_labels_c100):
    """sink 類別本身只收不送——sink 類別的樣本不得出現在 noisy_idx 裡。"""
    m = cifar100_asym_sink_map()
    sink_classes = set(m.values())
    y_noisy, noisy_idx = make_asymmetric_noise(
        clean_labels_c100, noise_rate=0.375, dataset="cifar100", seed=SEED, variant="sink",
    )
    flipped_sources = set(np.unique(clean_labels_c100[noisy_idx]).tolist())
    assert not (flipped_sources & sink_classes), "sink 類別本身被翻動了，違反非互惠定義"


def test_asym_cycle_variant_is_default_and_unaffected(clean_labels_c100):
    """PATCH-006：新增 variant 參數，預設值必須維持 cycle 的既有行為不變。"""
    y_default, idx_default = make_asymmetric_noise(
        clean_labels_c100, noise_rate=0.30, dataset="cifar100", seed=SEED,
    )
    y_explicit, idx_explicit = make_asymmetric_noise(
        clean_labels_c100, noise_rate=0.30, dataset="cifar100", seed=SEED, variant="cycle",
    )
    assert np.array_equal(y_default, y_explicit)
    assert np.array_equal(idx_default, idx_explicit)


def test_sink_variant_not_defined_for_cifar10(clean_labels_c10):
    """sink 只在 cifar100 定義；cifar10 沒有對應的 superclass 結構。"""
    with pytest.raises(ValueError):
        make_asymmetric_noise(
            clean_labels_c10, noise_rate=0.30, dataset="cifar10", seed=SEED, variant="sink",
        )


# ---------------------------------------------------------------------------
# Instance-dependent 非對稱雜訊（PATCH-008 A-1）
# ---------------------------------------------------------------------------


def test_instance_dep_selects_highest_ambiguity_within_class(clean_labels_c10):
    """挑的必須是類別內部熵最高（最模稜兩可）的樣本，不是隨機、也不是最低。"""
    rng = np.random.default_rng(1)
    scores = rng.random(len(clean_labels_c10))

    y_noisy, noisy_idx = make_instance_dependent_asymmetric_noise(
        clean_labels_c10, scores, noise_rate=0.30, dataset="cifar10",
    )
    for src in CIFAR10_ASYM_MAP:
        pos = np.flatnonzero(clean_labels_c10 == src)
        k = int(round(0.30 * len(pos)))
        expected_top_k = set(pos[np.argsort(-scores[pos])[:k]].tolist())
        actual_picked = set(np.intersect1d(noisy_idx, pos).tolist())
        assert actual_picked == expected_top_k, f"類別 {src} 沒有選到熵最高的 {k} 個樣本"


def test_instance_dep_uses_same_map_and_rate_as_class_dependent(clean_labels_c10):
    """翻轉對應與每類比率跟 class-dependent 版本完全相同，只有挑法不同。"""
    rng = np.random.default_rng(2)
    scores = rng.random(len(clean_labels_c10))

    y_noisy, noisy_idx = make_instance_dependent_asymmetric_noise(
        clean_labels_c10, scores, noise_rate=0.30, dataset="cifar10",
    )
    for i in noisy_idx:
        assert y_noisy[i] == CIFAR10_ASYM_MAP[clean_labels_c10[i]]

    actual_rate = float((y_noisy != clean_labels_c10).mean())
    assert actual_rate == pytest.approx(0.15, abs=1e-2)  # per-class 30% * 5/10 類 = 整體 15%


def test_instance_dep_is_deterministic_no_seed(clean_labels_c10):
    """挑選規則本身沒有隨機性，不需要 seed，重複呼叫結果完全相同。"""
    rng = np.random.default_rng(3)
    scores = rng.random(len(clean_labels_c10))

    a, ia = make_instance_dependent_asymmetric_noise(clean_labels_c10, scores, 0.30, "cifar10")
    b, ib = make_instance_dependent_asymmetric_noise(clean_labels_c10, scores, 0.30, "cifar10")
    assert np.array_equal(a, b) and np.array_equal(ia, ib)


def test_instance_dep_differs_from_random_selection_given_nonuniform_scores(clean_labels_c10):
    """
    在熵不是均勻分佈的情況下，instance-dependent 選出的樣本集合應該
    跟隨機選（class-dependent）不同——否則這個實驗的操縱變因沒有生效。
    """
    rng = np.random.default_rng(4)
    scores = rng.random(len(clean_labels_c10))

    _, idx_instance = make_instance_dependent_asymmetric_noise(
        clean_labels_c10, scores, noise_rate=0.30, dataset="cifar10",
    )
    _, idx_class = make_asymmetric_noise(
        clean_labels_c10, noise_rate=0.30, dataset="cifar10", seed=SEED,
    )
    assert not np.array_equal(idx_instance, idx_class)
    assert len(idx_instance) == len(idx_class)  # 但整體翻轉數量相同


def test_instance_dep_noisy_idx_is_exactly_the_changed_set(clean_labels_c10):
    rng = np.random.default_rng(5)
    scores = rng.random(len(clean_labels_c10))
    y_noisy, noisy_idx = make_instance_dependent_asymmetric_noise(
        clean_labels_c10, scores, noise_rate=0.30, dataset="cifar10",
    )
    changed = np.flatnonzero(y_noisy != clean_labels_c10)
    assert np.array_equal(np.sort(noisy_idx), changed)


def test_instance_dep_rejects_mismatched_scores_length(clean_labels_c10):
    with pytest.raises(ValueError):
        make_instance_dependent_asymmetric_noise(
            clean_labels_c10, np.random.default_rng(0).random(100),
            noise_rate=0.30, dataset="cifar10",
        )


# ---------------------------------------------------------------------------
# 互惠對照 map（PATCH-010 §1）
# ---------------------------------------------------------------------------


def test_reciprocal_pair_map_covers_same_classes_as_asym_map():
    """涉及的類別跟 CIFAR10_ASYM_MAP 完全相同（只差互惠性）。"""
    m = cifar10_reciprocal_pair_map()
    classes_in_reciprocal = set(m.keys())
    classes_in_asym = set(CIFAR10_ASYM_MAP.keys()) | set(CIFAR10_ASYM_MAP.values())
    assert classes_in_reciprocal == classes_in_asym


def test_reciprocal_pair_map_is_symmetric():
    """每一對都互為目標：m[m[c]] == c。"""
    m = cifar10_reciprocal_pair_map()
    for c, target in m.items():
        assert m[target] == c, f"{c} -> {target} 沒有反方向"


def test_reciprocal_pair_map_has_eight_entries():
    m = cifar10_reciprocal_pair_map()
    assert len(m) == 8  # 4 對 x 2 個方向


def test_reciprocal_pair_noise_reaches_declared_per_class_rate(clean_labels_c10):
    y_noisy, noisy_idx = make_asymmetric_noise(
        clean_labels_c10, noise_rate=0.40, dataset="cifar10", seed=SEED,
        variant="reciprocal_pair",
    )
    m = cifar10_reciprocal_pair_map()
    for src in m:
        mask = clean_labels_c10 == src
        per_class_rate = float((y_noisy != clean_labels_c10)[mask].mean())
        assert per_class_rate == pytest.approx(0.40, abs=0.02)

    # 8/10 類參與，整體錯誤率 = 0.40 * 8/10 = 32%
    overall = float((y_noisy != clean_labels_c10).mean())
    assert overall == pytest.approx(0.32, abs=0.02)


def test_reciprocal_pair_noise_only_flips_within_declared_pairs(clean_labels_c10):
    y_noisy, noisy_idx = make_asymmetric_noise(
        clean_labels_c10, noise_rate=0.40, dataset="cifar10", seed=SEED,
        variant="reciprocal_pair",
    )
    m = cifar10_reciprocal_pair_map()
    for i in noisy_idx:
        assert y_noisy[i] == m[clean_labels_c10[i]]


def test_reciprocal_pair_variant_rejected_for_cifar100(clean_labels_c100):
    with pytest.raises(ValueError):
        make_asymmetric_noise(
            clean_labels_c100, noise_rate=0.40, dataset="cifar100", seed=SEED,
            variant="reciprocal_pair",
        )


# ---------------------------------------------------------------------------
# 2-class 對照 map（PATCH-014）
# ---------------------------------------------------------------------------


def test_asym_2class_map_has_two_entries():
    m = cifar10_asym_2class_map()
    assert len(m) == 2


def test_asym_2class_map_is_subset_of_asym_map():
    m = cifar10_asym_2class_map()
    for src, tgt in m.items():
        assert CIFAR10_ASYM_MAP[src] == tgt


def test_asym_2class_map_excludes_reciprocal_cat_dog_pair():
    """PATCH-014 §3.1：刻意不選 cat/dog，避免混入互惠性這個變因。"""
    m = cifar10_asym_2class_map()
    assert 3 not in m and 5 not in m


def test_asym_2class_noise_reaches_declared_per_class_and_overall_rate(clean_labels_c10):
    y_noisy, noisy_idx = make_asymmetric_noise(
        clean_labels_c10, noise_rate=0.40, dataset="cifar10", seed=SEED,
        variant="asym_2class",
    )
    m = cifar10_asym_2class_map()
    for src in m:
        mask = clean_labels_c10 == src
        per_class_rate = float((y_noisy != clean_labels_c10)[mask].mean())
        assert per_class_rate == pytest.approx(0.40, abs=0.02)

    # 2/10 類參與，整體錯誤率 = 0.40 * 2/10 = 8%
    overall = float((y_noisy != clean_labels_c10).mean())
    assert overall == pytest.approx(0.08, abs=0.01)


def test_asym_2class_noise_only_flips_within_declared_map(clean_labels_c10):
    y_noisy, noisy_idx = make_asymmetric_noise(
        clean_labels_c10, noise_rate=0.40, dataset="cifar10", seed=SEED,
        variant="asym_2class",
    )
    m = cifar10_asym_2class_map()
    for i in noisy_idx:
        assert y_noisy[i] == m[clean_labels_c10[i]]


def test_asym_2class_variant_rejected_for_cifar100(clean_labels_c100):
    with pytest.raises(ValueError):
        make_asymmetric_noise(
            clean_labels_c100, noise_rate=0.40, dataset="cifar100", seed=SEED,
            variant="asym_2class",
        )


# ---------------------------------------------------------------------------
# 非對稱雜訊的比率語意（PROTOCOL.md §2.2.1）
# ---------------------------------------------------------------------------


def test_asym_c10_per_class_semantics(clean_labels_c10):
    """
    CIFAR-10（次線）採 **per-class 語意**（文獻慣例，PROTOCOL.md §2.2.1）。

    noise_rate 指的是每個受影響類別的翻轉率，
    整體錯誤率因此是 0.30 × 5/10 = 15%。

    代價是與 symmetric 30% 不同率，§2「兩種類型皆同率」的控制目的
    在 CIFAR-10 上無法達成 —— 換來的是與文獻可比、且不越過
    50% 可辨識性界線。這件事必須在論文中揭露（§2.2.1）。
    """
    y_noisy, _ = make_asymmetric_noise(
        clean_labels_c10, noise_rate=0.30, dataset="cifar10", seed=SEED,
        rate_semantics="per_class",
    )
    affected = np.isin(clean_labels_c10, list(CIFAR10_ASYM_MAP))
    assert float((y_noisy != clean_labels_c10)[affected].mean()) == pytest.approx(0.30, abs=1e-2)
    assert float((y_noisy != clean_labels_c10).mean()) == pytest.approx(0.15, abs=1e-2)


def test_asym_c10_defaults_to_per_class(clean_labels_c10):
    """
    協定已定案，預設值就要對，不能靠呼叫端每次記得傳 rate_semantics。

    若預設仍是 overall，CIFAR-10 的次線實驗會在無人察覺的情況下
    翻掉受影響類別的 60%，越過可辨識性界線。
    """
    y_default, _ = make_asymmetric_noise(
        clean_labels_c10, noise_rate=0.30, dataset="cifar10", seed=SEED
    )
    assert float((y_default != clean_labels_c10).mean()) == pytest.approx(0.15, abs=1e-2), (
        "CIFAR-10 的 asym 預設語意不是 per-class，違反 PROTOCOL.md §2.2.1"
    )


def test_asym_c100_per_class_equals_overall(clean_labels_c100):
    """
    ★ 這是選 CIFAR-100 當主線的技術理由，值得釘死。

    CIFAR-100 於 superclass 內循環翻轉，100 類全部參與，
    所以「整體 30%」與「每類 30%」是同一件事 —— 兩種 rate_semantics
    必須給出相同的錯誤率，語意歧義在主線上不存在（PROTOCOL.md §2.2.1）。

    若哪天有人改了 CIFAR-100 的翻轉對應（例如只讓部分 superclass 參與），
    這個等價性會破掉，而 §2.2.1 的整段論證會跟著失效。
    """
    y_overall, _ = make_asymmetric_noise(
        clean_labels_c100, noise_rate=0.30, dataset="cifar100", seed=SEED,
        rate_semantics="overall",
    )
    y_per_class, _ = make_asymmetric_noise(
        clean_labels_c100, noise_rate=0.30, dataset="cifar100", seed=SEED,
        rate_semantics="per_class",
    )

    rate_overall = float((y_overall != clean_labels_c100).mean())
    rate_per_class = float((y_per_class != clean_labels_c100).mean())

    assert rate_overall == pytest.approx(0.30, abs=1e-3)
    assert rate_per_class == pytest.approx(0.30, abs=1e-3)
    assert rate_overall == pytest.approx(rate_per_class, abs=1e-6), (
        "CIFAR-100 上兩種語意應完全等價；不等價代表翻轉對應沒有涵蓋全部 100 類"
    )

    # 逐類檢查：每一類的翻轉率都應是 30%，沒有任何一類越過 50%
    for c in range(100):
        mask = clean_labels_c100 == c
        per_c = float((y_per_class != clean_labels_c100)[mask].mean())
        assert per_c == pytest.approx(0.30, abs=0.02), f"類別 {c} 的翻轉率是 {per_c:.1%}"
        assert per_c < 0.5, f"類別 {c} 越過可辨識性界線"


# ---------------------------------------------------------------------------
# 存檔與 sha1：PROTOCOL.md §2「一次生成、存成 .npy、記錄 sha1、所有方法共用」
# ---------------------------------------------------------------------------


def test_save_and_load_roundtrip(tmp_path, clean_labels_c10):
    y_noisy, noisy_idx = make_symmetric_noise(clean_labels_c10, 0.30, 10, seed=SEED)
    path = tmp_path / "c10_sym30_seed2026.npy"

    sha1 = save_noisy_labels(path, y_noisy, noisy_idx, meta={"noise_type": "sym"})
    assert len(sha1) == 40 and all(ch in "0123456789abcdef" for ch in sha1)

    loaded_y, loaded_idx, meta = load_noisy_labels(path)
    assert np.array_equal(loaded_y, y_noisy)
    assert np.array_equal(loaded_idx, noisy_idx)
    assert meta["noise_type"] == "sym"
    assert meta["sha1"] == sha1


def test_sha1_is_content_addressed(tmp_path, clean_labels_c10):
    """
    同樣的標籤內容 → 同樣的 sha1；差一個標籤 → 不同的 sha1。

    PROTOCOL.md §2 要求所有方法共用同一份雜訊標籤。sha1 是唯一的驗證手段，
    它必須只取決於標籤內容，不能被檔名或時間戳影響。
    """
    y, idx = make_symmetric_noise(clean_labels_c10, 0.30, 10, seed=SEED)
    p1, p2 = tmp_path / "a.npy", tmp_path / "b.npy"
    assert save_noisy_labels(p1, y, idx) == save_noisy_labels(p2, y, idx)

    y2 = y.copy()
    y2[0] = (y2[0] + 1) % 10
    assert save_noisy_labels(tmp_path / "c.npy", y2, idx) != save_noisy_labels(p1, y, idx)


def test_noisy_idx_is_saved_alongside(tmp_path, clean_labels_c10):
    """
    PROTOCOL.md §2：「同時存 noisy_idx（ground-truth 雜訊索引，供 §7.3 的
    AUC 分析使用）」。少存這個，precision@k 分析就做不了，而且是事後補不回來的
    —— 除非重新用同一個 seed 生成一次。
    """
    y, idx = make_symmetric_noise(clean_labels_c10, 0.30, 10, seed=SEED)
    path = tmp_path / "c10_sym30_seed2026.npy"
    save_noisy_labels(path, y, idx)
    _, loaded_idx, _ = load_noisy_labels(path)
    assert loaded_idx.dtype.kind == "i"
    assert len(loaded_idx) == 15_000


@pytest.mark.parametrize("bad_rate", [-0.1, 1.5])
def test_invalid_noise_rate_raises(clean_labels_c10, bad_rate):
    with pytest.raises(ValueError):
        make_symmetric_noise(clean_labels_c10, bad_rate, 10, seed=SEED)


# ---------------------------------------------------------------------------
# CIFAR-N 真人標註雜訊（PATCH-007 §1）
# ---------------------------------------------------------------------------


def _write_fake_cifar_n_pt(path, clean_label, **label_sets):
    import torch

    payload = {"clean_label": clean_label, **label_sets}
    torch.save(payload, path)


def test_load_cifar_n_labels_rejects_misaligned_clean_label(tmp_path, clean_labels_c10):
    """
    PATCH-007 踩過的坑：CIFAR-N 同時提供 .pt 與 _ordered.npy 兩種順序，
    用錯順序不會報錯，只會靜默把標籤對到錯的圖片。載入時必須驗證
    clean_label 與呼叫端的 torchvision 標籤逐項相同。
    """
    root = tmp_path / "cifar-n"
    root.mkdir()
    misaligned = np.roll(clean_labels_c10, 1)  # 故意錯開一格，製造順序不一致
    _write_fake_cifar_n_pt(
        root / "CIFAR-10_human.pt", misaligned,
        worse_label=misaligned,
    )
    with pytest.raises(ValueError, match="樣本順序對不上"):
        load_cifar_n_labels("cifar10", "worse_label", clean_labels_c10, cifar_n_root=root)


def test_load_cifar_n_labels_returns_labels_and_idx(tmp_path, clean_labels_c10):
    root = tmp_path / "cifar-n"
    root.mkdir()
    noisy = clean_labels_c10.copy()
    noisy[:100] = (noisy[:100] + 1) % 10  # 前 100 筆故意翻錯
    _write_fake_cifar_n_pt(root / "CIFAR-10_human.pt", clean_labels_c10, worse_label=noisy)

    y, idx = load_cifar_n_labels("cifar10", "worse_label", clean_labels_c10, cifar_n_root=root)
    assert np.array_equal(y, noisy)
    assert np.array_equal(idx, np.arange(100))


def test_load_cifar_n_labels_rejects_unknown_label_set(tmp_path, clean_labels_c10):
    root = tmp_path / "cifar-n"
    root.mkdir()
    _write_fake_cifar_n_pt(root / "CIFAR-10_human.pt", clean_labels_c10, worse_label=clean_labels_c10)
    with pytest.raises(ValueError):
        load_cifar_n_labels("cifar10", "not_a_real_label_set", clean_labels_c10, cifar_n_root=root)


def test_load_cifar_n_labels_missing_file_raises(tmp_path, clean_labels_c10):
    with pytest.raises(FileNotFoundError):
        load_cifar_n_labels("cifar10", "worse_label", clean_labels_c10, cifar_n_root=tmp_path / "nope")
