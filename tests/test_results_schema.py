"""
結果紀錄格式的測試。

對應 PROTOCOL.md §8.3、CLAUDE.md 硬性規則 4 與 5、NEXT_PHASE_PLAN.md §3.6。

為什麼這一檔值得存在：CLAUDE.md 把欄位清單寫得很清楚，但「寫在文件裡靠人記得」
在 W2 之後會有 5 run × 3 seed × 75 domain × 多方法的量級。
漏一個 pass_rate，就等於整批結果失去靜默失效的偵測能力，
而且要到分析階段才會發現 —— 那時候 GPU 時數已經花掉了。
"""

from __future__ import annotations

import json

import pytest

from src.results.schema import REQUIRED_FIELDS, done_keys, make_record, write_record

#: PROTOCOL.md §8.3 / CLAUDE.md 硬性規則 5 的完整清單，逐字抄錄。
EXPECTED_FIELDS = [
    "dataset",
    "noise_type",
    "noise_rate",
    "noise_label_sha1",
    "train_method",
    "seed",
    "corruption",
    "severity",
    "adapt_method",
    "adapt_mode",
    "adapt_protocol",
    "adapt_seed",
    "batch_size",
    "acc",
    "ece",
    "adaece",
    "nll",
    "pass_rate",
    "mean_entropy",
    "entropy_threshold",
    "n_steps",
    "skipped_batches",
    "trainable_params",
    "total_params",
    "adapt_flops_per_sample",
    "gpu_name",
    "torch_version",
    "tf32_enabled",
    "git_commit",
    "timestamp",
]


@pytest.fixture
def sample_kwargs():
    return dict(
        dataset="cifar100",   # 主線資料集（PROTOCOL.md §1.0）
        noise_type="sym",
        noise_rate=0.30,
        noise_label_sha1="a" * 40,
        train_method="ce",
        seed=2026,
        corruption="gaussian_noise",
        severity=5,
        adapt_method="tent",
        adapt_mode="bn_only",
        adapt_protocol="online_1pass",
        adapt_seed=2026,
        batch_size=128,
        acc=0.6123,
        ece=0.1842,
        adaece=0.1901,
        nll=1.4421,
        pass_rate=0.55,
        # 刻意選落在 [0, ln(10)=2.3026] 內的值（不是 ln(100)）——
        # test_record_key_covers_all_experiment_dimensions 會把 dataset 換成
        # cifar10 來測 record_key，同一組 sample_kwargs 兩種 dataset 都要合法。
        mean_entropy=0.9,
        entropy_threshold=1.3810,       # 0.6 × ln(10)，ratio 模式的典型值
        n_steps=79,
        skipped_batches=0,
        trainable_params=9600,
        total_params=11_173_962,
        adapt_flops_per_sample=1.66e9,
    )


# ---------------------------------------------------------------------------
# 欄位完整性
# ---------------------------------------------------------------------------


def test_required_fields_match_protocol_exactly():
    assert list(REQUIRED_FIELDS) == EXPECTED_FIELDS, (
        f"欄位清單與 PROTOCOL.md §8.3 不符。\n"
        f"多：{set(REQUIRED_FIELDS) - set(EXPECTED_FIELDS)}\n"
        f"少：{set(EXPECTED_FIELDS) - set(REQUIRED_FIELDS)}"
    )


def test_record_contains_every_required_field(sample_kwargs):
    rec = make_record(**sample_kwargs)
    missing = set(REQUIRED_FIELDS) - set(rec)
    assert not missing, f"紀錄缺少欄位：{sorted(missing)}"


def test_no_required_field_is_none(sample_kwargs):
    """
    欄位「存在但是 None」跟「不存在」一樣糟 —— 分析時一樣要特判，
    而且 None 在 JSON 裡是 null，很容易在 pandas 裡被靜默當成 NaN 混進平均。

    PATCH-2.1：`entropy_threshold` 是白名單裡唯一的例外——`none` / `bn_adapt`
    本來就沒有熵閾值，quantile 模式的閾值也逐 batch 變動沒有單一定值，
    None 在這裡才是誠實值，不是漏填。
    """
    ALLOWED_NONE = {"entropy_threshold"}
    rec = make_record(**sample_kwargs)
    nones = [k for k in REQUIRED_FIELDS if k not in ALLOWED_NONE and rec.get(k) is None]
    assert not nones, f"這些必填欄位是 None：{nones}"


def test_entropy_threshold_none_is_accepted(sample_kwargs):
    """entropy_threshold=None 不該被 make_record 拒絕（none / bn_adapt 的正常情況）。"""
    kwargs = dict(sample_kwargs, entropy_threshold=None)
    rec = make_record(**kwargs)
    assert rec["entropy_threshold"] is None


def test_mean_entropy_none_is_rejected(sample_kwargs):
    """mean_entropy 不在白名單裡——None 代表真的漏算了，必須 fail loud。"""
    kwargs = dict(sample_kwargs, mean_entropy=None)
    with pytest.raises((TypeError, ValueError)):
        make_record(**kwargs)


@pytest.mark.parametrize("bad", [-0.1, 5.0])
def test_mean_entropy_out_of_bounds_rejected(sample_kwargs, bad):
    """dataset=cifar100 時 mean_entropy 必須落在 [0, ln(100)=4.6052]。"""
    kwargs = dict(sample_kwargs, mean_entropy=bad)
    with pytest.raises(ValueError):
        make_record(**kwargs)


@pytest.mark.parametrize("field", ["pass_rate", "n_steps", "skipped_batches"])
def test_silent_failure_fields_cannot_be_omitted(sample_kwargs, field):
    """
    CLAUDE.md：「pass_rate / n_steps / skipped_batches 絕對不能省 ——
    它們是熵閾值靜默失效的唯一偵測手段。」

    所以少傳這三個必須直接 TypeError / ValueError，不能給預設值蒙混過去。
    """
    kwargs = dict(sample_kwargs)
    kwargs.pop(field)
    with pytest.raises((TypeError, ValueError)):
        make_record(**kwargs)


def test_environment_fields_are_auto_filled(sample_kwargs):
    """
    gpu_name / torch_version / tf32_enabled / git_commit / timestamp
    由 make_record 自動填，不該要求呼叫端每次傳。

    PROTOCOL.md §8.1 允許準確率跨機器，但**必須記錄機器**；
    git_commit 則對應 NEXT_PHASE_PLAN.md §3.4：任何一個數字都要能追回產生它的程式碼。
    """
    rec = make_record(**sample_kwargs)
    for f in ["gpu_name", "torch_version", "tf32_enabled", "git_commit", "timestamp"]:
        assert f in rec and rec[f] is not None
    assert isinstance(rec["tf32_enabled"], bool)


def test_record_is_json_serialisable(sample_kwargs):
    """numpy scalar / torch tensor 混進來的話 json.dumps 會炸，而且是在跑完之後才炸。"""
    json.dumps(make_record(**sample_kwargs))


# ---------------------------------------------------------------------------
# 值域驗證
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "field,bad",
    [
        ("adapt_protocol", "offline"),
        ("adapt_mode", "stats_only"),
        ("severity", 6),
        ("pass_rate", 1.5),
        ("noise_type", "gaussian"),
    ],
)
def test_invalid_values_rejected(sample_kwargs, field, bad):
    """
    協定欄位拼錯要 fail loud。

    特別注意 adapt_mode="stats_only"：那是 2026-08-03 之前的舊名字，
    PROTOCOL.md §7.2 已明令改為 bn_adapt 並歸屬 Schneider et al. 2020。
    舊名字混進 JSONL，做表時就會出現兩個實際上是同一個方法的列。
    """
    kwargs = dict(sample_kwargs)
    kwargs[field] = bad
    with pytest.raises(ValueError):
        make_record(**kwargs)


def test_severity_zero_is_accepted(sample_kwargs):
    """PROTOCOL.md §5.1：severity 0（乾淨測試集）是合法的對照組。"""
    kwargs = dict(sample_kwargs, severity=0, corruption="clean")
    assert make_record(**kwargs)["severity"] == 0


# ---------------------------------------------------------------------------
# PATCH-2.2：noise_type / noise_rate / noise_label_sha1 跨欄位一致性
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "noise_type,noise_rate,sha1,ok",
    [
        ("clean", 0.0, "clean" * 8, True),
        ("clean", 0.30, "clean" * 8, False),   # ← W1 實際產生的那種紀錄
        ("clean", 0.0, "a" * 40, False),
        ("sym", 0.30, "a" * 40, True),
        ("sym", 0.0, "a" * 40, False),
        ("asym", 0.30, "clean" * 8, False),
    ],
)
def test_noise_fields_must_be_mutually_consistent(sample_kwargs, noise_type, noise_rate, sha1, ok):
    """
    W1 的 results/*.jsonl 出現過 noise_type='clean' 配 noise_rate=0.3。
    閘門分析依賴這兩欄分組，混入會靜默污染結果——而且算出來的數字看起來完全合理。
    """
    kwargs = dict(
        sample_kwargs,
        noise_type=noise_type, noise_rate=noise_rate, noise_label_sha1=sha1,
    )
    if ok:
        rec = make_record(**kwargs)
        assert rec["noise_type"] == noise_type
    else:
        with pytest.raises(ValueError):
            make_record(**kwargs)


# ---------------------------------------------------------------------------
# append-only 與斷線續跑
# ---------------------------------------------------------------------------


def test_write_record_appends(tmp_path, sample_kwargs):
    """CLAUDE.md 硬性規則 4：結果只能 append，禁止覆寫。"""
    path = tmp_path / "results.jsonl"
    write_record(path, make_record(**sample_kwargs))
    write_record(path, make_record(**dict(sample_kwargs, severity=4)))

    lines = path.read_text(encoding="utf-8").strip().split("\n")
    assert len(lines) == 2
    assert json.loads(lines[0])["severity"] == 5
    assert json.loads(lines[1])["severity"] == 4


def test_write_record_flushes_and_fsyncs(tmp_path, sample_kwargs, monkeypatch):
    """
    CLAUDE.md：open(path,"a") + flush() + os.fsync()。

    「絕對不要把所有結果收集在記憶體最後才寫檔 —— 那是斷線一次就損失六小時的寫法」
    （NEXT_PHASE_PLAN.md §3.6）。Colab 一定會斷，這不是防禦性程式設計，是設計要求。
    """
    import os

    called = {"fsync": 0}
    real_fsync = os.fsync
    monkeypatch.setattr(os, "fsync", lambda fd: (called.__setitem__("fsync", called["fsync"] + 1), real_fsync(fd))[1])

    write_record(tmp_path / "r.jsonl", make_record(**sample_kwargs))
    assert called["fsync"] >= 1, "沒有呼叫 os.fsync，斷線時最後幾筆會留在 buffer 裡遺失"


def test_done_keys_enables_resume(tmp_path, sample_kwargs):
    """
    斷線後續跑：開頭掃描已完成的 key 並跳過（CLAUDE.md 硬性規則 4）。

    key 必須涵蓋所有會產生不同結果的維度。少一個維度（例如漏了 adapt_protocol），
    續跑時 online 跑完就會把 offline 那格也當成做完了。
    """
    path = tmp_path / "results.jsonl"
    write_record(path, make_record(**sample_kwargs))
    write_record(path, make_record(**dict(sample_kwargs, adapt_protocol="offline_2ep")))

    keys = done_keys(path)
    assert len(keys) == 2

    same = make_record(**sample_kwargs)
    from src.results.schema import record_key

    assert record_key(same) in keys


def test_record_key_covers_all_experiment_dimensions(sample_kwargs):
    """
    key 至少要含這些維度，否則續跑會誤判。

    NEXT_PHASE_PLAN.md §3.6 的範例只用了 6 個欄位
    （dataset / noise / corruption / severity / method / seed），
    但協定演進之後多了 adapt_mode、adapt_protocol、adapt_seed、batch_size，
    這些都會改變結果，必須進 key。
    """
    from src.results.schema import record_key

    rec = make_record(**sample_kwargs)
    base = record_key(rec)

    for field, other in [
        ("dataset", "cifar10"),
        ("noise_type", "asym"),
        ("train_method", "coteaching"),
        ("seed", 2027),
        ("corruption", "fog"),
        ("severity", 3),
        ("adapt_method", "bn_adapt"),
        ("adapt_mode", "bn_adapt"),
        ("adapt_protocol", "offline_2ep"),
        ("adapt_seed", 2027),
        ("batch_size", 64),
    ]:
        variant = make_record(**dict(sample_kwargs, **{field: other}))
        assert record_key(variant) != base, f"`{field}` 沒有進 record_key，續跑會誤判"


def test_done_keys_on_missing_file_returns_empty(tmp_path):
    assert done_keys(tmp_path / "nope.jsonl") == set()


def test_done_keys_tolerates_truncated_last_line(tmp_path, sample_kwargs):
    """
    斷線的典型症狀就是最後一行只寫了一半。

    續跑時若因為一行壞掉的 JSON 就整個掛掉，等於斷線一次就要人工修檔案。
    壞行應該被跳過並告警，前面完整的紀錄照樣算數。
    """
    path = tmp_path / "results.jsonl"
    write_record(path, make_record(**sample_kwargs))
    with open(path, "a", encoding="utf-8") as f:
        f.write('{"dataset": "cifar10", "sever')  # 斷在一半

    keys = done_keys(path)
    assert len(keys) == 1
