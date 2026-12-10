"""
結果紀錄格式 —— PROTOCOL.md §8.3、CLAUDE.md 硬性規則 4 與 5。

CLAUDE.md 把欄位清單寫得很清楚，但「寫在文件裡靠人記得」在 W2 之後
會有 5 run × 3 seed × 75 domain × 多方法 × 2 資料集的量級。
漏一個 `pass_rate`，整批結果就失去靜默失效的偵測能力，
而且要到分析階段才會發現 —— 那時候 GPU 時數已經花掉了。

所以 make_record() 把三個靜默失效偵測欄位設成**必填且無預設值**：
少傳就 TypeError，不可能靜默略過。
"""

from __future__ import annotations

import json
import math
import os
import re
import subprocess
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional, Set, Tuple

from src.protocol import ADAPT_MODES, ADAPT_PROTOCOLS, DATASETS, NOISE_TYPES, NUM_CLASSES, SEVERITIES

#: PROTOCOL.md §8.3 的完整清單，順序即為輸出順序。
REQUIRED_FIELDS: Tuple[str, ...] = (
    "dataset", "noise_type", "noise_rate", "noise_label_sha1", "train_method", "seed",
    "corruption", "severity", "adapt_method", "adapt_mode", "adapt_protocol", "adapt_seed",
    "batch_size", "acc", "ece", "adaece", "nll",
    "pass_rate", "mean_entropy", "entropy_threshold", "n_steps", "skipped_batches",  # ← 靜默失效偵測
    "trainable_params", "total_params", "adapt_flops_per_sample",
    "gpu_name", "torch_version", "tf32_enabled", "git_commit", "timestamp",
)

#: PATCH-2.1：REQUIRED_FIELDS 裡唯一允許為 None 的欄位。
#: none / bn_adapt 兩個方法本來就沒有熵閾值，None 才是誠實值；
#: quantile 模式的閾值逐 batch 變動，也沒有單一定值可報。
_ALLOWED_NONE_FIELDS = frozenset({"entropy_threshold"})

#: noise_type == "clean" 時，noise_label_sha1 的哨兵值（PATCH-2.2）。
CLEAN_SHA1_SENTINEL = "clean" * 8

_HEX40 = re.compile(r"^[0-9a-fA-F]{40}$")

#: 續跑用的 key。**必須涵蓋所有會改變結果的維度** ——
#: 少一個（例如漏了 adapt_protocol），online 跑完就會把 offline 那格也當成做完了。
KEY_FIELDS: Tuple[str, ...] = (
    "dataset", "noise_type", "noise_rate", "train_method", "seed",
    "corruption", "severity", "adapt_method", "adapt_mode",
    "adapt_protocol", "adapt_seed", "batch_size",
)


def _git_commit() -> str:
    """NEXT_PHASE_PLAN.md §3.4：任何一個數字都要能追回產生它的那份程式碼。"""
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True, timeout=5,
        )
        return out.stdout.strip() or "unknown"
    except Exception:
        return "unknown"


def _env_fields() -> Dict[str, Any]:
    import torch

    if torch.cuda.is_available():
        gpu = torch.cuda.get_device_name(0)
    else:
        gpu = "cpu"
    return {
        "gpu_name": gpu,
        "torch_version": torch.__version__,
        "tf32_enabled": bool(torch.backends.cuda.matmul.allow_tf32),
        "git_commit": _git_commit(),
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


def _validate(rec: Dict[str, Any]) -> None:
    if rec["dataset"] not in DATASETS:
        raise ValueError(f"dataset 必須是 {list(DATASETS)}，收到 {rec['dataset']!r}")
    if rec["noise_type"] not in NOISE_TYPES:
        raise ValueError(f"noise_type 必須是 {list(NOISE_TYPES)}，收到 {rec['noise_type']!r}")
    if rec["adapt_protocol"] not in ADAPT_PROTOCOLS:
        raise ValueError(
            f"adapt_protocol 必須是 {list(ADAPT_PROTOCOLS)}，收到 {rec['adapt_protocol']!r}"
        )
    if rec["adapt_mode"] not in ADAPT_MODES:
        raise ValueError(
            f"adapt_mode 必須是 {list(ADAPT_MODES)}，收到 {rec['adapt_mode']!r}。"
            "注意 `stats_only` 是 2026-08-03 之前的舊名，已改為 `bn_adapt`"
            "（PROTOCOL.md §7.2）。"
        )
    if rec["severity"] not in SEVERITIES:
        raise ValueError(f"severity 必須是 {list(SEVERITIES)}，收到 {rec['severity']}")
    if not (0.0 <= float(rec["pass_rate"]) <= 1.0):
        raise ValueError(f"pass_rate 必須落在 [0,1]，收到 {rec['pass_rate']}")
    if int(rec["n_steps"]) < 0 or int(rec["skipped_batches"]) < 0:
        raise ValueError("n_steps / skipped_batches 不可為負")

    # PATCH-2.1：mean_entropy 必填，entropy_threshold 可為 None（見 _ALLOWED_NONE_FIELDS）。
    nc = NUM_CLASSES[rec["dataset"]]
    upper = math.log(nc) + 1e-6
    if rec["mean_entropy"] is None:
        raise ValueError("mean_entropy 必填，不可為 None（熵不可能算不出來——即使是 none，"
                          "呼叫端也該用評測本身的前向補上）")
    me = float(rec["mean_entropy"])
    if not (0.0 <= me <= upper):
        raise ValueError(f"mean_entropy 必須落在 [0, ln({nc})={upper:.4f}]，收到 {me}")
    if rec["entropy_threshold"] is not None:
        thr = float(rec["entropy_threshold"])
        if not (0.0 <= thr <= upper):
            raise ValueError(f"entropy_threshold 必須落在 [0, ln({nc})={upper:.4f}]，收到 {thr}")

    # PATCH-2.2：noise_type / noise_rate / noise_label_sha1 跨欄位一致性。
    # W1 產生過 noise_type="clean" 配 noise_rate=0.3 的紀錄（沿用 protocol.NOISE_RATE
    # 常數帶入，未歸零）——閘門分析靠這兩欄分組，混入會靜默污染結果且看起來完全合理。
    nt = rec["noise_type"]
    nr = float(rec["noise_rate"])
    sha1 = rec["noise_label_sha1"]
    if nt == "clean":
        if nr != 0.0 or sha1 != CLEAN_SHA1_SENTINEL:
            raise ValueError(
                f"noise_type='clean' 時 noise_rate 必須是 0.0 且 noise_label_sha1 必須是"
                f"哨兵值 {CLEAN_SHA1_SENTINEL!r}，收到 noise_rate={nr}, "
                f"noise_label_sha1={sha1!r}（是否不小心從 protocol.NOISE_RATE 帶入了預設值？）"
            )
    else:  # "sym" / "asym"，已由前面的 NOISE_TYPES 檢查排除其他值
        if not (nr > 0.0) or not _HEX40.match(str(sha1)):
            raise ValueError(
                f"noise_type={nt!r} 時 noise_rate 必須 > 0.0 且 noise_label_sha1 必須是 40 字元 "
                f"hex，收到 noise_rate={nr}, noise_label_sha1={sha1!r}"
            )


def make_record(
    *,
    dataset: str,
    noise_type: str,
    noise_rate: float,
    noise_label_sha1: str,
    train_method: str,
    seed: int,
    corruption: str,
    severity: int,
    adapt_method: str,
    adapt_mode: str,
    adapt_protocol: str,
    adapt_seed: int,
    batch_size: int,
    acc: float,
    ece: float,
    adaece: float,
    nll: float,
    pass_rate: float,          # ← 以下沒有預設值，少傳就 TypeError
    mean_entropy: float,
    entropy_threshold: Optional[float],
    n_steps: int,
    skipped_batches: int,
    trainable_params: int,
    total_params: int,
    adapt_flops_per_sample: float,
    **extra: Any,
) -> Dict[str, Any]:
    """組出一筆完整的結果紀錄。環境欄位自動填入。"""
    rec: Dict[str, Any] = {
        "dataset": dataset,
        "noise_type": noise_type,
        "noise_rate": float(noise_rate),
        "noise_label_sha1": noise_label_sha1,
        "train_method": train_method,
        "seed": int(seed),
        "corruption": corruption,
        "severity": int(severity),
        "adapt_method": adapt_method,
        "adapt_mode": adapt_mode,
        "adapt_protocol": adapt_protocol,
        "adapt_seed": int(adapt_seed),
        "batch_size": int(batch_size),
        "acc": float(acc),
        "ece": float(ece),
        "adaece": float(adaece),
        "nll": float(nll),
        "pass_rate": float(pass_rate),
        "mean_entropy": float(mean_entropy),
        "entropy_threshold": float(entropy_threshold) if entropy_threshold is not None else None,
        "n_steps": int(n_steps),
        "skipped_batches": int(skipped_batches),
        "trainable_params": int(trainable_params),
        "total_params": int(total_params),
        "adapt_flops_per_sample": float(adapt_flops_per_sample),
    }
    _validate(rec)
    rec.update(_env_fields())
    rec.update(extra)

    missing = [
        f for f in REQUIRED_FIELDS
        if f not in _ALLOWED_NONE_FIELDS and rec.get(f) is None
    ]
    if missing:
        raise ValueError(f"必填欄位為 None：{missing}")
    return rec


def record_key(rec: Dict[str, Any]) -> Tuple:
    return tuple(rec[f] for f in KEY_FIELDS)


def write_record(path: str | Path, rec: Dict[str, Any]) -> None:
    """
    append + flush + fsync。

    CLAUDE.md 硬性規則 4：結果只能 append，禁止覆寫。
    「絕對不要把所有結果收集在記憶體最後才寫檔 —— 那是斷線一次就損失六小時的寫法」。
    Colab 一定會斷，這不是防禦性程式設計，是設計要求。
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def done_keys(path: str | Path) -> Set[Tuple]:
    """
    掃描已完成的 key，供斷線續跑跳過。

    斷線的典型症狀是最後一行只寫了一半 —— 壞行跳過並告警，
    前面完整的紀錄照樣算數。若因為一行壞 JSON 就整個掛掉，
    等於斷線一次就要人工修檔案。
    """
    path = Path(path)
    done: Set[Tuple] = set()
    if not path.exists():
        return done

    bad = 0
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                done.add(record_key(rec))
            except (json.JSONDecodeError, KeyError):
                bad += 1
    if bad:
        warnings.warn(f"{path} 有 {bad} 行無法解析（可能是斷線造成的截斷），已跳過。", UserWarning)
    return done
