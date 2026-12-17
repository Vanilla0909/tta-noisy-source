"""
測試共用的小工具。

這裡只放「合成已知答案的資料」與「快照 / 比對模型狀態」的函式。
任何有實質邏輯的東西都不該放這裡 —— 那應該在 src/ 底下，並且被測試。
"""

from __future__ import annotations

from typing import Dict, Iterable

import numpy as np
import torch
import torch.nn as nn

# ---------------------------------------------------------------------------
# 模型狀態快照（對應 HANDOFF.md §5.2 BN 污染、§5.3 requires_grad 沒關）
# ---------------------------------------------------------------------------


def snapshot_requires_grad(model: nn.Module) -> Dict[str, bool]:
    """記下每個參數的 requires_grad，供 adapt() 前後比對。"""
    return {name: p.requires_grad for name, p in model.named_parameters()}


def snapshot_bn_stats(model: nn.Module) -> Dict[str, torch.Tensor]:
    """
    記下所有 BatchNorm 的 running_mean / running_var / num_batches_tracked。

    HANDOFF.md §5.2：曾經有一版 `_bn_recalibrate()` 只還原 momentum、
    沒還原 running_mean/var，導致每次 forward 都被前一批資料污染。
    """
    out: Dict[str, torch.Tensor] = {}
    for name, m in model.named_modules():
        if isinstance(m, nn.modules.batchnorm._BatchNorm):
            for attr in ("running_mean", "running_var", "num_batches_tracked"):
                buf = getattr(m, attr, None)
                if buf is not None:
                    out[f"{name}.{attr}"] = buf.detach().clone()
    return out


def snapshot_state(model: nn.Module) -> Dict[str, torch.Tensor]:
    """整份 state_dict 的 CPU 深拷貝，供 episodic 重置使用。"""
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def bn_modules(model: nn.Module) -> Iterable[nn.Module]:
    for m in model.modules():
        if isinstance(m, nn.modules.batchnorm._BatchNorm):
            yield m


def bn_param_names(model: nn.Module) -> set[str]:
    """所有屬於 BatchNorm 的 affine 參數名（weight / bias）。"""
    names: set[str] = set()
    for mod_name, m in model.named_modules():
        if isinstance(m, nn.modules.batchnorm._BatchNorm):
            for p_name, _ in m.named_parameters(recurse=False):
                names.add(f"{mod_name}.{p_name}" if mod_name else p_name)
    return names


def assert_states_equal(a: Dict[str, torch.Tensor], b: Dict[str, torch.Tensor], msg: str = "") -> None:
    assert set(a) == set(b), f"{msg} state_dict 的鍵不一致：{set(a) ^ set(b)}"
    for k in a:
        assert torch.equal(a[k].cpu(), b[k].cpu()), f"{msg} `{k}` 不相同"


def assert_states_differ(a: Dict[str, torch.Tensor], b: Dict[str, torch.Tensor], msg: str = "") -> None:
    assert set(a) == set(b), f"{msg} state_dict 的鍵不一致：{set(a) ^ set(b)}"
    changed = [k for k in a if not torch.equal(a[k].cpu(), b[k].cpu())]
    assert changed, f"{msg} 所有張量都沒變動，但預期應該要變"


# ---------------------------------------------------------------------------
# 合成「已知答案」的校準資料（對應 NEXT_PHASE_PLAN.md §9 的 ECE 測試）
# ---------------------------------------------------------------------------


def make_calibrated_probs(
    confidences: Iterable[float],
    n_per_level: int = 400,
    num_classes: int = 10,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    造出「完美校準」的 (probs, labels)：信心 c 的那群樣本，恰好有 c 比例答對。

    做法是確定性的（不抽樣），所以 ECE 應該落在浮點誤差等級，而不是統計波動等級。

    ⚠️ 答對／答錯必須在每個信心水準內**均勻交錯**，不能把答對的全排在前面。

    原因是 AdaECE 用等樣本數分箱：資料先依信心排序，同一個信心水準是一個
    tie group，等樣本數的箱會切進 tie group 內部。若答對的全在前半，
    某個箱會拿到「全部答對」、下一個箱拿到「全部答錯」，
    於是這份「完美校準」的資料在 AdaECE 上會算出 0.28 而不是 0。

    這裡用 Bresenham 式的累加把答對的樣本均勻散開，
    讓任何連續子區段的正確率都約等於 c。ECE 不受影響（它按信心值分箱，
    整個 tie group 落在同一個等寬箱裡），AdaECE 則從 0.28 降到 ~0。

    注意 c 必須 > 1/num_classes，否則 top-1 不會是我們指定的那一類。
    """
    probs_rows = []
    labels = []
    for c in confidences:
        assert c > 1.0 / num_classes, f"信心 {c} 太低，top-1 不會是指定類別"
        rest = (1.0 - c) / (num_classes - 1)
        for i in range(n_per_level):
            row = torch.full((num_classes,), rest, dtype=torch.float64)
            row[0] = c
            probs_rows.append(row)
            # Bresenham：第 i 個樣本答對 iff floor((i+1)c) > floor(i·c)
            is_correct = int((i + 1) * c) - int(i * c) > 0
            labels.append(0 if is_correct else 1)
    return torch.stack(probs_rows), torch.tensor(labels, dtype=torch.long)


def make_overconfident_probs(
    n: int = 1000,
    accuracy: float = 0.5,
    num_classes: int = 10,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    信心恆為 1.0、但實際只有 `accuracy` 比例答對 → ECE 應為 |accuracy - 1.0|。

    答對／答錯同樣均勻交錯，理由見 make_calibrated_probs 的說明
    （信心全部相同 = 一個大 tie group，等樣本數分箱會切進它內部）。
    """
    probs = torch.zeros(n, num_classes, dtype=torch.float64)
    probs[:, 0] = 1.0
    labels = torch.ones(n, dtype=torch.long)
    for i in range(n):
        if int((i + 1) * accuracy) - int(i * accuracy) > 0:
            labels[i] = 0
    return probs, labels


def entropy_of(probs: torch.Tensor) -> torch.Tensor:
    """Shannon 熵，nats。與 src.metrics 的定義必須一致，這裡只供測試自行構造資料。"""
    return -(probs.clamp_min(1e-12) * probs.clamp_min(1e-12).log()).sum(dim=1)


# ---------------------------------------------------------------------------
# 假 DataLoader
# ---------------------------------------------------------------------------


def make_loader(x: torch.Tensor, batch_size: int = 8, seed: int = 2026, shuffle: bool = True):
    """
    建一個帶固定 generator 的 DataLoader（PROTOCOL.md §5.3）。

    TTA 的 loader 只吃影像、不吃標籤 —— source-free 設定下適應階段看不到標籤。
    """
    from torch.utils.data import DataLoader, TensorDataset

    g = torch.Generator().manual_seed(seed)
    return DataLoader(
        TensorDataset(x),
        batch_size=batch_size,
        shuffle=shuffle,
        generator=g,
        num_workers=0,
        drop_last=False,
    )


def count_trainable(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def rel_close(a: float, b: float, tol: float = 1e-6) -> bool:
    return abs(a - b) <= tol * max(1.0, abs(a), abs(b))


def np_sha1(arr: np.ndarray) -> str:
    import hashlib

    return hashlib.sha1(np.ascontiguousarray(arr).tobytes()).hexdigest()
