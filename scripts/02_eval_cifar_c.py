#!/usr/bin/env python
"""
CIFAR-C 評測 —— PROTOCOL.md §5、§6、§8.3。

**所有方法走這一條路徑。** 同一個 predict_proba、同一套 metrics、
同一個 episodic 重置機制。方法之間的差距只能來自方法本身，
不能來自評測程式碼寫法不同（CLAUDE.md）。

三個設計要求：

1. **Episodic 重置**：每個 domain 從同一份 base state 重來。
   用 state_dict 快照而非 deepcopy —— 75 個 domain，deepcopy 會多佔一份模型記憶體。
2. **append-only + 續跑**：開頭掃描已完成的 key 並跳過。Colab 一定會斷。
3. **pass_rate / n_steps / skipped_batches 一定要寫進去**，
   否則熵閾值靜默失效無法偵測。
"""

import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("PYTHONHASHSEED", "2026")

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from torch.utils.data import DataLoader, TensorDataset

from src.adapt.base import entropy_from_probs
from src.adapt.bn_adapt import BNAdapt
from src.adapt.confidence_weighted import ConfidenceWeighted
from src.adapt.eata import EATA
from src.adapt.none import NoAdapt
from src.adapt.prototype import PrototypeAdapter, compute_source_prototypes
from src.adapt.tent import Tent
from src.data.cifar_c import CORRUPTIONS_15, load_cifar_c
from src.metrics.calibration import all_metrics
from src.models.probs import predict_proba_dataset
from src.models.resnet import load_checkpoint
from src.protocol import PRIMARY_DATASET
from src.results.schema import done_keys, make_record, record_key, write_record
from src.utils.determinism import pick_device, set_seed

#: adapt_method → (Adapter 類別, PROTOCOL.md §7.2 的 adapt_mode)
#: ⚠️ PATCH-012 §4：`eata` 這個 key 是歷史命名，舊紀錄的 `adapt_method`
#: 欄位也是 "eata"（append-only，不改寫）——保留這個 key 是為了不破壞
#: 既有續跑邏輯，但圖表/報告一律顯示成 `tent_entropy_filter`（TENT + 熵
#: 硬閾值篩選）。新方法（PATCH-012 §2.1/§2.2）直接用最終顯示名建立，
#: 不需要事後映射。
ADAPTERS = {
    "none": (NoAdapt, "none"),
    "bn_adapt": (BNAdapt, "bn_adapt"),
    "tent": (Tent, "bn_only"),
    "eata": (EATA, "bn_only"),
    "tent_conf_weighted": (ConfidenceWeighted, "bn_only"),
    "prototype": (PrototypeAdapter, "bn_only"),
}

#: 顯示用的方法名映射（PATCH-012 §4 EATA 正名）——分析/報告腳本讀這個，
#: 不改動 JSONL 裡的 `adapt_method` 欄位本身。
DISPLAY_NAME = {
    "eata": "tent_entropy_filter",
}

#: 閘門主體只跑這三個（PATCH-3.5 前的既有範圍不變）。EATA（現顯示名
#: `tent_entropy_filter`）是 PATCH-3.5 新增的獨立機制診斷（3 種腐蝕 ×
#: severity 5，約 15 分鐘），連同 PATCH-012 新增的兩個方法都刻意不進
#: 預設矩陣——否則 GETTING_STARTED.md 步驟 8.5 那種不帶 --methods 的
#: 預設呼叫，會在閘門主體悄悄多跑沒被核准進主矩陣的方法。
DEFAULT_METHODS = ["none", "bn_adapt", "tent"]

#: PrototypeAdapter 需要每個 checkpoint 各自的 source prototypes（PATCH-012
#: §2.2），跟其餘 adapter 的零參數建構不同，需要特殊處理。
_PROTOTYPE_METHOD = "prototype"


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="CIFAR-C 評測（可續跑，寫 JSONL）")
    p.add_argument("--ckpt", required=False, help="source model checkpoint 路徑")
    p.add_argument("--dataset", default=PRIMARY_DATASET, choices=["cifar10", "cifar100"])
    p.add_argument("--cifar-c-root", default=None,
                   help="預設 data/cifar/CIFAR-100-C 或 CIFAR-10-C")
    p.add_argument("--data-root", default="data/cifar")
    p.add_argument("--methods", nargs="+", default=DEFAULT_METHODS, choices=list(ADAPTERS))
    p.add_argument("--corruptions", nargs="+", default=list(CORRUPTIONS_15))
    p.add_argument("--severities", nargs="+", type=int, default=[1, 2, 3, 4, 5])
    p.add_argument("--protocol", default="online_1pass",
                   choices=["online_1pass", "offline_2ep"])
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--adapt-seed", type=int, default=2026)
    p.add_argument("--out", default="results/eval.jsonl")
    p.add_argument("--smoke", action="store_true",
                   help="1 腐蝕 × 1 severity × 500 張，30 秒內跑完整條路徑")
    return p


def default_c_root(args) -> Path:
    if args.cifar_c_root:
        return Path(args.cifar_c_root)
    name = "CIFAR-100-C" if args.dataset == "cifar100" else "CIFAR-10-C"
    return Path(args.data_root) / name


def _load_training_images_and_labels(dataset: str, extra: dict, data_root: str):
    """
    PATCH-012 §2.2：PrototypeAdapter 的原型初始化需要 source 訓練集的
    影像 + **模型訓練時實際看到的那份標籤**（含雜訊，不清洗）。

    標籤依 checkpoint 的 `extra` 中繼資料（noise_type / noise_rate / seed）
    反查快取檔，跟 `scripts/01_train_source.py` 的 `prepare_labels()` 是
    同一套檔名慣例。`noise_type == "real"` / `"instance_dep"` 的特殊檔名
    不在 PATCH-012 §3 的評測範圍內（只評 clean/sym/asym），故不處理。
    """
    from torchvision.datasets import CIFAR10, CIFAR100

    from src.data.cifar import build_test_transform
    from src.data.noise import load_noisy_labels, noisy_label_path

    cls = {"cifar10": CIFAR10, "cifar100": CIFAR100}[dataset]
    base = cls(root=data_root, train=True, download=True)
    clean_labels = torch.tensor(base.targets, dtype=torch.long)

    noise_type = extra.get("noise_type", "clean")
    if noise_type == "clean":
        y = clean_labels
    elif noise_type in ("sym", "asym"):
        seed = int(extra.get("seed", 0))
        rate = float(extra.get("noise_rate", 0.0))
        path = noisy_label_path(dataset, noise_type, rate, seed)
        if not path.exists():
            raise FileNotFoundError(
                f"找不到訓練標籤 {path}，無法為 PrototypeAdapter 建原型"
                "（PATCH-012 §3 只評 clean/sym/asym，若要評其他 noise_type 需先擴充這裡）"
            )
        y_np, _, _ = load_noisy_labels(path)
        y = torch.from_numpy(y_np)
    else:
        raise ValueError(
            f"noise_type={noise_type!r} 不在 PATCH-012 §3 的評測範圍內"
            "（PrototypeAdapter 原型只支援 clean/sym/asym）"
        )

    transform = build_test_transform()
    imgs = torch.stack([transform(img) for img, _ in base])
    return imgs, y


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    device = pick_device()
    c_root = default_c_root(args)

    if args.smoke:
        args.corruptions = ["gaussian_noise"]
        args.severities = [5]

    if not args.ckpt:
        raise SystemExit("需要 --ckpt。先跑 scripts/01_train_source.py 產生 source model。")

    model, meta = load_checkpoint(args.ckpt, map_location="cpu")
    extra = meta["extra"]
    model = model.to(device)

    # episodic 重置用的快照。放 CPU，比 deepcopy 少佔一份 GPU 記憶體。
    base_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    # PATCH-012 §2.2：PrototypeAdapter 需要每個 checkpoint 各自的 source
    # prototypes，只算一次（不隨 corruption/severity 變動），供下面迴圈
    # 裡的每一格 prototype 評測共用。
    source_prototypes = None
    if _PROTOTYPE_METHOD in args.methods:
        num_classes = model.fc.out_features
        x_train, y_train = _load_training_images_and_labels(args.dataset, extra, args.data_root)
        source_prototypes = compute_source_prototypes(
            model, x_train, y_train, num_classes=num_classes, device=device,
        )
        print(f"[prototype] 已從 {len(x_train)} 張訓練影像算出 {num_classes} 個原型")

    done = done_keys(args.out)
    print(f"[resume] {args.out} 已完成 {len(done)} 格")

    n_new = 0
    for corruption in args.corruptions:
        for severity in args.severities:
            x, y = load_cifar_c(c_root, corruption, severity, dataset=args.dataset)
            if args.smoke:
                x, y = x[:500], y[:500]

            for method in args.methods:
                cls, adapt_mode = ADAPTERS[method]

                key_probe = {
                    "dataset": args.dataset,
                    "noise_type": extra.get("noise_type", "clean"),
                    "noise_rate": float(extra.get("noise_rate", 0.0)),
                    "train_method": extra.get("run", "unknown"),
                    "seed": int(extra.get("seed", 0)),
                    "corruption": corruption, "severity": severity,
                    "adapt_method": method, "adapt_mode": adapt_mode,
                    "adapt_protocol": args.protocol, "adapt_seed": args.adapt_seed,
                    "batch_size": args.batch_size,
                }
                if record_key(key_probe) in done:
                    continue

                # --- episodic：每個 domain 從同一份 base state 重置 ---
                model.load_state_dict({k: v.clone() for k, v in base_state.items()})
                set_seed(args.adapt_seed)

                g = torch.Generator().manual_seed(args.adapt_seed)
                loader = DataLoader(
                    TensorDataset(x), batch_size=args.batch_size,
                    shuffle=True, generator=g, num_workers=0,
                )

                if method == _PROTOTYPE_METHOD:
                    adapter = cls(source_prototypes=source_prototypes)
                else:
                    adapter = cls()
                prepared = adapter.prepare(model)
                info = adapter.param_info(prepared)
                adapted = adapter.adapt(prepared, loader, protocol=args.protocol)

                probs = predict_proba_dataset(adapted, x, device=device)
                m = all_metrics(probs, y)
                s = adapter.stats()

                # PATCH-2.1：none 從不呼叫 _record_entropy（它連 loader 都不碰），
                # 所以 s["mean_entropy"] 是 None。用評測本身就要做的這次
                # predict_proba_dataset 前向補上，不額外多跑一次前向。
                mean_entropy = s["mean_entropy"]
                if mean_entropy is None:
                    mean_entropy = float(entropy_from_probs(probs).mean())

                rec = make_record(
                    noise_label_sha1=extra.get("noise_label_sha1", ""),
                    acc=m["acc"], ece=m["ece"], adaece=m["adaece"], nll=m["nll"],
                    pass_rate=s["pass_rate"], mean_entropy=mean_entropy,
                    entropy_threshold=s["entropy_threshold"],
                    n_steps=s["n_steps"],
                    skipped_batches=s["skipped_batches"],
                    trainable_params=info["trainable_params"],
                    total_params=info["total_params"],
                    adapt_flops_per_sample=0.0,   # TODO：接 thop，見 scripts/03_efficiency.py
                    brier=m["brier"],
                    adapter_variant=getattr(cls, "variant", ""),
                    **key_probe,
                )
                write_record(args.out, rec)
                done.add(record_key(rec))
                n_new += 1

                flag = "  ← ★ pass_rate 過低" if s["pass_rate"] < 0.05 else ""
                thr_str = f"{s['entropy_threshold']:.3f}" if s["entropy_threshold"] is not None else "None"
                print(f"{corruption:22s} s{severity} {method:9s} "
                      f"acc={m['acc']:.4f} ece={m['ece']:.4f} "
                      f"pass={s['pass_rate']:.2f} steps={s['n_steps']} "
                      f"skip={s['skipped_batches']} "
                      f"mean_H={mean_entropy:.3f} thr={thr_str}{flag}")

    print(f"\n新增 {n_new} 格 → {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
