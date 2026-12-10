#!/usr/bin/env python
"""
訓練 source model —— 定位AC指導手冊.md Part 3.2、PROTOCOL.md §7.5.1。

★★ **每 1 epoch 存一次 checkpoint，這是這支腳本最重要的一行。**

PROTOCOL.md §7.5.1 的雙變數配對需要沿途 checkpoint 的密度，
而且 §10 明確記載：**這件事事後無法補救**。跑完才發現沒存，
整組閘門實驗要從頭再來一次。

閘門訓練組（每個資料集 5 個 run × 3 seeds）：

| run | 說明 |
|---|---|
| `clean-50k` | 上界 |
| `ce-noisy-50k` (sym30) | 實驗組 |
| `ce-noisy-50k` (asym30) | 實驗組（診斷用） |
| `clean-20k`（C100）/ `clean-10k`（C10） | 收斂但 OOD 準確率低的錨點 |
| `clean-30k`（C100）/ `clean-20k`（C10） | 同上 |

⚠️ 錨點必須通過收斂檢查（訓練損失最後 5 個 epoch 變化 < 5%）才可用於配對，
否則它隔離不了「未收斂」這個混淆變因（§7.5.1）。
"""

import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("PYTHONHASHSEED", "2026")

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
import torch.nn as nn

from src.data.cifar import build_subset_indices, build_train_loader, num_classes_of
from src.data.cifar_c import load_clean_test_set
from src.data.noise import (
    load_cifar_n_labels, load_noisy_labels, make_asymmetric_noise,
    make_instance_dependent_asymmetric_noise, make_symmetric_noise,
    noisy_label_path, save_noisy_labels,
)
from src.metrics.calibration import accuracy
from src.models.probs import predict_proba_dataset
from src.models.resnet import resnet18_cifar, save_checkpoint
from src.models.vgg import vgg11_bn_cifar
from src.protocol import NOISE_RATE, PRIMARY_DATASET
from src.results.schema import CLEAN_SHA1_SENTINEL
from src.utils.determinism import pick_device, set_seed


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="訓練 source model（每 epoch 存 checkpoint）")
    p.add_argument("--dataset", default=PRIMARY_DATASET, choices=["cifar10", "cifar100"])
    p.add_argument("--data-root", default="data/cifar")
    p.add_argument("--run", default="clean-50k",
                   help="clean-50k / ce-noisy-50k / clean-20k / clean-30k / clean-10k ...")
    p.add_argument("--noise-type", default="clean",
                   choices=["clean", "sym", "asym", "real", "instance_dep"])
    p.add_argument("--noise-rate", type=float, default=NOISE_RATE)
    p.add_argument("--asym-variant", default="cycle",
                   choices=["cycle", "sink", "reciprocal_pair", "asym_2class"],
                   help="PATCH-006/010/014：asym 的翻轉結構。cycle=既有 5-cycle（互惠，預設）、"
                        "sink=非互惠 sink map（僅 cifar100）、"
                        "reciprocal_pair=Patrini 對應全改雙向互翻（互惠，僅 cifar10）、"
                        "asym_2class=Patrini 對應僅保留2個單向方向（非互惠，僅 cifar10）")
    p.add_argument("--real-label-set", default=None,
                   help="PATCH-007 §1：--noise-type real 時必填。cifar10: "
                        "aggre_label/worse_label/random_label1-3；cifar100: noisy_label。"
                        "3 個 seed 共用同一份真人標註（沒有 target rate，不受 --noise-rate 影響）。")
    p.add_argument("--cifar-n-root", default="data/cifar/cifar-n",
                   help="PATCH-007：CIFAR-10_human.pt / CIFAR-100_human.pt 所在目錄")
    p.add_argument("--ambiguity-scores-file", default=None,
                   help="PATCH-008 A-1：--noise-type instance_dep 時必填，"
                        "scripts/run_patch008_score_ambiguity.py 的輸出 .npy。"
                        "3 個 seed 共用同一份標籤（挑選規則本身無隨機性）。")
    p.add_argument("--subset-size", type=int, default=None, help="錨點 run 的樣本數，例如 20000")
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--arch", default="resnet18", choices=["resnet18", "vgg11_bn"],
                   help="PATCH-008 B-2：主線恆為 resnet18；vgg11_bn 僅供架構泛化性對照")
    p.add_argument("--ckpt-root", default="ckpt")
    p.add_argument("--smoke", action="store_true", help="1 epoch × 500 張，30 秒內跑完")
    return p


def prepare_labels(args, clean_labels: np.ndarray, num_classes: int):
    """生成（或載入）雜訊標籤。PROTOCOL.md §2：一次生成、存檔、所有方法共用。"""
    if args.noise_type == "clean":
        # PATCH-2.2：noise_type="clean" 的哨兵 sha1，不可以是 ""——
        # 空字串通過不了 make_record 新增的跨欄位一致性檢查（src/results/schema.py）。
        return clean_labels, np.empty(0, dtype=np.int64), CLEAN_SHA1_SENTINEL

    if args.noise_type == "real":
        # PATCH-007 §1：真人標註，沒有 target rate、沒有 per-seed 生成——
        # 3 個 seed（模型訓練隨機性）共用同一份標註，用 --real-label-set
        # 而非 --seed 區分快取檔，避免誤以為每個 seed 有不同的雜訊。
        if not args.real_label_set:
            raise SystemExit("--noise-type real 需要搭配 --real-label-set")
        path = Path("noisy_labels") / f"{args.dataset}_real-{args.real_label_set}.npy"
        if path.exists():
            y, idx, meta = load_noisy_labels(path)
            print(f"[noise] 沿用既有檔案 {path}  sha1={meta['sha1']}")
            return y, idx, meta["sha1"]
        y, idx = load_cifar_n_labels(
            args.dataset, args.real_label_set, clean_labels, cifar_n_root=args.cifar_n_root,
        )
        sha1 = save_noisy_labels(path, y, idx, meta={
            "dataset": args.dataset, "noise_type": "real",
            "real_label_set": args.real_label_set,
            "source": "https://github.com/UCSC-REAL/cifar-10-100n (CC BY-NC 4.0, Wei et al. ICLR 2022)",
        })
        actual = float((y != clean_labels).mean())
        print(f"[noise] 生成 {path}  sha1={sha1}  實際錯誤率={actual:.4f}"
              f"（CIFAR-N {args.real_label_set}，無 target rate）")
        return y, idx, sha1

    if args.noise_type == "instance_dep":
        # PATCH-008 A-1：跟 real 一樣，3 個訓練 seed 共用同一份標籤——
        # 挑選規則（熵最高的樣本優先）本身沒有隨機性。
        if not args.ambiguity_scores_file:
            raise SystemExit("--noise-type instance_dep 需要搭配 --ambiguity-scores-file")
        path = Path("noisy_labels") / f"{args.dataset}_instance-dep{int(round(args.noise_rate*100))}.npy"
        if path.exists():
            y, idx, meta = load_noisy_labels(path)
            print(f"[noise] 沿用既有檔案 {path}  sha1={meta['sha1']}")
            return y, idx, meta["sha1"]
        scores = np.load(args.ambiguity_scores_file)
        y, idx = make_instance_dependent_asymmetric_noise(
            clean_labels, scores, args.noise_rate, args.dataset,
        )
        sha1 = save_noisy_labels(path, y, idx, meta={
            "dataset": args.dataset, "noise_type": "instance_dep",
            "noise_rate": args.noise_rate,
            "ambiguity_scores_file": str(args.ambiguity_scores_file),
        })
        actual = float((y != clean_labels).mean())
        print(f"[noise] 生成 {path}  sha1={sha1}  實際錯誤率={actual:.4f}")
        return y, idx, sha1

    path = noisy_label_path(args.dataset, args.noise_type, args.noise_rate, args.seed)
    if args.noise_type == "asym" and args.asym_variant == "sink":
        # PATCH-006：sink 是新增的雜訊型別，不可以跟現行 cycle 共用快取檔——
        # 目前剛好因為 noise_rate 不同（0.375 vs 0.30）而不會撞檔名，
        # 但仍在檔名裡標明 variant，避免日後改參數時靜默撞檔。
        path = path.with_name(path.stem.replace("_asym", "_asymsink") + path.suffix)
    if args.noise_type == "asym" and args.asym_variant == "reciprocal_pair":
        # PATCH-010 §1：reciprocal_pair 在 noise_rate=0.40 時會跟 PATCH-009
        # 劑量反應曲線的 asym40（單向 Patrini map，同樣是 0.40）撞檔名——
        # 兩者是完全不同的雜訊結構，共用快取會靜默用錯雜訊。
        path = path.with_name(path.stem.replace("_asym", "_asymrecip") + path.suffix)
    if args.noise_type == "asym" and args.asym_variant == "asym_2class":
        # PATCH-014：asym_2class 在 noise_rate=0.40 時同樣會跟 dose40（完整
        # 5 個方向的 Patrini map，也是 0.40）撞檔名——只有 2 個方向，
        # 是完全不同的雜訊結構，必須用獨立快取檔。
        path = path.with_name(path.stem.replace("_asym", "_asym2class") + path.suffix)
    if path.exists():
        y, idx, meta = load_noisy_labels(path)
        print(f"[noise] 沿用既有檔案 {path}  sha1={meta['sha1']}")
        return y, idx, meta["sha1"]

    if args.noise_type == "sym":
        y, idx = make_symmetric_noise(clean_labels, args.noise_rate, num_classes, args.seed)
    else:
        # rate_semantics 預設 per_class：CIFAR-100 上與 overall 等價，
        # CIFAR-10 上整體錯誤率為 15%（PROTOCOL.md §2.2.1）
        y, idx = make_asymmetric_noise(
            clean_labels, args.noise_rate, args.dataset, args.seed,
            variant=args.asym_variant,
        )

    sha1 = save_noisy_labels(path, y, idx, meta={
        "dataset": args.dataset, "noise_type": args.noise_type,
        "noise_rate": args.noise_rate, "seed": args.seed,
        "asym_variant": args.asym_variant if args.noise_type == "asym" else None,
    })
    actual = float((y != clean_labels).mean())
    print(f"[noise] 生成 {path}  sha1={sha1}  實際錯誤率={actual:.4f}")
    return y, idx, sha1


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    set_seed(args.seed)
    device = pick_device()
    nc = num_classes_of(args.dataset)

    if args.smoke:
        args.epochs = 1

    from torchvision.datasets import CIFAR10, CIFAR100
    base = {"cifar10": CIFAR10, "cifar100": CIFAR100}[args.dataset](
        root=args.data_root, train=True, download=True
    )
    clean_labels = np.asarray(base.targets, dtype=np.int64)

    labels, noisy_idx, sha1 = prepare_labels(args, clean_labels, nc)

    subset = None
    if args.subset_size:
        # 每類等量抽樣，避免子集本身引入類別不平衡這個混淆變因
        subset = build_subset_indices(clean_labels, args.subset_size, nc, args.seed)
        print(f"[subset] {args.run}: {len(subset)} 張（每類 {len(subset)//nc} 張）")

    loader = build_train_loader(
        dataset=args.dataset, root=args.data_root, batch_size=args.batch_size,
        seed=args.seed, noisy_labels=labels, subset_indices=subset,
        num_workers=args.num_workers,
    )

    arch_builders = {"resnet18": resnet18_cifar, "vgg11_bn": vgg11_bn_cifar}
    model = arch_builders[args.arch](num_classes=nc).to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9, weight_decay=5e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    criterion = nn.CrossEntropyLoss()

    # PATCH-006：sink variant 用可區分的目錄名稱，避免與現有的 asym（cycle）組混淆。
    # PATCH-007：真人標註用 *_realN_* 命名（patch 原文用詞），另外帶上 label_set 避免
    # aggre/worse/random1-3 之間互相混淆。
    if args.noise_type == "asym" and args.asym_variant == "sink":
        noise_tag = "asym-sink"
    elif args.noise_type == "asym" and args.asym_variant == "reciprocal_pair":
        noise_tag = "asym-recip"
    elif args.noise_type == "asym" and args.asym_variant == "asym_2class":
        noise_tag = "asym-2class"
    elif args.noise_type == "real":
        noise_tag = f"realN-{args.real_label_set}"
    else:
        noise_tag = args.noise_type
    # PATCH-008 B-2：非 resnet18 的 arch 要標在目錄名稱裡，避免跟主線的
    # resnet18 checkpoint（同 dataset/run/noise_type/seed）撞名覆蓋。
    arch_tag = "" if args.arch == "resnet18" else f"_{args.arch}"
    ckpt_dir = Path(args.ckpt_root) / f"{args.dataset}_{args.run}_{noise_tag}_seed{args.seed}{arch_tag}"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    test_x, test_y = load_clean_test_set(dataset=args.dataset, root=args.data_root)
    max_batches = 500 // args.batch_size + 1 if args.smoke else None
    history = []

    # PATCH-2.3：W1 實測 10 epoch 就到 clean_acc=0.633（預期收斂約 76–78%），
    # 代表雜訊模型的收斂 OOD 準確率可能對應到乾淨模型很前面的 epoch。
    # 雙變數配對（PROTOCOL.md §7.5.1）的可用區間因此被壓縮在訓練最前面幾個
    # epoch——每 1 epoch 存一份的話，40 份裡可能只有 4–6 份落在配對窗口內，
    # 達不到 §7.5.1 要求的 8 對下限。前 3 epoch 改成每 200 iteration 存一份。
    DENSE_EPOCHS = 3
    DENSE_EVERY = 200

    # PATCH-2.2：noise_type="clean" 時 noise_rate 必須記成 0.0，不可以讓
    # --noise-rate 的預設值（NOISE_RATE=0.3，給 sym/asym 用的）靜默帶進來——
    # W1 就是這樣產生了 noise_type='clean' 配 noise_rate=0.3 的紀錄。
    # PATCH-007：real 沒有 target rate，記錄的是實測值（跟合成組的「宣稱值」
    # 語意不同，論文裡不能混著比）。
    if args.noise_type == "clean":
        recorded_noise_rate = 0.0
    elif args.noise_type == "real":
        recorded_noise_rate = float((labels != clean_labels).mean())
    else:
        recorded_noise_rate = args.noise_rate

    def _save(
        epoch: int, it_in_epoch: int, global_step: int, train_loss, acc,
        converged=None, last5_acc_delta=None,
    ) -> None:
        save_checkpoint(
            model, ckpt_dir / f"ep{epoch:03d}_it{it_in_epoch:05d}.pt",
            extra={
                "run": args.run, "dataset": args.dataset,
                "noise_type": args.noise_type, "noise_rate": recorded_noise_rate,
                "asym_variant": args.asym_variant if args.noise_type == "asym" else None,
                "real_label_set": args.real_label_set if args.noise_type == "real" else None,
                "ambiguity_scores_file": args.ambiguity_scores_file if args.noise_type == "instance_dep" else None,
                "noise_label_sha1": sha1, "seed": args.seed, "epoch": epoch,
                "global_step": global_step,
                "train_loss": train_loss, "clean_test_acc": acc,
                "subset_size": args.subset_size,
                # PATCH-3.2：只有訓練結束後才知道（需要最後 5 epoch 的資料），
                # 中途存檔一律是 None，最後一份 checkpoint 會被重新存一次補上。
                "converged": converged, "last5_acc_delta": last5_acc_delta,
            },
        )

    global_step = 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        total, n, correct = 0.0, 0, 0
        t0 = time.perf_counter()
        for i, (x, y, _idx) in enumerate(loader):
            if max_batches is not None and i >= max_batches:
                break
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            total += float(loss) * len(x)
            n += len(x)
            # PATCH-002 §5.2：train_acc 印出來跟 clean_test_acc 對照，用來排查
            # 「訓練路徑是不是誤用了 test transform（沒有 §3.1 擴增）」。這裡是在
            # **擴增過的** batch 上算的（跟 loss 用同一次前向，不多跑一次），
            # 不是拿乾淨圖再測一次——那樣量到的就不是這個問題要看的東西了。
            with torch.no_grad():
                correct += int((logits.argmax(dim=1) == y).sum())
            global_step += 1
            it_in_epoch = i + 1

            if epoch <= DENSE_EPOCHS and it_in_epoch % DENSE_EVERY == 0:
                # 中途存檔：不重跑乾淨測試集評測（那是 epoch 邊界才做的事），
                # train_loss 用目前這個 epoch 累積到此為止的平均。
                _save(epoch, it_in_epoch, global_step, total / max(n, 1), acc=None)

        scheduler.step()
        train_loss = total / max(n, 1)
        train_acc = correct / max(n, 1)

        probs = predict_proba_dataset(model, test_x, device=device)
        acc = accuracy(probs, test_y)
        history.append({
            "epoch": epoch, "train_loss": train_loss,
            "train_acc": train_acc, "clean_test_acc": acc,
        })

        # ★★ epoch 邊界一定存檔 —— 事後補不回來。it 用該 epoch 的總 iteration 數，
        # 確保檔名可排序（PATCH-2.3）。
        _save(epoch, it_in_epoch, global_step, train_loss, acc)
        print(f"ep{epoch:03d}  loss={train_loss:.4f}  train_acc={train_acc:.4f}  "
              f"clean_acc={acc:.4f}  ({time.perf_counter()-t0:.1f}s)")

    # 收斂檢查（PATCH-3.2：docs/proposals/2026-08-07-anchor-convergence-plateau.md）
    # 改用 clean_test_acc 平台期，不用訓練損失——CosineAnnealingLR 在 T_max
    # 把 LR 推到 0，LR≈0 時訓練損失必然停滯，舊判準會被側效應 trivially 滿足，
    # 與模型是否真的收斂無關。
    converged = None
    last5_acc_delta = None
    if len(history) >= 5:
        last5 = [h["clean_test_acc"] for h in history[-5:]]
        last5_acc_delta = abs(last5[-1] - last5[0]) * 100  # 百分點
        converged = bool(last5_acc_delta < 0.5)
        print(f"[收斂檢查] 最後 5 epoch clean_test_acc 變化 {last5_acc_delta:.2f} 個百分點 → "
              f"{'通過' if converged else '★ 未通過，此 run 不得作為配對錨點'}")

        # 補寫回最後一份 checkpoint 的 extra，配對分析直接讀，不必重算。
        _save(epoch, it_in_epoch, global_step, train_loss, acc,
              converged=converged, last5_acc_delta=last5_acc_delta)

    (ckpt_dir / "history.json").write_text(
        json.dumps({
            "history": history, "converged": converged,
            "last5_acc_delta": last5_acc_delta, "args": vars(args),
        }, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\ncheckpoint 序列：{ckpt_dir}（共 {args.epochs} 份）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
