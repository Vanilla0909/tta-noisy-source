"""
原型距離適應 —— PATCH-012 §2.2，DPL 核心思想的簡化版。

核心設計：**完全不使用分類器（`fc`）的輸出做適應決策**。用 source model
的特徵抽取器（`fc` 之前）取特徵，維護每類別的移動平均原型，適應目標是
拉近樣本與最近原型的餘弦距離、推遠其餘原型。只更新 BN affine（與
TENT/EATA 更新範圍一致，確保放大倍率等下游分析可以公平比較）。

⚠️ **關鍵設計約束**：適應階段的損失不得包含任何 `fc` 層的輸出。原型的
**初始化**同樣必須來自特徵、不是 logits/pseudo-label——用分類器的
pseudo-label 決定原型，就等於沒有繞過分類器，整個「依不依賴分類器」的
預測就失去意義（PATCH-012 §1）。`compute_source_prototypes()` 因此
全程只呼叫 `extract_features()`，不碰 `model.fc`。

⚠️ **推論時**（`scripts/02_eval_cifar_c.py` 呼叫 `predict_proba_dataset`）
仍走原本的 `fc`——只有這裡的**適應損失**繞過分類器，不是整個任務都不用
分類器了。

⚠️ 這是本專案自建的簡化版本，不是 DPL 的完整復現——只取「特徵空間原型
取代分類器信心」這個核心機制。PATCH-012 §8 明確要求只能宣稱「其核心
機制的簡化版」。
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.adapt.base import Adapter


def extract_features(model: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """
    複製 torchvision ResNet 標準 forward，但停在 avgpool+flatten，不呼叫
    `fc`。這就是本模組「適應損失不得依賴 fc 輸出」約束的具體實作——
    繞過分類器指的正是不呼叫這裡的 `model.fc`。

    只支援 `resnet18_cifar`（`src/models/resnet.py`）的模組命名——
    PATCH-012 §3 的評測範圍只有主線 ResNet-18，不涉及 VGG。
    """
    if not hasattr(model, "layer4") or not hasattr(model, "avgpool"):
        raise ValueError(
            "extract_features 只支援 resnet18_cifar 架構（PATCH-012 範圍內未涉及 VGG）"
        )
    x = model.conv1(x)
    x = model.bn1(x)
    x = model.relu(x)
    x = model.maxpool(x)
    x = model.layer1(x)
    x = model.layer2(x)
    x = model.layer3(x)
    x = model.layer4(x)
    x = model.avgpool(x)
    return torch.flatten(x, 1)


@torch.no_grad()
def compute_source_prototypes(
    model: nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    num_classes: int,
    device: torch.device | str,
    batch_size: int = 256,
) -> torch.Tensor:
    """
    對 source 訓練集算每類平均特徵，L2 normalize 後作為原型初始化。

    `(x, y)` 必須是**模型訓練時實際看到的那份標籤**（含雜訊，不是清洗過
    的 ground truth）——用乾淨標籤建原型等於引入這個 source-free 設定
    裡本來不該有的監督訊號，會讓「原型方法是否真的繞過受污染的分類器」
    這個問題失去意義（分類器本身也是用同一份雜訊標籤訓練的，兩者要站在
    同一個資訊基礎上比較才公平）。

    全程 `no_grad`，且只呼叫 `extract_features`（不碰 `model.fc`）。
    """
    model.eval()
    feat_dim = model.fc.in_features
    sums = torch.zeros(num_classes, feat_dim, dtype=torch.float64)
    counts = torch.zeros(num_classes, dtype=torch.float64)

    for i in range(0, len(x), batch_size):
        xb = x[i : i + batch_size].to(device)
        yb = y[i : i + batch_size]
        feats = extract_features(model, xb).double().cpu()
        for c in torch.unique(yb).tolist():
            mask = yb == c
            sums[c] += feats[mask].sum(dim=0)
            counts[c] += int(mask.sum())

    counts = counts.clamp_min(1).unsqueeze(1)
    protos = (sums / counts).float()
    return F.normalize(protos, dim=1)


class PrototypeAdapter(Adapter):
    """特徵空間原型距離適應：拉近最近原型、推遠其餘原型，不碰 fc。"""

    name = "prototype"
    citation = "Simplified from DPL-style feature-space prototype TTA (PATCH-012 §2.2, core idea only)"

    def __init__(
        self,
        source_prototypes: torch.Tensor,
        lr: float = 1e-3,
        steps: int = 1,
        momentum: float = 0.9,
        min_samples: int = 8,
    ):
        """
        Args:
            source_prototypes: `(num_classes, feat_dim)`，已 L2 normalize，
                由 `compute_source_prototypes()` 產生。每個 domain 開始時
                （`_before_adapt`）都會從這份原始拷貝重新出發，維持與
                模型本身一致的 episodic 重置。
            momentum: 原型 EMA 更新的動量——0.9 代表新一個 batch 的
                pseudo-assignment 中心只佔 10% 權重，避免單一 batch 的
                雜訊把原型拉太遠。
        """
        super().__init__(min_samples=min_samples, entropy_filter=None)
        self.source_prototypes = source_prototypes
        self.lr = lr
        self.steps = steps
        self.momentum = momentum
        self.prototypes: Optional[torch.Tensor] = None

    def _configure(self, model: nn.Module) -> None:
        model.requires_grad_(False)

        params = []
        for m in model.modules():
            if isinstance(m, nn.modules.batchnorm._BatchNorm):
                m.track_running_stats = True
                if m.weight is not None:
                    m.weight.requires_grad_(True)
                    params.append(m.weight)
                if m.bias is not None:
                    m.bias.requires_grad_(True)
                    params.append(m.bias)

        self.optimizer = torch.optim.Adam(params, lr=self.lr)

    def _before_adapt(self, model: nn.Module) -> None:
        model.train()
        device = next(model.parameters()).device
        # episodic：每個 domain 都從 source prototypes 重新出發，
        # 跟模型本身的 episodic 重置（load_state_dict(base_state)）一致，
        # 不讓上一個 domain 的原型漂移污染下一個 domain。
        self.prototypes = self.source_prototypes.clone().to(device)

    def _process_batch(self, model: nn.Module, x: torch.Tensor) -> None:
        device = next(model.parameters()).device
        x = x.to(device)

        for _ in range(self.steps):
            feats = extract_features(model, x)
            feats_n = F.normalize(feats, dim=1)
            sims = feats_n @ self.prototypes.t()               # (N, C) cosine 相似度
            nearest = sims.argmax(dim=1)

            # 原型方法不做熵篩選——每個樣本都貢獻梯度，沒有 skip 分支，
            # pass_rate 因此恆為 1.0。entropy 相關欄位留給呼叫端用評測
            # 本身已經要做的那次前向補上（src/adapt/base.py 的既有機制，
            # NoAdapt 也是這樣，見該檔案 stats() 的說明）。
            self._pass_rates.append(1.0)

            pull = 1.0 - sims.gather(1, nearest.unsqueeze(1)).squeeze(1)
            mask_other = torch.ones_like(sims, dtype=torch.bool)
            mask_other.scatter_(1, nearest.unsqueeze(1), False)
            push = (sims * mask_other).sum(dim=1) / mask_other.sum(dim=1).clamp_min(1)
            loss = (pull + push).mean()

            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            self.optimizer.step()
            self._n_steps += 1

            # 原型的 EMA 更新：用本 batch（更新前）的特徵與最近原型指派，
            # 不需要為這步再求梯度。
            with torch.no_grad():
                new_proto = self.prototypes.clone()
                for c in torch.unique(nearest).tolist():
                    m = nearest == c
                    center = F.normalize(
                        feats_n[m].detach().mean(dim=0, keepdim=True), dim=1
                    ).squeeze(0)
                    new_proto[c] = self.momentum * self.prototypes[c] + (1 - self.momentum) * center
                self.prototypes = F.normalize(new_proto, dim=1)

        self.optimizer.zero_grad(set_to_none=True)
