# 訓練標籤含方向性錯誤時，測試時適應的失效模式

**Failure Modes of Test-Time Adaptation under Directional Label Noise**

國立彰化師範大學 實務專題｜洪煒勳（Wei-Hsun Hung）｜指導教授：張孟洲（Meng-Chou Chang）

📄 [專題報告（PDF）](docs/report_zh.pdf)｜🖼️ [中文海報](docs/poster_zh.pdf)｜🖼️ [English poster](docs/poster_en.pdf)

---

## 摘要

測試時適應（TTA）讓已部署的模型僅以無標籤的現場資料即時調整，但既有研究幾乎都預設來源模型以乾淨標籤訓練。本專題以 ResNet-18 在 CIFAR-10/100-C 上檢驗此預設（約 60 次來源模型訓練、逾一萬筆評測），發現一個兩層的決定結構：

1. **會不會出事**：取決於單一類別邊界的翻轉率（失效門檻落在 30% 與 37.5% 之間）。
2. **有多糟**：取決於雜訊是否單向（非互惠）。

僅 8% 的整體雜訊集中在兩條邊界、每條 40%，就使 TENT 在乾淨影像上比 BN-Adapt 低 7.23 個百分點。在 asym30、severity 5（TENT 為 −5.16）上，改由特徵空間的類別原型取得適應訊號，可達 +2.86 個百分點。

## 實驗設定

| 項目 | 內容 |
| :-- | :-- |
| 資料集 | CIFAR-10／100 及 CIFAR-10-C／100-C（15 種腐蝕，severity 0–5） |
| 標籤雜訊 | 非互惠（A→B）、互惠（A↔B）、CIFAR-100 sink（單一類別 10–50%）；對稱 30%；instance-dependent；真實標註 CIFAR-N |
| 模型 | ResNet-18（32×32 版），40 epoch，多數條件 3 個種子 |
| 比較方法 | BN-Adapt、TENT、熵篩選（EATA 式）、信心加權、類別原型 |
| 指標 | reversal = TENT 準確率 − BN-Adapt 準確率（個百分點），負值即 TTA 更差 |

## 程式結構

```
src/
  adapt/     統一 Adapter 介面（base.py）與各 TTA 方法：none, bn_adapt, tent, eata,
             confidence_weighted, prototype, bias_correction
  data/      CIFAR 載入、CIFAR-C 載入、標籤雜訊產生（noise.py）
  models/    ResNet-18（32×32 版）、VGG-11-BN、predict_proba（唯一機率出口）
  metrics/   ACC / ECE / NLL、NRI 等分析指標
  results/   結果紀錄格式（append-only JSONL，可續跑）
  train/     Co-teaching（對照用）
  utils/     決定論設定
  protocol.py  實驗協定常數
scripts/
  01_train_source.py   以含雜訊標籤訓練來源模型
  02_eval_cifar_c.py   在 CIFAR-C 上評測各 TTA 方法
```

## 使用方式

```bash
pip install -r requirements.txt

# 煙霧測試（1 epoch × 500 張，確認整條管線可跑）
python scripts/01_train_source.py --smoke
python scripts/02_eval_cifar_c.py --smoke --ckpt <上一步產生的 checkpoint>

# 訓練：CIFAR-10、非互惠 30% 雜訊
python scripts/01_train_source.py --dataset cifar10 --run ce-noisy-50k \
    --noise-type asym --noise-rate 0.30 --seed 2026

# 評測：BN-Adapt 與 TENT
python scripts/02_eval_cifar_c.py --ckpt <checkpoint 路徑> --dataset cifar10 \
    --cifar-c-root <CIFAR-10-C 目錄> --methods none bn_adapt tent
```

CIFAR-10/100 會由 torchvision 自動下載；CIFAR-10-C／100-C 請自行下載（Hendrycks & Dietterich, 2019）。
結果寫入 `results/*.jsonl`，每筆含 `pass_rate`、`n_steps`、`skipped_batches`，可偵測熵閾值造成的「完全沒更新」。

## 限制

所有結果皆來自單一訓練設定（ResNet-18、40 epoch）。Oracle 偏移校正使用了標籤，僅作為上界參考。
