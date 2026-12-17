# 訓練標籤含方向性錯誤時，測試時適應的失效模式

**Failure Modes of Test-Time Adaptation under Directional Label Noise**

國立彰化師範大學 電子工程學系 實務專題｜洪煒勳（Wei-Hsun Hung）｜指導教授：張孟洲（Meng-Chou Chang）

📄 [專題報告（PDF）](docs/report_zh.pdf)｜🖼️ [中文海報](docs/poster_zh.pdf)｜🖼️ [English poster](docs/poster_en.pdf)｜🌐 [English README](README_en.md)

---

## 摘要

測試時適應（TTA）讓已部署的模型僅以無標籤的現場資料即時調整，但既有研究幾乎都預設來源模型以乾淨標籤訓練。本專題以 ResNet-18 在 CIFAR-10/100-C 上檢驗此預設（約 60 次來源模型訓練、逾一萬筆評測），發現一個兩層的決定結構：

1. **會不會出事**：取決於單一類別邊界的翻轉率（失效門檻落在 30% 與 37.5% 之間）。
2. **有多糟**：取決於雜訊是否單向（非互惠）。

僅 8% 的整體雜訊集中在兩條邊界、每條 40%，就使 TENT 在乾淨影像上比 BN-Adapt 低 7.23 個百分點。在 asym30、severity 5（TENT 為 −5.16）上，改由特徵空間的類別原型取得適應訊號，可達 +2.86 個百分點。

<p align="center"><img src="docs/figures/failure_mode_schematic.png" width="720"><br>
<sub>失效模式示意：方向性雜訊使分類邊界位移，TENT 再沿同方向推得更遠（示意圖，非實驗數據）</sub></p>

## 主要結果

**第一層：會不會出事。** 乾淨影像上，單一邊界翻轉率 30% 的條件都不失效，≥ 37.5% 的全部失效，與整體雜訊率無關。

<p align="center"><img src="docs/figures/layer1_threshold.png" width="620"></p>

**第二層：有多糟。** 同樣 40% 的翻轉率，非互惠（A→B）比互惠（A↔B）更傷：severity 5 為 2.2 倍，乾淨影像為 10.6 倍。

<p align="center"><img src="docs/figures/layer2_zh.png" width="440"></p>

**機制與解法。** 用 oracle logit 偏移扣掉邊界位移後，TENT 反而超越基準 3.14 個百分點（上界，需目標域標籤）；改用特徵空間的類別原型取得訊號，不需標籤即可達 +2.86 個百分點。四種取自分類器輸出的訊號都比基準差。

<p align="center">
<img src="docs/figures/causal_zh.png" width="400">
<img src="docs/figures/signals_zh.png" width="400"></p>

<sub>除另註明外：CIFAR-10 asym30（非互惠、單一類別 30%）、severity 5、15 種腐蝕 × 3 個種子的平均；誤差線為 ±1 SD。</sub>

## 實驗設定

| 項目 | 內容 |
| :-- | :-- |
| 資料集 | CIFAR-10／100 及 CIFAR-10-C／100-C（15 種腐蝕，severity 0–5） |
| 標籤雜訊 | 非互惠（A→B）、互惠（A↔B）、CIFAR-100 sink（單一類別 10–50%）；對稱 30%；instance-dependent；真實標註 CIFAR-N |
| 模型 | ResNet-18（32×32 版），40 epoch，多數條件 3 個種子 |
| 比較方法 | BN-Adapt、TENT、熵篩選（EATA 式）、信心加權、類別原型 |
| 指標 | reversal = TENT 準確率 − BN-Adapt 準確率（個百分點），負值即 TTA 更差 |

## 專案結構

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
  01_train_source.py      以含雜訊標籤訓練來源模型
  02_eval_cifar_c.py      在 CIFAR-C 上評測各 TTA 方法
  figures/make_charts.py  重畫海報與 README 的長條圖
results/     實驗原始結果（JSONL，每列一次評測）
tests/       pytest 單元測試
docs/        報告、海報、圖片
```

## 使用方式

```bash
pip install -r requirements.txt

# 單元測試（不需下載資料集）
pytest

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

## 結果數據

`results/` 收錄報告用到的原始評測紀錄，每列一筆（資料集、雜訊設定、種子、腐蝕、嚴重度、適應方法、準確率、ECE、NLL 等）。報告與海報的數字都可由這些檔案重算，例如 reversal 為同一組（種子、腐蝕、嚴重度）下 `tent` 與 `bn_adapt` 的 `acc` 差。

| 檔案 | 內容 |
| :-- | :-- |
| `main.jsonl` | 主實驗：clean（含不同訓練集大小）、sym30、asym30（CIFAR-10／100） |
| `reciprocal30.jsonl`、`reciprocal40.jsonl` | 互惠雜訊 |
| `c100_sink.jsonl` | CIFAR-100 非互惠 sink |
| `asym2class40.jsonl` | 只汙染兩條邊界（整體 8%） |
| `dose_response.jsonl` | 翻轉率劑量反應 |
| `existing_defenses.jsonl` | 信心加權與類別原型兩種適應訊號 |
| `bias_correction.jsonl` | logit 偏移因果干預 |
| `cifar_n.jsonl`、`instance_dep.jsonl` | 真實標註與 instance-dependent 雜訊 |
| `vgg_generalization.jsonl` | VGG-11-BN 架構對照 |

## 限制

所有結果皆來自單一訓練設定（ResNet-18、40 epoch）。Oracle 偏移校正使用了標籤，僅作為上界參考。

## 授權與引用

程式碼採 [MIT 授權](LICENSE)。報告、海報與圖片的著作權屬作者所有。引用格式見 [CITATION.cff](CITATION.cff)。
