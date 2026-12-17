# tests/

設計原則：**優先測「不會報錯的錯」**。會報錯的 bug 自己會現形；這裡的測試守的是「跑得出數字，但結論是錯的」那類問題，例如熵閾值把每個 batch 都濾掉、TTA 一步都沒更新，卻照樣寫出結果。

| 測試檔 | 守的是什麼 |
| :-- | :-- |
| `test_models_resnet.py` | 32×32 版 ResNet-18 的改動、forward 不改狀態、checkpoint 讀寫 |
| `test_models_vgg.py` | VGG-11-BN 對照架構 |
| `test_data_noise.py` | 實際翻轉率等於標稱值、不會翻回原類別、各種雜訊結構（非互惠、互惠、sink） |
| `test_data_cifar_c.py` | CIFAR-C 的 severity 切片與載入；嚴重度越高，與乾淨影像的距離越大 |
| `test_adapt_tent.py` | TENT 只更新 BN 仿射參數、熵閾值靜默失效時有紀錄可查 |
| `test_adapt_eata.py` | 熵篩選門檻與通過率 |
| `test_adapt_confidence_weighted.py` | 信心加權 |
| `test_adapt_prototype.py` | 類別原型的計算與適應 |
| `test_adapt_bias_correction.py` | logit 偏移校正 |
| `test_metrics_nri.py`、`test_metrics_prediction_proxy.py` | 雜訊結構指標 |
| `test_results_schema.py` | 必填欄位、append-only、斷線續跑 |
| `test_train_coteaching.py` | Co-teaching 對照 |

## 執行

```bash
pytest                      # 預設排除需要真實資料的 slow 測試，用 conftest.py 造的小假資料集
CIFAR10_C_ROOT=data/cifar/CIFAR-10-C CIFAR100_C_ROOT=data/cifar/CIFAR-100-C \
  pytest -m slow            # 只跑真實 CIFAR-C 資料的測試
```

`conftest.py` 的假資料集刻意放了 `gaussian_noise` 與 `contrast` 兩種方向相反的腐蝕：對比壓縮會讓像素變異數「下降」，所以「嚴重度越高、變異數越大」這種錯誤的不變量會被抓出來。
