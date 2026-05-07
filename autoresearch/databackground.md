# 資料背景與切分規則（autoresearch 共用參考）

本檔案是 `program.md` / `data_program.md` / `debug_program.md` 在規劃 trial 之前
**首要查閱**的事實來源。記錄資料切分契約、各 config 的 kline 數量、以及任何
影響「能訓練多久 / valid 多大 / test 多大」的預設參數。

當 `modules/load_data.py` 的切分邏輯或 `modules/params.py` 的預設值變動時，**必
須同步更新本檔案**並在訓練報告中提示行為變更（避免歷史 trial 的指標被誤用）。

> **歷史警示**：此檔案於 commit `59cc184` 建立。在該 commit 之前，
> `prepare_all_data()` 的 valid 段是 hardcoded `2020-08-20` 起算，且**完全被
> train 包住**（valid 是 train 的子集）。任何 commit 早於 `59cc184` 的訓練
> 報告，其 `valid_sharpe` 都是「在已被訓練的資料上評估」，不可作為泛化指標
> 與本表後產出的 trial 比較。

---

## 1. 預設參數（[modules/params.py](../modules/params.py) `DataConfig`）

| 欄位                     | 預設值       | 說明                                            |
| ------------------------ | ------------ | ----------------------------------------------- |
| `train_end_date`         | `2022-01-01` | train_full 結束（不含此日當天的後續資料）       |
| `test_start_date`        | `2022-01-01` | test 起始（含此日及之後）                       |
| `train_valid_split_rate` | `0.7`        | train_full 內 train 段比例（剩餘 0.3 為 valid） |

---

## 2. BTCUSDT 1MIN raw（預設參數下的 kline 數量）

資料來源： BTCUSDT_1min 有下列數量的 kline, 這邊不計算 data process 後的 Features。（套用預設值）：

| Split    | 數量          | 比例（總資料） | 時間範圍                            |
| -------- | ------------- | -------------- | ----------------------------------- |
| train    | **1,604,629** | 39.67%         | 2017-08-17 04:00 ~ 2020-09-09 11:35 |
| valid    | **687,699**   | 17.00%         | 2020-09-09 11:36 ~ 2021-12-31 23:59 |
| test     | **1,752,401** | 43.33%         | 2022-01-01 00:00 ~ 2025-05-02 00:00 |
| **合計** | **4,044,729** | 100%           | 三段互斥涵蓋全資料                  |

**train_full 內部比例**：train ÷ train_full = 0.7000；valid ÷ train_full = 0.3000。

### 3 衍生數量參考（給程式自動化計算 timesteps / n_steps 時用）

| 參考量                                     | 值                               |
| ------------------------------------------ | -------------------------------- |
| train 段每天 kline 數（1MIN，24h × 60min） | 1,440                            |
| train 段約等於                             | ~1,114 天 ≈ 3.05 年              |
| valid 段約等於                             | ~478 天 ≈ 1.31 年                |
| test 段約等於                              | ~1,217 天 ≈ 3.33 年              |
| `total_timesteps=3e6` 對 train 的繞行次數  | 3e6 / 1,604,629 ≈ **1.87 epoch** |
| `total_timesteps=6e7` 對 train 的繞行次數  | 6e7 / 1,604,629 ≈ **37.4 epoch** |


## 5. 給 autoresearch 程式的使用指引

### 5.1 規劃階段

- 計算 `total_timesteps` 預算前，先在本檔案查 train 段 kline 數，確認
  「相對於 train 段，要繞幾個 epoch」。BTC 1MIN 預設下 `3e6` 約等於 1.87
  epoch，僅夠粗略掃描；要做精細收斂建議 ≥ `3e7`（≈18.7 epoch）。
- valid 段與 test 段的數量差會影響 Hold-out 失敗判斷的統計穩健度；BTC
  1MIN 下 valid 約 0.69M、test 約 1.75M，test 約為 valid 的 2.5 倍 ——
  Hold-out `test_sharpe ≥ valid_sharpe × 0.80` 的容差合理。

### 5.2 訓練命令

不需要在訓練命令傳入 `train_end_date` / `train_valid_split_rate` ——
`configs/*.yaml` 都未覆寫，皆走 `params.py` 預設。
若 trial 的目的就是調整 split 行為（例如 ablation `rate=0.8`），需在報告
明確標示，且該 trial 的指標**不可與本表預設下的歷史 trial 直接比較**。

### 5.3 Bug 調查（debug_program）

`logs/{project}/trade_log_*.csv` 的長度對應 evaluate 階段的 split 大小：
- `--run.evaluate_data train`：~1.6M rows（BTC 1MIN）
- `--run.evaluate_data validate`：~0.69M rows
- `--run.evaluate_data test`：~1.75M rows

若 trade_log 長度與本表預期相差 > 5%，極可能 split 邏輯又被破壞，
需先檢查 [modules/load_data.py](../modules/load_data.py) 是否回退到舊版
hardcoded 行為。
