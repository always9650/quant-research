# Phase 2'(a) Report — V3 HLC3 / MultiScaleRange Features MI Re-test

> 對應 [phase1_oracle_ceiling.md §8](./phase1_oracle_ceiling.md) 提出的第一步 pivot 路徑。
> 產出時間: 2026-05-30。
> 目的: 驗證 V3 cache 的 HLC3 family + MultiScaleRange features 能否將 features-MI（vs oracle `best_target_flat`）推至 ≥ 0.05 門檻；若不能則跳 Phase 2'(b) 多 timeframe broadcast。

## 摘要

| 軸 | Go 門檻 | 實測 | 判定 |
|---|---|---|:---:|
| 任一 V3-new 特徵 MI(best_target_flat) | ≥ 0.05 | **0.0131**（RSI_HLC3_100 為最高）| ❌ |
| 與 V2 baseline 最高 MI 對比 | 顯著提升 | V3 最高 0.0131 vs V2 最高 0.0135 | **V3 略低** |

**Verdict: NoGo**。V3 cache 的 HLC3 / MultiScaleRange features **不僅無法突破 0.05 門檻，且略遜於 V2 baseline 的 RSI_100**。

→ **跳 Phase 2'(b)**：多 timeframe broadcast（1H / 4H RSI、Regime tag 下放進 1MIN observation）。

---

## §1 實驗設定

- Oracle 來源: 重新生成的 Phase 1 D=60 valid parquet (`BTCUSDT_1min_D60_valid.parquet`, n=687,699 valid bars)
- V3 cache: `Datas/BTCUSDT_1min_v3.npy`（4,044,629 × 108 columns，2026-05-30 重新生成）
- Target: `best_target_flat` ∈ {SHORT, FLAT, LONG}（current_pos=FLAT 時的最優開倉決策）
- MI 估計: sklearn `mutual_info_classif`，sub-sample n=50,000，固定 seed=0
- 對照組: V2 baseline 14 個 strong_test features（與 Phase 1 §3 一致）
- 實驗組: V3-exclusive 26 個 features
  - HLC3 family: RSI / BB_Width / BB_Position / Skew / Kurt / Autocorr / Momentum (windows 20/50/100)
  - MultiScaleRange: MS_Range / MS_BodyRatio (周期 1/5/30/240/1440)

## §2 結果

### Top 15 by MI（V2 + V3 混排）

| feature | n | MI | group |
|---|---:|---:|---|
| **RSI_100** | 687,639 | **0.01351** | V2_baseline |
| RSI_HLC3_100 | 687,639 | 0.01307 | V3_new |
| Regime_Quadrant_100 | 687,639 | 0.01261 | V2_baseline |
| BB_Position_100 | 687,639 | 0.00826 | V2_baseline |
| BB_Position_HLC3_100 | 687,639 | 0.00746 | V3_new |
| Skew_HLC3_State_50 | 687,639 | 0.00732 | V3_new |
| Skew_HLC3_State_20 | 687,639 | 0.00709 | V3_new |
| Regime_Trend_100 | 687,639 | 0.00587 | V2_baseline |
| Momentum_HLC3 | 687,639 | 0.00466 | V3_new |
| BB_Width_HLC3_100 | 687,639 | 0.00424 | V3_new |
| Autocorr_HLC3_State_100 | 687,639 | 0.00416 | V3_new |
| Skew_HLC3_State_100 | 687,639 | 0.00374 | V3_new |
| Kurt_HLC3_State_100 | 687,639 | 0.00358 | V3_new |
| Kurt_HLC3_State_50 | 687,639 | 0.00349 | V3_new |
| RSI_50 | 687,639 | 0.00332 | V2_baseline |

詳見 [features_mi_D60_valid_v3.tsv](./features_mi_D60_valid_v3.tsv)。

### MS_Range / MS_BodyRatio family（V3 獨有，已知 Layer 1 |IC| 0.035–0.037）

| feature | MI |
|---|---:|
| MS_Range_5 | 0.00221 |
| MS_BodyRatio_240 | 0.00210 |
| MS_Range_30 | 0.00155 |
| MS_BodyRatio_30 | 0.00085 |
| MS_BodyRatio_1 | 0.00070 |
| MS_Range_1440 | 0.00065 |
| MS_Range_240 | 0.00053 |
| MS_BodyRatio_5 | 0.00000 |
| MS_BodyRatio_1440 | 0.00000 |
| MS_Range_1 | 0.00000 |

**所有 MS_* features MI < 0.003**。

## §3 解讀

### 3.1 HLC3 vs Close-only 的 information 等價性

對 oracle decision target 而言，HLC3 typical price 衍生的 RSI / BB / 統計量**幾乎與 close-only 版本提供相同信息**：

| 配對 | V2 MI | V3 (HLC3) MI | 差距 |
|---|---:|---:|:---:|
| RSI_100 vs RSI_HLC3_100 | 0.01351 | 0.01307 | -0.0004 |
| BB_Position_100 vs BB_Position_HLC3_100 | 0.00826 | 0.00746 | -0.0008 |
| RSI_50 vs RSI_HLC3_50（V3 only） | 0.00332 | n/a | – |

兩者 MI 接近且 V2 略勝。這對應 Layer 1 |IC| 報告中 RSI_100 與 RSI_HLC3_100 同為 -0.0577：**HLC3 對 forward direction prediction 不增訊號**。

### 3.2 MultiScaleRange 失效

`MS_BodyRatio` / `MS_Range` 在 Layer 1 |Test IC| 報告中標為 strong_test（0.035–0.037），但對 oracle decision 的 MI ≤ 0.003。

可能原因：
- Layer 1 |IC| 衡量「特徵與下一步 forward return 的線性相關」
- MI 衡量「特徵與多步 oracle 最優決策的整體訊息量」
- 二者不等價——|IC| 可在線性相關下捕捉到 noise-correlated 結構；但這結構不足以區辨「未來 60 bar 內的最佳 target_state」
- → **Layer 1 |IC| 是 necessary but not sufficient gate**；MI vs oracle 是更嚴格的 information bound

### 3.3 強化 L-MO02 結論

baseline.md §C-5 L-MO02 假設：「V2 全 14 個 strong_test features 對 oracle entry 決策 MI 全部 < 0.02 ——所有 close-only OHLC 的無狀態 lossy 壓縮同類數學變換都觸頂同一 ceiling」。

本實驗**進一步證實**：
1. V3 加入 HLC3 typical price 通道 → 屬於「同類 lossy 壓縮，只是 input pixel 由 close 改成 (H+L+C)/3」→ 落在同一 ceiling
2. V3 加入 MultiScaleRange (HL range / body ratio) → 屬於「不同 pixel，但仍是無狀態 lossy 壓縮」→ 落在同一 ceiling
3. **L-MO02 升級**：不只「close-only」會觸頂；任何**「過去 OHLC 的無狀態變換」**都觸頂

→ 突破必須來自**新的隨機變數來源**：
- (2b) 多 timeframe broadcast（1H/4H 的 RSI/Regime → 1MIN observation）：對 1MIN agent 來說是「看不到的歷史聚合」
- (2c) 外部資料源（funding rate / OI / spot-perp basis）：完全新的訊息流

## §4 Phase 2'(b) 啟動準備

### 4.1 (2b) 設計重點

| 項目 | 內容 |
|---|---|
| 新 features | 1H-aggregated: RSI_100_1H, Regime_Trend_100_1H, MS_Return_60_1H, BB_Position_100_1H；4H 同樣 |
| 計算方式 | 對每個 1MIN bar，broadcast「**最近完成的** 1H/4H bar」的特徵（避開 lookahead leakage）|
| Cache 策略 | 新增 `BTCUSDT_1min_v3_mtf.npy`（V3 + multi-TF broadcast columns） |
| 測試方法 | 同本報告：用同一個 Phase 1 oracle D60 valid parquet 算 MI |
| Go 門檻 | 任一 multi-TF feature MI ≥ 0.05；最高 MI ≥ 0.1 為 strong Go |
| NoGo → (2c) | 全部 < 0.05 → 跳外部資料源 |

### 4.2 程式碼變更範圍預估

| 檔案 | 變更類型 | 估時 |
|---|---|---|
| `modules/processors/realtime_dataprocessor_v3.py` | 加 multi-TF broadcast 子模組或獨立新 processor | 1–2 天 |
| `modules/processors/core/multi_timeframe.py` (新) | resample 1MIN → 1H/4H 算特徵 → forward-fill broadcast 回 1MIN | 1 天 |
| `tools/process2npy.py` | 新增 v3_mtf suffix 分派 | 0.5 天 |
| `tools/mcts_oracle/oracle_analyzer_mtf.py` | 鏡像本 analyzer，換特徵列表 | 0.5 天 |
| `modules/load_data.py` `_resolve_npy_suffix` | 加 mtf 處理 | 0.5 天 |
| **總計** | | **3–5 天** |

### 4.3 Leakage 紅線

依 design.md §1.2，**multi-TF broadcast 必須只用「已完成的歷史 bar」**：
- bar t 的 1H feature = 距 t 最近的 **完整** 1H bar（不含 t 自己所在的進行中 1H 視窗）
- 否則 bar 在 1H 內前 59 個 1MIN bar 會「偷看」自己 1H 視窗的後續
- 實作必須在 resample 後做 `.shift(1)` 或同等操作

## §5 Open Questions 更新

新增到 design.md §5 候選：

| ID | 問題 |
|---|---|
| OQ-09 | Multi-TF broadcast 對 oracle MI 的 lift（vs V3 baseline 0.013）？ |
| OQ-10 | 若 (2b) MI 仍 < 0.05，(2c) funding rate broadcast 的 MI 級別？ |
| OQ-11 | 是否該重新檢視 Layer 1 |IC| 與 oracle MI 的相關性矩陣，作為未來特徵篩選的更嚴 gate？ |

## §6 對 baseline.md 的增補建議

請在 §C-5 補一條：

> **L-MO04**: Phase 2'(a) V3 HLC3 / MultiScaleRange features MI 重測同樣 NoGo（最高 RSI_HLC3_100 = 0.0131，略低於 V2 RSI_100 0.0135；MS_BodyRatio/MS_Range MI ≤ 0.003）。**升級 L-MO02**：不只「close-only 的無狀態壓縮」觸頂，任何「過去 OHLC 的無狀態變換」（含 HLC3、HL range、body ratio）皆觸頂同一 information ceiling。突破必須來自新訊息源（multi-TF broadcast 或外部資料）。
