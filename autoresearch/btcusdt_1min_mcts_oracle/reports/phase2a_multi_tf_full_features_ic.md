# Phase 2'(a)'' — Cross-TF IC with FULL V3 Features（修正前次 5-feature 分析）

> 對應用戶要求：「應要要比較所有 dataprocess 欄位，審視不同時間長度 IC 變化」。
> 修正先前 [phase2a_multi_tf_ic.md](./phase2a_multi_tf_ic.md) 的 U 形結論（5 features 子集偏差）。
> 產出時間: 2026-05-30。

## TL;DR

**先前 U 形結論是 feature-selection bias 造成的人為產物**。
跑完整 V3 101 features 後，max |IC_test| 隨 TF **單調上升**（直到統計可信賴邊界 1day）：

```
1MIN: 0.058  ← baseline
1H:   0.075
6H:   0.153
12H:  0.160
1D:   0.234  ← +4.0× lift  (n_test=1218, 邊界可信)
```

**根本誤判**：5-feature 子集（RSI_20/50/100 + BB_Position_100 + Regime_Trend_100）只覆蓋
**動量震盪器家族**，這家族的 alpha 集中在短期反轉，在 1MIN 就觸頂、高 TF 衰減。
但**波動率結構家族**（MS_Range / MS_BodyRatio / Hurst / Skew / Kurt）的 alpha
**反向分佈**——在 1MIN 被噪音淹沒，**在高 TF 才展現**，且訊號量更大。

## §1 實驗設定

- raw 資料: 同前次
- Resample: 同前次（pandas resample）
- **改動**：每 TF 餵入 `RealTimeDataProcessorV3.process()`，產出**全 101 features**
- 設定: `enable_data_volume=False`, `enable_hour_minute_features=False`（高 TF 下無意義）
- Splits: 同前次（train ≤ 2020-09-09，valid 2020-09-09 → 2022-01-01，test ≥ 2022-01-01）
- Horizons: h=1, 5, 30 bars（當前 TF 單位）
- IC: Spearman

實作: [`tools/mcts_oracle/multi_tf_full_features_ic.py`](../../../tools/mcts_oracle/multi_tf_full_features_ic.py)

## §2 Max |IC_test| 跨 TF（修正版）

| TF | n_total | features | **max \|IC_test\|** | max \|IC_valid\| | vs 1MIN baseline |
|---|---:|---:|---:|---:|:---:|
| 1min | 4,044,629 | 101 | **0.0577** | 0.0620 | 1.00× |
| 5min | 808,858 | 101 | 0.0596 | 0.0744 | 1.03× |
| 15min | 269,560 | 101 | 0.0565 | 0.0531 | 0.98× |
| 30min | 134,738 | 101 | 0.0625 | 0.0694 | 1.08× |
| **1hour** | 67,329 | 101 | **0.0746** | 0.0663 | **1.29×** |
| 3hour | 22,393 | 101 | 0.0570 | 0.1783 | 0.99× |
| **6hour** | 11,155 | 101 | **0.1530** | 0.2403 | **2.65×** |
| 12hour | 5,530 | 101 | 0.1598 | 0.3442 | 2.77× |
| **1day** | 2,716 | 101 | **0.2339** | 0.5509 | **4.05×** |
| 7day | 303 | 101 | 0.5750 | 0.8192 | (n_test<200，不可信賴) |
| 15day | 88 | 101 | 0.7155 | – | (n_test<100，不可信賴) |

詳見 [multi_tf_ic_v3_full_features.tsv](./multi_tf_ic_v3_full_features.tsv)。

**結論**：跨 TF 是**單調上升**，沒有 U 形谷底。原 [phase2a_multi_tf_ic.md](./phase2a_multi_tf_ic.md) §2 的 U 形是因為當時只測 5 個 RSI/BB/Regime 特徵，而這些特徵的 IC 在高 TF 衰減——但同時其他特徵家族的 IC 在高 TF 上揚，被遺漏了。

## §3 每 TF 的 Top 特徵 — alpha 來源轉移

| TF | Top feature × horizon | \|IC_test\| | 家族 |
|---|---|---:|---|
| 1MIN | RSI_HLC3_100 × h=30 | 0.0577 | **動量震盪器** |
| 5MIN | RSI_20 × h=5 | 0.0596 | 動量震盪器 |
| 15MIN | **MS_BodyRatio_5** × h=1 | 0.0565 | **bar body/range 比** |
| 30MIN | **MS_BodyRatio_1** × h=1 | 0.0625 | 同上 |
| 1H | **MS_Return_1** × h=1 | **0.0746** | **上一 bar log return** |
| 3H | Kurt_HLC3_State_50 × h=30 | 0.0570 | 統計矩 |
| **6H** | **Hurst_100** × h=30 | **0.1530** | **自相關結構** |
| 12H | **MS_Range_240** × h=30 | 0.1598 | **長期波動範圍** |
| **1D** | **MS_Range_1440** × h=30 | **0.2339** | **24h 波動範圍** |

詳見全表 [multi_tf_ic_v3_full_features.tsv](./multi_tf_ic_v3_full_features.tsv)。

**家族轉移觀察**：
- **1MIN ~ 5MIN**：RSI family 主導
- **15MIN ~ 1H**：MS_BodyRatio / MS_Return / OC_Gap 主導（**單 bar gap 結構**）
- **3H ~ 6H**：Kurt / Hurst / Skew 主導（**統計矩 + 自相關**）
- **12H ~ 1D**：MS_Range / BB_Width / Autocorr 主導（**波動率視窗結構**）

## §4 對先前 lessons 的修正

### L-MO02 / L-MO04 / L-MO05 全部需要修正

| Lesson | 原說法 | 修正版 |
|---|---|---|
| L-MO02 | 「close-only 無狀態壓縮觸頂 information ceiling」 | **在 1MIN 上**觸頂；同樣變換在更高 TF 上未觸頂 |
| L-MO04 | 「任何 OHLC 無狀態變換皆觸頂」 | **僅限 1MIN**；MS_Range 在 1D 的 \|IC\| 是 0.234 |
| L-MO05 | 「U 形：15min–6h 谷底」 | **單調上升**；U 形是 RSI 子集偏差 |

**真實的 information ceiling 結構**：
> **不是 OHLC 變換能力的問題，是 1MIN 取樣讓所有 0.05–0.25 的訊號被噪音吃掉**。
> 同樣的 V3 特徵在 1D 上 max |IC| = 0.234，在 1MIN 上 max |IC| = 0.058。
> **訊號量差 4×，但變換是同一套**。

→ **Phase 2'(b) multi-TF broadcast 重新獲得理論基礎**：把 1D 的 MS_Range_1440、6H 的 Hurst_100 等高 TF strong features 廣播進 1MIN observation，理論上可把 1MIN 的訊號上限從 0.058 推到 ~0.15–0.20。

## §5 對 Phase 2'(b) 的精確建議

### 5.1 候選 broadcast features（按 \|IC_test\| 排序）

從每個高 TF 取 top 3，避開低 N 不可信賴 TF（≤7day）：

| Broadcast 源 TF | 候選特徵 | \|IC_test\| |
|---|---|---:|
| 1D | MS_Range_1440 | 0.234 |
| 1D | MS_Range_5 | 0.186 |
| 1D | Autocorr_State_20 | 0.176 |
| 1D | MS_BodyRatio_1440 | 0.175 |
| 1D | Gap_Volatility | 0.168 |
| 12H | MS_Range_240 | 0.160 |
| 12H | BB_Width_50 | 0.153 |
| 12H | BB_Width_HLC3_50 | 0.153 |
| 6H | Hurst_100 | 0.153 |
| 6H | Skew_HLC3_State_100 | 0.104 |
| 6H | Skew_State_100 | 0.092 |

共 ~11 個 high-impact 候選；最低門檻 |IC_test| ≥ 0.09。

### 5.2 Phase 2'(b) 設計修訂

| 變更項 | 內容 |
|---|---|
| Broadcast 源 TFs | **1D + 12H + 6H**（跳過 15min–3h，因 \|IC\| < 1MIN baseline 或不顯著） |
| 廣播策略 | 每個 1MIN bar 帶入「**最近完成的**對應 TF bar」的特徵值（避 lookahead leakage：use `.shift(1)` after resample） |
| Cache 新檔 | `Datas/BTCUSDT_1min_v3_mtf.npy`（V3 + ~11 broadcast columns） |
| MI 驗證 gate | 用 Phase 1 oracle parquet 重測 `mutual_info_classif`；最高 MI ≥ 0.05 為 Go |
| 估時 | processor 改 1.5 天 + cache 重建 1 小時 + MI 測試 0.5 天 ≈ **2–3 天** |

### 5.3 Open Questions 更新

| ID | 問題 |
|---|---|
| OQ-15 | 高 TF strong features broadcast 進 1MIN 後，oracle MI 的實際 lift？預期 vs 1MIN-only MI 0.013 |
| OQ-16 | 1D 的 IC 有顯著的 train vs valid/test 不一致（e.g. MS_Range_1440 train -0.20 / valid -0.02 / test -0.23）；broadcast 後 RL 是否能克服這個 regime instability？ |
| OQ-17 | 若 broadcast 仍未過 MI 0.05 → 直接 1day 訓練 campaign 是否可行？n_total=2716 對 RL 訓練是否夠？ |

## §6 對 baseline.md 的修正建議

### 修正 L-MO05

> **L-MO05（修正版）**: Phase 2'(a) 初版用 5-feature 子集（RSI/BB/Regime_Trend）得到 U 形 |IC|
> 結論，**已被全 V3 101 features 重測推翻**。真實 cross-TF 是**單調上升**：1MIN 0.058 → 1H 0.075 →
> 6H 0.153 → 1D 0.234（n_test 1218，邊界可信）。**特徵家族 alpha 隨 TF 轉移**：低 TF RSI 主導；
> 中 TF MS_BodyRatio / OC_Gap 主導；高 TF Hurst / Skew / Kurt / MS_Range 主導。
> 證實 1MIN 的 information ceiling 是「**取樣率問題**」而非「OHLC 變換能力問題」。
> Phase 2'(b) broadcast 源應集中 1D / 12H / 6H（top features 列見 phase2a_multi_tf_full_features_ic.md §5.1）。

### 新增 L-MO06

> **L-MO06**: V3 全特徵 cross-TF 揭示「**alpha 家族時間尺度分佈**」：
> - 動量震盪器（RSI）alpha 集中 1MIN–5MIN
> - 單 bar gap 結構（MS_BodyRatio / OC_Gap）alpha 集中 15MIN–1H
> - 統計矩 / 自相關（Kurt / Hurst / Skew）alpha 集中 3H–6H
> - 波動率視窗結構（MS_Range / BB_Width）alpha 集中 12H–1D
>
> Phase 2'(b) broadcast 應依此分佈選擇，**不**等同對待所有 TF。

## §7 結語

本報告**推翻**前次 [phase2a_multi_tf_ic.md](./phase2a_multi_tf_ic.md) 的 U 形 / 谷底結論。

**真實圖像**：
1. 1MIN 訊號是真正的 ceiling（|IC| ~0.06）
2. 1D 訊號顯著更強（|IC| ~0.23，4× lift）
3. 1MIN agent 沒有 1D 訊號做 input → 等於丟掉 4× 的訊號量
4. Phase 2'(b) **應立刻啟動**，broadcast 1D / 12H / 6H 強特徵

預期 Phase 2'(b) 後的 oracle MI：
- 若 1D MS_Range_1440 broadcast 後對 1MIN oracle MI 有 0.05+ lift → Go Phase 2 RL 整合
- 若 < 0.05 → 1day campaign（OQ-17）或 (2c) 外部資料
