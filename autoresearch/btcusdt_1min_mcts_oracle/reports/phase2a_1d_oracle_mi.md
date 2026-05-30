# Phase 2'(a)''' — 1D Oracle MI 驗證

> 對應 [phase2a_multi_tf_full_features_ic.md §6 OQ-12 / §7 路徑 A](./phase2a_multi_tf_full_features_ic.md)。
> 直接測試「1D 取樣的 features 對 1D oracle 決策」的 MI，與 Phase 1 的「1MIN features 對 1MIN oracle」MI 對比。
> 產出時間: 2026-05-30。

## TL;DR

| 指標 | 1MIN baseline | 1D 實測 | 比例 |
|---|---:|---:|:---:|
| Best features-MI(best_target_flat) | 0.0135 (RSI_100) | **0.0466** (Open_Position_vH100) | **3.45×** |

**Verdict: 邊界 Go**——3.45× lift 顯著但**未過 0.05 安全 Go 門檻**；且 n_valid=458 → MI 估計有 ±0.01–0.02 noise。

**含意**：
- **1day campaign（path C）邊際可行**——訊號量比 1MIN 強得多，但 n_total=2816 對 RL 收斂與 test split 1198 對統計檢驗都是邊界值
- **Phase 2'(b) broadcast（path B）為主路徑**——目標把 1D MS_Range_1440 / Autocorr 等強特徵廣播進 1MIN observation，使 1MIN agent 直接拿到 1D 級別的訊息

## §1 實驗設定

- raw: `Datas/BTCUSDT_1min_raw.npy`（4,044,729 bars）
- Resample: pandas `resample('1D').agg(OHLC)`，結果 **2,816 bars**（2017-08-17 → 2025-05-02）
- Splits: 同前次（train ≤ 2020-09-09, valid 2020-09-09→2022-01-01, test ≥ 2022-01-01）
  - train: ~1100 bars
  - valid: ~480 bars
  - test: ~1200 bars
- DP solver: 重用 `tools/mcts_oracle/dp_solver.py`，cost=0.0007/side, lev=50, pos_ratio=0.85
- D values: {10, 20, 30, 60}（10–60 天 lookahead）
- Features: `RealTimeDataProcessorV3.process()` on 1D，105 columns（含 OHLC）
- MI: sklearn `mutual_info_classif` per feature

實作: [`tools/mcts_oracle/oracle_analyzer_1d.py`](../../../tools/mcts_oracle/oracle_analyzer_1d.py)

## §2 Oracle 策略結構（與 1MIN 對比）

### Entry decision 分佈

| TF | SHORT% | FLAT% | LONG% | 含意 |
|---|---:|---:|---:|---|
| 1MIN (Phase 1) | 25.3% | **52.6%** | 22.1% | 高 FLAT 比例：noisy 環境下選不開倉 |
| 1D D=20 valid | 44.4% | **3.4%** | 52.2% | 幾乎不 FLAT：每日都有方向訊號 |

→ **完全不同的策略結構**。1D oracle 認定「每天都該持倉，不是 LONG 就是 SHORT」；1MIN oracle 認定「多數時刻不該持倉」。
這呼應 BTC 1MIN 的市場本質（noise dominated），與 1D（趨勢結構顯著）。

### D 對 1D oracle 的影響

| D（天）| n_valid | SHORT/FLAT/LONG | n_FLAT 變化 |
|---|---:|---|---|
| 10 | 468 | 44/3/53 | – |
| 20 | 458 | 44/3/53 | 持平 |
| 30 | 448 | 46/3/51 | 持平 |
| 60 | 418 | 43/3/54 | 持平 |

→ D 對 1D 結構影響極微，**選 D=20**（一個月內視野，配合 BTC 週期）為代表進 MI 分析。

## §3 Top 15 V3 features × 1D oracle MI

| feature | n | MI |
|---|---:|---:|
| **Open_Position_vH100** | 458 | **0.04659** |
| Autocorr_HLC3_State_50 | 458 | 0.03790 |
| BB_Position_HLC3_20 | 458 | 0.03443 |
| BB_Width_HLC3_20 | 458 | 0.03403 |
| Regime_VolHigh_20 | 458 | 0.03301 |
| Skew_State_20 | 458 | 0.03199 |
| BB_Width_HLC3_50 | 458 | 0.02832 |
| BB_Width_50 | 458 | 0.02731 |
| Kurt_State_100 | 458 | 0.02661 |
| Lower_Shadow | 458 | 0.02522 |
| HL_Gap_x_Hurst | 458 | 0.02454 |
| HL_Gap | 458 | 0.02454 |
| Return_5 | 458 | 0.02214 |
| RSI_HLC3_50 | 458 | 0.02084 |
| MS_Return_30 | 458 | 0.02066 |

詳見 [features_mi_1d_D20_valid.tsv](./features_mi_1d_D20_valid.tsv)。

**對比 Phase 1 1MIN top features**：

| 排名 | 1MIN MI（Phase 1）| 1D MI（本實驗）|
|:---:|---|---|
| #1 | RSI_100 — 0.0135 | **Open_Position_vH100 — 0.0466** |
| #2 | Regime_Quadrant_100 — 0.0063 | Autocorr_HLC3_State_50 — 0.0379 |
| #3 | Regime_Trend_100 — 0.0050 | BB_Position_HLC3_20 — 0.0344 |
| #4 | RSI_20 — 0.0045 | BB_Width_HLC3_20 — 0.0340 |
| #5 | Regime_Trend_50 — 0.0041 | Regime_VolHigh_20 — 0.0330 |

→ **完全不同的特徵集**：1MIN 由動量震盪器（RSI）主導，1D 由波動率結構（BB_Width, Vol regime, Autocorr）+ 位置 (Open_Position_vH100) 主導。完全印證 [L-MO06](../../../baseline.md)「alpha 家族時間尺度分佈」。

## §4 對 1day campaign（path C）可行性的評估

| 維度 | 1MIN baseline | 1D 實驗 | 評估 |
|---|---|---|:---:|
| Features-MI vs oracle | 0.0135 | 0.0466 | ✅ 3.5× lift |
| n_train | 1.6M | 1,100 | ❌ **1450× 少**，RL convergence 不保證 |
| n_test | 1.75M | 1,198 | ⚠ test split 統計力下降 |
| Test split coverage | ~3.3 年 | ~3.3 年 | ≈ 相同時間 |
| Trades per year(oracle) | ~100k | ~120 | 完全不同的策略類型 |
| 持倉週期 | 平均 < 1h | 平均 1+ 週 | **戰略級** vs 戰術級 |
| MI 安全裕度 | – | **0.0466 vs 0.05** | ⚠ 在誤差範圍內 |

**結論**：1day campaign **路徑邊際可行但風險高**。優先順序低於 Phase 2'(b)。

## §5 對 Phase 2'(b) 啟動的明確指引

### 5.1 為何 (b) 變成主路徑

| 路徑 | Pros | Cons |
|---|---|---|
| **(b) broadcast** | 保留 1MIN 訓練量（1.6M）+ 引入 1D 訊號（最強 MI 0.047）→ 期望 1MIN oracle MI 也 lift ~3× | 需新 processor + cache + leakage 防護 |
| (c) 1day campaign | 訊號量 3.5×；策略類型完全不同 | n_train 僅 1100，RL 收斂困難；MI 0.047 邊界 |

(b) 的關鍵期望：把 1D 已驗證的「Open_Position_vH100 / Autocorr / BB_Width」訊號（單獨 MI 0.03–0.05）**廣播進 1MIN observation**，使 1MIN agent 拿到複合訊號（理論上至少加總 0.03 級別 lift；組合可能更多）。

### 5.2 1D top features broadcast 候選（取代之前 phase2a_multi_tf_full_features_ic.md §5.1 的 |IC_test| 排序）

本實驗用 oracle MI 直接驗證，更可靠：

| Broadcast 候選 | 來源 TF | 單獨 MI(1D oracle) | broadcast 後預期效用 |
|---|:---:|---:|---|
| **Open_Position_vH100** | 1D | 0.0466 | 高 |
| Autocorr_HLC3_State_50 | 1D | 0.0379 | 高 |
| BB_Position_HLC3_20 | 1D | 0.0344 | 中高 |
| BB_Width_HLC3_20 | 1D | 0.0340 | 中高 |
| Regime_VolHigh_20 | 1D | 0.0330 | 中 |
| Skew_State_20 | 1D | 0.0320 | 中 |
| **MS_Range_1440** | 12H/1D | 0.234 (|IC|) | 高（|IC| 證據強，MI 待驗）|
| Hurst_100 | 6H | 0.153 (|IC|) | 中（換 6H 來源）|

→ Phase 2'(b) 廣播 **6–8 個 1D features + 1–2 個 6H/12H features**，避免 broadcast 過多引入噪音。

## §6 對 baseline.md 補充

### 新增 L-MO07

> **L-MO07**: 1D oracle DP + V3 features-MI 直接驗證 cross-TF 訊號上限：
> 1MIN baseline MI = 0.0135（Phase 1）→ **1D MI = 0.0466**（**3.45× lift**，Open_Position_vH100；n_valid=458）。
> 1D oracle 行為與 1MIN 截然不同：FLAT 比例 52% → 3%（每日皆有方向）。
> 1day campaign 路徑邊際可行但 RL 收斂風險高（n_train 僅 1,100）；**Phase 2'(b) broadcast 為主路徑**。

## §7 Open Questions 更新

| ID | 問題 | 緊迫性 |
|---|---|:---:|
| OQ-18 | broadcast 進 1MIN 後，1MIN oracle MI 能否從 0.0135 推至 0.04+？ | 高 |
| OQ-19 | 1D 的 Open_Position_vH100 為何排第 1，超過 RSI 系列？close vs 100 期 high 的位置是否暗示「**距離歷史頂部的多少**」是 1D 戰略訊號？ | 中（值得深挖） |
| OQ-20 | MI 估計 n=458 的不確定性：重跑 5 個 seed 看 std 是否 > 0.01？若是，0.0466 不一定真的 > 0.05 不安全 | 中 |
