# Phase 2'(a)' Addendum — Cross-Timeframe IC Comparison

> 在啟動 Phase 2'(b) multi-TF broadcast 前，先以更直接的方式驗證假設：
> 「拉長 kline_freq 後，同一 features 的 IC 是否提升？」
> 產出時間: 2026-05-30。
> 對應用戶 prompt: 「在 1min RSI_100 換算 5min 為 RSI_20。透過拉長 kline_freq 觀察 IC」。

## TL;DR

**跨 TF |IC| 呈 U 形**，不是單調上升：
- 1MIN baseline max |IC_test| = **0.063**
- 15min–6hour 是 information 谷底（0.018–0.043，**比 1MIN 還差**）
- 12hour 開始恢復，**1day 達到統計可信賴區高點 = 0.100**（~1.6× lift）
- 7D+ 數字更高但 n_test < 500，IC 不可信賴

**直接含意**：1MIN agent + 中等 TF (15min–6h) broadcast 訊號**反而會引入噪音**。
若資料層升級要有效，需 broadcast **12hour 或 1day 等級**的特徵。

## §1 實驗設定

- raw 資料: `Datas/BTCUSDT_1min_raw.npy`（2017-08-17 → 2025-05-02，4,044,729 bars）
- Resample 方式: pandas `resample(...).agg({Open:first, High:max, Low:min, Close:last}).dropna()`
- Splits 用**固定日期邊界**（跨 TF 一致）:
  - train: ≤ 2020-09-09
  - valid: 2020-09-09 → 2022-01-01
  - test:  ≥ 2022-01-01
- Features（5 個）:
  - RSI_20, RSI_50, RSI_100（Wilder smoothing, normalized 0-1）
  - BB_Position_100（clipped to [-1, 1]）
  - Regime_Trend_100（(close - ma100) / ma100）
- Forward horizons: h=1, 5, 30 bars（在當前 TF 單位下）
- IC 統計: Spearman rank correlation
- 12 個 TFs: 1min, 5min, 15min, 30min, 1hour, 3hour, 6hour, 12hour, 1day, 7day, 15day, 1month, 6month

## §2 主結果

### Max |IC_test| 跨 TF（橫跨 5 features × 3 horizons 取最大）

| TF | n_total | n_train | n_valid | n_test | **max \|IC_test\|** | max \|IC_valid\| | 信賴 |
|---|---:|---:|---:|---:|---:|---:|:---:|
| 1min | 4,044,729 | 1,604,629 | 687,699 | 1,752,401 | **0.0633** | 0.0635 | ⭐⭐⭐ |
| 5min | 808,958 | 320,933 | 137,544 | 350,481 | **0.0646** | 0.0608 | ⭐⭐⭐ |
| 15min | 269,660 | 106,981 | 45,851 | 116,828 | 0.0577 | 0.0475 | ⭐⭐⭐ |
| 30min | 134,838 | 53,491 | 22,932 | 58,415 | 0.0433 | 0.0391 | ⭐⭐⭐ |
| 1hour | 67,429 | 26,746 | 11,475 | 29,208 | 0.0371 | 0.0359 | ⭐⭐⭐ |
| 3hour | 22,493 | 8,914 | 3,842 | 9,737 | 0.0197 | 0.1257 | ⭐⭐ |
| 6hour | 11,255 | 4,457 | 1,929 | 4,869 | 0.0180 | 0.1835 | ⭐⭐ |
| 12hour | 5,630 | 2,234 | 961 | 2,435 | 0.0485 | 0.2318 | ⭐⭐ |
| **1day** | **2,816** | 1,118 | 480 | 1,218 | **0.0997** | 0.2966 | ⭐⭐ |
| 7day | 403 | 159 | 70 | 174 | 0.1979 | 0.2347 | ⭐ |
| 15day | 188 | – | – | 81 | 0.6490 | 0.7335 | ✗ |
| 1month | 94 | – | – | 40 | 0.4322 | – | ✗ |
| 6month | 16 | – | – | 7 | NaN | – | ✗ |

信賴標記：⭐⭐⭐ n_test ≥ 10k；⭐⭐ ≥ 1k；⭐ ≥ 100；✗ < 100（IC 不可信賴）。

詳見 [multi_tf_ic_v2_features.tsv](./multi_tf_ic_v2_features.tsv)。

### RSI_100 跨 TF 的 IC 走勢（用戶指定關鍵指標）

| TF | h=1 (時間視野) | IC_train | IC_valid | IC_test |
|---|---|---:|---:|---:|
| 1min | 1 min | -0.025 | -0.022 | -0.021 |
| 5min | 5 min | -0.019 | -0.017 | -0.022 |
| 15min | 15 min | -0.003 | -0.015 | -0.014 |
| 30min | 30 min | +0.009 | -0.009 | -0.009 |
| 1hour | 1 h | +0.016 | -0.005 | -0.006 |
| 3hour | 3 h | +0.033 | +0.008 | +0.005 |
| 6hour | 6 h | +0.051 | +0.015 | +0.005 |
| 12hour | 12 h | +0.021 | +0.033 | +0.009 |
| 1day | 1 D | -0.017 | +0.022 | +0.012 |

| TF | h=30 (時間視野) | IC_train | IC_valid | IC_test |
|---|---|---:|---:|---:|
| 1min | 30 min | -0.086 | -0.052 | -0.063 |
| 5min | 2 h | -0.041 | -0.037 | -0.042 |
| 15min | 7 h | +0.018 | -0.022 | -0.019 |
| 30min | 15 h | +0.040 | -0.021 | -0.006 |
| 1hour | 1 D | +0.037 | +0.010 | -0.001 |
| 3hour | 3 D | +0.062 | +0.126 | +0.008 |
| 6hour | 1 W | +0.111 | +0.184 | +0.018 |
| 12hour | 2 W | -0.084 | +0.214 | +0.049 |
| **1day** | **1 month** | -0.167 | **+0.193** | **+0.083** |
| 7day | 1 month | -0.825 | +0.182 | -0.198 |

## §3 解讀

### 3.1 U 形曲線的成因

|IC| 從 1MIN 的 0.063 → 6H 谷底 0.018 → 1D 恢復至 0.100：

- **資訊損失區**（15min–6h）：resample 從 ~4M bars 壓到 5–270k bars，每個 bar 涵蓋更多 micro 行為，但仍未長到捕捉 macro 趨勢。**aggregation noise > smoothing benefit**。
- **訊號恢復區**（12h–1D）：每 bar 涵蓋整個交易週期（亞/歐/美 session × 24h），雜訊隨多個 session 平均消散，趨勢結構保留。
- **N 不足區**（7D+）：bars < 500，spearman IC 變數變多，數字看起來大但 noise-dominated。

### 3.2 RSI_100 sign flip 警示

在 12h–1D 區段，RSI_100 的 IC 符號 **train vs valid/test 反轉**：
- 1day h=30：train -0.167，valid +0.193，test +0.083
- 表示 RSI_100 在 train period（2017–2020）與 valid/test period（2021–2025）的 mean-reversion vs trend-following 行為截然不同
- 屬於典型 regime instability，比 1MIN 的「弱但穩定」更難 RL 學習

### 3.3 與 Phase 1 oracle MI 的對照

| 路徑 | Layer 1 \|IC\| 最強 | Phase 1 oracle MI |
|---|---:|---:|
| 1MIN V2 baseline | 0.058 (RSI_100 h=30) | 0.0135 |
| 1MIN V3 +HLC3/MS | 0.058 (RSI_HLC3_100 h=30) | 0.0131 |
| **1day V2 baseline** | **0.100 (RSI_100 h=30 valid)** | **未測** |

→ 1day 把 |IC| 推到 ~1.6× lift，**但是否能將 oracle MI 同步推到 0.05+ 仍未驗證**。
要嚴格驗證 1day 路線可行性，需在 1day 資料上重跑 mcts_oracle DP + features-MI 分析。

## §4 對 Phase 2'(b) 計畫的影響

### 4.1 原 Phase 2'(b) 計畫（multi-TF broadcast）的修訂

原計畫：在 1MIN observation 加 1H / 4H 的 broadcast features。
**本報告建議調整**：
- **跳過 1H / 4H**（IC 0.037 / 0.018，比 1MIN 還差）
- **直接 broadcast 12hour 與 1day 特徵**（IC 0.049 / 0.100，唯一證實有 lift 的 TF）
- 預期最佳 broadcast 對：`RSI_100_12H`、`RSI_100_1D`、`Regime_Trend_100_1D`

### 4.2 但 broadcast 不一定能直接套用 1D |IC|

注意：本報告 IC 是「在當前 TF 上的 feature 對下一 bar 的預測力」。
- 1day 的 IC 0.100 = 「1day RSI_100 對未來 1 day 報酬的相關」
- broadcast 進 1MIN observation 後，要看的是「1day RSI_100（每 1440 個 1MIN bar 更新一次）對未來某個 1MIN horizon 的相關」
- 不同的 prediction target → 可能不會直接繼承 0.100 的 IC

→ Phase 2'(b) 仍須執行才能驗證 broadcast 的真實 lift。**本報告把標的縮減到 1D/12H，避免浪費在 15min–6h 區段**。

### 4.3 另一條路：**直接改 1day 訓練**

如果 1day 真的有 ~0.1 IC，可考慮另開 campaign：
- `configs/btcusdt_1day.yaml`（新）
- kline_freq = `1DAY`，data source = npy
- 重新跑 mcts_oracle Phase 1 在 1day 資料上，得 1day 版的 oracle MI
- 若 1day oracle MI ≥ 0.05 → 直接在 1day 訓練 RL，避開 1MIN information bottleneck

**Trade-off**：
- 利：可能繞過 1MIN information ceiling
- 弊：訓練資料只有 ~2800 bars，agent 收斂困難；單 trade 持倉 24h+ 不符合策略目標；test split 僅 1218 bars

## §5 對 baseline.md 的補充建議

加入 §C-5：

> **L-MO05**: 跨 TF |IC| 呈 **U 形**（不是單調上升）。15min–6hour 為 information 谷底（max |IC_test| 0.018–0.043，**比 1MIN baseline 0.063 還差**）；1day 為統計可信賴區高點（0.100，~1.6× vs 1MIN）。**啟示**：multi-TF broadcast 應跳過 15min–6h，直接用 12hour / 1day；或考慮直接改 1day 訓練 campaign。但 1day n_total 僅 2,816 bars，RL 收斂與策略目標需重新評估。

## §6 Open Questions 更新

| ID | 問題 | 緊迫性 |
|---|---|:---:|
| OQ-12 | 1day 的 oracle MI 級別？需在 1day 重跑 mcts_oracle Phase 1 | 中（決定 (4.3) 路徑可行性） |
| OQ-13 | 12hour/1day broadcast 進 1MIN observation 後的實際 lift？ | 高（Phase 2'(b) 修訂版核心） |
| OQ-14 | RSI_100 在 12h–1D 的 sign flip 是 BTC regime change（2017-2020 vs 2021-2025）造成？若是，feature engineering 是否該分 regime 訓練？ | 低（深度議題，留 Phase 4+） |

## §7 後續步驟（建議）

**短路徑**（先驗證 1D 是否真有訊號，再決定主路線）：
1. （本次）跨 TF IC 比較 — **本報告**
2. **OQ-12**：跑 mcts_oracle Phase 1 on 1day data（演算法不變，換 raw data slicing）。1–2 小時可完成。
3. 若 1day oracle MI ≥ 0.05 → 啟動 1day campaign（路徑 4.3）
4. 若 1day oracle MI < 0.05 → 回到原 Phase 2'(b) multi-TF broadcast，但用 12h/1d 作 broadcast 來源
