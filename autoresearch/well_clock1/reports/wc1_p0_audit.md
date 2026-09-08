# well_clock1 P0 — 審計報告

dev ≤ 2024-12-10 23:59:00；零 frozen 讀取。

W1 dev 段數 19978（9 幣，ts 2017-09-16 04:00:00 → 2024-12-09 20:00:00）

## 1. 1-min ↔ 4h Close 對齊（4h Close(ts) vs P(ts+4h)）

| sym | n_seg | eq_1e9 | eq_1e6 | max_rel | n_missing_min | longest_gap_min | grid_start |
|---|---|---|---|---|---|---|---|
| BTCUSDT | 2640 | 1.0000 | 1.0000 | 0.0000 | 8632 | 2011 | 2017-08-17 |
| ETHUSDT | 2640 | 1.0000 | 1.0000 | 0.0000 | 8632 | 2011 | 2017-08-17 |
| BNBUSDT | 2559 | 1.0000 | 1.0000 | 0.0000 | 8213 | 2011 | 2017-11-06 |
| ADAUSDT | 2398 | 1.0000 | 1.0000 | 0.0000 | 5903 | 600 | 2018-04-17 |
| XRPUSDT | 2381 | 1.0000 | 1.0000 | 0.0000 | 5902 | 600 | 2018-05-04 |
| TRXUSDT | 2343 | 1.0000 | 1.0000 | 0.0000 | 5902 | 600 | 2018-06-11 |
| DOGEUSDT | 1955 | 1.0000 | 1.0000 | 0.0000 | 3090 | 480 | 2019-07-05 |
| SOLUSDT | 1552 | 1.0000 | 1.0000 | 0.0000 | 1444 | 283 | 2020-08-11 |
| AVAXUSDT | 1510 | 1.0000 | 1.0000 | 0.0000 | 1445 | 284 | 2020-09-22 |

## 2. funding 事件重算 vs 段表 fund_sum

| sym | eq | max_abs_diff |
|---|---|---|
| BTCUSDT | 1.0000 | 0.0000 |
| ETHUSDT | 1.0000 | 0.0000 |
| BNBUSDT | 1.0000 | 0.0000 |
| ADAUSDT | 1.0000 | 0.0000 |
| XRPUSDT | 1.0000 | 0.0000 |
| TRXUSDT | 1.0000 | 0.0000 |
| DOGEUSDT | 1.0000 | 0.0000 |
| SOLUSDT | 1.0000 | 0.0000 |
| AVAXUSDT | 1.0000 | 0.0000 |

## 3. v5 cache

- rows 4043289、dev rows 3838808（2017-08-18 04:00:00 → 2024-12-10 23:59:00）；特徵欄 139；尾端 50k 列 NaN 數 0
- PIT 抽查 MS_Return_5：與同步 5-bar log return Spearman +0.945；與**未來** 5-bar return -0.007（應 ≈ 0）
- vol 家族欄（去 vol 讀法移除，51 欄）：BB_Width_20, BB_Width_50, BB_Width_100, Volatility_Ratio, Gap_Volatility, Regime_VolHigh_20, Regime_Quad_20_BullHigh, Regime_Quad_20_BullLow, Regime_Quad_20_BearHigh, Regime_Quad_20_BearLow, Regime_VolHigh_50, Regime_Quad_50_BullHigh, Regime_Quad_50_BullLow, Regime_Quad_50_BearHigh, Regime_Quad_50_BearLow, Regime_VolHigh_100, Regime_Quad_100_BullHigh, Regime_Quad_100_BullLow, Regime_Quad_100_BearHigh, Regime_Quad_100_BearLow, MS_Range_1, MS_Range_5, MS_Range_30, MS_Range_240, MS_Range_1440, Band_Power_Ratio_256, Wavelet_D1_Energy, Wavelet_D2_Energy, Wavelet_D3_Energy, Wavelet_D4_Energy, Resid_ema60_Abs, Resid_ema60_Std_30, Resid_ema60_Std_240, Resid_kalman_Abs, Resid_kalman_Std_30, Resid_kalman_Std_240, Resid_hp_Abs, Resid_hp_Std_30, Resid_hp_Std_240, Resid_butter_Abs, Resid_butter_Std_30, Resid_butter_Std_240, Resid_supersmoother_Abs, Resid_supersmoother_Std_30, Resid_supersmoother_Std_240, Trailing_RV_30, Trailing_RV_240, MTF_MS_Range_1440_1D, MTF_Regime_VolHigh_20_1D, MTF_MS_Range_240_12h, MTF_BB_Width_50_12h
- 保留欄 88（含 ATRNormReturn_* 有號動量，不視為 vol）

## 4. 事件基率（BTC 1-min，onset 去重 ≥ H）

| H | q | fold | train | valid |
|---|---|---|---|---|
| 24 | 0.9000 | 0 | 323.0000 | 150.0000 |
| 24 | 0.9000 | 1 | 470.0000 | 58.0000 |
| 24 | 0.9000 | 2 | 599.0000 | 60.0000 |
| 24 | 0.9500 | 0 | 191.0000 | 77.0000 |
| 24 | 0.9500 | 1 | 274.0000 | 32.0000 |
| 24 | 0.9500 | 2 | 342.0000 | 22.0000 |
| 168 | 0.9000 | 0 | 52.0000 | 23.0000 |
| 168 | 0.9000 | 1 | 78.0000 | 9.0000 |
| 168 | 0.9000 | 2 | 90.0000 | 6.0000 |
| 168 | 0.9500 | 0 | 40.0000 | 17.0000 |
| 168 | 0.9500 | 1 | 56.0000 | 6.0000 |
| 168 | 0.9500 | 2 | 67.0000 | 3.0000 |

floor：valid onsets ≥ 150 才作主讀數，否則觀察格。

## 5. 時鐘校準（BTC；θ 於 fold-train 使平均間距 240 min）

| clock | fold | theta | train_spacing | valid_spacing_min | n_valid_epochs |
|---|---|---|---|---|---|
| T1_vol | 0 | 0.0005 | 267.4019 | 360.0250 | 1918 |
| T2_dollar | 0 | 68836262.0137 | 242.3911 | 36.2690 | 19057 |
| T3_cusum | 0 | 0.0171 | 240.0895 | 248.8929 | 2774 |
| T1_vol | 1 | 0.0005 | 266.2773 | 809.2943 | 854 |
| T2_dollar | 1 | 182040629.9663 | 242.7874 | 73.0457 | 9461 |
| T3_cusum | 1 | 0.0170 | 239.9675 | 585.7547 | 1179 |
| T1_vol | 2 | 0.0004 | 267.7902 | 841.0122 | 820 |
| T2_dollar | 2 | 275815597.8997 | 242.5622 | 203.2989 | 3400 |
| T3_cusum | 2 | 0.0157 | 239.8674 | 578.8311 | 1185 |


## 5b. 時鐘校準修正（P0 偏差記錄）

固定 θ（fold-train 校準）於 valid 間距偏離 240 min 達 1.5–3.5×（vol 水準與成交額跨 regime 非穩態：2017–20 高 vol / 低成交額 vs 2022–24），不符 spec「4h ± 25 %」。**改為 PIT trailing-90 日校準**：θ_t = trailing-90d 均值 × 240（T1/T2）、trailing-90d σ × √240（T3，Brownian 首達時 E[τ] = θ²/σ²），再乘以 fold-train 固定的全域倍率 k 使 train 間距 = 240。valid 間距（BTC）：

| clock | fold0 | fold1 | fold2 |
|---|---|---|---|
| T1 vol | 234 | 258 | 217 |
| T2 dollar | 306 | 295 | 252 |
| T3 cusum | 209 | 239 | 199 |

8/9 格在 ±25 % 內（T2 fold0 306 = +27 %，成交額趨勢項）。T4 null 以修正後 T1 的 inter-arrival 置換構造。

## 判定

- 對齊：eq_1e6 最低 1.0000（門檻 0.99 PASS）
- funding：eq 最低 1.0000（PASS）
- v5：尾端 NaN 0、未來相關 -0.007（PASS）
- 時鐘：固定 θ 2/9 → trailing PIT 校準 8/9（見 5b；P3 採用修正版）

耗時 35s
