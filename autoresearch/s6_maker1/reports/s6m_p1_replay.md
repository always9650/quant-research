# s6_maker1 P1 — S6 規則臂 × 執行模型（BTC 15min；1-min 成交模擬；零訓練）

模型：T = 次分鐘市價 7 bps；Mfb(τ) = 訊號收盤價掛限價、τ 分鐘內穿越即以 c0 成交 2 bps、否則第 τ 分鐘市價 7 bps；Mcx(τ) = 未成交進場取消（出場一律 Mfb）。`fill_rate` = 被動成交比例；`adverse_bps` = 被動成交分鐘收盤相對 c0 的順向（+）/逆向（−）均值；統計窗 2020-01→2024-12。

- 過 gate（Mfb ∧ Mcx Sharpe > 0.5 ∧ 年 ≥ 4/5 ∧ U9 延伸幣 ≥ 6/9）：**0/20**

## BTC 全表

| family | arm | model | sharpe | ann_pct | years_pos | n_years | n_legs | fill_rate | adverse_bps | eff_cost_bps |
|---|---|---|---|---|---|---|---|---|---|---|
| REVERSAL | kline_hammer | T | -1.04 | -29.54 | 0 | 5 | 3864 | 0.00 | nan | 7.00 |
| REVERSAL | kline_hammer | Mfb15 | -0.89 | -25.08 | 0 | 5 | 4030 | 0.88 | -4.54 | 2.61 |
| REVERSAL | kline_hammer | Mfb60 | -0.95 | -26.86 | 0 | 5 | 4030 | 0.94 | -4.10 | 2.31 |
| REVERSAL | kline_hammer | Mcx15 | -0.92 | -24.04 | 0 | 5 | 3734 | 0.94 | -4.30 | 2.30 |
| REVERSAL | kline_hammer | Mcx60 | -1.03 | -28.00 | 0 | 5 | 3868 | 0.97 | -3.96 | 2.14 |
| REVERSAL | kline_invham | T | -0.89 | -30.49 | 0 | 5 | 3383 | 0.00 | nan | 7.00 |
| REVERSAL | kline_invham | Mfb15 | -0.79 | -26.98 | 0 | 5 | 3511 | 0.88 | -4.28 | 2.60 |
| REVERSAL | kline_invham | Mfb60 | -0.66 | -22.61 | 0 | 5 | 3511 | 0.94 | -4.05 | 2.30 |
| REVERSAL | kline_invham | Mcx15 | -1.05 | -34.70 | 0 | 5 | 3278 | 0.94 | -4.17 | 2.31 |
| REVERSAL | kline_invham | Mcx60 | -0.80 | -26.94 | 0 | 5 | 3382 | 0.97 | -4.02 | 2.14 |
| REVERSAL | kline_engulf | T | -1.79 | -70.70 | 0 | 5 | 5187 | 0.00 | nan | 7.00 |
| REVERSAL | kline_engulf | Mfb15 | -1.74 | -67.29 | 0 | 5 | 5530 | 0.89 | -4.51 | 2.57 |
| REVERSAL | kline_engulf | Mfb60 | -1.60 | -62.26 | 0 | 5 | 5530 | 0.94 | -4.30 | 2.28 |
| REVERSAL | kline_engulf | Mcx15 | -1.68 | -64.88 | 0 | 5 | 5191 | 0.93 | -4.25 | 2.33 |
| REVERSAL | kline_engulf | Mcx60 | -1.60 | -61.33 | 0 | 5 | 5346 | 0.97 | -4.19 | 2.14 |
| REVERSAL | kline_star | T | -0.11 | -0.84 | 4 | 5 | 150 | 0.00 | nan | 7.00 |
| REVERSAL | kline_star | Mfb15 | -0.11 | -0.79 | 4 | 5 | 150 | 0.87 | -3.73 | 2.67 |
| REVERSAL | kline_star | Mfb60 | -0.05 | -0.38 | 4 | 5 | 150 | 0.93 | -3.31 | 2.37 |
| REVERSAL | kline_star | Mcx15 | 0.11 | 0.78 | 4 | 5 | 143 | 0.92 | -3.82 | 2.42 |
| REVERSAL | kline_star | Mcx60 | -0.02 | -0.11 | 4 | 5 | 147 | 0.95 | -3.28 | 2.27 |
| REVERSAL | sr_bounce | T | -13.56 | -1039.43 | 0 | 5 | 35644 | 0.00 | nan | 7.00 |
| REVERSAL | sr_bounce | Mfb15 | -12.63 | -1019.86 | 0 | 5 | 70725 | 0.89 | -5.34 | 2.57 |
| REVERSAL | sr_bounce | Mfb60 | -12.32 | -993.40 | 0 | 5 | 70725 | 0.94 | -5.16 | 2.28 |
| REVERSAL | sr_bounce | Mcx15 | -12.15 | -894.06 | 0 | 5 | 62608 | 0.94 | -5.25 | 2.28 |
| REVERSAL | sr_bounce | Mcx60 | -12.11 | -933.32 | 0 | 5 | 66657 | 0.97 | -5.09 | 2.14 |
| BREAKOUT | sr_breakout | T | -12.19 | -826.82 | 0 | 5 | 29362 | 0.00 | nan | 7.00 |
| BREAKOUT | sr_breakout | Mfb15 | -11.53 | -803.23 | 0 | 5 | 57281 | 0.90 | -5.25 | 2.51 |
| BREAKOUT | sr_breakout | Mfb60 | -11.35 | -780.67 | 0 | 5 | 57281 | 0.95 | -5.09 | 2.26 |
| BREAKOUT | sr_breakout | Mcx15 | -11.36 | -730.64 | 0 | 5 | 51451 | 0.95 | -5.16 | 2.25 |
| BREAKOUT | sr_breakout | Mcx60 | -11.22 | -746.76 | 0 | 5 | 54297 | 0.97 | -5.02 | 2.13 |
| BREAKOUT | donch_N20 | T | -3.48 | -211.56 | 0 | 5 | 9019 | 0.00 | nan | 7.00 |
| BREAKOUT | donch_N20 | Mfb15 | -3.55 | -218.46 | 0 | 5 | 10487 | 0.91 | -6.73 | 2.44 |
| BREAKOUT | donch_N20 | Mfb60 | -3.57 | -219.87 | 0 | 5 | 10487 | 0.95 | -6.52 | 2.24 |
| BREAKOUT | donch_N20 | Mcx15 | -3.39 | -200.03 | 0 | 5 | 9882 | 0.96 | -6.48 | 2.22 |
| BREAKOUT | donch_N20 | Mcx60 | -3.44 | -206.11 | 0 | 5 | 10149 | 0.98 | -6.37 | 2.12 |
| BREAKOUT | donch_N55 | T | -1.42 | -88.65 | 0 | 5 | 3719 | 0.00 | nan | 7.00 |
| BREAKOUT | donch_N55 | Mfb15 | -1.52 | -95.40 | 0 | 5 | 4219 | 0.90 | -7.90 | 2.48 |
| BREAKOUT | donch_N55 | Mfb60 | -1.52 | -95.36 | 0 | 5 | 4219 | 0.95 | -7.66 | 2.26 |
| BREAKOUT | donch_N55 | Mcx15 | -1.69 | -93.62 | 1 | 5 | 3943 | 0.95 | -7.61 | 2.24 |
| BREAKOUT | donch_N55 | Mcx60 | -1.82 | -103.02 | 1 | 5 | 4071 | 0.97 | -7.50 | 2.13 |
| TREND | zz_kz3 | T | -1.98 | -134.69 | 0 | 5 | 4886 | 0.00 | nan | 7.00 |
| TREND | zz_kz3 | Mfb15 | -2.19 | -151.97 | 0 | 5 | 9771 | 0.91 | -7.49 | 2.44 |
| TREND | zz_kz3 | Mfb60 | -2.13 | -146.31 | 0 | 5 | 9771 | 0.95 | -7.28 | 2.23 |
| TREND | zz_kz3 | Mcx15 | -1.99 | -132.45 | 0 | 5 | 8877 | 0.96 | -7.49 | 2.21 |
| TREND | zz_kz3 | Mcx60 | -2.07 | -139.24 | 0 | 5 | 9291 | 0.98 | -7.29 | 2.11 |
| BREAKOUT | dtb_tol025 | T | -0.13 | -1.16 | 2 | 5 | 332 | 0.00 | nan | 7.00 |
| BREAKOUT | dtb_tol025 | Mfb15 | -0.13 | -1.14 | 2 | 5 | 334 | 0.89 | -6.08 | 2.57 |
| BREAKOUT | dtb_tol025 | Mfb60 | -0.13 | -1.22 | 2 | 5 | 334 | 0.93 | -5.95 | 2.34 |
| BREAKOUT | dtb_tol025 | Mcx15 | -0.02 | -0.20 | 2 | 5 | 312 | 0.95 | -5.19 | 2.27 |
| BREAKOUT | dtb_tol025 | Mcx60 | -0.06 | -0.52 | 2 | 5 | 318 | 0.97 | -5.32 | 2.13 |

## gate 表（含 U9 延伸）

| arm | tau | btc_T | btc_Mfb | btc_Mcx | years_fb | fill_fb | adverse_fb | syms_pos | n_syms | gate |
|---|---|---|---|---|---|---|---|---|---|---|
| donch_N20 | 15 | -3.48 | -3.55 | -3.39 | 0 | 0.91 | -6.73 | 0 | 1 | False |
| donch_N20 | 60 | -3.48 | -3.57 | -3.44 | 0 | 0.95 | -6.52 | 0 | 1 | False |
| donch_N55 | 15 | -1.42 | -1.52 | -1.69 | 0 | 0.90 | -7.90 | 0 | 1 | False |
| donch_N55 | 60 | -1.42 | -1.52 | -1.82 | 0 | 0.95 | -7.66 | 0 | 1 | False |
| dtb_tol025 | 15 | -0.13 | -0.13 | -0.02 | 2 | 0.89 | -6.08 | 0 | 1 | False |
| dtb_tol025 | 60 | -0.13 | -0.13 | -0.06 | 2 | 0.93 | -5.95 | 0 | 1 | False |
| kline_engulf | 15 | -1.79 | -1.74 | -1.68 | 0 | 0.89 | -4.51 | 0 | 1 | False |
| kline_engulf | 60 | -1.79 | -1.60 | -1.60 | 0 | 0.94 | -4.30 | 0 | 1 | False |
| kline_hammer | 15 | -1.04 | -0.89 | -0.92 | 0 | 0.88 | -4.54 | 0 | 1 | False |
| kline_hammer | 60 | -1.04 | -0.95 | -1.03 | 0 | 0.94 | -4.10 | 0 | 1 | False |
| kline_invham | 15 | -0.89 | -0.79 | -1.05 | 0 | 0.88 | -4.28 | 0 | 1 | False |
| kline_invham | 60 | -0.89 | -0.66 | -0.80 | 0 | 0.94 | -4.05 | 0 | 1 | False |
| kline_star | 15 | -0.11 | -0.11 | 0.11 | 4 | 0.87 | -3.73 | 2 | 9 | False |
| kline_star | 60 | -0.11 | -0.05 | -0.02 | 4 | 0.93 | -3.31 | 2 | 9 | False |
| sr_bounce | 15 | -13.56 | -12.63 | -12.15 | 0 | 0.89 | -5.34 | 0 | 1 | False |
| sr_bounce | 60 | -13.56 | -12.32 | -12.11 | 0 | 0.94 | -5.16 | 0 | 1 | False |
| sr_breakout | 15 | -12.19 | -11.53 | -11.36 | 0 | 0.90 | -5.25 | 0 | 1 | False |
| sr_breakout | 60 | -12.19 | -11.35 | -11.22 | 0 | 0.95 | -5.09 | 0 | 1 | False |
| zz_kz3 | 15 | -1.98 | -2.19 | -1.99 | 0 | 0.91 | -7.49 | 0 | 1 | False |
| zz_kz3 | 60 | -1.98 | -2.13 | -2.07 | 0 | 0.95 | -7.28 | 0 | 1 | False |

## U9 延伸（BTC 上任一 maker 模型 Sharpe > 0 的臂）

| sym | arm | model | sharpe | ann_pct | years_pos | fill_rate | adverse_bps |
|---|---|---|---|---|---|---|---|
| ETHUSDT | kline_star | T | -0.50 | -4.99 | 1 | 0.00 | nan |
| ETHUSDT | kline_star | Mfb15 | -0.43 | -4.14 | 2 | 0.91 | -5.49 |
| ETHUSDT | kline_star | Mfb60 | -0.47 | -4.52 | 2 | 0.95 | -5.34 |
| ETHUSDT | kline_star | Mcx15 | -0.52 | -4.76 | 2 | 0.95 | -5.34 |
| ETHUSDT | kline_star | Mcx60 | -0.63 | -5.99 | 1 | 0.97 | -5.21 |
| BNBUSDT | kline_star | T | -1.18 | -12.45 | 1 | 0.00 | nan |
| BNBUSDT | kline_star | Mfb15 | -1.28 | -13.92 | 0 | 0.92 | -8.22 |
| BNBUSDT | kline_star | Mfb60 | -1.28 | -13.90 | 0 | 0.96 | -7.87 |
| BNBUSDT | kline_star | Mcx15 | -1.26 | -13.66 | 0 | 0.96 | -7.92 |
| BNBUSDT | kline_star | Mcx60 | -1.27 | -13.78 | 0 | 0.98 | -7.81 |
| ADAUSDT | kline_star | T | -0.54 | -5.29 | 2 | 0.00 | nan |
| ADAUSDT | kline_star | Mfb15 | -0.86 | -9.23 | 1 | 0.85 | -12.67 |
| ADAUSDT | kline_star | Mfb60 | -0.85 | -9.24 | 1 | 0.93 | -11.78 |
| ADAUSDT | kline_star | Mcx15 | -0.69 | -6.86 | 1 | 0.93 | -10.94 |
| ADAUSDT | kline_star | Mcx60 | -0.82 | -8.68 | 1 | 0.96 | -11.25 |
| XRPUSDT | kline_star | T | -0.16 | -1.29 | 3 | 0.00 | nan |
| XRPUSDT | kline_star | Mfb15 | -0.14 | -1.19 | 3 | 0.86 | -6.25 |
| XRPUSDT | kline_star | Mfb60 | -0.02 | -0.15 | 3 | 0.94 | -6.02 |
| XRPUSDT | kline_star | Mcx15 | -0.16 | -1.33 | 4 | 0.92 | -5.81 |
| XRPUSDT | kline_star | Mcx60 | -0.03 | -0.24 | 3 | 0.97 | -5.88 |
| TRXUSDT | kline_star | T | -0.04 | -0.29 | 3 | 0.00 | nan |
| TRXUSDT | kline_star | Mfb15 | -0.10 | -0.69 | 3 | 0.86 | -6.23 |
| TRXUSDT | kline_star | Mfb60 | -0.10 | -0.64 | 3 | 0.92 | -5.95 |
| TRXUSDT | kline_star | Mcx15 | -0.16 | -1.08 | 3 | 0.92 | -5.87 |
| TRXUSDT | kline_star | Mcx60 | -0.00 | -0.02 | 3 | 0.96 | -5.74 |
| DOGEUSDT | kline_star | T | 0.79 | 11.54 | 5 | 0.00 | nan |
| DOGEUSDT | kline_star | Mfb15 | 0.52 | 8.37 | 5 | 0.89 | -10.45 |
| DOGEUSDT | kline_star | Mfb60 | 0.55 | 8.50 | 5 | 0.94 | -9.94 |
| DOGEUSDT | kline_star | Mcx15 | 0.35 | 5.52 | 4 | 0.93 | -9.77 |
| DOGEUSDT | kline_star | Mcx60 | 0.45 | 6.66 | 4 | 0.96 | -9.33 |
| SOLUSDT | kline_star | T | 0.44 | 6.21 | 4 | 0.00 | nan |
| SOLUSDT | kline_star | Mfb15 | 0.43 | 6.10 | 4 | 0.90 | -7.56 |
| SOLUSDT | kline_star | Mfb60 | 0.48 | 6.80 | 4 | 0.95 | -7.41 |
| SOLUSDT | kline_star | Mcx15 | 0.56 | 7.92 | 4 | 0.96 | -6.88 |
| SOLUSDT | kline_star | Mcx60 | 0.58 | 8.17 | 4 | 0.98 | -6.85 |
| AVAXUSDT | kline_star | T | -0.32 | -5.44 | 1 | 0.00 | nan |
| AVAXUSDT | kline_star | Mfb15 | -0.55 | -9.38 | 1 | 0.88 | -12.00 |
| AVAXUSDT | kline_star | Mfb60 | -0.47 | -8.12 | 1 | 0.94 | -11.44 |
| AVAXUSDT | kline_star | Mcx15 | -0.26 | -4.11 | 1 | 0.95 | -9.64 |
| AVAXUSDT | kline_star | Mcx60 | -0.18 | -2.86 | 2 | 0.97 | -10.71 |
