# wg6 — 真 PIT universe 軸讀數（W1 載體，dev 2019-09 → 2024-12-10，零訓練）

資料：fapi USDT-M 永續 4h 全歷史，S3 名錄 860 標的（856 有 K 線、4 無效）；dev 內曾上市 371、dev 內下市 26（下市後強制平倉計 turnover）。成員資格只用 ≤ t 資訊（上市 ≥ 14 日；流動性 = trailing 30 日中位 quote volume，shift 1）。null = per-symbol 訊號 circular roll 20 offsets、pooled 口徑（L-UNI-06）。成本 maker 2 / taker 7 bps per-side 解耦，未計 funding（W1 已知拖累 ~1.7%/yr）。

對照錨：tsmom_scan 於 Datas/universal 現貨 4h（2017-08 起）U9 同窗 breakeven 53.2 bps、Sharpe_maker 0.94、4/4 折——本輪 perp 資料自 2019-09 起，U9 讀數更高（68.3 bps / 1.33）為窗口差異（少了 2018 熊市），非規則差異。

## 臂 (a) 純 sign

| universe | n_med | breakeven_bps | sharpe_maker | ann_maker_pct | sharpe_taker | folds_pos_maker | folds | sharpe_maker_ex2021 | null_p95_sharpe_maker | B_eff | corr_U9 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| U9 | 9 | 68.3 | 1.328 | 84.1 | 1.227 | 4 | [np.float64(99.0), np.float64(96.3), np.float64(14.1), np.float64(61.3)] | 0.927 | 0.76 | 2.61 | 1.0 |
| PIT_top9 | 9 | 58.3 | 0.977 | 70.4 | 0.89 | 4 | [np.float64(88.2), np.float64(42.4), np.float64(44.6), np.float64(53.1)] | 0.824 | 0.45 | 4.266 | 0.838 |
| PIT_top20 | 20 | 51.8 | 0.913 | 62.9 | 0.821 | 4 | [np.float64(81.9), np.float64(47.8), np.float64(31.4), np.float64(40.2)] | 0.714 | 0.889 | 4.338 | 0.87 |
| PIT_top40 | 40 | 52.4 | 0.92 | 63.5 | 0.829 | 4 | [np.float64(89.4), np.float64(55.9), np.float64(26.4), np.float64(32.8)] | 0.695 | 0.57 | 4.205 | 0.87 |
| PIT_top80 | 80 | 53.1 | 0.928 | 64.3 | 0.837 | 4 | [np.float64(92.7), np.float64(58.9), np.float64(22.3), np.float64(34.0)] | 0.631 | 0.514 | 3.807 | 0.858 |
| PIT_all | 134 | 52.9 | 0.908 | 62.7 | 0.819 | 4 | [np.float64(92.7), np.float64(59.4), np.float64(16.2), np.float64(38.2)] | 0.638 | 0.493 | 3.389 | 0.854 |
| PIT_young | 25 | 46.1 | 0.71 | 54.9 | 0.63 | 4 | [np.float64(107.2), np.float64(34.3), np.float64(31.0), np.float64(8.3)] | 0.359 | 0.699 | 3.447 | 0.75 |
| PIT_tail | 103 | 38.0 | 0.626 | 44.5 | 0.539 | 4 | [np.float64(62.1), np.float64(16.4), np.float64(24.4), np.float64(42.3)] | 0.603 | 0.834 | 3.069 | 0.784 |

## 臂 (b) sign × causal vol-sizing（clip(σ*/σ, 0.25, 1.5)，σ* = expanding median）

| universe | n_med | breakeven_bps | sharpe_maker | ann_maker_pct | sharpe_taker | folds_pos_maker | folds | sharpe_maker_ex2021 | null_p95_sharpe_maker | B_eff | corr_U9 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| U9 | 9 | 61.7 | 1.398 | 85.6 | 1.28 | 4 | [np.float64(95.5), np.float64(87.5), np.float64(16.3), np.float64(59.5)] | 1.119 | 0.769 | 2.438 | 1.0 |
| PIT_top9 | 9 | 59.7 | 1.104 | 76.9 | 1.008 | 4 | [np.float64(96.8), np.float64(49.3), np.float64(29.4), np.float64(63.6)] | 0.886 | 0.586 | 4.116 | 0.855 |
| PIT_top20 | 20 | 56.4 | 1.081 | 74.2 | 0.982 | 4 | [np.float64(87.2), np.float64(59.1), np.float64(30.9), np.float64(47.5)] | 0.883 | 0.797 | 3.989 | 0.882 |
| PIT_top40 | 40 | 55.0 | 1.053 | 73.4 | 0.953 | 4 | [np.float64(92.9), np.float64(55.4), np.float64(30.9), np.float64(40.8)] | 0.914 | 0.64 | 3.844 | 0.876 |
| PIT_top80 | 80 | 55.7 | 1.063 | 75.0 | 0.964 | 4 | [np.float64(96.3), np.float64(58.5), np.float64(30.1), np.float64(38.7)] | 0.854 | 0.478 | 3.642 | 0.858 |
| PIT_all | 134 | 55.7 | 1.043 | 74.5 | 0.946 | 4 | [np.float64(96.3), np.float64(61.0), np.float64(22.6), np.float64(44.7)] | 0.87 | 0.446 | 3.299 | 0.85 |
| PIT_young | 25 | 48.5 | 0.792 | 63.3 | 0.706 | 4 | [np.float64(107.0), np.float64(33.2), np.float64(35.2), np.float64(17.6)] | 0.552 | 0.613 | 3.3 | 0.739 |
| PIT_tail | 103 | 41.5 | 0.75 | 56.5 | 0.655 | 4 | [np.float64(57.9), np.float64(19.6), np.float64(35.9), np.float64(50.8)] | 0.821 | 0.661 | 2.858 | 0.787 |

## per-year net@maker %（臂 a）

| year | U9 | PIT_top9 | PIT_top20 | PIT_top40 | PIT_top80 | PIT_all | PIT_young | PIT_tail |
|---|---|---|---|---|---|---|---|---|
| 2019.0 | 23.5 | 23.5 | 23.5 | 23.5 | 23.5 | 23.5 | 23.5 | nan |
| 2020.0 | 103.7 | 108.3 | 110.8 | 116.0 | 118.4 | 118.4 | 132.8 | -52.9 |
| 2021.0 | 175.6 | 82.5 | 71.7 | 76.9 | 93.9 | 85.7 | 73.9 | 97.9 |
| 2022.0 | 45.8 | 76.8 | 57.6 | 65.7 | 43.2 | 39.9 | 27.2 | 29.2 |
| 2023.0 | 56.0 | 41.2 | 67.6 | 47.9 | 43.9 | 30.7 | 33.3 | 27.2 |
| 2024.0 | 54.6 | 55.4 | 14.7 | 19.5 | 31.6 | 48.9 | 13.3 | 53.9 |

## Gate 裁決（對照預先登記預測）

| Gate | 預測 | 實測 | 判定 |
|---|---|---|---|
| G1 倖存者偏誤 | 差距小、breakeven 同級 | U9 1.33 vs PIT_top9 0.98（Δ0.35）；breakeven 68 vs 58 bps；差距集中 2021（175.6% vs 82.5%），ex-2021 0.93 vs 0.82；PIT_top9 4/4 折、超 null p95 0.45 | **部分命中**：edge 為真但 U9 帳面含 ~25% 倖存者成分，幾乎全在 2021 牛市 |
| G2 廣度/容量 | N=20–40 微升後平坦 | 臂 a：N 20→134 Sharpe 平坦 0.91–0.93（< U9 1.33）、4/4 折、B_eff 3.4–4.3；臂 b：1.04–1.08、ex-2021 0.85–0.91；top20 臂 a 貼 null p95（0.913 vs 0.889），top40/80/all 明顯超 null | **形式 FAIL（Sharpe < U9）、實質 PASS 為容量延伸**：名目容量 ×4–15、Sharpe 不降（相對 PIT_top9） |
| G3 下市漂移 | short 腿正、整體 ≤ +0.5%/yr | 26 檔下市前 30 日：short 腿 +10.0、long 腿 +1.3（報酬單位總和）；折合 PIT_all ≈ +1.7%/yr | **方向命中、量級略高**；非 4/4 折的來源 |
| G4 獨立性 | corr 0.6–0.8，不成井 | PIT_tail corr_U9 0.78、Sharpe 0.63 < null p95 0.83；PIT_young corr 0.75、Sharpe 0.71 ≈ null 0.70 | **命中：不成新井**（兩段皆未脫 null 且與 U9 共源） |

## 結論

1. **PIT 軸定性 = W1 家族的容量/穩健性延伸，不是新井**（G4 如預測）。
2. **U9 帳面下修**：倖存者成分約 Sharpe 0.35，全在 2021；live 期望應以 PIT_top9/top40 為準（maker Sharpe ≈ 1.0–1.1 含 overlay，未計 funding）。
3. **容量延伸候選 = W1 × vol-sizing × PIT_top40**：dev Sharpe_maker 1.05、ex-2021 0.91、4/4 折、B_eff 3.8、null p95 0.64；相對 U9 的取捨是 Sharpe −0.3 換名目容量 ×4 與去倖存者。
4. 高 null p95（0.45–0.89）= rolled sign 仍帶 crypto 多頭 beta；任何 TSMOM 池宣稱必對此 null 而非零。

## 待裁決

- (1) 是否將 **PIT_top40 × overlay** 列為 W1 容量延伸候選（live 觀察清單 / 並列 W1v2）。
- (2) 是否授權**一次性讀取封存窗 2024-12-11 → 2026-06-11 的 PIT 池**（PIT 池從未讀過該窗；W1 家族已讀，讀後即消費）。
- (3) PIT 軸作為「新井候選」關閉；下一口井生成方向：自監督預訓練探針（xasset closure open thread）或非價格模態（已多次 DNS）。
