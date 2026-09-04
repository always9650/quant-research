# Phase 0 — PIT 對齊審計（xasset_daily_attention）

panel_7d_s1：days=2551（2019-09-10 → 2026-09-03），tokens=19，dev_end=2024-12-10
dev rows=1919，post-dev（凍結不讀）rows=632

## 1. crypto 日線 close 交叉驗證：Binance 1d API vs 既有 1min raw 重採樣

| symbol | n_overlap | med |rel| | p99 |rel| | max |rel| | 窗口 |
|---|---|---|---|---|---|
| BTCUSDT | 2816 | 0.00e+00 | 0.00e+00 | 3.58e-03 | 2017-08-17→2025-05-02 |
| ETHUSDT | 3221 | 0.00e+00 | 0.00e+00 | 2.97e-02 | 2017-08-17→2026-06-11 |
| SOLUSDT | 2131 | 0.00e+00 | 0.00e+00 | 5.44e-02 | 2020-08-11→2026-06-11 |

判讀：兩來源同源（Binance），med/p99 = 0 通過；max 尾差來自 1min raw 個別日尾端缺分鐘（daily API 取真實收盤），故 panel 以 Binance 1d 為準。

## 2. macro shift 驗證（row D 的 macro 特徵 = bar D−1）

| token | corr(shift1[D], shift0[D−1]) | corr(shift1[D], shift0[D]) | fresh 比例 | 週末 fresh 比例 |
|---|---|---|---|---|
| PAXGUSDT | -0.019 | 1.000 | 0.86 | 0.86 |
| GLD | 1.000 | -0.027 | 0.69 | 0.48 |
| TLT | 1.000 | -0.015 | 0.69 | 0.48 |
| IEF | 1.000 | -0.019 | 0.69 | 0.48 |
| UUP | 1.000 | -0.010 | 0.69 | 0.48 |
| SPY | 1.000 | -0.116 | 0.69 | 0.48 |
| QQQ | 1.000 | -0.108 | 0.69 | 0.48 |
| ACWI | 1.000 | -0.110 | 0.69 | 0.48 |
| USO | 1.000 | 0.062 | 0.69 | 0.48 |

判讀：ETF corr(shift1[D], shift0[D−1]) 應 =1.000、同日 corr ≈ 0（SPY/QQQ −0.11 為日線自相關，非洩漏）；PAXG 24/7 不 shift，同日 corr=1。fresh 為「本列 macro 值相對前一列是否為新 bar」：shift 1 下週六列=週五 bar（新）、週日/週一列=ffill（舊）→ 週末 fresh ≈ 0.5 為預期值。

## 3. FRED 發布延遲與 conditioning token

| feat | 有效比例 | 首個有效日 | 值域 p1/p99 |
|---|---|---|---|
| term_spread | 1.00 | 2019-09-10 | -0.94 / 1.5 |
| d_term5 | 1.00 | 2019-09-10 | -0.18 / 0.2 |
| real_yield | 1.00 | 2019-09-10 | -1.1 / 2.43 |
| d_real5 | 1.00 | 2019-09-10 | -0.26 / 0.26 |
| walcl_4w | 1.00 | 2019-09-10 | -0.0183 / 0.234 |
| m2_yoy | 1.00 | 2019-09-10 | -0.0475 / 0.237 |
| vix_log | 1.00 | 2019-09-11 | 2.49 / 3.85 |
| d_vix5 | 1.00 | 2019-09-16 | -0.33 / 0.4 |
| tnx_d5 | 1.00 | 2019-09-16 | -0.302 / 0.255 |

DGS10/DGS2/DFII10 +1d、WALCL +2d、M2SL +30d 發布延遲後再套 macro shift 1。

## 4. Target 無前視 sanity

target r5 對 row D 自身 ret1 的相關應接近 0 或弱負（均值回歸），對 row D+1..D+5 的 ret1 相關應顯著為正（因為那是 label 的組成）。

| symbol | corr(ret1[D], r5[D]) | corr(ret1[D+1], r5[D]) | corr(ret1[D+5], r5[D]) | corr(ret1[D+6], r5[D]) |
|---|---|---|---|---|
| BTCUSDT | 0.026 | 0.437 | 0.442 | 0.017 |
| ETHUSDT | 0.010 | 0.436 | 0.443 | 0.005 |

判讀：lag 0 與 lag 6 應近 0，lag 1..5 應為正（~0.4）。

## 5. 已知限制

- Dukascopy 1h 在此環境 429 後 ConnectTimeout（fetch_log.tsv 有紀錄）→ macro 全走 yfinance 日線 + PAXG 24/7；1h 週末 lead-lag 改用日線 Open 近似。
- 期貨 CL=F / GC=F 僅落地供交叉檢查，token 用可交易 ETF（USO/GLD）的 AdjClose 總報酬（carry 內嵌）；crypto carry 用 fapi 真實 funding。
- BTC 定位=高 beta 流動性資產；token 角色（risk_on/safe/real/cond）只用於報告分組，不寫入模型。
