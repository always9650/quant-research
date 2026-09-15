# Design — well_carry1（Funding carry / 基差井；零訓練）

> **預登記凍結（2026-09-14；用戶裁決「其餘同意」，方案表第 1 項）**。零 RL、零訓練、零 frozen 讀取（dev ≤ 2024-12-10；W1 段 ts + 24h ≤ 2024-12-11；永續 K 線只抓到 2024-12）。
> 打破的共同假設：「方向必須被預測」→ 方向改由**別人付的錢**決定：永續 funding 為正時做空腿收費。對手方 = 要槓桿的多頭。這是 saga 第一次從「誰在對面付錢」出發選題（09-14 對話裁定）。
> 資料：`Datas/universal/funding_{SYM}.csv`（Binance USDT-M 8h 結算、2019-09 起，wf1 快取）；現貨 4h `Datas/universal/{SYM}_4hour.npy`；**永續 4h**（新抓：data.binance.vision `futures/um/monthly/klines/{SYM}/4h`，`--resolve` 繞 DNS，只抓 ≤ 2024-12）。U9。

## 座標
- **W1 格**：4h bar、決策於 bar ts（收盤 = ts+4h）、持有 (ts+4h, ts+28h]，沿 `wf1_run.build_segments_full`；段內 funding 加總沿 `wf1_funding_supp.seg_funding_sum`（wg8 `net_mf` 會計：net = pos·seg_fwd − |Δpos|·maker − pos·Σf）。
- **funding 訊號 PIT**：f̄_k = 最近 k 次**已結算**費率均值，k ∈ {1, 3, 9, 21}（8h / 1d / 3d / 7d），只用結算時間 ≤ ts+3h 的結算（08:00 當期結算保守排除）。中性點 = 預設費率 1 bp/8h（|rate| 中位 = 1.0 bp：一半時間停在預設值）。
- **成本**：永續 maker 2 bps / taker 7 bps 每腿；現貨一般用戶 10 bps 每腿（BNB 折扣 7.5 bps 另報）；B 臂來回 = 2×(2+10) = 24 bps。
- **價格腿**：A 臂以永續 4h 收盤計 seg_fwd（P0 對帳現貨 vs 永續 seg_fwd 差 = 基差變動，兩者皆報）。

## 臂
| 臂 | 定義 | 判定對象 |
|---|---|---|
| **A1** carry 方向（無對沖） | pos = −sign(f̄_k − 1bp)，k 四格；A1x：僅 f̄_k 超出 train 折 q10/q90 才進場 | 統計 + 經濟（shift null） |
| **A2** W1 × 擁擠閘 | W1 sig1；當 sig1 = +1 且 f̄_k > q90 或 sig1 = −1 且 f̄_k < q10（train 折分位）→ 倉位 ×0.5 / ×0（兩格） | ΔSharpe(mf) vs W1 基線，shift null |
| **A3** 預測探針 | Spearman IC(f̄_k, 次 24h 永續報酬) 逐折逐年；條件於 W1 方向 | 報告層（|IC| 尺度） |
| **B1** 現貨對沖 carry | f̄_21 > τ_enter → 空永續 + 多現貨（各 1 單位名目），f̄_21 < τ_exit 或最短持有 7 天後退出；τ_enter ∈ {1.5, 3, 5} bp/8h、τ_exit = τ_enter/2；P&L/4h = 結算 funding − (r_perp − r_spot) − 進出成本 | 經濟 gate（見下） |
| **B0** 恆在 carry | 全程空永續多現貨（參照：funding 收入 vs 基差拖累的上限） | 報告層 |

只做正費率側（負費率側需借現貨做空，一般用戶不可得）。

## Null
- A1 / A2：**funding 序列逐幣 circular shift**（偏移 ∈ [30d, N−30d]，200 抽；規則對價格非路徑相依，shift null 有效——L-WSAT1-01 (c) 的例外條件成立）；讀 Sharpe(mf) 的 null p95。
- B：funding 收入為機械量，不設 null；報「Δbasis 拖累 / funding 收入」比與最差 5% 日。

## 讀數
A：Sharpe(gross / maker / taker / mf)、年化 %、逐年、逐幣、funding 收入與價格腿拆解、null p95。B：年化淨 carry、日 Sharpe、MDD、在倉時間比、逐年逐幣、Δbasis 拖累比、進出次數。**獨立性**：與 W1（maker+funding）日損益相關、最差 5% 日共現比（vs 獨立期望 0.05）。

## Gate（凍結）
- A1 / A2：Sharpe(mf) > 0 ∧ > shift null p95 ∧ 逐年 ≥ 4/5（2020–2024）∧ 逐幣 ≥ 6/9；A2 另需 ΔSharpe ≥ +0.05。
- B1：24 bps 來回成本後年化淨 carry > 0 於 ≥ 4/5 年 ∧ pooled 日 Sharpe > 1.0（τ 三格中至少兩格，孤立峰不立案）∧ 與 W1 日相關 < 0.3。過 gate = **出水（執行 / carry 井）**，附容量與左尾註記。

## 預測（凍結）
- **P-1** A1 四格 Sharpe(mf) ≤ +0.3 且 ≤ null p95：funding 收入為正（+3～12%/yr）但價格腿為負（費率符號 ≈ 動量符號，做空正費率 = 逆勢）。
- **P-2** A2 ΔSharpe ≤ null p95（funding 是動量代理，與 W1 冗餘）。
- **P-3** A3 |IC| < 0.03 全折；k ≥ 9 時符號為負（逆勢）。
- **P-4** B1 τ=3：2020 / 2021 / 2024 年化淨 carry 為正、2022–2023 ≤ 0；pooled 日 Sharpe > 1.0；Δbasis 拖累 < funding 收入 30%；與 W1 日相關 < 0.3，但最差 5% 日共現 ≥ 2×（去槓桿日基差爆開）。
- **P-5** 出水者只可能是 B；A 全敗。

## STOP
P0（永續抓取 + 現貨/永續對帳 + funding PIT 審計）→ P1（A1/A2/A3）→ P2（B0/B1）→ report → STOP；每 Phase 落盤。工具 `tools/well_gen/wcr1_*.py`（import wf1_run / wf1_funding_supp / wg8_common）。
