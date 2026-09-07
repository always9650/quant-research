# P0 — 路徑與橫斷面 label 審計（well_gen10）

W1 dev 段表 19978 段（2017-09-16 → 2024-12-09）；路徑 = `Datas/universal/{SYM}_4hour.npy`（W1 同源 Close）；長窗 W=42 根、短窗 6 根；signature 可算段 19978（1.000；缺 = 歷史不足 42 根或 BTC σ 未 warmup）。耗時 0.1 分。

## 1. Signature 基本恆等（隨機抽 2000 段）

| 檢查 | 值 | 判定 |
|---|---|---|
| level-1 = 窗總增量（max abs diff） | 0.00e+00 | PASS |
| level-2 對稱部 = S1⊗S1/2（shuffle identity，max abs diff） | 5.12e-13 | PASS |
| Lévy area(asset, BTC) 分佈 mean / sd / p5 / p95 | +0.942 / 14.302 / -19.877 / +25.126 | 反對稱項非退化 |
| t 通道總增量 = 1 | 1.000000–1.000000 | PASS |
| level-1 asset 通道 vs S0 r42·√42 相關 | 1.0000 | 同量（S0 含 signature 的一階項） |

## 2. 對齊 / 前視

- BTC 通道以資產 ts reindex + ffill；資產 bar ts = bar open，窗末 bar i 的 close 在 ts+4h（決策時刻）已知；BTC 同 ts 的 bar 同時收盤。ETH 4h ts 與 BTC 4h ts 交集比例 = 1.0000。
- corr(level-1 asset 通道, seg_fwd/σ)（未來）= +0.0670（應接近 0）；corr(level-1, 回看 r42/σ) = 1.000（應 ≈ 1）→ PASS

## 3. 橫斷面 label 統計（valid 聯集）

- 每 ts 成員數分佈：{9: 12951}；橫斷面 = 同 ts 的 U9 全體 24h 前瞻報酬（各幣自身 4h 序列；**修正**：段表同 ts 只有 2 或 5 個 rebalance 成員，故不用段表成員）；cs24 定義段（成員 ≥ 5）比例 1.000
- cs24 基率 0.445；ll24 基率 0.456（alt 段 11512）；dir24 基率 0.505
- corr(cs24, dir24) = 0.259；corr(cs_excess, seg_fwd) = 0.772（橫斷面超額與市場方向的重疊）
- cs_excess bps p10 / p50 / p90 = -291 / -23 / +286

| fold | cut | n_train(sig ok) | n_valid(sig ok) | cs24 基率 tr / va | csrank 切點 (pct) | BTC 衝擊層 va 段 |
|---|---|---|---|---|---|---|
| 0 | 2021-01-01 | 7009 | 4320 | 0.453 / 0.429 | 0.43 / 0.71 | 461（0.107） |
| 1 | 2022-04-26 | 11329 | 4320 | 0.443 / 0.454 | 0.43 / 0.71 | 533（0.123） |
| 2 | 2023-08-19 | 15649 | 4311 | 0.446 / 0.453 | 0.43 / 0.71 | 571（0.132） |

## 4. S0 / 分層

- S0 17 欄（+ per-fold sigma_ratio）全有限比例 1.000；BTC 衝擊層（前 24h |r_btc| > 1.5σ_btc·√6）於 valid 佔 0.121
- 衝擊層 alt 相對 BTC 超額 mean bps：in +60.1（n=1392）vs out +18.4

## 5. 紀律
- 零 RL、零 frozen 讀取；label 視界 24h ≤ purge 1 日；signature 只用窗末 bar 及之前的 close；BTC 通道 ffill 不前視；橫斷面 label 用同 ts 成員（成員 < 5 設 −1）。
