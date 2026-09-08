# P0 — 五模態可得性 / PIT / 覆蓋 / 陳舊度 / 價格冗餘審計（well_gen12）

W1 dev 段表 19978 段（2017-09-16 → 2024-12-09，U9，ts + 24h ≤ 2024-12-11）；決策時刻 = ts + 4h。抓取紀錄 `Datas/external/wg12/fetch_log.tsv`（15 列，gitignored）。零 RL、零 frozen 讀取（資料抓到今日，但只在 dev 段上對齊）。

## 1. 可得性（2026-09-08 實抓）

| 模態 | 來源 | 原始歷史 | 列數 | 狀態 / 備註 |
|---|---|---|---|---|
| C1 | deribit get_volatility_index_data res=3600 | 2021-03-24 00:00:00 → 2026-09-08 06:00:00 | 95726 | 可得；BTC+ETH; ts = hour-bar open (UTC) |
| C2 | cftc fut_fin_txt_{YYYY}.zip + newcot/FinFutWk.txt (TFF futures-only) | 2018-04-10 → 2026-09-01 | 718 | 可得；markets: BITCOIN - CHICAGO MERCANTILE EXCHANGE | MICRO BITCOIN - CHICAGO MERCANTILE EXCHANGE; as_of = Tuesday  |
| C3 | defillama stablecoincharts/all + stablecoin/1 + stablecoin/2 | 2017-11-29 → 2026-09-08 | 3206 | 可得；daily 00:00 UTC snapshot; consumer shifts 1 day |
| C4 | blockchain.info charts (n-unique-addresses,hash-rate,estimated-transaction-volume-usd,transaction-fees-usd,total-bitcoins) | 2009-01-03 → 2026-09-07 | 6457 | 可得；daily; consumer shifts 1 day |
| C4 | blockchain.info charts mempool-size (15-min) | 2016-06-14 14:45:00 → 2026-09-08 05:15:00 | 358691 | 可得；last value before decision time |
| C5 | binance vision futures/um/daily/bookDepth/BTCUSDT | 2023-01-01 → 2024-12-11 | 4210 | 可得；missing_days=3; 4h agg of ~30s snapshots (±1%/±5% cumulative notional) |
| C5 | binance vision futures/um/daily/bookDepth/ETHUSDT | 2023-01-01 → 2024-12-11 | 4216 | 可得；missing_days=2; 4h agg of ~30s snapshots (±1%/±5% cumulative notional) |
| C5 | binance vision futures/um/daily/bookDepth/BNBUSDT | 2023-01-01 → 2024-12-11 | 4210 | 可得；missing_days=3; 4h agg of ~30s snapshots (±1%/±5% cumulative notional) |
| C5 | binance vision futures/um/daily/bookDepth/XRPUSDT | 2023-01-01 → 2024-12-11 | 4210 | 可得；missing_days=3; 4h agg of ~30s snapshots (±1%/±5% cumulative notional) |
| C5 | binance vision futures/um/daily/bookDepth/ADAUSDT | 2023-01-01 → 2024-12-11 | 4210 | 可得；missing_days=3; 4h agg of ~30s snapshots (±1%/±5% cumulative notional) |
| C5 | binance vision futures/um/daily/bookDepth/TRXUSDT | 2023-01-01 → 2024-12-11 | 4204 | 可得；missing_days=4; 4h agg of ~30s snapshots (±1%/±5% cumulative notional) |
| C5 | binance vision futures/um/daily/bookDepth/DOGEUSDT | 2023-01-01 → 2024-12-11 | 4210 | 可得；missing_days=3; 4h agg of ~30s snapshots (±1%/±5% cumulative notional) |
| C5 | binance vision futures/um/daily/bookDepth/SOLUSDT | 2023-01-01 → 2024-12-11 | 4204 | 可得；missing_days=4; 4h agg of ~30s snapshots (±1%/±5% cumulative notional) |
| C5 | binance vision futures/um/daily/bookDepth/AVAXUSDT | 2023-01-01 → 2024-12-11 | 4210 | 可得；missing_days=3; 4h agg of ~30s snapshots (±1%/±5% cumulative notional) |
| C5 | binance vision futures/um/daily/liquidationSnapshot | - → - | 0 | **不可得**；UNAVAILABLE: prefix empty on data.binance.vision (daily and monthly listings, 2026-09-08) |

預先指定但來源不提供的特徵（依 design「取得失敗記不可得、不補替代」）：
- C1: dvol_term (API has no tenor data)
- C5: liq_notional_24h/σ, liq_long_share_24h, liq_burst_z (liquidationSnapshot not on Vision)；spread_z (bookDepth is %-bucket cumulative notional, no top-of-book)

## 2. PIT 規則、覆蓋率、陳舊度（dev 段）

| 模態 | PIT 規則 | 特徵數 | 覆蓋（全 dev） | 首個可用段 | fold0 / fold1 / fold2 valid 覆蓋 | 陳舊度 med / p95 / max（h） | PIT 自檢 |
|---|---|---|---|---|---|---|---|
| C1 | 小時 bar（open ts）於 ts+1h 完成 → 最後 ts+1h ≤ dec | 5 | 0.598（11948） | 2021-04-22 | 0.77 / 1.00 / 1.00 | 0.0 / 0.0 / 0.0 | PASS（stale ≥ 0 全列） |
| C2 | as_of 週二、公佈週五 20:30 UTC（as_of+3d 20:30）→ ffill 至下次公佈 | 6 | 0.929（18557） | 2018-10-05 | 1.00 / 1.00 / 1.00 | 79.5 / 155.5 / 191.5 | PASS（stale ≥ 0 全列）；自 as_of 最小 lag 96.0h ≥ 75.5h ✓（自公佈最小 3.5h） |
| C3 | 日線 D 於 D+1 00:00 可用（shift 1 日） | 5 | 0.978（19540） | 2018-01-13 | 1.00 / 1.00 / 1.00 | 4.0 / 20.0 / 20.0 | PASS（stale ≥ 0 全列）；自公佈最小 lag 0.0h（自日線 D 起 ≥ 24h） |
| C4 | 日線 D 於 D+1 04:00 可用（shift 1 日 + 一根 4h bar 處理餘裕，較 design 更保守）；mempool 15 分鐘取 ≤ dec 最後值 | 6 | 0.996（19892） | 2017-09-16 | 0.99 / 1.00 / 0.99 | 16.0 / 20.0 / 20.0 | PASS（stale ≥ 0 全列）；自公佈最小 lag 0.0h（自日線 D 起 ≥ 24h） |
| C5 | 4h bar（快照 ≤ bar_end）→ 最後 bar_end ≤ dec；>24h 缺口設 NaN | 2 | 0.317（6336） | 2023-01-04 | 0.00 / 0.47 / 1.00 | 0.0 / 0.0 / 24.0 | PASS（stale ≥ 0 全列） |

C5 逐幣 fallback（缺者用 BTC）：0 段（U9 全部有 bookDepth）。
C5 4h 聚合：37884 列、(sym, bar_end) 重複 0 列（日檔邊界拆分；讀出時以最後一列為準）；每 bar 快照數 med 480、< 100 者 54 列（0.1%）。

K1+all（五模態全有限）覆蓋 0.315（6300 段，首段 2023-01-04）→ K1+all 只在 fold 2 可讀（C5 起 2023-01）；C1 起 2021-04 → fold 0 valid（2021-01-01 起）前 3.5 個月 NaN。

## 3. 特徵摘要與價格冗餘（fold-2 train 列；K1 = wg8 20 特徵；ρ = 與 K1 各特徵的最大 |Spearman|；R² = ridge(α=1) 以標準化 K1 解釋該特徵）

| 模態 | 特徵 | n | mean | std | p5 | p50 | p95 | max \|ρ\|（對哪個 K1） | R²_K1 |
|---|---|---|---|---|---|---|---|---|---|
| C1 | dvol_z250 | 7619 | -0.589 | 1.150 | -2.280 | -0.594 | +1.477 | 0.569（vol_size） | 0.402 |
| C1 | dvol_chg_24h | 7859 | -0.001 | 0.052 | -0.073 | -0.004 | +0.078 | 0.196（trend_r6） | 0.144 |
| C1 | dvol_chg_168h | 7811 | -0.007 | 0.121 | -0.160 | -0.022 | +0.209 | 0.250（mom_strength） | 0.251 |
| C1 | ivrv | 7867 | -0.003 | 0.485 | -0.815 | +0.022 | +0.775 | 0.575（hl20） | 0.404 |
| C1 | dvol_eth_btc | 7867 | +0.162 | 0.109 | -0.017 | +0.151 | +0.367 | 0.245（vol60） | 0.174 |
| C2 | lev_net | 10424 | -0.343 | 0.126 | -0.522 | -0.366 | -0.106 | 0.363（vol_size） | 0.278 |
| C2 | am_net | 10424 | +0.236 | 0.206 | -0.033 | +0.305 | +0.505 | 0.516（sigma_ratio） | 0.475 |
| C2 | dealer_net | 10424 | -0.078 | 0.096 | -0.239 | -0.050 | +0.032 | 0.620（vol_size） | 0.433 |
| C2 | lev_net_chg_4w | 10424 | +0.000 | 0.087 | -0.148 | +0.005 | +0.144 | 0.175（vol60） | 0.100 |
| C2 | oi_chg_4w | 10424 | +0.025 | 0.202 | -0.230 | -0.011 | +0.449 | 0.212（rsi14） | 0.115 |
| C2 | crowd_z | 10424 | -0.013 | 1.174 | -1.567 | -0.185 | +2.216 | 0.305（ma200_dist） | 0.228 |
| C3 | supply_chg_7d | 10424 | +0.016 | 0.036 | -0.010 | +0.006 | +0.073 | 0.558（ma200_dist） | 0.301 |
| C3 | supply_chg_30d | 10424 | +0.069 | 0.114 | -0.036 | +0.036 | +0.294 | 0.574（ma200_dist） | 0.491 |
| C3 | supply_z_90d | 10424 | +0.316 | 1.729 | -2.216 | +1.171 | +2.235 | 0.522（carry7） | 0.379 |
| C3 | usdt_share_chg_30d | 10424 | -0.003 | 0.026 | -0.039 | -0.003 | +0.038 | 0.489（vol_size） | 0.303 |
| C3 | supply_accel | 10424 | -0.053 | 0.090 | -0.232 | -0.027 | +0.029 | 0.552（ma200_dist） | 0.458 |
| C4 | addr_z_90d | 10417 | +0.079 | 1.061 | -1.871 | +0.247 | +1.569 | 0.270（dd60） | 0.105 |
| C4 | txvol_usd_z_90d | 10388 | +0.045 | 1.055 | -1.868 | +0.200 | +1.636 | 0.247（ret60） | 0.086 |
| C4 | hashrate_chg_30d | 10424 | +0.031 | 0.159 | -0.233 | +0.043 | +0.260 | 0.174（dd60） | 0.118 |
| C4 | fees_z_90d | 10424 | +0.032 | 1.220 | -1.827 | -0.014 | +2.096 | 0.326（tsmom60） | 0.131 |
| C4 | mempool_z_30d | 10424 | +0.129 | 1.076 | -1.608 | +0.215 | +1.665 | 0.103（vol60） | 0.046 |
| C4 | nvt_proxy | 10388 | +5.183 | 0.511 | +4.444 | +5.130 | +6.128 | 0.169（sigma_ratio） | 0.063 |
| C5 | depth_imb_5 | 2036 | +0.050 | 0.073 | -0.071 | +0.050 | +0.170 | 0.194（carry7） | 0.079 |
| C5 | depth_total_z | 2007 | +0.068 | 1.253 | -1.985 | +0.102 | +1.963 | 0.278（ret5） | 0.156 |

模態層冗餘（各特徵 R²_K1 的最大值）：C1 0.40、C2 0.47、C3 0.49、C4 0.13、C5 0.16。R² > 0.5 者視為「與價格路徑共線」，其邊際 MI 讀數需特別配同構 null。

## 4. 模態內特徵相關（|Spearman| 最大對）

- C1: max |ρ| = 0.35（dvol_z250 × dvol_eth_btc）
- C2: max |ρ| = 0.67（am_net × dealer_net）
- C3: max |ρ| = 0.97（supply_chg_30d × supply_accel）
- C4: max |ρ| = 0.79（txvol_usd_z_90d × nvt_proxy）
- C5: max |ρ| = 0.03（depth_imb_5 × depth_total_z）

## 5. Label 於各 fold valid（vs5 三分位以 fold-train 切）

| fold | n_va | y_net P(1) | cs24 P(1)（定義率） | vs5 低/中/高 |
|---|---|---|---|---|
| 0 | 4320 | 0.495 | 0.429（1.00） | 0.30 / 0.39 / 0.30 |
| 1 | 4320 | 0.481 | 0.454（1.00） | 0.39 / 0.31 / 0.30 |
| 2 | 4311 | 0.485 | 0.453（1.00） | 0.26 / 0.38 / 0.35 |

## 6. 判定

- 可得：C1 / C2 / C3 / C4 / C5(bookDepth)；**不可得：C5 liquidationSnapshot**（Vision daily 與 monthly 目錄皆空）→ C5 只剩簿深兩特徵（depth_imb_5、depth_total_z），強平三特徵與 spread_z 不補替代。C1 dvol_term 無 tenor 端點，省略。
- PIT 自檢全 PASS（每列對齊值的公佈時間 ≤ 決策時刻；COT 自持倉日最小 lag ≥ 75.5h；C3 自日線 D 起 ≥ 24h；C4 日線 ≥ 28h）。C2 假設公佈永遠在週五 20:30 UTC——假日延後至週一的週（每年 ~4–5 次）會提早 3 日可見，屬保守方向的反面；P1 若 C2 過線需補「+6 日」變體重驗。
- 覆蓋：C2/C3/C4 幾乎全 dev；C1 從 2021-04（fold 0 valid 前 3.5 月缺）；C5 從 2023-01（只 fold 2 完整、fold 1 valid 末段 ~7 個月）→ 每模態邊際 MI 在「該模態有限列 ∩ K1 有限列」上與 K1 同列重擬合比較（K1r_x），不跨模態共用 valid 列。
- 冗餘：見 §3 R²_K1；C1 ivrv 與 sigma_ratio / vol_size 天然共線（RV 分母），dvol_z250 為外部量。

耗時 0.1 分。工具 `tools/well_gen/wg12_{fetch,common,p0_audit}.py`。