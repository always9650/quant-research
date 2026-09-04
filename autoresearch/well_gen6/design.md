# Design — well_gen6：真 point-in-time universe 軸（W1 載體的倖存者偏誤與容量檢驗）

> **北極星動作**（2026-09-04）：xasset_daily_attention 結案後生成新井候選。well_gen 帳面唯一未開的價格內軸 =
> **真 PIT universe**（wg5 P1 的 dynamic universe19 仍是今日存活者手選池）。本輪零訓練、零 frozen 讀取。
> 預先登記：本軸**預設定性為 W1 家族的容量/穩健性延伸**，「新井」宣稱只在 G4 獨立性成立時才允許。

## 資料（Phase 0）
- 名錄：data.binance.vision S3 listing `data/futures/um/monthly/klines/` = 曾有 K 線的全部 USDT-M 標的（860 個 USDT，
  其中 31 個已下市且不在 exchangeInfo）；fapi exchangeInfo 補 status / onboardDate（SETTLING 129、TRADING 718）。
- K 線：fapi `/fapi/v1/klines` 4h 全歷史（fapi 保留已下市標的歷史；首 bar = 上市、末 bar = 下市，例 LUNAUSDT 止於 2022-05-12）。
- 窗口：dev ≤ 2024-12-10（crypto_universal OOS_START）；2024-12-11 之後**封存不讀**（W1 家族已消費該窗，PIT 池則未讀 → 若要讀需用戶明確授權，列入待裁決）。
- 落地 `Datas/external/pit_universe/{SYM}_4h.parquet` + `roster.tsv`（gitignored）。

## 載體（沿用 baseline §A 冠軍，不改）
`sig = sign(Close_t − Close_{t−168h})`、4H bar、每 24h rebalance、等權池化、maker 2 / taker 7 bps per-side 解耦（tsmom_scan 同式）。
兩臂：(a) 純 sign；(b) sign × clip(σ*/σ_t, 0.25, 1.5) vol-sizing，σ* 改為 **causal expanding median**（PIT 標的無 dev 中位可用；U9 同套以保可比）。
下市處理：末 bar 後強制平倉，turnover 計 |pos|；末 bar 報酬照算（下市前崩跌由 short 腿收、long 腿付）。

## Universe 定義（成員資格只用 ≤ t 資訊）
| 代號 | 定義 |
|---|---|
| U9 | 冠軍等權 9 幣（基線，倖存者池） |
| PIT_top{N} | 每次 rebalance 以 trailing 30 日中位 quote volume 排名取前 N，N ∈ {9, 20, 40, 80}；上市 ≥ 14 日才可入 |
| PIT_all | 全部上市 ≥ 14 日且未下市者 |
| PIT_young | 上市 14–180 日（新幣段） |
| PIT_tail | PIT_all 扣除 PIT_top40（低流動性段） |

## Gate（預先登記）
- **G1 倖存者偏誤**：PIT_top9 vs U9 的 net@maker Sharpe 與 breakeven。U9 − PIT_top9 > 4 折 IQR → 9 幣池 edge 含倖存者成分。預測：差距小（TSMOM 對池不敏感），breakeven 兩者同級。
- **G2 廣度/容量**：Sharpe_maker(PIT_topN) 對 N 單調？B_eff（等權組合 σ² 對平均 σ² 之比的倒數）；**通過**=存在 N ≥ 20 使 Sharpe ≥ U9 且 4 折 net@maker ≥ 3/4 正。預測：N=20–40 微升後平坦（crypto 高相關，L-UNI-04 G3 B_eff 天花板）。
- **G3 下市漂移**：下市前 30 日的策略報酬貢獻（拆 long/short 腿）。預測：short 腿正貢獻、整體 ≤ +0.5%/yr。
- **G4 獨立性（L-WG5 教訓）**：PIT_tail 與 PIT_young 對 U9 日淨報酬 corr；**新井宣稱**需 corr < 0.5 且自身 net@maker Sharpe > null p95 且 4 折 ≥ 3/4。預測：corr 0.6–0.8 → 不成井，只記容量延伸。
- null：per-symbol 訊號 circular roll 20 offsets（pooled 口徑，L-UNI-06）。四檢查：per-year、median per-symbol、%pos、去 2020–21。

## STOP
G1–G4 全部離線一次跑完 → 報告 → 待裁決（是否讀封存窗、是否進 live 監測、PIT_tail 是否立井）。
