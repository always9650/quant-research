# Design — session_drift1（美國時段方向漂移 + Coinbase premium 前置小測；零訓練）

> **預登記凍結（2026-09-14；用戶裁決「其餘同意」，方案表第 2 項）**。零 RL、零訓練、零 frozen 讀取（dev ≤ 2024-12-10）。
> 外部視野的具體入口：公開評論常說「BTC 的漲幅集中在美國交易時段」、「Coinbase premium 反映美國機構買盤」。saga 的 well_session1 已把**執行成本、極值時刻、W1 換倉相位**三個時段軸關閉（L-WS1-01），但**沒有測過 BTC 自身的方向漂移按時段分層**，也沒測過 Coinbase premium。本井只補這兩格。
> 打破的共同假設：「方向與時鐘無關」→ 方向漂移是否集中在美國參與時段；「觀測只有 Binance」→ 跨所價差作為美國流量代理。

## 資料
- U9 1-min raw（`Datas/{SYM}_1min_raw.npy`，Binance 現貨）；主窗 2020-01-01→2024-12-10（永續時代、九幣共同）；BTC 延伸窗 2017-09→2019-12 只作報告。
- Coinbase Exchange 公開小時 K（`api.exchange.coinbase.com/products/BTC-USD/candles`，granularity 3600，新抓 ≤ 2024-12-10，快取 `Datas/universal/coinbase_BTCUSD_1h.csv`）。premium_t = Coinbase 收盤 / Binance 1h 收盤 − 1（同一 UTC 小時）。

## S1 時段漂移（統計）
- 時段（UTC 固定）：ASIA 00:00–08:00、EU 08:00–13:30、US 13:30–20:00（NYSE 現金盤）、LATE 20:00–24:00。**NY 時鐘版**：US = 09:30–16:00 America/New_York 逐日換算（DST 自動位移）。
- 讀數：每時段每日 log 報酬 → **每小時漂移**（bps/h）、每小時 vol、漂移/vol；U9 等權 pooled 與 BTC 單獨；逐年 2020–2024；週間 vs 週末。
- **Null 1（旋轉時鐘）**：時段邊界整體旋轉 δ ~ U[0, 24h)（全部日子同一 δ，保留 24h 週期結構、破壞與真時鐘的對齊），200 抽 → US 每小時漂移的 p95。固定相位規則，shift null 有效（L-WSAT1-01 (c) 例外條件）。
- **Null 2（vol 時鐘）**：每日把當日總報酬按各時段 realized vol 份額分配 → 「漂移均勻分佈在 vol 時間」下的 US 隱含漂移；actual − implied 之 30 日 block bootstrap 95% CI。
- **DST placebo**：NY 時鐘版 vs UTC 固定版差異須 > 旋轉 null 之對應差異 p95 才算「美國參與」機制；否則不可歸因。

## S2 時段可交易性（經濟）
- E1：只在 US 時段做多（13:30 進、20:00 出，每日 2 腿）；maker 2 / taker 7 bps 每腿；U9 等權與 BTC。
- E2：W1 方向 × 只持 US 時段（sig1 沿 W1 段，其餘時間空手）vs W1 全持：ΔSharpe（同成本）。
- 讀數：年化淨值、Sharpe、逐年。

## S3 Coinbase premium（BTC）
- 特徵（小時級，PIT = 該小時收盤）：prem、prem 30 日 rolling z、prem 24h 均值、prem 24h 變化。
- IC（Spearman）對次 1h / 4h / 24h Binance 報酬；逐年；null = premium 序列 circular shift（≥30 天）200 抽 p95。
- W1 段級：決策時刻前 24h prem 均值對 seg_fwd（BTC 段）IC + 同 null。

## Gate（凍結）
- S1：US 每小時漂移 > 旋轉 null p95 ∧ (actual − vol-implied) CI lo > 0 ∧ 逐年 ≥ 4/5 ∧ NY 時鐘版同過 → 時段方向軸「統計活」。
- S2：E1 maker 淨年化 > 0 ∧ Sharpe > 0.5；E2 ΔSharpe ≥ +0.05。
- S3：任一 horizon |IC| > 0.03 ∧ > null p95 ∧ 逐年同號 ≥ 4/5。
- 任一過 → 升格議題；全不過 → 時段方向軸與 premium 關閉。

## 預測（凍結）
- **P-1** pooled 2020–24 US 時段每小時漂移高於其他時段（牛市偏態），但逐年一致 ≤ 3/5，且 actual − vol-implied 落 CI 內 ⇒ 「美國時段效應」主要是 vol 時間非漂移時間。
- **P-2** NY 時鐘版與 UTC 版差異落旋轉 null 內（無法歸因美國參與）。
- **P-3** E1 maker 淨值 < 0（每日 4 bps 成本 > 漂移）；E2 ΔSharpe ≤ 0。
- **P-4** premium 對次 1h |IC| < 0.03、24h ≈ 0；W1 段級 ≈ 0。
- **P-5** 全不過 → GateFail；時段方向軸與免費跨所價差關閉，與 L-WS1-01 合併成時段軸四尺度關閉。

## STOP
P0（Coinbase 抓取 + 對齊審計）→ P1（S1 + S2）→ P2（S3）→ report → STOP。工具 `tools/well_gen/sd1_*.py`。
