# Research Tree — session_drift1（美國時段方向漂移 + Coinbase premium 前置小測；零訓練）

ROOT：09-14 方案表第 2 項——外部視野入口：「BTC 漲幅集中在美國時段」「Coinbase premium = 美國機構買盤」。well_session1 已關執行成本 / 極值時刻 / W1 相位三個時段軸（L-WS1-01），但未測方向漂移本身與跨所價差。spec 凍結 30fddf6。dev 2020-01-01→2024-12-10，零 frozen 讀取。

├─✓ P0 | Coinbase BTC-USD 小時 K 抓取（公開 API，2017-09→2024-12-10，63,757 根）+ 對齊 | 與 Binance 小時邊界對齊；premium 中位 / p1 / p99 見 [p2](reports/sd1_p2_premium.md) 首段
├─⚠ 儀器修正 | NY 時鐘 mask 初版取「00:00 UTC 換算 NY 日」致全空（NY 讀數 0.0）→ 改為同曆日 NY 09:30–16:00；premium null 迴圈對 rolling 特徵的 NaN 未遮罩致 null 為 nan → 修正。判準未動
├─✗ P1 | S1 時段漂移 + S2 可交易性 | **S1 0/2、S2 0/6**。U9 等權 US 時段 −0.09 bps/h（CI −1.75～+1.29；其他時段均值 +1.26）、BTC +0.42（CI −1.08～+1.85）；旋轉時鐘 null p95 2.02 / 1.59；vol 時鐘 excess −0.88 / −0.18（CI 含 0）；NY 時鐘版 −0.45 / +0.20，時鐘差 −0.36 / −0.22 < null 2.2 / 1.4；逐年 2/5 與 3/5（2020 +2.0/+3.2 → 2022 −3.2/−2.5）；週間 −0.65 / +0.20、週末 +1.30 / +0.96；**漂移最高的時段是 LATE 20–24 UTC（+2.5 bps/h，兩者皆是）非 US**；E1 只在 US 時段做多 maker 年化 −16.7% / −4.7%、taker −53% / −41%；E2 W1 只持 US 時段 Sharpe 1.02 → 0.64 → [p1](reports/sd1_p1_session.md)
├─✗ P2 | S3 Coinbase premium（BTC） | **0/13**。prem 對 r1h IC +0.023（null ±0.012、**5/5 年同號 +0.018～+0.024**）、r4h +0.026（null ±0.022、5/5）、r24h +0.030（null ±0.045、2/5）；prem_z30d r4h +0.026（5/5）、r24h +0.039（null ±0.039、3/5）；prem_ma24 / chg24 全落 null；W1 段級 +0.014 落 null ⇒ 一致同號的次門檻訊號（|IC| < 0.03；小時 vol ~60 bps × 0.02 ≈ 1 bps/h ≪ maker 來回 4 bps） → [p2](reports/sd1_p2_premium.md)
└─○ 出水 | 無；時段方向軸與免費跨所價差關閉，與 L-WS1-01 合併為時段軸四尺度關閉 → [closure](closure.md)
