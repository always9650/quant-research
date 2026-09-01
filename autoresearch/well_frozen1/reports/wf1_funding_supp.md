# wf1_funding_supp — 資金費率實算補充：D1/D2 決策在 funding-adjusted 會計下不變

> 日期：2026-09-01　|　授權：用戶裁決「funding 可實算、先行納入；滑價留 live 實測；
> 容量/衝擊不計」　|　工具：`tools/well_gen/wf1_funding_{fetch,supp}.py`
> **紀律聲明**：frozen 窗已於 2026-08-31 消費。本補充是已消費 tape 上的**成本會計精修**
> （配方零改動、無新決策 gate），非新的 frozen 讀取；讀數如實記錄，決策翻轉與否交用戶。

## 0. 一句話結論

**funding 拖累真實但不翻盤：W1v2 frozen +0.380 → +0.351（拖累 1.66%/yr），D1 換裝
不變；R2 反而收 funding（+0.569 → +0.581），D2 觀察清單被強化。** live-forward 的
紙上預期應以本表 fadj 欄為準；殘餘未建模項只剩滑價/fill 率（留 live 實測）。

## 1. 資料與會計

- Funding 來源：Binance USDT-M `fapi/v1/fundingRate` 全歷史（UNIVERSE9，各自上市起
  ~2019-09..2020-09 → 2026-06-11），快取 `Datas/universal/funding_{SYM}.csv`（gitignored）。
  平均費率多為正（BTC +1.08、ETH +1.30、XRP +1.38 bp/8h；BNB/SOL ≈0）——多頭腿付、
  空頭腿收。
- 會計：段 (ts, ts+24h] 內 pos 恆定（ts=bar open，訊號於 close(ts+4h) 成立），
  funding 事件窗 = (ts+4h, ts+28h]，段拖累 = pos × Σ rate，直接自 net 中扣除。
- 覆蓋率：frozen 窗 1.00；dev 窗 0.78（perp 上市前之段以 0 計）→ dev 拖累略被低估。

## 2. 讀數總表（段口徑 Sharpe，√365）

| 臂 | 窗 | no-funding | **fadj** | funding 拖累 (%/yr) |
|---|---|---|---|---|
| W1 overlay | dev* | 1.074 | 1.002 | +5.44 |
| W1 overlay | frozen | +0.148 | **+0.121** | +2.05 |
| **W1v2 full** | dev* | 1.366 | 1.274 | +5.95 |
| **W1v2 full** | frozen | **+0.380** | **+0.351** | +1.66 |
| R2 maker | dev | 0.460 | 0.465 | −0.19（收費） |
| **R2 maker** | frozen | **+0.569** | **+0.581** | −0.30（收費） |
| R2 taker | frozen | +0.432 | +0.444 | −0.30 |

\* dev 列為**同管線內部對照**（wf1_run 的 walk-forward 續訓管線，meta-keep 折僅覆蓋
frozen，dev 段 keep 視為 1）——與 wg2 正典 dev 讀數（1.530/1.199）口徑不同，
僅用於量測 funding 拖累量級，不取代 wg2 記錄。

Frozen 逐段（fadj，yearly）：W1v2 = 2024尾 −2.24 / 2025 **+0.48** / 2026H1 +0.31；
R2 = −2.43 / +0.43 / **+1.52**。與 no-funding 版形狀一致。

## 3. 決策複核

- **D1（W1v2 換裝）不變**：fadj 下 +0.351 vs W1 +0.121，Δ+0.23 保持；2025 防禦年
  W1 −0.11 vs W1v2 +0.48 依舊成立（L-WF1-02 濾網防禦結論對 funding 穩健）。
- **D2（R2 觀察清單）強化**：R2 是「大動量後反向」——事件後做空的腿多處於正費率
  環境**收取** funding，dev 與 frozen 皆為負拖累（−0.2~−0.3%/yr 增益）。機制一致性
  佐證：這不是雜訊，是逆勢載體的結構性小順風。
- **D3（CS 否決）無需複核**：CS 已被 no-funding 讀數否決（−0.759），funding 只會更差
  （其多空腿與 W 家族同屬動量方向，淨拖累同號），不另計。

## 4. 量級解讀與 live-forward 含義

1. **拖累量級 ≈ 手續費的同一數量級**：W1v2 frozen 年換手下 maker 費 ≈ 數 %/yr，
   funding 1.66%/yr 與之相當——證實「先算 funding」的裁決必要；若留到 live 才發現，
   會被誤讀為 alpha 衰減。
2. **dev（含 2020-21 牛市）拖累 ~6%/yr 遠高於 frozen ~2%/yr**：正費率環境下 TSMOM
   偏淨多、付費最重；frozen 窗費率溫和。live-forward 若重回高費率牛市，W1v2 應預期
   拖累回到 3-6%/yr 帶——監測面板應把「淨 funding 暴露」列為常設欄。
3. **未建模殘項只剩執行面**：滑價與 maker fill 率（留 live，L2 pilot 之 0.89–0.99
   fill 為先驗）；容量/衝擊依用戶裁決不計。
4. R2 的 funding 順風依費率 regime 而變（費率轉負時反轉為拖累）——觀察清單監測
   沿 L-WF1-03 事件段 rolling 讀數時，同步記事件段 funding 淨額。

## 5. 產出物

`wf1_funding.tsv`（本表全數字）、`tools/well_gen/wf1_funding_fetch.py`（抓取，含快取）、
`tools/well_gen/wf1_funding_supp.py`（實算）。
