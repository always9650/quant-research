# Design — s6_maker1（S6 規則臂於 maker 成交模型下重放；零訓練）

> **預登記凍結（2026-09-15；用戶裁決「其餘同意」，方案表第 4 項）**。零 RL、零訓練、零 frozen 讀取（dev < 2024-12-11）。
> 背景：L-S6-01 把 Stage 6 五張 TA 卡的 15min 可執行臂 8/8 判死，座標是每腿 7 bps taker。反轉族 gross 為正但小於成本（hammer +4.7k vs 10.3k bps）。一般用戶 maker 費率 2 bps，但掛單成交伴隨逆選擇與未成交風險，**不能把 7 換成 2 重算**。本井用 1-min 高低價模擬掛單成交，回答「maker 是否救回 S6 規則臂」。
> 打破的共同假設：「成本 = 固定 taker 費率」→ 成本 = 費率 + 成交機率 + 逆選擇。

## 資料與座標
- BTC 1-min（`Datas/BTCUSDT_1min_raw.npy`，wsat1 快取）為主（S6 域）；U9 延伸為報告層。15min bar = 1-min calendar floor；規則沿 `tools/mcts_oracle/s6_ta_scanner.card_scan` 逐字（S6 RULES 10 臂：kline×4、sr×2、donch×2、zz、dtb；warmup 60 TF bar）。
- 統計窗 2020-01-01→2024-12-10；BTC 延伸窗 2017-09 起報告層。

## 執行模型（每個倉位變動 = 一腿；翻倉 = 兩單位腿）
| 模型 | 進場腿 | 出場腿 | 成本 |
|---|---|---|---|
| **T**（S6 基準） | 訊號 bar 收盤後次 1-min 收盤市價 | 同 | 7 bps |
| **M-fb(τ)** | 於訊號 bar 收盤價 c0 掛限價；τ 分鐘內 1-min low < c0（買）/ high > c0（賣）即以 c0 成交；未成交 → 第 τ 分鐘收盤市價 | 同 | 成交 2 bps / 退路 7 bps |
| **M-cx(τ)** | 同上，未成交 → **取消**（該進場訊號跳過） | 出場腿一律 M-fb（必須離場） | 同上 |

τ ∈ {15, 60} 分鐘。成交價 = c0（保守：要求穿越而非觸及）。

## 會計（1-min 引擎）
逐分鐘倉位 p_t；非成交分鐘 Δ_t = p_{t−1}·(C_t/C_{t−1} − 1)；成交分鐘 f（p_old → p_new，價 P_f）Δ_f = p_old·(P_f/C_{f−1} − 1) + p_new·(C_f/P_f − 1) − |p_new − p_old|·cost。日加總 → Sharpe（√365）、年化 %、逐年。

## 讀數
每臂 × 模型：net Sharpe、年化 %、逐年、成交率、退路比例、**逆選擇**（成交分鐘收盤相對 c0 的順逆向均值 bps）、每腿實際成本（含逆選擇）；與 T 基準的 ΔSharpe。U9 延伸：逐幣 Sharpe 符號。

## Gate（凍結）
- 臂過 gate：M-fb 與 M-cx 兩模型（任一 τ）net Sharpe 皆 > 0.5 ∧ 逐年 ≥ 4/5（2020–24）∧ U9 延伸逐幣 ≥ 6/9。
- 反轉族與趨勢／突破族分開報：趨勢／突破族 gross 本身負（L-S6-01），預期 maker 無法翻正。

## 預測（凍結）
- **P-1** 成交率：τ=15 約 60–85%、τ=60 約 85–95%（15min 反轉訊號後價格常回穿 c0）。
- **P-2** 逆選擇存在：成交分鐘收盤相對 c0 平均逆向（買單成交時價格已低於 c0），把每腿有效成本推回 4–6 bps，maker 節省被吃掉一半以上。
- **P-3** 反轉族（hammer / invham / engulf / star / sr_bounce）在 M-fb 下 Sharpe ≤ +0.3，無臂過 gate；M-cx 略優於 M-fb 但仍 ≤ 0.5。
- **P-4** 趨勢／突破族（donch / zz / sr_breakout / dtb）維持負（gross 負）。
- **P-5** 0 臂過 gate → L-S6-01 於 maker 座標維持；「費率等級重開條件」關閉。

## STOP
P1（10 臂 × 5 模型 × BTC）→ P2（U9 延伸，僅 BTC 上 Sharpe > 0 的臂）→ report → STOP。工具 `tools/well_gen/s6m_*.py`。
