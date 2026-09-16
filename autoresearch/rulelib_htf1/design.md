# Design — rulelib_htf1（規則庫高 TF replay：趨勢 / 突破 / 反轉 / 區間 × 4h / 1D / 1W × U9；零訓練）

> **預登記凍結（2026-09-15；用戶裁決「其餘同意」，方案表第 3 項）**。零 RL、零訓練、零 frozen 讀取（dev < 2024-12-11）。
> 背景：Stage 6 的五張 TA 卡只在 15min（與 1min 文件化）測過（L-S6-01：8/8 可執行臂 costed replay 負）；同一條規則在 4h（TSMOM L=168h）是 live 配方。本井把規則庫拉到 4h / 1D / 1W，並加上 W1 獨立性 gate 與家族層多重檢定，回答「趨勢 / 區間 / 突破」的可行性是不是 timeframe 問題。
> 打破的共同假設：「規則臂只在短 TF 測」。

## 資料與座標
- U9 4h OHLCV（`Datas/universal/{SYM}_4hour.npy`，Binance 現貨），dev < 2024-12-11；1D / 1W 為 4h 的曆法重採樣（UTC 日；週一起算週）。掃描器 warmup 60 根 TF bar（1W 為 60 週）。
- 執行：bar t 收盤確認 → 倉位作用於 t→t+1 的收盤對收盤報酬（與 wg1 / W1 同會計）；成本 |Δpos| × maker 2 / taker 7 bps。
- Basket：逐日（4h 加總六根、1D 原樣、1W 以週為單位）跨幣等權；Sharpe 年化（日 √365、週 √52）。年份 2020–2024（2017–19 只有部分幣，報告層）。

## 規則庫（家族 × 參數；掃描器沿 `tools/mcts_oracle/s6_ta_scanner.card_scan` 逐字）
| 家族 | 臂 | 參數格 |
|---|---|---|
| TREND | zz（always-in） | kz ∈ {2.4, 3.0, 3.6} |
| TREND | TSMOM sign(r_L)（always-in 多空） | L ∈ {5, 10, 20, 40} bar |
| TREND | TSMOM 多頭 only | 同上 |
| BREAKOUT | Donchian N 進 N/2 出 | N ∈ {20, 55} |
| BREAKOUT | sr breakout（band 0.25 ATR） | — |
| BREAKOUT | 雙頂底 dtb（tol 0.25） | — |
| REVERSAL | sr bounce（band 0.25） | — |
| REVERSAL | K 線 hammer / invham / engulf / star（前置趨勢 1 ATR，時間出場 20 bar） | 4 |
| REVERSAL | 1-bar reversal pos = −sign(r_1) | — |
| REVERSAL | Bollinger MR：\|z20\| > 2 進反向、\|z20\| < 0.5 出 | — |

3 TF × 20 臂 = **60 cells**。

## Null 與判準
- **Null**：倉位序列逐幣 circular shift（k ∈ [30, N−30] bar），400 抽 → net maker Sharpe 分佈；p = 抽樣 ≥ 實際 的比例。規則為固定 backward 函數、曝險非未來路徑函數，shift null 有效（L-WSAT1-01 (c) 例外條件）；它檢驗的是細尺度時點對齊，粗尺度 regime 曝險由逐年一致性把關。
- **家族層多重檢定**：α_family = 0.05 / (該 TF 該家族臂數)。
- **W1 獨立性**：與 W1（wg1 maker 口徑、dev）日 basket 相關；最差 5% 日共現比。
- **經濟 gate（cell）**：net maker Sharpe > 0.5 ∧ p < α_family ∧ 逐年 ≥ 4/5（2020–24）∧ 逐幣 ≥ 6/9。
- **獨立 gate**：經濟 gate ∧ corr(W1) < 0.5 ∧ 尾部共現 < 2×。經濟過而獨立不過 = **冗餘**（記錄，不立案）。
- 孤立峰不立案：同家族鄰參數或鄰 TF 至少一格同過。

## 預測（凍結）
- **P-1** TREND 於 4h / 1D 有臂過經濟 gate（Sharpe 0.6–1.0）但 corr(W1) ≥ 0.5 → 全部冗餘。
- **P-2** BREAKOUT 於 1D 淨正但 ≤ TREND，corr(W1) ≥ 0.5。
- **P-3** REVERSAL 於 4h / 1D 淨值 ≤ 0 或落 null；1-bar reversal 因每 bar 換手淨負。
- **P-4** 1W 全部落 null（樣本少），無 gate。
- **P-5** 獨立井 0 口；規則庫的淨產出 = 確認 W1 是趨勢族代表、日線反轉不成立。

## STOP
P1（60 cells + null + 獨立性）→ report → STOP。工具 `tools/well_gen/rl1_common.py` / `rl1_p1_replay.py`。

## P4 — kline_freq × lookback 二維網格（預註冊 2026-09-16；用戶裁決「研究者的問題」）

問題：Sharpe 的 60–800h 高原（P3）是「回看小時數」的性質，還是「4h bar」的性質？換 K 線週期時把回看小時數固定，決策時鐘是否有甜蜜點？

### 座標
- 資料：U9 `Datas/{SYM}_1min_OHLCV.npy` → Close 重採樣至 {1min, 15m, 1h, 4h, 1D}（UTC 左閉左標，與 `resample_ohlcv.py` 同）；dev < 2024-12-11、統計窗 2020–24；會計同 P1（pos_t 作用於 t→t+1 收盤報酬、|Δpos| × maker 2 / taker 7 bps）；basket 逐日等權；shift null 400（1min / 15m 亦 400）。
- 臂（每週期 8 格，共 40 cells）：
  | 臂 | 定義 | 回答 |
  |---|---|---|
  | TSMOM L=42h / 168h / 672h | L_bars = round(L_h / bar_h)，H = 1 bar | 時鐘不變性（同列跨週期） |
  | TSMOM L=168 bars | 用戶設計（對角線；1h 與 168h 列、4h 與 672h 列重合） | 配方跨圖 |
  | MACD fixed (12,26,9) bars：zero / cross | 用戶設計 | 配方跨圖 |
  | MACD scaled→168h：zero k = 168/(28.6·bar_h)、cross k = 168/(9·bar_h) | 以 P3 換算律把 L* 釘在 168h | L* 是否為作用變數 |
- 判準：**不變性** = 同一 L_h 列於 {1h, 4h, 1D} 的 gross Sharpe 極差 ≤ 0.3（≈ P3 null p95 帶寬）；econ gate 同 P1（maker > 0.5 ∧ p < α_family ∧ 年 ≥ 4/5 ∧ 幣 ≥ 6/9，α = 0.05/8）。

### 凍結預測
- **P4-1（時鐘不變性）**：L=168h 列 gross Sharpe 五週期極差 ≤ 0.3；maker 於 1h / 4h / 1D 平坦，15m 與 1min 因零點附近抖動使 legs/yr 單調上升而下降（1min legs ≥ 3× 4h），1min taker < 0。
- **P4-2（對角線）**：L=168 bars 峰值在 4h（=672h）；1min（2.8h）gross 即負；15m（42h）0–1；1D（4032h）< 0.75。
- **P4-3（MACD fixed）**：cross 只在 1D 過 econ（L* 216h）；zero 於 4h、1D 過；兩臂在 1min / 15m gross 亦 ≤ 0（L* 落反轉區）。
- **P4-4（MACD scaled）**：與 TSMOM 168h 列同形（gross 極差 ≤ 0.3）→ L* 是作用變數，bar 週期不是。
- **P4-5**：本井不產生 W1 之外的獨立載體（corr / 共現同 P1–P3 量級）。

工具 `tools/well_gen/rl1_p4_freqgrid.py`；STOP：40 cells → report → STOP。

## P5 — 常規指標參數 = 篩選出的核形狀？RSI(14) / Bollinger(20,2)（預註冊 2026-09-16；用戶裁決開啟）

假設（由 P4 L-RL1-02 延伸）：散戶指標的「常規參數」在日線上之所以存活，是因為 (a) 其等效回看 L* 落進 60–800h 高原，且 (b) 核對最新 bar 的權重小（時鐘不敏感）；預測力本身不是原因。本井用 MACD 之外的兩個常規指標檢驗 (a)(b)，並把核邊緣律分級：矩形（TSMOM，兩端滿權重）> SMA 距離（新端滿權重、舊端 1/N）> EMA 類（RSI Wilder / MACD，兩端平滑）。

### 座標
同 P4（U9 1min → {1min,15m,1h,4h,1D}；dev < 2024-12-11；統計窗 2020–24；會計同 P1；shift null 400；α = 0.05/8）。L* 以 P3 的一致率法在各週期就地估計（`eq_hours`）。

### 臂（每週期 8 格，40 cells）
| 臂 | 定義 | 檢驗 |
|---|---|---|
| rsi_trend(14) | pos = sign(RSI14 − 50)（= Wilder EMA 有號動量） | (a)(b) EMA 類 |
| rsi_mr(14) | RSI < 30 做多 / > 70 做空，回 50 出場（常規反轉用法） | 散戶方向 |
| boll_trend(20) | pos = sign(Close − SMA20)（中軌動量） | (a)(b) SMA 距離 |
| boll_breakout(20,2) | 收盤破上軌做多 / 破下軌做空，穿中軌出場 | Bollinger 本人的趨勢用法 |
| boll_mr(20,2) | \|z20\| > 2 反向進、\|z20\| < 0.5 出（P1 同臂） | 散戶方向 |
| rsi_trend→168h | n 依 4h 就地估得的 L* 線性縮放使 L* = 168h | (b) 不變性 |
| boll_trend→168h | 同上 | (b) 不變性 |
| boll_breakout→168h | 同上（k = 2 不變） | (b) 不變性 |

### 凍結預測
- **P5-1（常規參數落高原）**：1D 上 rsi_trend(14)、boll_trend(20)、boll_breakout(20,2) 的 L* 落 60–800h 且過 econ gate；4h 上 boll_trend / rsi_trend 過；1h / 15m / 1min 三者 L* < 48h，gross ≤ null p95。
- **P5-2（核邊緣律分級）**：縮放至 168h 後，1min legs/yr 排序 TSMOM(4992，P4) > boll_trend > rsi_trend ≈ MACD(≈100)；gross 極差（1min→4h）rsi_trend ≤ 0.3、boll_trend 介於 0.3 與 TSMOM 的 0.77 之間。
- **P5-3（散戶反轉方向）**：rsi_mr、boll_mr 五週期全不過 econ（P1 REVERSAL 0/18 的延伸；gross ≤ 0 於 ≥ 4/5 週期）。
- **P5-4**：無 W1 之外獨立載體；boll_breakout 1D 若過 econ 則 corr(W1) ≥ 0.5 或共現 ≥ 2×。
- **P5-5（假設本體）**：若 P5-1 與 P5-2 同時成立 → 「常規參數 = 落高原的平滑核」獲支持；若 rsi_trend 在 1h/15m 亦過 gate → (a) 被推翻（高原不是必要條件）；若 rsi_trend 縮放後極差 > 0.3 → (b) 被推翻。

工具 `tools/well_gen/rl1_p5_retail_kernel.py`；STOP：40 cells → report → STOP。
