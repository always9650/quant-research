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

## P6 — regime × 橫斷面排名（文章規則最後一條；預註冊 2026-09-17，用戶裁決開啟）

問題：Binance Square 文章的「上漲行情做多最強幣、下跌行情做空最弱幣」是 W1 之外的獨立來源，還是 W1 多頭曝險的換寫法？這是文章四條規則中唯一未驗證的一條，也是本井唯一尚未測的機制類型（橫斷面排名 × 市場 regime 條件）。

### 座標
同 P1（U9 `Datas/universal/{SYM}_4hour.npy`；dev < 2024-12-11；統計窗 2020–24；bar t 收盤確認 → 作用於 t→t+1 收盤報酬；|Δpos| × maker 2 / taker 7 bps；basket 逐日等權、4h 六根加總；Sharpe 年化 √365；倉位逐幣 circular shift null 400 抽）。**零 RL、零訓練、零 frozen 讀取。**
- 市場 regime：`R_t = sign(r_{L_reg})`，r 取 U9 等權 basket 的價格指數（逐幣 Close 正規化後平均），`L_reg ∈ {168h, 720h}`。
- 橫斷面分數：每幣 `r_{L_cs}`，`L_cs ∈ {168h, 336h, 720h}`，跨九幣排名（rank 1 = 最強）。
- TF：4h（決策每 24h，同 W1 時鐘；倉位在 24h 邊界更新、期間持有）與 1D。
- 倉位正規化：每腿 1/k 權重，總曝險 ≤ 1（A/B 兩腿各 1/(2k) 時為市場中性；A 單腿時 1/k）。

### 臂（每 TF × 每 (L_reg, L_cs, k) 組合）
| 臂 | 定義 |
|---|---|
| A 文章規則 | R>0 → 等權做多 top-k、R<0 → 等權做空 bottom-k、R=0 空手；k ∈ {2, 3} |
| B 純橫斷面（市場中性對照） | 永遠 long top-k / short bottom-k，不看 R |
| C regime-only（W1 對照） | 以 R 的符號等權持有九幣（不做橫斷面選擇） |
| D 文章規則的中性腿 | A 的日損益對 C 的日損益 OLS 迴歸取殘差（beta 以全窗估計，記錄件；殘差 = A 扣掉 regime 曝險後剩下的橫斷面成分） |

臂數：A/B 隨 (L_reg, L_cs, k) 變化，C 只隨 L_reg 變化。每 TF：A = 2×3×2 = 12、B = 3×2 = 6（B 不看 R）、C = 2、D = 12 → 32 cells/TF，**兩 TF 共 64 cells**。α_family = 0.05 / 該 TF 該臂家族的臂數（A 12、B 6、C 2、D 12）。

### 判準
- econ gate：net maker Sharpe > 0.5 ∧ p_null < α_family ∧ 年 ≥ 4/5 ∧ 幣 ≥ 6/9。**幣層一致性對 A/B/D 以「拿掉該幣後 basket 仍為正」定義**（橫斷面臂的單幣損益不可分離）。
- indep gate：econ ∧ **corr(W1) < 0.3**（P6 從嚴，預先宣告；P1–P5 用 0.5）∧ 最差 5% 日共現 < 2×。W1 日損益用 `rl1_common.w1_daily()` 並**對齊 ts+1 日**（L-RL1-01 儀器教訓）。
- 孤立峰規則：同家族鄰參數（相鄰 L_cs / k）或鄰 TF 至少一格同過才立案。

### 凍結預測（寫入後不得改）
- **P6-1** A 於 4h / 1D 過 econ（maker Sharpe 0.8–1.5）但 corr(W1) ≥ 0.5、最差 5% 日共現 ≥ 3× → 冗餘（＝ W1 的多頭趨勢曝險換了個選股外衣）。
- **P6-2** B（市場中性）corr(W1) < 0.3 成立，但 maker Sharpe < 0.5 或 p ≥ α_family → 不過 econ（cross_asset 結案 L-CA01：橫斷面 alpha 真但薄、breakeven ≈ 2.5 bps，成本殺）。
- **P6-3** C ≈ W1：corr(W1) ≥ 0.8（L_reg=168h 時），確認 regime 腿就是 W1 載體。
- **P6-4** D 的殘差 Sharpe ≤ null p95（即 A 扣掉 regime 後無剩餘）；若 D 過 indep gate 且鄰格同過 → 這才是唯一可立案的東西。
- **P6-5** 立案 0/64；文章四條規則全部落入 W1 載體或已關閉的軸。

工具 `tools/well_gen/rl1_p6_csregime.py`；STOP：64 cells → report → STOP（裁決合併後才開 P7）。

## P7 — 成交量調變趨勢臂：關閉指標軸最後一塊（預註冊 2026-09-17，用戶裁決開啟）

問題：P1–P6 的規則庫只吃 OHLC。成交量是唯一還沒進過本井的價格內觀測。把它當輸入（成交量核）或當調變（gate / sizing），能不能讓趨勢載體變成 W1 之外的獨立來源，或至少提升 Sharpe？

### 座標
同 P1（U9 `Datas/universal/{SYM}_4hour.npy` 含 Volume；1D 為 4h 曆法重採樣、Volume 加總；dev < 2024-12-11、統計窗 2020–24；bar t 收盤確認 → 作用於 t→t+1 收盤報酬；|Δpos| × maker 2 / taker 7 bps；basket 逐日跨幣等權；Sharpe 年化 √365；倉位逐幣 circular shift null 400 抽）。**零 RL、零訓練、零 frozen 讀取。** TF ∈ {4h, 1D}，各臂以該 TF 原生時鐘逐 bar 再平衡（同 P1，不做 P6 的 24h gating）。

### 臂（每 TF 17 格 → **34 cells**）
| 家族 | 臂 | 定義 |
|---|---|---|
| VOL_KERNEL | `obv_slope(L)` × L ∈ {168, 336, 720}h | OBV = cumsum(sign(ΔC)·V)；pos = sign(OBV_t − OBV_{t−L}) |
| VOL_KERNEL | `mfi_50(14)` | 常規 bar 參數；pos = sign(MFI₁₄ − 50) |
| VOL_KERNEL | `mfi_50→168h` | n = 168/bar_h bars（P5 縮放律） |
| VOL_KERNEL | `cmf(20)` | 常規 bar 參數；pos = sign(CMF₂₀) |
| VOL_KERNEL | `cmf→168h` | n = 168/bar_h bars |
| VOL_KERNEL | `vwap_dist(L)` × L ∈ {168, 336, 720}h | pos = sign(C − rolling VWAP_L) |
| VOL_KERNEL | `vw_mom(L)` × L ∈ {168, 336, 720}h | pos = sign(Σ vᵢ·rᵢ / Σ vᵢ)，成交量加權動量 |
| VOL_MOD | `tsmom_volgate_hi` | TSMOM 168h，僅在 volume z(240 bar) > 0 時持倉 |
| VOL_MOD | `tsmom_volgate_lo` | 對照：僅在 z < 0 時持倉 |
| VOL_MOD | `tsmom_volsize` | TSMOM 168h 倉位 × clip(z, 0.25, 1.5) |
| REF | `tsmom(168h)` | P1/P3 baseline，報告用，不計入家族 α、不進 gate 計數 |

α_family = 0.05 / 13（VOL_KERNEL）、0.05 / 3（VOL_MOD）。

### 判準
- econ gate 同 P1：net maker Sharpe > 0.5 ∧ p_null < α_family ∧ 年 ≥ 4/5 ∧ 幣 ≥ 6/9。
- indep gate：econ ∧ **corr(W1) < 0.3**（沿用 P6 共用座標的從嚴門檻；同時記錄 0.5 口徑讀數，兩種讀法都可回答）∧ 最差 5% 日共現 < 2×。W1 對齊 ts+1 日（L-RL1-01）。**落在 [1.5, 2.5] 的共現讀數依 L-RL1-04 必須配起點掃描與最差 10% 日第二口徑才可採信。**
- 孤立峰不立案：同家族鄰參數或鄰 TF 至少一格同過。
- VOL_MOD 的增量以對 REF 的 ΔSharpe 判定，並配 null p95 帶寬。

### 凍結預測（寫入後不得改）
- **P7-1** 所有成交量核（obv / mfi / cmf / vwap / vw_mom）在 L* 落 60–800h 高原時過 econ，但 corr(W1) ≥ 0.5 或最差 5% 日共現 ≥ 3× → 全部冗餘（成交量只是價格核的重加權）。
- **P7-2** `tsmom_volgate_hi` 降曝險但不升 Sharpe（ΔSharpe 對 REF ≤ null p95 帶寬）；`tsmom_volgate_lo` 對照**不比 hi 差**（|Sharpe_hi − Sharpe_lo| ≤ 0.3）→ 成交量對趨勢載體無條件性。
- **P7-3** `tsmom_volsize` 對 REF 零增量（|ΔSharpe| ≤ 0.1）。
- **P7-4** 立案 0/34；指標軸（核 × 方向 × 遲滯 × 成交量）於 4h–1D 完整收口，寫成 **L-RL1-05**（L-RL1-04 已由 P6 佔用）。

工具 `tools/well_gen/rl1_p7_volume.py`；STOP：34 cells → report → STOP。

## P8 — 高成交量條件性的預註冊複驗（P7 open thread；預註冊 2026-09-17，用戶裁決開啟）

P7 非預註冊地讀到：`tsmom(168h)` 在成交量 z 高半邊的 gross Sharpe 是低半邊的 2.1–4.4 倍（Δ +0.74 / +0.73），且不被已實現波動解釋。依 L-WSW1-01 (d)，非預註冊的 gate 讀數只能生成 open thread，必須以預註冊複驗才能採信。本井回答三個問題：**(1) 它是不是只屬於那一條臂？(2) 機制是方向準確度還是幅度？(3) 可不可以變現？**

### 座標
同 P7（U9 4h OHLCV，1D 為曆法重採樣；dev < 2024-12-11、統計窗 2020–24；bar t 收盤確認 → 作用於 t→t+1；|Δpos| × maker 2 / taker 7 bps；basket 逐日等權；Sharpe 年化 √365）。**零 RL、零訓練、零 frozen 讀取。** 所有條件變數在 t 以 t 之前（含 t）的資料計算，倉位作用於 t→t+1，因果無洩漏。**所有臂共用 warmup** = max(60, L_bars, 2 × 240)（L-RL1-05 儀器教訓）。

### 載體（5 條，涵蓋三種核形狀）
| 載體 | 定義 | 核類別（L-RL1-02/03） |
|---|---|---|
| `tsmom168` / `tsmom336` / `tsmom720` | sign(r_L) | 矩形（最新 bar 滿權重） |
| `macd_ema168` | sign(DIF)，(12k, 26k, 9k) 且 k = 168/(28.6·bar_h) | 價格 EMA 差（零延遲權重 ≈ 0） |
| `donch20` | Donchian 20 進 / 10 出 | 遲滯死區 |

### 家族 S — 條件分半（測試臂 10 格 + 對照 30 格）
條件變數於 t 計算，以其自身 240-bar rolling median 分半（各 50% bar，曝險對齊）：
- **測試**：`volume_z`（成交量 z，240 bar）× 5 載體 × {4h, 1D} = **10 cells**，α_S = 0.05/10 = **0.005**。
- **對照（報告用，不計入 gate）**：`rv_z`（已實現波動 z）、`absr_z`（|1-bar 報酬| z）、`volume_z_lag30`（成交量 z 落後 30 bar 的 placebo）× 5 載體 × 2 TF = 30 cells。
- 統計量：Δ gross Sharpe（高半邊 − 低半邊）；null = **逐幣 circular shift 條件遮罩**（載體倉位與報酬不動），400 抽 → 檢驗「遮罩是否對準好 bar」而非「載體是否賺錢」。
- **機制分解（預註冊為判別式）**：兩半邊各自的 (i) 命中率 = mean[sign(pos_t)·sign(r_{t+1}) > 0]，(ii) mean |r_{t+1}|。Sharpe 對尺度不變 ⇒ 純幅度效應不會產生 Sharpe 差；Sharpe 有差就必須來自命中率或報酬不對稱。

### 家族 H — 可變現性（30 cells）
always-in 加權（不 gate，避免換手爆炸），w 作用於載體倉位：
| map | 定義 |
|---|---|
| `lin03` | w = clip(1 + 0.3·z, 0, 2) |
| `lin05` | w = clip(1 + 0.5·z, 0, 2) |
| `bin` | w = 1.5（z > rolling median）/ 0.5（否則） |

3 map × 5 載體 × 2 TF = **30 cells**，α_H = 0.05/30 = **0.00167**。統計量 = net maker Sharpe 與**同 warmup 未加權載體**的差；null = 逐幣 circular shift **權重序列**（載體不動）400 抽。過 gate 者再看 corr(W1) 與最差 5% 日共現（門檻同 P7：corr < 0.3、共現 < 2×；[1.5, 2.5] 依 L-RL1-04 必須配起點掃描）。

### 判準
- **條件性成立**：家族 S 測試臂 Δ > 0 於 ≥ 7/10 ∧ p < 0.005 於 ≥ 4/10 ∧ 三組對照各自 p < 0.005 的格數 ≤ 2/10。
- **可變現**：家族 H 有格 ΔSharpe > 0 ∧ p < 0.00167，且鄰 map 或鄰載體至少一格同過（孤立峰規則）。
- **立案**：可變現 ∧ 過 W1 indep gate。

### 凍結預測（寫入後不得改）
- **P8-1（普遍性）** volume_z 分半 Δ gross > 0 於 ≥ 8/10，中位數 Δ +0.4 ～ +0.8；p < 0.005 於 3–6 格。矩形核三條的 Δ 大於 `macd_ema168` 與 `donch20`（遲滯核曝險已被平滑，條件變數能作用的邊際較小）。
- **P8-2（機制）** 高半邊命中率 − 低半邊命中率 **≥ 2 個百分點**（Sharpe 尺度不變 ⇒ 差異必須來自方向）；mean |r| 比值 1.2–1.8（幅度同時上升但不是 Sharpe 差的來源）。
- **P8-3（特異性）** `rv_z` 與 `absr_z` 對照的 p < 0.005 格數 ≤ 2/10；`volume_z_lag30` placebo 的中位數 Δ ≤ 當期 Δ 的 50%。
- **P8-4（可變現性）** 家族 H **0/30** 過 α_H：加權的 ΔSharpe 落在 ±0.15 內，因為 always-in 加權把條件性攤平成微幅傾斜，而換手增加抵銷。
- **P8-5** 立案 0；P7 的 open thread 降為「已複驗但不可變現的條件性事實」，寫進 L-RL1-05 補充。

工具 `tools/well_gen/rl1_p8_volcond.py`；STOP：70 cells → report → STOP。
