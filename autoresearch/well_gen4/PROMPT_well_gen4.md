# well_gen4 — 「新 label／新目標框架」象限（北極星新井生成第四輪）

> 日期：2026-08-31｜承 wg1（3/3 過 gate）→ wg2（W1v2＋R2 記錄件）→ wg3（(b) 真獨立輪 0/4）。
> wg1~3 已覆蓋象限：機制軸（多尺度/棄權/lead-lag）、升格軸（疊加消融/經濟化）、
> 移植軸（E 股，死）、sizing-forecast（死）、路徑編碼（死）。
> **本輪＝唯一未開象限：label 本身／目標框架的重定義**。全離線、零 RL、零 frozen。

## 0. 紀律（與 wg1~3 同）

- 全讀數 **dev < 2024-12-11**；**零 frozen 接觸**（frozen 非經用戶明確裁決不得新讀）。
- null 全實跑（**≥20 offsets pooled**，L-UNI-06）；預測 P-WG4-1..5 於分析前凍結（本 spec commit）。
- 過 gate ≠ 加冕；升格另立 spec 待裁決。讀數對不上預測如實寫。
- W2 註記：cross_asset_alloc 的 frozen test（test≥2024-01）**已消費**——本輪 Cell A 一切讀數
  即使落在 2024 窗內也只具 dev 語意，不作任何 OOS 宣稱。
- 禁止重開的死軸（本 spec 設計已迴避）：出場/時長 label（L-XO01/L-TT01~03）、
  **vol label 與 sizing-forecast**（wg3 C4/L-WG3-02）、路徑編碼（wg3 C5/L-WG3-03）、
  TB/CUSUM 進場母體重定義（L-LR01）、機制跨資產類別移植（L-WG3-01）。
  → Cell C 的「幅度」面因鄰接 vol label 死軸，**降為 supplementary（非 gating）**且
  必配 EWMA-σ partial 控制（L-WG3-03 合規）。

## 1. 候選登記表（三格，定案凍結）

| Cell | 打破的假設 | 載體 | 為何不踩死軸 |
|---|---|---|---|
| **A. meta-label→W2** | 「label=資產報酬」→「label=**本次 tilt 是否勝 equal-weight**」（決策品質 label） | W2 Path B tilt（τ=1.5，`_a1_samples_v3.pkl` walk-forward 重放） | 活井上的目標框架改造（L-ES-03 合規：載體自帶正 premium）；**非**跨資產類別移植（meta 作用在混合組合自身，非把 crypto 機制搬到股） |
| **B. crypto9 4H CS rank** | 「絕對方向符號」→「**橫斷面相對報酬 rank**」（市場中性相對強弱） | UNIVERSE9 4H close、24h 非重疊 rebalance、top3-bottom3 dollar-neutral | 1min CS 死於成本（L-CA01~03，breakeven≈2.5bps）；本格存在理由＝**頻率域不同**（24h 持有、換手可控），且 wg1 C2 已證 4H CS 反轉統計成分存活 |
| **C. 事件條件化 label** | 「全母體平均 IC」→「**僅在事件母體上定義 label**」（條件母體重定義） | 8 alts、24h 段；事件＝R2 conviction gate（\|r_btc,4H\|>1.5·EWMAσ，wg2 凍結定義） | 非 TB/CUSUM 式進場母體重定義（L-LR01 死的是 label 濾波技術；本格事件由**外生標的** BTC 定義，且問題是「監督鏈厚度」非「進場點重造」） |

**共用會計**：4H 段口徑同 wg2（√365·6bars=24h、maker 2bps/taker 7bps）；
Cell A 沿用 W2 口徑（crypto 2bps/equity 10bps、日報酬 √252）。

## 2. 各格設計與 gate（數值預註冊）

### Cell A — meta-label 一般化到 W2

1. 以 `_a1_samples_v3.pkl` 重放 W2 champion 協定：W=48/V=6 walk-forward、
   GBDT(112 特徵) → z-score → softmax(τ=1.5) tilt；**只取 date < 2024-12-11**。
2. 對每個 OOS rebalance t：算 tilt 組合與 equal 組合在 (t, t_next] 的淨報酬差 Δr_t；
   meta-label y_t = 1[Δr_t > 0]。
3. meta-features（t 時點可得，6 個，不掃描）：score 橫斷面離散度（std、iqr）、
   mean|z|、TSMOM 方向 breadth（多頭占比）、trailing 6-rebalance 已實現 Δr 均值（lag 1）、
   trailing 20d equal 組合波動。
4. meta 模型 HGB classifier 二階 walk-forward（前 36 個 OOS rebalance 起訓、每 6 個滑動）；
   p(win) 底部 20%（train 分位）→ 該 rebalance 棄權回 equal-weight。
5. **G-A**：pooled ΔSharpe(gated − plain tilt) > null p95（同折同比例隨機回 equal ×20）
   **且** 年折 wins ≥ 過半。樣本小（meta OOS ≈ 60-70 段）→ 誠實邊界必記。

### Cell B — crypto9 4H 橫斷面 rank label（24h rebalance）

1. UNIVERSE9 共同 4H index、dev cut；24h 非重疊 grid（stride 6）。
2. 預註冊 3 臂（無掃描）：**REV**（CS rank of −r_24h；wg1 C2 反轉方向）、
   **MOM**（CS rank of r_168h；W1 載體之 CS 版）、**MIX**（兩 rank z 之均值）。
3. 統計面：per-timestamp Spearman（n=9）對 CS-demeaned fwd 24h return，pooled mean IC；
   null＝per-symbol **獨立** circular shift（破壞橫斷面對齊）×20 pooled。
   **G-B-stat**：|pooled IC| > null p95。
4. 經濟面：long top-3 / short bottom-3（各 1/6 權重，dollar-neutral）、24h rebalance、
   maker 2bps 主讀＋taker 7bps 副讀，換手實算。null＝同 shift 訊號重算淨額 ×20。
   **G-B-econ**：maker Sharpe > 0 且 > null p95（taker 報讀數不 gating）。

### Cell C — 事件條件化 direction label

1. 母體：8 alts × 24h 非重疊段（同 wg1 C2 grid）；事件段＝該段起點 BTC 4H bar
   |r_b| > 1.5·EWMAσ(span180)（wg2 R2 凍結 gate；事件占比預期 ~10-12%）。
2. 預註冊 4 特徵（wg1 C2 家族，無掃描）：btc_lag1、eth_lag1、own_lag1、own r_168h。
3. 方向面（gating）：feature 對 fwd 24h signed return 的 pooled Spearman IC，
   事件母體 vs 全母體。null＝**size-matched 隨機子母體 ×20**（控制估計噪音；L-UG04 精神）。
   **G-C**：存在 ≥1 特徵使 |IC_event| > size-matched null p95 **且** |IC_event| > 2×|IC_full|
   （「監督鏈在事件母體上顯著更厚」的強判準；僅超 null 不夠——那只說明訊號還在）。
4. 幅度面：**supplementary only**（|fwd r| label、必配 EWMA-σ partial 控制），不 gating。

## 3. 凍結預測（P-WG4-1..5，分析前）

- **P-WG4-1（Cell A）**：**FAIL**——pooled Δ ≤ null p95。理由：per-rebalance Δr 薄且噪
  （W2 全期 Δ 僅+0.129）、meta OOS 樣本 ~60-70 段訓練不動 HGB；C1 的過熱迴避載體
  已證 crypto-4H-特定（E2 死），W2 混合日線組合上無同構結構。
- **P-WG4-2（Cell B 統計面）**：**REV PASS**（pooled |IC| ≈ 0.03-0.05 > null；wg1 C2
  own_lag1 −0.031 與 btc_lag1 −0.043 的家族延伸）；MOM 邊際（CS 動量未測，
  時序動量強不保證橫斷面強）；MIX 跟隨 REV。
- **P-WG4-3（Cell B 經濟面）**：**taker 全 FAIL；maker ≤1 臂 PASS**（刀鋒：top3-bottom3
  日換手雙腿、gross spread ≈ IC×σ_cs 對 4-8bps/day 成本），L-CA 前科方向。
- **P-WG4-4（Cell C）**：**FAIL**——|IC_event| 落在 size-matched null 內或 <2×|IC_full|。
  理由：R2 的 edge 是「事件作為固定規則的 conviction 濾網」，不等於事件母體上
  可監督的資訊更厚（根因 A：observation 資訊上限不因條件化而改變）。
- **P-WG4-5（總量）**：≥1/3 格至少一面過 gate（經由 P-WG4-2 REV 統計面）。

## 4. 產出物與收口

`tools/well_gen/wg4_run.py`；`autoresearch/well_gen4/reports/wg4_{a,b,c}.tsv` + `wg4_read.md`
+ `research_tree.md`；baseline.md 一行索引；記憶檔更新。commit 分層 spec/code/report。
升格路徑（僅過 gate 者、另立 spec 待裁決）：B 統計面過→成本後 rule probe 已在本輪（econ 面）
完成一半，升格＝與 W1 家族重疊度/疊加檢驗；A 過→W2v2 記錄件；C 過→事件母體監督 probe。
