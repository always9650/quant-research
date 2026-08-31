# wg4_read — 「新 label／新目標框架」象限：2/3 格出讀數（預測 2/5 命中，3 個有利向反預測）

> 日期：2026-08-31　|　spec：`PROMPT_well_gen4.md`（P-WG4-1..5 分析前凍結，commit 8b3f2b9）
> 工具：`tools/well_gen/wg4_run.py`（三格 gate）、`wg4_supp.py`（PASS 面拆解，SUPPLEMENTARY）
> 紀律：全讀數 dev < 2024-12-11、零 frozen 接觸；null 全實跑（gate ×20，supp 加密 ×100）。

## 0. 一句話結論

**Cell A（meta-label→W2）如預測 FAIL**；**Cell B 統計面全滅但 MOM 經濟面 PASS**——crypto9
24h 橫斷面動量 spread maker Sharpe 1.586（**taker 仍 1.396**）、逐年全正含 2022 熊市年、
β=0.13＝saga 第二個 taker-也正載體候選；**Cell C 反預測 PASS**——R2 事件母體上 24h 反轉
監督鏈確實濃縮 2.8~4.1×（三個 lag 特徵過 size-matched null），但 **2024 事件 IC ≈ 0**
（與 R2 衰減註記同步）。「新 label／新目標框架」象限出水。

## 1. Cell A — meta-label 一般化到 W2：FAIL（P-WG4-1 命中）

| 量 | 值 |
|---|---|
| eval span（meta 二階 walk-forward 後段） | 2022-12-06 → 2024-12-10、36 rebalances |
| plain tilt → gated | Sharpe 1.173 → 1.183（Δ **+0.010**）、棄權 7/36 |
| null p95（同比例隨機回 equal ×20） | **+0.077** → Δ 深在 null 內 |
| 年折 | 2023 −0.103／2024 +0.076（wins 1/2） |

「本次 tilt 是否勝 equal-weight」的決策品質 label 在 W2 上**學不動**：per-rebalance Δr 薄且噪
（W2 全期 Δ 僅 +0.129）、meta 訓練樣本 ~36-100 段。與 E2（美股 meta-abstain 死）合讀：
**meta-label 機制目前只在 crypto-4H 高頻密集母體上成立（C1），低頻/混合組合兩度失敗**。
格關。誠實邊界：eval span 僅 36 段、2 年折——樣本小到只能判「無證據」，非「證偽機制」。

## 2. Cell B — crypto9 4H CS rank label：統計面 FAIL／**MOM 經濟面 PASS**

共同窗 2020-09-29 → 2024-12-09（AVAX 上市起、9 幣齊全）、1,533 個 24h 非重疊段。

| 臂 | pooled CS-IC | IC null p95 | stat | maker Sharpe | taker Sharpe | ann(maker) | 換手/段 | Sharpe null p95 | econ |
|---|---|---|---|---|---|---|---|---|---|
| REV（−r_24h） | −0.007 | 0.012 | fail | −1.567 | −2.084 | −72.6% | 1.312 | 0.217 | fail |
| **MOM（r_168h）** | +0.010 | 0.018 | fail | **1.586** | **1.396** | **+74.4%** | 0.489 | 0.464 | **PASS** |
| MIX | −0.007 | 0.014 | fail | −0.115 | −0.712 | −3.6% | 1.025 | 0.409 | fail |

**兩個反預測**：
- **P-WG4-2 反**：REV 統計面死（CS-IC −0.007 vs wg1 C2 時序 pooled −0.031~−0.043）——
  wg1 C2 的反轉是**共同成分**（BTC 大動 → 全體 alt 同向回擺），CS demean 後歸零。
  與 Cell C 合讀口徑一致：lead-lag 反轉活在時序面、死在橫斷面。
- **P-WG4-3 半反（有利向）**：預測 taker 全滅，實際 MOM taker 仍 1.396。低換手（0.489/段，
  ranks 高持續性）＝成本刀鋒不 binding，與 REV（1.312/段，被成本斬殺 −72.6%/yr）成對照。

**S1 拆解（supplementary，`_wg4_supp.tsv`）**：
- 逐年 maker Sharpe：2020 3.10／2021 2.05／2022 **1.39**／2023 1.51／2024 1.31；
  **ex-2021 仍 1.583（ann +46%）**——非牛市紅利，2022 熊市年 spread +37.8%。
- 市場中性：corr(mkt)=0.218、β=+0.129——非 beta 載體（2022 正報酬直接證明）。
- 腿分解：long_top3 Sharpe 1.813（ann +201%）／short_bot3 −0.618（ann −52.5%）——
  edge 集中在多腿跑贏、空腿是對沖成本；等權 buy-and-hold 錨 Sharpe 1.608（ann +128%）。
- 選臂多重性：3 臂預登記各配自身 null，僅 MOM 過且 margin 巨大（1.586 vs 0.464），
  非邊際選擇。

**誠實邊界**：(1) survivorship——UNIVERSE9 為 2026 視角倖存者池；空腿在真實 point-in-time
池會納入死幣（利多 spread）但多腿倖存者膨脹（利空），淨向未知，與 crypto_universal 同
open thread；(2) 全 dev、零 OOS 宣稱；(3) 窗僅 4.2 年（受 AVAX 上市限制）；(4) 對照
buy-and-hold 錨（L-CAA08 精神）：spread Sharpe 1.586 ≈ 等權 1.608 打平，但**相關性僅 0.22**
＝增量在分散非絕對量級。

## 3. Cell C — 事件條件化 direction label：**PASS（P-WG4-4 反預測，有利向）**

母體：8 alts × 24h 非重疊段 pooled n=17,498；事件（|r_btc,4H|>1.5·EWMAσ，wg2 R2 凍結
gate）n=1,699（9.7%，653 個事件時戳）。

| 特徵 | IC_full | IC_event | 濃縮倍率 | null p95（size-matched ×20） | gate | supp ×100 複讀 |
|---|---|---|---|---|---|---|
| btc_lag1 | −0.044 | **−0.125** | 2.85× | 0.101 | PASS | 存活（p95 0.095，>p99 亦過） |
| eth_lag1 | −0.040 | **−0.112** | 2.77× | 0.094 | PASS | 存活（p95 0.097；<p99 0.116 邊際） |
| own_lag1 | −0.031 | **−0.128** | 4.09× | 0.063 | PASS | **最強**（>p99 0.092） |
| own_mom168 | +0.001 | −0.063 | — | 0.061 | PASS | **翻面**（<p95 0.078）＝20-draw 順位噪音 |

- 核心事實：**大 BTC 日的 24h 反轉監督鏈厚 3~4×**，且 own_lag1（alt 自身反轉）濃縮最強
  ＝超出 R2 已知內容（R2 只用 btc+eth 符號規則）；own_mom168 的 gate PASS 經 100-draw
  複讀為假陽性，如實降格（凍結 gate 讀數不改，判讀以 supp 為準）。
- **衰減同步（關鍵風險）**：own_lag1 事件 IC 逐年 2018 −0.23／2020 −0.15／2021 −0.17／
  2022 −0.16／2023 −0.14／**2019 +0.02、2024 +0.01**——與 R2 的「2024≈0」完全同步。
  事件母體監督鏈是真結構但**正在消失**，任何升格都得面對此點。
- 幅度面（supplementary，非 gating）：σ-partial 後殘餘 IC 0.06-0.15 但 σ 自身 IC 0.28-0.36
  支配——vol 面續由 QV/EWMA 家族統治（L-WG3-03 三度複現），不重開 vol label 軸。

## 4. P-WG4-1..5 裁決

| 預測 | 裁決 |
|---|---|
| P-WG4-1（A FAIL） | **命中** |
| P-WG4-2（B 統計面 REV PASS） | **反預測**（CS demean 移除共同成分反轉；三臂統計面全滅） |
| P-WG4-3（B 經濟面 taker 全滅） | **半反（有利向）**：MOM maker PASS 且 taker 1.396 仍正 |
| P-WG4-4（C FAIL） | **反預測（有利向）**：3 特徵過 size-matched null；但 2024≈0 衰減 |
| P-WG4-5（≥1/3 過） | 命中（經 B econ＋C，非預測的 REV stat 路徑） |

## 5. 待裁決（Step 5 回報）

1. **Cell B MOM 升格與否**：crypto9 24h CS 動量 spread（taker-也正、逐年全正、β=0.13）
   → 若升格，另立 spec：與 W1 TSMOM 重疊度/疊加檢驗（同池同向持倉相關性）、
   point-in-time universe 壓測、慢速變體。這是「絕對方向符號」假設被打破的第一個經濟面正讀數。
2. **Cell C 升格與否**：事件母體監督 probe（HGB on event population）——但 2024≈0 衰減
   ＋與 R2 家族重疊 → 建議降位為 R2 記錄件的**機制佐證附件**而非獨立新井。
3. Cell A 格關（meta-label 限 crypto-4H 密集母體）；REV/MIX 格關（CS 反轉=共同成分）。

## 6. 產出物

`wg4_{a,b,c}.tsv`、`_wg4_supp.tsv`、`tools/well_gen/wg4_{run,supp}.py`。
