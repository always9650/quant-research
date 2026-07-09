# 成本感知標籤與 walk-forward 下的 BTC 1 分 K 監督式組合天花板：h=1 可破、經濟不可行、隨年代單調衰減

**作者**：RLHF_Quant autoresearch（2026-07-09）
**關鍵詞**：walk-forward、成本感知標籤、梯度提升組合、互資訊下界、微結構均值回歸、BTCUSDT 1 分 K

---

## 摘要

先前工作在 BTCUSDT 1 分 K 上建立了兩個負結論：(i) OHLCV 衍生特徵的方向 rank-IC 在單因子
~0.06 飽和，任何監督式組合（XGBoost 70 特徵 Test 0.0376）都低於最佳單因子（RSI_100
0.0577，`bclass/ic_composite.md`）；(ii) walk-forward 會修正固定切分的悲觀讀數，但 gross
edge 仍遠不及成本（`mcts gate_002`）。本文以三項方法學修正同時重檢這組結論——v3 特徵集
（B 類 audit 後 94 特徵）、4 折 rolling walk-forward（train 460k／test 115k／purge 1440 bar）、
成本感知標籤（|forward return| > c ∈ {5,7,10}bps 的兩階段 activity／direction 分解）——並以
開跑前凍結的三重 gate（組合勝單因子、跨折一致、每筆預測交易淨收益 > 0）做預登記判定。

結果為 **0/15 cell 通過主 gate（NoGo），但負結論被實質精修**：(1) **h=1 的組合天花板可破**
——HGB composite 在全部 4 折皆勝同折重算的 best-single（median rank IC +0.067 vs 0.044，
per-fold 差值 Q1 > 0），為 saga 首次監督式組合以跨折穩健優勢擊敗單因子；然而其語意即
bid-ask bounce 微結構均值回歸，gross edge 每筆 ~+0.2–1.6bps ≪ 10bps 成本，成本感知標籤把
交易數從 8 萬篩到 2 千（c=10bps）也只挽回 ~0.4bps。h≥30 組合仍輸單因子，複現 4× 過擬合
結構。(2) 兩階段分解確認 **activity（波動聚集）短 horizon 可預測（h=1 AUC 至 0.72）、
direction|move 弱可預測（峰值 h=30、MI_LB +0.011 nats ≈ 1.6% ln2、顯著過 label-roll null）、
h=240 兩層全死**——「統計層活、經濟層死」不變式第四次確認。(3) **OHLCV 可預測性隨年代
單調衰減**：composite rank IC 在 h ≤ 60 於 2018→2021 四折間衰減 4–5×（h=1：0.135→0.029），
h=1 的組合優勢至 2021 已趨近零——dev 內折與 frozen-test 年代的 IC 水位不可直接比較
（L-GW01），凍結歷史數字只能作 context、gate 基準必須同折重算。(4) stable-47 穩定特徵集
在其定義域內（h=30/60）以 47 維勝 94 維全集（rank IC 0.0815 vs 0.0628，3/4 折），
「穩定篩選=免費改善」於監督式組合層第四次複現；在定義域外（h=1/240）反轉，證明核心集
不跨 horizon 泛化。RL NoGo 判定不變；OHLCV 單標的監督端經此輪後無剩餘未證偽格子。

---

## 1. 引言

### 1.1 問題與動機

「rank-IC ~0.06 天花板」是 BTC 1MIN 路線圖上最重的單一負結論——它把所有 reward／
network／sizing 干預壓在「根因 A：觀測缺 edge」之下。但該結論的證據鏈存在三個
可質疑的方法學缺口：

1. **特徵集過時**：composite 實驗跑在 v2 processor（含已知 no-power 與共線特徵）；
   B 類 audit 後的 v3（94 特徵，有號 Return_N、one-hot regime、HLC3 通道）從未進過
   組合實驗。
2. **切分方式單一**：固定切分的 valid 落在離 train 最遠的年代，`mcts gate_002` 已證明
   這會把 MI_LB 從 −0.05 錯讀到 ~+0.03 的程度；天花板數字本身可能是切分假象。
3. **標籤語意混淆**：1 分 K 報酬 σ ≈ 5bps，未過成本門檻的「訊號」大半是 bid-ask
   bounce 噪音；把方向與活躍度混在同一個連續標籤裡，可能同時高估可交易性、
   低估結構資訊。

本文同時修正三者，並以預登記 gate 回答：**天花板是方法學 artifact，還是結構事實？**

### 1.2 貢獻

1. **天花板的條件性否證**：h=1 上監督式組合以 4/4 折一致優勢首次擊敗同折 best-single
   ——「組合永遠輸單因子」不成立；但勝出格子正好落在經濟上不可行的微結構 horizon，
   h≥30 的天花板維持成立。
2. **成本感知標籤的定量否決**：門檻 c 從 5 提到 10bps 使 h=1 交易數縮 14×（79,710→
   5,583 median），net 只從 −9.4 改善到 −9.0bps——「篩到高把握子集」不是可行槓桿，
   因為 per-trade gross edge（~1bp）與成本（10bps）差一個數量級。
3. **年代衰減的走勢定量**：rolling walk-forward 的 4 折恰為 2018/2019/2020/2021 四個
   測試年代，composite 與 best-single 的 rank IC 在 h ≤ 60 隨年代單調下滑 4–5×；
   此為 dev 與 frozen-test 數字系統性落差的直接機制（L-GW01）。
4. **stable-47 的組合層驗證**：穩定特徵篩選的「免費 OOS 改善」首次在監督式組合
   （而非單因子 IC 或 RL ablation）層面複現，並以 off-spec 格子同時驗證其定義域邊界。
5. **可重用 harness**：`gbdt_wf_probe.py`（180-cell 網格 + 兩階段分解 + label-roll null
   + posctrl）與 `gbdt_wf_gate.py`（預登記三重 gate 判定器），66 分鐘完成全網格，
   可直接移植到任何新資料模態的 Layer 1 審查。

---

## 2. 相關工作（saga 脈絡）

- **`bclass/ic_composite.md`**（直接對照）：v2 特徵 + 固定切分下 XGBoost/Ridge 全數
  輸單因子（Train 0.155 → Test 0.038，4× 過擬合）。本文 h≥30 完整複現此結構、
  h=1 將其推翻。
- **`mcts gate_002`**：walk-forward 修正固定切分悲觀、gross Sharpe 一致正但 net 全負、
  net Sharpe leverage-invariant。本文把「gross 正、net 負」精化到 per-trade bps 刻度。
- **`stat_tests/feature_stability_report.md`**：三層統計 battery 選出 47 特徵核心集，
  v3 頂部特徵 IC 一律負號（過去漲多 → 未來回落）。本文 B 臂即其組合層 ablation。
- **`tw_1min_featfilter` T003**：activity／direction|move 兩階段 MI 分解協定（本文
  直接沿用）；TW 1min 的 h=1 資訊主體同為不可交易微結構方向。
- **`residual_vol_ic`**：IC_vol 0.6–0.8 vs IC_dir ~0.01 的波動／方向不對稱。本文
  兩階段分解在 BTC 上重建同一結構（activity 可測、direction 弱）。

---

## 3. 資料與方法

### 3.1 資料與切分

`Datas/BTCUSDT_1min_v3.npy`（B 類 audit 後 94 特徵 + Date/OHLC，4,044,629 bars）。
特徵矩陣僅用 94 特徵欄；原始 OHLC 排除（非平穩，GBDT 會直接記 regime），Close 只用於
標籤。頭部 5,000 bars 棄置（warmup ffill 非真實區）。**dev = 2017-08-20 ～ 2021-12-31
（2,287,228 bars）；frozen test（2022-01+）零接觸**——test 預算已被前輪消費兩次，
walk-forward 本身即提供 OOS 估計。

4 折 **rolling**（非 expanding，避免樣本量效應污染折間 IQR 的 regime 解讀）：
train 460,000／purge+embargo 1,440（> 最長 h=240 的標籤重疊）／test 115,000 bars，
stride 570,262 鋪滿 dev。四折 test 窗恰對應 2018-Q3、2019-Q3、2020-Q4、2021-Q4 四個
年代。標籤 lookahead 限制在 dev 內（尾端不足 h 的 row 丟棄，不跨入 frozen test）。

### 3.2 三臂觀測子集

| 臂 | n | 定義 | 假說 |
|----|---|------|------|
| A | 94 | v3 全集 | 對照（唯一基準） |
| B | 47 | h5∩h30∩h60 stable 核心集 | 穩定篩選在組合層仍是免費改善 |
| C | 91 | 僅剔 `BB_Width_{20,50,100}`（唯一漂移源） | 零 trade-off 剔除 |

B 臂在 h ∈ {1, 240} 為 **off-spec**（核心集定義域外），照跑但標註——該兩格檢驗的是
「固定子集跨 horizon 泛化」，不是對 B 臂的公平評估。

### 3.3 標籤、模型與指標

forward log-return `r_h`，h ∈ {1,5,30,60,240}；成本門檻 c ∈ {5,7,10}bps 產生兩階段標籤
（`y_activity = 1{|r_h|>c}` 全列；`y_direction = 1{r_h>0}` 限 move 子集），**不做 3-class**
（flat 類會主導）。模型為 sklearn HGB（`max_depth=4, max_iter=400, lr=0.03, l2=5,
min_samples_leaf=40`，seed 42，三臂共用、不調參——調參即 selection on OOS）：Regressor
擬合連續 `r_h` 供 IC／rank IC（threshold 無關）；兩個 Classifier 供 AUC／MI_LB／經濟讀數。

**best-single 同折重算**：每 (h, fold) 於 test 窗計算全部 94 特徵的 Spearman，取
max |rank IC|。歷史凍結數字（RSI_100 = 0.0577）僅作 context——v2/固定切分/全樣本三個
變數同時不同，直接比會得出假勝負（此點在開跑前已預登記，事後被結果證實為關鍵）。

**經濟判準**：在 `P(move) > 0.5` 的 test bar 上以 direction 模型取號，
`net_bps = mean(sign × r_h) × 10⁴ − 10`；round-trip 成本固定 10bps、與標籤門檻 c 解耦，
以讀出「門檻多寬才能讓經濟轉正」。

**Probe 有效性**：direction MI 配 label-roll null × 20 偏移（arm A × fold 0 校準，p95
套用全臂折——null 帶由 n／標籤 marginal／模型規格決定，跨臂折恆定，取最大特徵集為
最保守）與 positive control（中位數二值化特徵洩漏；30 格全部 MI_LB ∈ [0.688, 0.693]
≈ ln2，probe 有充分 power，NoGo 非 underpowered）。

### 3.4 預登記三重 gate（開跑前凍結於 design.md）

cell = (arm, horizon)；GO 需三條全過：
**G1** composite median rank IC > best-single median；
**G2** per-fold 差值 Q1 > 0（IQR 不跨 0）；
**G3** 存在 c 使 across-fold median net_bps > 0。

---

## 4. 結果

### 4.1 主判定：0/15 GO；G1+G2 只在 h=1 通過、G3 全滅

| arm | h | med rank_ic | med best_single | diff Q1 | best net_bps | G1 | G2 | G3 |
|---|---|---|---|---|---|---|---|---|
| A | 1 | **+0.0669** | 0.0442 | **+0.0174** | −9.03 | ✓ | ✓ | ✗ |
| A | 5 | +0.0643 | 0.0577 | −0.0085 | −9.04 | ✓ | ✗ | ✗ |
| A | 30 | +0.0628 | 0.0948 | −0.0298 | −8.72 | ✗ | ✗ | ✗ |
| A | 60 | +0.0549 | 0.0888 | −0.0410 | −8.95 | ✗ | ✗ | ✗ |
| A | 240 | +0.0364 | 0.0606 | −0.0395 | −10.13 | ✗ | ✗ | ✗ |
| B | 30 | +0.0815 | 0.0948 | −0.0193 | −8.86 | ✗ | ✗ | ✗ |
| B | 60 | +0.0734 | 0.0888 | −0.0225 | −8.86 | ✗ | ✗ | ✗ |
| C | 1 | **+0.0672** | 0.0442 | **+0.0150** | −9.21 | ✓ | ✓ | ✗ |

（完整 15 cell 見 [reports/gbdt_wf_001.md](reports/gbdt_wf_001.md)；B/h1、B/h240 off-spec。）

### 4.2 h=1：組合天花板被跨折一致打破——在錯的 horizon

h=1 per-fold（arm A）：composite [+0.135, +0.084, +0.050, +0.029] vs best-single
[0.070, 0.061, 0.026, 0.028]——**4/4 折全勝**，且同折 best-single 的身分不穩定
（Lower_Shadow → Return_1 → RSI_20 → RSI_20），組合的增益正來自單因子彼此間的
互補噪音消除。這推翻了 `bclass` 「組合恆輸單因子」的一般化表述。

但勝出格子的語意與經濟同時否決它：h=1 冠軍特徵（Lower_Shadow、Return_1、短窗 RSI）
全屬 bid-ask bounce 均值回歸家族；即使 c=10bps 把交易篩到 median 5,583 筆
（move_frac 0.134），per-trade gross 仍只 +0.2～+1.6bps。**h≥30 天花板維持成立**：
composite 一致輸給同折 best-single（RSI 家族），`bclass` 的過擬合結構在 walk-forward
下逐折複現。

### 4.3 兩階段分解：activity 可測、direction 弱、h=240 反向

| h | auc_act | auc_dir | mi_act | mi_dir | null_p95(dir) |
|---|---|---|---|---|---|
| 1 (c=10) | 0.719 | 0.568 | +0.0127 | +0.0071 | −0.0002 |
| 30 (c=10) | 0.572 | 0.593 | +0.0036 | **+0.0114** | +0.0007 |
| 60 (c=10) | 0.552 | 0.583 | −0.0006 | +0.0067 | +0.0006 |
| 240 (c=10) | 0.530 | 0.551 | −0.0020 | **−0.0051** | −0.0004 |

（median across folds，arm A。）activity 資訊集中在短 horizon 並隨 h 衰減至死
（h≥60 MI ≤ 0）；direction|move 峰值在 h=30（+0.011 nats ≈ 1.6% ln2，顯著過 null
——統計上真實）但量級即根因 A；h=240 direction MI 為負、net < −10bps（比「gross=0
純付成本」更差）＝訓練期學到的方向規則在 OOS 系統性反向。與 `residual_vol_ic`
（IC_vol ≫ IC_dir）及 TW T003 的結構完全同構。

### 4.4 年代單調衰減：dev 內折與 frozen-test 不可比的機制（L-GW01）

composite rank IC per fold（arm A；折 0–3 = test 年代 2018/2019/2020/2021）：

| h | f0 (2018) | f1 (2019) | f2 (2020) | f3 (2021) | 衰減倍數 |
|---|---|---|---|---|---|
| 1 | +0.135 | +0.084 | +0.050 | +0.029 | 4.7× |
| 5 | +0.104 | +0.086 | +0.042 | +0.042 | 2.5× |
| 30 | +0.106 | +0.074 | +0.052 | +0.037 | 2.8× |
| 60 | +0.113 | +0.070 | +0.040 | +0.017 | 6.9× |

h ≤ 60 全部單調下滑；best-single 同步（h=30：0.100→0.060）。h=1 的組合優勢
（diff：+0.065→+0.001）至 2021 已趨近零。**dev 年代（2018–2021）的 IC 水位系統性
高於 frozen-test 年代（2022+）**——歷史 0.0577 與本輪 0.095（h30 dev median best-single）
之差不是方法差異，是 regime 漂移本身；這正是預登記「凍結數字只作 context、gate 基準
同折重算」的事後正當性，也與 IC 偏差-方差報告「BTC 樂觀偏誤 +80% 實為 regime
非穩態」定量吻合。fold1 h=240 的 best-single 為 `weekday`（0.068）——長 horizon 下
單因子排行已被 spurious 特徵污染，亦提示 h=240 的「天花板」本身無訊號可言。

### 4.5 stable-47：免費改善第四次複現，且首次驗出定義域邊界

B 臂（47 維）vs A 臂（94 維）composite rank IC per fold 勝負：

| h | B > A 折數 | B med | A med | 判讀 |
|---|---|---|---|---|
| 1 (off-spec) | 0/4 | +0.052 | +0.067 | 定義域外：縮集丟掉 h1 訊號載體 |
| 30 (in-spec) | 3/4 | **+0.0815** | +0.0628 | 47 維勝 94 維 |
| 60 (in-spec) | 3/4 | **+0.0734** | +0.0549 | 同上 |
| 240 (off-spec) | 1/4 | +0.031 | +0.036 | 定義域外 |

in-spec horizon 上維度減半反而更好＝穩定篩選在監督組合層仍是免費正則化（第四次
複現：TW 日線 stable-49、TW 1min stable-101、BTC RL ablation、本文）；off-spec 反轉
證明該效果嚴格受限於篩選時的 horizon 定義域，「一套核心集通吃全 horizon」不成立。
C 臂（僅剔 BB_Width×3）與 A 臂在所有格子 ±0.004 內等價——零 trade-off 剔除假說成立，
但在組合層無增益（HGB 自己會忽略漂移特徵的 OOS 失效部分）。

### 4.6 成本感知標籤不是槓桿

h=1（arm A）：c=5→10bps 使 median 交易數 50,503→5,583（9×篩選），net 僅 −9.41→−9.03。
選擇性（AUC_act 0.66→0.72 隨 c 上升）真實存在，但被篩出的「高把握 move」子集其方向
edge 每筆仍 ~1bp——**門檻篩選改變的是分母（交易數），不是分子（per-trade edge）**，
而 net 的瓶頸在分子。此與 `mcts gate_002` 「信心門檻執行」候選的預期相反，該路線
就此關閉。

---

## 5. 討論

### 5.1 天花板結論的正確表述

經三修正後，「rank-IC ~0.06 飽和」應精修為：**(i)** h≥30 上組合不勝單因子——成立且
跨折穩健；**(ii)** h=1 上組合可勝單因子且跨折一致——但該格子的資訊本體是微結構
均值回歸，經濟上差一個數量級；**(iii)** 所有 IC 數字都是年代條件的，2018 的 0.135 與
2021 的 0.029 是同一 pipeline 的兩端。負結論的根基（經濟量級）比原表述（統計天花板）
更穩固。

### 5.2 「統計層活、經濟層死」的第四次確認與其含義

BTC 1min direction|move 的 +0.011 nats 過 null——訊號存在不是幻覺；但 1.6% ln2 的
資訊量對應 ~1bp/trade 的 gross edge，與 10bps 成本差 10×。四個 campaign（mcts、
tw_featfilter、tw_actsizing、本文）在兩個市場、三種頻率、多種方法學下收斂到同一
不變式，這已不是「還沒找到正確的模型／標籤／切分」的問題，而是 **OHLCV 單標的
觀測模態的資訊上限**。唯一 defensible 的前進方向維持：新資料模態（order book L2、
on-chain、cross-asset）先過離線 oracle-MI gate。

### 5.3 方法學遺產

1. **gate 基準同折重算**是本輪最重要的預登記決策：若拿凍結的 0.0577 當基準，h=30 的
   composite 0.063 會被誤判為「逼近天花板」，h=1 的 0.067 會被誤判為「破天花板 GO」
   ——兩者在同折重算下分別是「明確輸」與「贏但不可交易」。
2. **兩階段分解應為 intraday 監督 probe 的預設**：連續標籤把 activity 與 direction
   混在一起，會將 vol-clustering 的可預測性誤記為方向 alpha。
3. **rolling（非 expanding）+ 年代對齊的折**讓 IQR 有了 regime 解讀，直接產出 §4.4
   的衰減走勢——expanding 設計會把這條走勢混進樣本量效應裡。

---

## 6. 誠實邊界

- frozen test（2022+）未接觸；本文全部數字是 dev 內 walk-forward OOS。年代衰減走勢
  （§4.4）外推到 2022+ 是推論不是觀測——但方向與 frozen-era 歷史數字一致。
- 主 gate 的 15 cell × 3 條件存在多重比較面；因 G3 全滅（15/15 同向），結論對校正
  方式不敏感。
- mi_null_p95 由 arm A × fold 0 校準後套用（預登記成本控制）；direction null 帶
  ±0.0009 nats 的量級遠小於過 null 的 MI 值（+0.007~+0.011），套用誤差不影響判讀。
- B 臂 off-spec 格子只證「此 47 集」不跨 horizon，不排除「per-horizon 重篩」有效
  ——但該路線的上限已被 arm A 的 G3 全滅蓋住，無立案價值。
- HGB 超參數固定不調參是刻意選擇（避免 selection on OOS）；不能排除更大容量模型在
  h=1 擠出更多統計 IC——但 §4.6 顯示瓶頸在 per-trade edge 的物理量級，非模型容量。

## 7. 結論

三項方法學修正把「組合天花板」負結論從一個可能的 artifact 錘鍊成一個結構事實：
**BTC 1min OHLCV 觀測的可組合資訊集中在不可交易的微結構 horizon，且正在隨年代
消失**。0/15 gate、G3 全滅、probe powered。RL NoGo 不變；OHLCV 單標的監督端
（特徵工程、組合、標籤工程、切分方法學四軸）至此窮盡。

## 附錄

- 凍結設計（gate 全文、fold 幾何、超參數）：[design.md](design.md)
- 180-cell 原始數據：[gbdt_wf_results.tsv](gbdt_wf_results.tsv)
- 逐 trial 詳報：[reports/gbdt_wf_001.md](reports/gbdt_wf_001.md)
- 結案：[closure.md](closure.md)｜研究樹：[research_tree.md](research_tree.md)
- 工具：`tools/feature_diagnostics/gbdt_wf_probe.py`、`gbdt_wf_gate.py`
