# design.md — BTCUSDT 1MIN HGB 超參數軸探索(gbdt 監督 probe 系列第七輪)

**狀態:FROZEN(2026-07-18,用戶確認;搜索空間、H01–H30 清單、選擇協定、gate、判定樹、換錨規則不可事後修改)**

> 本輪唯一修改軸 = HGB 超參數空間。標籤、特徵、載體、fold 幾何全部凍結
> 沿用。定位 = **方法學保險絲**:檢驗前六輪「統計活、天花板低」是否部分
> 是凍結超參數點(第一輪沿襲 frozen-IC 年代慣例、從未調過)的 artifact。

## 0. 目的與先驗預測

凍結點:`max_depth=4, max_iter=400, lr=0.03, l2=5.0, min_samples_leaf=40,
early_stopping=False, random_state=42`(gbdt_3class_probe.py HGB_KW 原文;
注意 sklearn 預設 `max_leaf_nodes=31`,depth=4 時葉數上限 16 < 31,
實際綁的是 depth)。有效 boosting 單位 = 400×0.03 = 12,對 460k×94 偏保守
——「欠擬合側」是本輪唯一有先驗支撐的開放問題。

**先驗(偏悲觀,要被證偽的)**:天花板是資訊論的(觀測資訊量 + regime
非穩態)非容量的。旁證:LSTM probe 0/18、Kronos 兩臂落 null、v5-139 不破
v3-94(L-3C03)、XGBoost 二次組合 OOS < 單因子(composite ceiling ~0.06)、
TW bias-variance 資料越多過擬合越重。預測:winner 在 inner-val 贏、test
上 Δ 縮到 null 帶內(K-OF)或凍結點本就在平坦區(K-R)。

**兩個前輪未回答的具體問題**:
(1) 凍結點是否在欠擬合側(GT-H1);
(2) tte_reg qdiag 條件 IQR≈邊際(L-TT03,ratio 0.953)是否對容量敏感
(GT-H2,復活條件觸碰檢驗)。

兩種結局都有資訊價值:GO → 前六輪統計層數字重標定(範圍見 §6);
NoGo → 六輪「軸關閉」結論獲容量軸免疫背書(L-HP01)。

## 1. 載體與不變項(凍結)

- **主載體 = 3C 進場標籤**:y ∈ {−1,0,+1}、c=10bps、W0 自然分佈、
  h ∈ {30,60}、v3-94(**v5 砍**,L-3C03 先驗:容量假說與特徵集無交互)。
  標籤定義、c-mask、score = Σp_k·m_k、score_ic = Spearman(score, r_te)
  逐字沿用 gbdt_3class_probe 凍結件。
- **qdiag 翼(GT-H2 載體)**:tte_reg τ₊/W60/v3 quantile 對(q25/q75),
  標籤定義與 c-過濾遮罩聯動逐字沿用 gbdt_tte_reg_probe 凍結件。
  **不對 τ 通道獨立調參**——winner config 移植。
- **調參目標 = h60 單 h**(與 W60 錨對齊);winner 在 h30/h60 兩者 test
  (h30 = transfer 一致性檢查,防單 h 巧合)。
- fold 幾何逐字沿用:v3 HEAD_DROP=5000 / DEV_END=2292228 / TRAIN=460000 /
  PURGE=1440 / TEST=115000 / STRIDE=570262 / 4 折;frozen test 2022+ 零接觸。

## 2. 搜索空間與採樣(凍結)

**Random search N=30,帶種子採樣器一次性抽出,清單隨本檔凍結**
(採樣隨機、凍結件確定,null 與審計可複現):

- 採樣器:`np.random.RandomState(42)`;軸分佈:
  `max_depth` ∈ {3,4,6,8,None} 均勻;`max_leaf_nodes` = round(2^U(3,7))
  (8–128 log-uniform);`max_iter` = round(2^U(log2 100, log2 1600));
  `lr` = 2^U(log2 0.01, log2 0.3);`l2` = 2^U(log2 0.1, log2 50);
  `min_samples_leaf` = round(2^U(log2 20, log2 500))。
- 固定非軸:`max_bins=255`、`early_stopping=False`(確定性;iter 梯覆蓋
  其功能)、`random_state=42`。
- **成本護欄**:cost_mult = (iter × 有效葉數)/(400×16),
  有效葉數 = min(max_leaf_nodes, 2^depth);> 8× reject-resample
  (實際 reject 2 個)。
- smoke 必含採樣器復現 assert(seed 42 重抽 → 與下表 bit-identical)。

**凍結清單(H01–H30;C00 = 凍結點 baseline 臂,不佔額)**:

| id | depth | leaf_nodes | max_iter | lr | l2 | min_leaf | cost_mult |
|----|-------|-----------|----------|----|----|----------|-----------|
| H01 | 6 | 29 | 252 | 0.0163 | 5.711 | 24 | 1.14 |
| H02 | 8 | 108 | 100 | 0.2922 | 4.640 | 143 | 1.69 |
| H03 | None | 26 | 224 | 0.0801 | 0.238 | 51 | 0.91 |
| H04 | 6 | 23 | 1527 | 0.0489 | 20.939 | 179 | 5.49 |
| H05 | 3 | 10 | 1389 | 0.2669 | 15.200 | 53 | 1.74 |
| H06 | None | 15 | 195 | 0.1022 | 4.430 | 292 | 0.46 |
| H07 | 6 | 100 | 205 | 0.0952 | 0.694 | 107 | 2.05 |
| H08 | 4 | 39 | 109 | 0.1755 | 1.636 | 71 | 0.27 |
| H09 | None | 24 | 212 | 0.1676 | 0.918 | 49 | 0.80 |
| H10 | 8 | 17 | 227 | 0.0175 | 0.110 | 78 | 0.60 |
| H11 | 3 | 14 | 102 | 0.1602 | 8.087 | 209 | 0.13 |
| H12 | 3 | 43 | 1304 | 0.0916 | 29.475 | 309 | 1.63 |
| H13 | 8 | 20 | 119 | 0.0288 | 0.755 | 209 | 0.37 |
| H14 | 6 | 38 | 289 | 0.2725 | 19.552 | 204 | 1.72 |
| H15 | 6 | 34 | 327 | 0.0109 | 0.196 | 22 | 1.74 |
| H16 | 3 | 19 | 410 | 0.2191 | 0.471 | 75 | 0.51 |
| H17 | 6 | 14 | 1366 | 0.0767 | 7.502 | 340 | 2.99 |
| H18 | 4 | 75 | 579 | 0.1938 | 14.760 | 36 | 1.45 |
| H19 | 6 | 20 | 140 | 0.0336 | 28.022 | 48 | 0.44 |
| H20 | 6 | 26 | 966 | 0.1868 | 0.104 | 104 | 3.92 |
| H21 | 3 | 31 | 682 | 0.0250 | 0.456 | 34 | 0.85 |
| H22 | 3 | 25 | 120 | 0.0237 | 0.464 | 188 | 0.15 |
| H23 | 6 | 18 | 220 | 0.0113 | 4.418 | 101 | 0.62 |
| H24 | None | 21 | 581 | 0.1013 | 2.710 | 85 | 1.91 |
| H25 | 8 | 10 | 279 | 0.0228 | 14.711 | 91 | 0.44 |
| H26 | 4 | 46 | 442 | 0.0136 | 17.966 | 56 | 1.10 |
| H27 | None | 86 | 247 | 0.0212 | 8.306 | 271 | 3.32 |
| H28 | 8 | 48 | 162 | 0.1049 | 1.106 | 408 | 1.22 |
| H29 | 3 | 52 | 768 | 0.0204 | 2.893 | 188 | 0.96 |
| H30 | 8 | 13 | 1523 | 0.0580 | 0.506 | 494 | 3.09 |

覆蓋檢查(記錄):高 boosting 區(有效單位 lr×iter:H05≈371、H20≈180、
H12≈119、H17≈105、H30≈88、H04≈75 vs 凍結 12)與高容量區(葉數至 108)
皆有質量;`max_leaf_nodes` 與 depth 同抽,葉數軸真實生效。

## 3. 選擇協定(凍結;本輪方法學核心)

**嚴格 train 側 inner-validation 選擇;test 側只驗單一預登記比較。**

- **inner 切割(每折 TRAIN 460000 內)**:inner-train 343,560 / PURGE
  1440 / inner-val 115,000(尾段,時間上最貼 test;鏡像 TEST_LEN)。
- **兩段式(確定性預登記)**:
  - Stage A:C00 + H01–H30 全部 fit fold 0 inner,rank by inner-val
    score_ic(h60)→ **top-8 晉級**(C00 自動全折,不佔晉級額)。
  - Stage B:top-8 fit fold 1–3 inner → **全域 winner = argmax
    median(4 折 inner score_ic)**。
- **不用 fold 0 選、fold 1–3 驗**:fold 3 baseline IC 僅 fold 0 的 1/3
  (h60:0.146/0.135/0.089/0.046),折間 regime 異質性大,fold 0 單折選擇
  會挑到吃 fold 0 regime 的 config,且燒掉 fold 0 證據。
- **null-of-max 不適用之論證(預登記)**:test 側立論對象是單一 train 側
  預先固定的 config,非 N-config max;inner-val 取 max 只使 winner 在
  test 上向下回歸(curse 方向對假 GO 保護性)。**inner→test 收縮量
  (winner 與 C00 各自的 inner_med − test_med)入報表**,作為過擬合方向
  直接讀數。
- 退化情形預登記:top-8 中無 config 的 inner Δmed > 0 → K-R 已在 train
  側成立,但 inner 第一名仍上 test 留記錄(8 fits,便宜)。
- 選擇端偏置註記:inner-train 343k < 460k,對高容量 config 輕微不利
  (保守方向,接受)。

## 4. 讀數、null、posctrl 與自檢(凍結)

- **配對 Δ-null(gate null;FAST_KW 退出 gate 職能)**:label-roll × 20
  (offset 集與遮罩聯動慣例沿用),fold 0,樣本 cap 120k;每 offset 以
  **winner 與 C00 兩組真 kwargs** 各 fit 一次(h60),
  Δ = score_ic_winner − score_ic_C00,帶 = Δ 分佈 p95(p5 同報)。
  近似註記:cap 120k 的 null 方差偏寬 → 帶偏寬 → 保守方向,接受。
- **bit-identical 自檢(L-3C05)**:C00 test 面(v3 c10 h{30,60} × 4 折)
  對 `../btcusdt_1min_gbdt_3class/results.tsv` W0 行逐位重合
  (h30: 0.14321/0.14452/0.10930/0.05592;h60: 0.14627/0.13528/0.08888/
  0.04598);qdiag 側 C00 fold 0 對 results_qdiag.tsv(0.667/0.700)重合。
- **posctrl**:strict 模板(隨機特徵 + 洩漏列)以 **top-8 中最重 config
  的 kwargs** 跑一次(fold 0)——證明重配置下 harness powered 且不破。
- FAST_KW 原樣保留(非探索軸、非 gate),僅供非 gate 描述性讀數。
- E2 欄不進本輪 gate;test 階段持久化 winner/C00 的 pred 流,
  GO-major 觸發時以 numpy 後處理補跑 E2(§6;零額外 fit)。

## 5. 預登記 gate(凍結)

- **GT-H1(容量增益;主 gate)**,全部成立才算過:
  1. h60:Δ(score_ic) median(4 折 test)> 配對 Δ-null p95 且 > 0
  2. h60:per-fold Δ 的 Q1 > 0(跨折一致)
  3. h30:Δ median ≥ 0(transfer 一致性)
- **GT-H2(qdiag 面;獨立記錄件)**:winner kwargs 重跑 τ₊/W60/v3
  quantile 對:fold 0 IQR ratio p50 < **0.90**(C00 錨 0.953 × ~0.95
  裕度)且 fold 1 同向(< 0.95)。過 = 「tte 復活條件之一被觸碰」
  記錄件,**不自動重開 tte 軸**(經濟條件 <1bp/RT 仍在)。

## 6. 判定樹與 L 系列語意(凍結)

| 結果 | 判定 | 語意 |
|---|---|---|
| winner inner 贏、test Δ ≤ 0 或 ≤ null p95 | **K-OF** | 容量軸關閉;「容量越大過擬合越重」跨市場第三例(接 TW bias-variance);六輪免疫背書;L-HP01 |
| winner ≈ C00(inner 或 test |Δ| 皆小) | **K-R** | 凍結點位於平坦區;容量軸關閉;六輪免疫背書;L-HP01 |
| GT-H1 pass 且兩 h 相對增益 < +20% | **GO-minor** | 凍結點次優但量級小:baseline.md 加註,**不觸發**前六輪重標定;換錨(§7) |
| GT-H1 pass 且兩 h 相對增益 ≥ +20%(Δmed/C00_med;C00_med h30=0.127 h60=0.112) | **GO-major** | 統計天花板類結論(L-GW01 0.067、3C 排序基準、L-3C03 v5 對比)標註重標定;換錨(§7);補跑 E2 |
| GT-H2 單獨過 | 記錄件 | 復活條件觸碰;重開另案、仍需經濟條件 |

- **經濟層預登記算術翻譯(GO 分支專用)**:投影 gross ≈ 1bp ×
  (IC_winner/IC_C00)(gbdt_wf closure 量級錨)。投影 gross < 10bps 成本
  → **前六輪經濟 NoGo 明文「免疫於本輪」**;≥ 10bps(需 IC ~10×,先驗
  極低)才觸發經濟結論重審。GO-major 補跑之 E2(numpy 後處理,重用
  3class E2 引擎)為此翻譯的實證對照,非 gate。
- overfit 方向結果(K-OF)為本輪先驗主預測,closure 須引 inner→test
  收縮量數字為機制證據。
- 明文:任何分支下「單源 OHLCV 各已關軸」判定不因本輪自動重開;
  GO 只重標定**統計層數字**,重開任何軸需獨立立案。

## 7. 換錨規則(凍結,預先寫死)

- **GO(minor/major)→ 換錨**:新錨具名 `HGB_KW_V2`(winner kwargs 原文
  入 closure);下一個 campaign 過渡期 baseline 臂雙跑(舊錨 + 新錨),
  之後舊錨退役;歷史 TSV 一律不重跑,baseline.md 歷史數字全部加
  「舊錨」註記;已關軸不因換錨自動重開。
- **NoGo → 錨不變**,凍結點獲「容量軸免疫」明文背書(L-HP01),
  後續輪次引用六輪結論時可註「已通過容量軸檢驗」。

## 8. 預算(凍結;基準 85s/fit @ C00 460k×94)

| 項 | fits | 時間 |
|---|---|---|
| Stage A:31 config × fold 0 inner(h60) | 31 full(inner) | ~0.8h |
| Stage B:top-8 + C00 × fold 1–3 inner | 27 full(inner) | ~1.4h |
| test:winner + C00 × 4 折 × h{30,60} | 16 full | ~1.2h(worst-case) |
| 配對 Δ-null:20 offsets × 2 configs(cap 120k) | 40 capped | ~0.8h |
| qdiag 翼:winner q{25,75} × fold{0,1} + C00 fold 0 復現 | ~6 full | ~0.3h |
| posctrl(最重晉級 config,strict) | 2 | 即時 |

**全程 ~4.5–5h**;單程序 sequential;C00 test 面即 bit-identical 自檢,
不另計。

## 9. 執行紀律、smoke 與輸出(凍結)

- **smoke 先行**:(1) 採樣器復現 assert(seed 42 → §2 表 bit-identical);
  (2) inner 切割 assert(邊界、purge、與 test 零重疊、日曆);(3) C00
  fold 0 先跑對 3class results.tsv 逐位重合再放行全程;(4) 最重 config
  50k 子樣本 dry-run,實測耗時對 cost_mult 模型校準(投影偏差 >2× 即回報
  重估預算);(5) posctrl 雙讀數自檢。
- 工具:**新檔** `tools/feature_diagnostics/gbdt_hgbparam_probe.py` +
  `gbdt_hgbparam_gate.py`(import 復用 gbdt_3class_probe 凍結件:
  load_dev / fold 幾何 / 3C 標籤 / score_ic / null / posctrl / E2 引擎;
  gbdt_tte_reg_probe 凍結件:τ 標籤 / c-mask 聯動 / qdiag;
  **舊工具零改動**;tools/ 在 gitignore 須 `git add -f`)。
- 執行順序:design FROZEN commit → /worktree 實作 + smoke → merge →
  Stage A → Stage B → winner test + Δ-null + qdiag 翼 → gate → report →
  closure(L-HP01 起編)→ baseline.md / research_tree / memory 同步。
- npy 不走 SQL;單程序 sequential;commit 分層 design / code / results /
  report;引用數字先查 TSV。
- 輸出:`autoresearch/btcusdt_1min_gbdt_hgbparam/{design.md,
  results_inner.tsv, results_test.tsv, results_null.tsv,
  results_qdiag.tsv, reports/, closure.md}`。
