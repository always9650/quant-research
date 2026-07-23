# design.md — BTCUSDT 1MIN 極值事件進場軸(gbdt_extremum,L-TT01 記名重開)

**狀態:FROZEN(2026-07-23,用戶確認;裁決點 A–J 採預設,含兩項
用戶修訂:(a) 訓練 cell = DEF×天然量法確認;(b) null 門檻 p95/p99
雙報並列比較——guard 裁決以 p99 為準,落在 [p95, p99) 之 cell =
具名灰帶記錄件,不立案不淘汰。標籤定義、θ、W 網格、A/B 紀律、
null 構造、判定樹不可事後修改。)**

> **記名重開聲明**:本案重開 L-TT01 記錄為終局的「單源 OHLCV 標籤
> 資訊軸(端點+路徑)」。逃逸假說(須被證明或證偽):**事件編碼
> (是否為極值)+ 幅度過濾(>成本尺度)+ 多尺度(W 三點)+ 進場
> 語意**,合起來能逃出已記錄的三死因——(i) tte 位置編碼的 U 型
> 條件分佈期望收縮(L-TT01/L-TT03);(ii) 方向重推導(L-AL01,
> tte corr(τ̂,方向 score)=0.80);(iii) 不平衡重加權=純校準
> (L-3C01/02/05)。重開先例:tte_reg(用戶指示,K2b 結案)。

## 0. 定位與判定語意

- **進場擇時軸**:模型在 bar t 預測「t 是否為 local min/max 事件」;
  預測 min → 做多、預測 max → 做空;出場 = 固定會計(h60 與 h=W
  雙臂),**不做出場決策**(出場決策軸已死,L-XO01,本案不觸碰)。
- 對抗的結案面 = 方向/進場監督軸(13+ 軸、複合 IC 天花板 ~0.06、
  根因 A),不是 L-XO01。
- **用戶前提命題(G0c 直接檢驗)**:「若 t 真為 local 極值,期望
  報酬應為正」——注意 DEF1 下 h=W 臂的 gross ≥ 0 是**構造保證**
  (argmin 定義蘊含 C[t+W] ≥ C[t]),故 G0c 的真問題不是「是否為正」
  而是:(a) 淨值(扣成本)是否為正;(b) premium 是否超出
  vol-matched null p99(幅度過濾把事件焊在高 vol 段,L-XO01 沉澱)。

## 1. 載體與凍結沿用(零改動)

- v3-94(`Datas/BTCUSDT_1min_v3.npy`)+ HGB C00 超參數凍結錨
  (L-HP01 容量軸關閉,不重開);fold 幾何 literal:HEAD_DROP=5000
  /TRAIN=460000/PURGE=1440/TEST=115000/STRIDE=570262/4 折;
  inner 切割 343,560/1,440/115,000(R-TH01 三面同框協定,選點
  一律 held-out inner-val,in-sample 面只當偏置對照臂)。
- npy 不走 SQL;sequential;零並行訓練;實作走 /worktree;
  tools/ 在 gitignore 須 `git add -f`。
- **標籤未來可及範圍 assert**:max lookahead = W_max=1440 ≤
  PURGE=1440(DEF1 W=1440 貼線,assert 等號安全;DEF2 為 W/2)。

## 2. 標籤構造【裁決點 A/B/C】

### 2.1 三種極值定義(A)——三者皆入 G0,訓練只進存活者

| DEF | 定義(min 例;max 鏡像) | 幅度量法(天然配對) |
|---|---|---|
| DEF1 單邊未來窗 | t = argmin(Close[t..t+W])(tie 取首) | 窗內 range:max(Close[t..t+W]) − Close[t](log-bps) |
| DEF2 雙邊置中窗 | t = argmin(Close[t−W/2..t+W/2]) | 窗內 range(置中窗) |
| DEF3 ZigZag pivot | 交替 pivot,反轉門檻 θ | swing:前一反向 pivot → 本 pivot(log-bps) |

- G0a 對三 DEF **同時報兩種幅度量法**(窗內 range 與 prev-pivot
  swing)的存活計數(便宜);但**訓練 cell 固定 DEF×天然量法**
  (3 cells/W),避免 9 量法組合的 forking paths。
- 3-class:{min, max, 0};同 bar 同時符合 min 與 max(僅平坦退化)
  → 歸 0;幅度未過門檻 → 歸 0。

### 2.2 幅度門檻 θ(B)

- **θ = 10 log-bps(主,凍結)**= taker10 成本尺度;歷史對齊:
  方向標籤系(3class/topq)label 門檻 c=10bps、極值標籤系(tte)
  c=0——本案首次把成本門檻加在極值擺幅上。
- θ = 20(2×成本)僅入 G0a 計數敏感度,**不進訓練**。

### 2.3 尺度網格(C)

- **W ∈ {30, 240, 1440}**(用戶同意自 10 點砍至 3 點);
- G0a 必報跨 W 事件巢套重疊(Jaccard):若 W=1440 事件幾乎是
  W=240 子集,有效自由度更少,Stage 1 再砍。

## 3. Stage 0:零 fit 預檢(G0a–G0d,全過才投訓練)【裁決點 D】

**G0 全部讀數限 per-fold train 段(460,000 bars,含 inner-val 子段;
test 面零接觸)**;標籤 lookahead 由 PURGE=1440 隔離。

- **G0a 標籤構造表**:per (DEF × W × fold × class) 計數、base rate、
  θ∈{10,20} 存活率、跨 W Jaccard、事件叢集長度分佈(去重前後)。
  容量下限:per-fold 訓練段事件叢集數(去重後)< 500 → cell 淘汰。
- **G0b 同源 corr 表**(L-TT02 #2,零 peeking):有號事件標籤
  (min=+1/max=−1/0)對 {有號 r_W、|r_W|、trailing RV60} 的 rank
  corr,per (DEF × W × fold)。**記錄不 gate**,但 Stage 1 統計 GT
  必須以方向分層(partial)形式設計(tte 前例:GT2 用有號分層)。
- **G0c 標籤完美 oracle 經濟上界(本案 guard,L-XO01 模板)**:
  以**真標籤**進場(min 多/max 空,叢集去重取首 bar),雙出場臂
  {h60, h=W} × 雙成本 {mk2, tk10},per-fold 叢集 med → med₄;
  null = off-event、容量 matched、side 比例 matched、trailing RV60
  十分位 vol-matched 分層抽樣,N=200/折,seed=20260723 凍結,
  **必附池退化診斷**(per-decile pool size + draw vs real vol 中位
  數;L-XO01 稽核沉澱)。
  **guard:cell(DEF×W)之 med₄(oracle net premium)≤ 其 null p99
  → cell 死;9 cells 全死 → 零訓練結案(NoGo 分支)**。
  (p95/p99 雙報並列:裁決以 p99 為準——9 cells 多重比較的
  Bonferroni 尺度;real ∈ [p95, p99) 之 cell = 具名灰帶記錄件。)
- **G0d 可學性篩**:v3-94 全特徵對事件標籤的單變量 rank-IC/AUC
  掃描(零 fit),錨定於 tte IC 帶(med 0.091–0.137 vs null
  0.022–0.046)——低於 tte 帶下緣 = 期望管理紅旗,記錄不 gate。

## 4. Stage 1:HGB 訓練(僅 G0 存活 cells)【裁決點 E/F/G】

- fits = 存活 cells × 4 折,**上限 24 fits**(超過→先砍 W 或 DEF,
  記名);C00 超參數零改動;3-class 原生訓練,**禁止 oversampling
  / class weighting**(L-3C01/02/05:純校準零資訊)。
- **統計 GT(E)**:rank-based IC(label-roll null;L-AL02:multiclass
  MI null 帶負值陷阱,rank 主判準預先免疫)+ **方向控制雙讀數**:
  (i) partial IC(控有號 r_W 與方向 score);(ii) 有號 r_W 分層 IC。
  兩者其一不過 → 該 cell = 方向重推導,死。
- **選點紀律(F)**:top-n 信心門檻一律 inner-val(held-out)選
  (R-TH01 三面同框;L-TQ01/L-XD01 雙向偏置),in-sample 面雙報
  作偏置刻度;test 面單點驗證,消耗記名。
- **經濟 GT(G)**:top-n 事件叢集去重進場,{h60, h=W} × {mk2,
  tk10},per-fold med/Q1 → med₄/Q1₄;**必配同容量 vol-matched
  off-signal null(同 G0c 構造,against 預測事件而非真標籤)+
  池退化診斷**;判準:med₄@mk2 > 0 且 > null p99,Q1₄ 與 tk10
  全欄雙報。

## 5. 判定樹【裁決點 H】

1. **G0c guard 全滅** → 零訓練 NoGo(最便宜分支;L-TT01 終局
   二次確認,含事件編碼變體);
2. G0 存活 → Stage 1;**統計 GT 過但經濟 GT 不過** → NoGo,死因
   記名(收縮/重推導/成本,對照 tte 譜系);
3. **雙 GT 過** → 記錄件立案(R-XT01 暫名),**不加冕**;下一步
   才談與既有 R-TQ01/R-TH01 疊加或取代——本案不預設。

任何分支不重開:出場決策軸(L-XO01)/sizing 決策/leverage/
已關 13+ 軸;oracle 紅線沿用(oracle/真標籤量不落 per-bar cache,
不進任何未來 observation)。

## 6. 預算與輸出【裁決點 I/J】

| 項 | fits | 投影 |
|---|---|---|
| G0a–G0d(9 cells × 4 折) | 0 | <1 天 |
| Stage 1(上限) | ≤24 | 視 cell 存活,逐 cell sequential |

輸出:`autoresearch/btcusdt_1min_gbdt_extremum/{design.md,
results_g0*.tsv, results_train.tsv, reports/, closure.md,
research_tree.md}`;commit 分層 design/code/results/report/docs;
baseline.md §C 一行索引(瘦身慣例)。

## 7. 裁決點彙總

| # | 裁決點 | 預設 |
|---|---|---|
| A | 極值定義 | DEF1/DEF2/DEF3 三者皆入 G0;訓練 cell = DEF×天然幅度量法(3/W) |
| B | 幅度門檻 | θ=10 log-bps 主凍結;θ=20 僅 G0a 敏感度 |
| C | 尺度 | W∈{30,240,1440};G0a 報跨 W Jaccard |
| D | G0 gates | G0a 容量(去重叢集≥500/fold)/G0b corr 表記錄/G0c guard(oracle premium ≤ null **p99** → cell 死,p95 雙報、[p95,p99) 灰帶記名;全死→零訓練結案)/G0d IC 篩記錄 |
| E | 統計 GT | rank-IC + label-roll null + 方向控制雙讀數(partial IC、有號分層)缺一不可 |
| F | 選點 | inner-val held-out 選 top-n;in-sample 雙報;test 單點消耗記名 |
| G | 經濟 GT | 叢集去重、{h60,h=W}×{mk2,tk10}、vol-matched null(p99 裁決、p95 雙報)+ 池退化診斷 |
| H | 判定樹 | §5 三分支;不重開已關軸;oracle 紅線沿用 |
| I | 預算 | Stage 1 上限 24 fits;sequential |
| J | null seed | 20260723 凍結;N=200/折;bit-identical 重現要求 |
