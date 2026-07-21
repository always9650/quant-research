# design.md — BTCUSDT 1MIN 執行域 bracket(gbdt 監督 probe 系列第十輪)

**狀態:FROZEN(2026-07-21,用戶確認,裁決點 A–K 全數採預設;座標
定義、選點規則、GT-F/bracket 條件式、fill proxy 語意不可事後修改)**

> 本輪 = R-TQ01(第九輪 maker 執行域立案,[[project-btc-gbdt-topq-closure]])
> 的兩層後續,**訊號層完全凍結**:載體固定 v3_C00 錨,消費第九輪已入
> repo 的 `preds/` 16 npz。原則零新 fit;唯一例外 = Phase 1 部署誠實
> 選點需要 train 尾段 proba 流 → 允許 **v3 C00 8 fits 重生**(bit-identical
> assert 對第七輪 TSV literal)並把 train-tail (p) 流補存入 npz(同檔
> 覆寫,錨點限定)。**Phase 1** = operating point 絕對座標化(p_side /
> |score| 雙座標 frontier + 部署誠實選點 gate GT-F);**Phase 2** =
> OHLC 層執行 bracket(maker fill proxy + 逆選擇直測 + taker 滑價
> stress,全零 fit)。定位 = 執行層首測,不動訊號層任何狀態。

## 0. 目的與前情

R-TQ01(第九輪)已立案:v3_C00 h60 top1%@maker2 GT-E 4/4(Q1 +10.37、
去重 med +8.05、taker10 med +6.23),但明文「立案≠可交易」——容量
4–6 叢集/天、**maker 成交率 / 逆選擇 / 滑價三層全未測**。本輪即該
獨立立案:把 operating point 從相對分位(top-q%)換成部署可執行的
**絕對座標**,再對選定單點做 OHLC 層執行 bracket。

**前情數字(2026-07-21 zero-fit 快掃;post-hoc 回顧形,gate 禁用、
僅當先驗)**:p_side 座標下 v3_C00 h60@maker2:med 轉正 ≈0.50、四折
全正(含 f1)≈0.65(+20.84/+17.75/+29.30/+19.29,Q1 +18.91,容量
231–1,902 筆/折);p_side 分佈 p99≈0.665、max≈0.765(門檻 0.999
物理不存在)。

**Phase 1 先驗**:中高(post-hoc 0.65 全折正),但部署誠實選點會
打折——train-tail 分佈與 test 錯位即第九輪校準讀數的已知風險
(部署誠實門檻 in-sample 偏置**方向載體依賴**,v3 緊/v5 鬆 2.3×,
「必然保守」先驗已被第九輪否證 → 本輪 train/test 分位一律雙報)。

**Phase 2 先驗**:fill rate 完全未知;cross_asset 前例
([[project-cross-asset-closure]] L-CA03)警示:1-min 方向限價單
內生逆選擇,maker 淨值 +1bp 折讓即翻負、breakeven 零容忍。bracket
「樂觀正悲觀負」的未決結局是合理產出(其產出 = L2 資料需求規格書);
兩 Phase 皆 NoGo 亦是產出(R-TQ01 邊界收緊為記錄)。

## 1. 載體與不變項(凍結沿用,零改動)

- **訊號層全凍結**:載體 v3-94(`Datas/BTCUSDT_1min_v3.npy`)+ C00
  凍結 HGB_KW(depth4 / iter400 / lr0.03 / l2=5 / min_leaf40;sklearn
  `max_leaf_nodes` 預設 31 陷阱已知);標籤 3C c=10bps W0 自然分佈,
  h ∈ {30,60}(主 h60 / h30 transfer);score = p₊₁ − p₋₁。
  **不開任何新 config、不動 v5/junk、不重開已關 13 軸。**
- **fold 幾何**(第九輪 design §1 逐字):v3 HEAD_DROP=5000 /
  DEV_END=2292228;TRAIN=460000 / PURGE=1440 / TEST=115000 /
  STRIDE=570262 / 4 折;frozen test 2022+ 零接觸。TAIL_LEN=115000
  (train 尾段,與第九輪裁決點 B 同段)。
- **npz 引用面**:`autoresearch/btcusdt_1min_gbdt_topq/preds/`
  v3_C00 × h{30,60} × f{0..3} 8 件(`p`(n×3, [−1,0,+1])/`r`(r_h,
  bps 換算前 log)/`pos`(v3 npy 絕對列座標)/`tau_q`/`meta`)。
  v5 側 8 件本輪不消費。
- **fits 面**:唯一例外 = v3 C00 8 full fits 重生(4 折 × h{30,60}),
  bit-identical assert 對第七輪 `results_test.tsv` literal(h60:
  0.14627/0.13528/0.08888/0.04598;h30: 0.14321/0.14452/0.10930/
  0.05592)。重生同時輸出 **train-tail 115k 的 proba 流 + 已實現 r**
  補存入原 8 npz(新增 `p_tr`(115000×3 float32)/`r_tr`/`pos_tr`
  三鍵,同檔覆寫;既有 `p/r/pos/tau_q` 逐位不變 assert)。此外零 fit。
- **OHLC 來源**:`Datas/BTCUSDT_1min_raw.npy`(Date/Open/High/Low/
  Close,object dtype 含 Date 欄)。v3 npy 相對 raw 有 warmup 列偏移
  (預期 Δ≈100)→ **對齊協定**:以 Close 流全 dev 段 bit-exact 匹配
  求 Δ,加 fold 邊界 Date 日曆 assert;npz `r` 與 raw 重算
  log(C[t+h]/C[t]) 之 max|diff| < 1e-6(float32 容差)全過才放行。
  npy 不走 SQL。
- **工具紀律**:新檔 `tools/feature_diagnostics/gbdt_execdom_probe.py`
  (+ `gbdt_execdom_gate.py`);import 復用四凍結工具(gbdt_3class /
  gbdt_hgbparam / gbdt_hgbparam_v5 / gbdt_topq probe)**零改動**。
  tools/ 在 gitignore 須 `git add -f`。/worktree 實作;sequential。

## 2. 雙座標定義與 frontier battery(Phase 1/2 共用)

**【裁決點 A】主座標 = p_side;|score| 座標同規則當對照臂。**

- `side_t` = sign(score_t)(score=0 → 不交易,排除);
- `p_side_t` = p₊₁(side=+1)或 p₋₁(side=−1)= 交易方向類的
  softmax 機率(絕對座標:跨折、跨再校準可比,部署時免知分佈形狀);
- |score| 座標 = 第九輪 battery 同座標(相對強度),對照臂用。

**【裁決點 B】frontier 門檻網格(預登記 literal,不掃描外推)**:
- p_side:`np.round(np.arange(0.340, 0.771, 0.005), 3)`(87 點;
  覆蓋 3-class 下界 1/3 至觀測 max 0.765);
- |score|:`np.round(np.arange(0.05, 0.76, 0.01), 2)`(71 點)。

**per-(coord, h, fold, τ) battery 讀數**(會計逐字沿用第九輪 §2:
`n_sel` / `n_live` / `hit`(move-only)/ `hit_c` / `gross_bps` /
`net@taker10` / `net@maker2` / `net@maker4` / `n_clu` / `clu_med_len` /
`net_clu@maker2`(叢集去重=每叢集首 bar 單筆);n_live<50 → 經濟欄
NaN)。全 curve 入 `results_frontier.tsv` 當記錄件(post-hoc 標註;
gate 只看 τ* 單點)。

**交叉錨**:|score| 座標在 τ = 第九輪 npz `tau_q` 三值處的 battery
列,須與第九輪 `results_topq.tsv` v3 對應列逐位重合(零 fit 自檢)。

## 3. Phase 1:operating point 絕對座標化(部署誠實選點 gate)

### 3.1 部署誠實選點(預登記規則,literal)

**【裁決點 C】選點規則**:per-fold、per-h,從該折重生模型對**自身
train 尾段 115k** 的 (p, r) 流計算 frontier(§2 同會計),選

```
τ*_(fold,h,coord) = min{ τ ∈ 網格 :
    train-tail net@maker2(τ) ≥ +10bps 且 train-tail n_live(τ) ≥ 500 }
```

- 主座標 p_side;|score| 座標同規則為對照臂;
- 「min」= 滿足經濟門檻的最寬鬆點(容量優先,不追最尖點——尖點
  選擇即第九輪 L-TQ01 curse 的入口);
- 某折無解(整條 curve 不達標)→ 該折 τ* = NaN → GT-F 條件①③
  該折視為 fail(記錄,不回頭放寬規則);
- test 只驗 τ* 單點;train-tail 與 test 兩側分位/讀數雙報(第九輪
  方法學慣例)。

### 3.2 GT-F 預登記 gate(h60,c10,主座標 p_side;四條全過才立案升級)

1. **τ* 單點 per-fold net@maker2 的 Q1 > 0**(4 折 25 分位);
2. **同點 net@taker10 的 4 折 median > 0**(不得只在 maker 假設下
   成立;鏡像 GT-T 條件 3);
3. **per-fold n_live ≥ 50**(4 折全數;容量下限,MIN_TRADES 慣例);
4. **第九輪 label-roll null 帶引用(零新 fit,statistic 換算門檻形)**:
   real = fold-0 test net@maker2(τ*);null = 第九輪
   `results_null.tsv` v3 臂 20 offsets,取 **q̂ 配對欄**——
   q̂ = fold-0 n_sel(τ*)/n_te,選 {net1_maker2, net5_maker2} 中
   名目 q 最接近 q̂ 者(q̂<1% 取 net1 欄);real > 該欄 p95。
   換算 caveat 明文:null 統計量為 |score| top-q 形、本輪為 p_side
   絕對門檻形,配對橋 = 相同選取比例的 top-fraction net 統計量;
   座標差異入報告不入 gate。

**四條全過 = 「絕對座標 operating point」立案升級(僅升級 R-TQ01
的 operating point 定義,不加冕、不觸發 RL/sizing);任一條不過 =
記錄件,R-TQ01 維持 top-q 相對座標形。** 無論結果,f1 單列全欄 +
train-tail vs test 分位錯位讀數入報告。

### 3.3 h30 transfer 同點讀數(記錄,不進 gate)

**【裁決點 D】**h30 讀數用 h30 自身 train-tail 同規則(§3.1)選出的
τ*₍h30₎(對 h30 部署誠實);另附「h60 τ* 直接套用 h30 流」敏感度列。
兩讀數皆記錄件。

### 3.4 Phase 1 完成即 commit(results_frontier + report),Phase 2
開跑不回改 Phase 1 數字。GT-F fail 不中止 Phase 2(改用 fallback 點,
見 §4.0)。

## 4. Phase 2:OHLC 層執行 bracket(零 fit,直讀 raw npy OHLC)

### 4.0 評估點

對 GT-F 選定的 τ*(主座標 p_side,per-fold,h60);**GT-F fail →
fallback = 第九輪 q=1% 錨點**(npz `tau_q[0]`,|score| 座標,
per-fold)。評估點在 Phase 2 開跑前固定,不得因 fill 讀數回頭換點。

**【裁決點 E】交易單位 = 叢集去重首 bar**(每叢集第一根選中 bar 掛
一單;與 R-TQ01 立案關鍵讀數 `net_clu` 同單位、與實際執行一致)。
全 bar 版(每根選中 bar 一單)為輔助欄同報。

### 4.1 讀數一:maker fill proxy

**【裁決點 F】fill proxy 語意(單 bar 有效期)**:
- 於 signal bar t 收盤掛限價單,限價 = Close_t,方向 = side_t;
- 有效期 = 下一根 bar(t+1)一根;**未成交即棄單**(不追價、不轉
  taker);
- 成交條件(雙格):
  - **樂觀格(touch 即成交)**:買單 iff Low_{t+1} ≤ Close_t;
    賣單 iff High_{t+1} ≥ Close_t;
  - **悲觀格(穿價才成交)**:買單 iff Low_{t+1} < Close_t;
    賣單 iff High_{t+1} > Close_t;
- 成交價 = 限價 = Close_t(限價單不劣於限價)→ filled-only 淨值
  可直接復用 npz `r`(進場價即 r 的基準價);**成交條件期望 =
  逆選擇內生計入**;
- 讀數:per-fold `fill_rate`(n_filled/n_orders)+ **filled-only
  net@maker2** = mean(side·r | filled)×1e4 − 2,樂觀/悲觀雙報;
  per-fold n_filled < 30 → 經濟欄 NaN(裁決點 H)。

**【裁決點 G】悲觀格加嚴項(出場計價)**:悲觀格另附
「worst-exit」欄——出場價由 Close_{t+h} 改為 bar t+h 的最差價
(多單出場 Low_{t+h}、空單出場 High_{t+h}),r 以 raw OHLC 重算。
樂觀格維持 Close_{t+h} 出場。bracket 判定樹(§4.4)的悲觀格統計量
= **穿價成交 + worst-exit 計價** 的 filled-only net@maker2。

### 4.2 讀數二:逆選擇直測

`adv_sel` = E[side·r | filled] − E[side·r | all](bps,per-fold,
樂觀/悲觀格各一;all = 該折全部掛單集)。負值幅度 = 限價被動成交的
內生逆選擇代價直測(對照 L-CA03「+1bp 折讓翻負」的經驗刻度)。

### 4.3 讀數三:taker 滑價 stress(記錄件,不進判定樹)

同一評估點改市價假設,兩情境 @taker10:
- **next-open**:進場價 = Open_{t+1}(訊號 bar 收盤後下市價單的
  現實下界);
- **worst-of-next-bar**:進場價 = 買單 High_{t+1} / 賣單 Low_{t+1}
  (單 bar 內最差成交);
- 出場皆 Close_{t+h};r' = side·log(C_{t+h}/P_entry)×1e4;報
  per-fold net@taker10 對「Close_t 成交假設」(= R-TQ01 taker10
  讀數)的退化量。

### 4.4 bracket 判定樹(預登記)

**【裁決點 I】**判定統計量 = h60 主評估點、叢集去重單位、
filled-only net@maker2:

| 結果 | 判定 | 語意 |
|---|---|---|
| **悲觀格**(穿價成交 + worst-exit)per-fold **Q1 > 0** 且 4 折 n_filled ≥ 30 | **執行域立案升級** | R-TQ01 從「maker 假設」升級為「fill proxy 悲觀格存活」;仍不加冕,**L2 orderbook / live paper-trade 為下一層且明文**(佇列位置、部分成交、cancel-race 皆非 OHLC 可測) |
| 樂觀格 med > 0 但悲觀格 fail | **未決記錄件** | OHLC 粒度不足以裁決;產出 = **L2 資料需求規格書**(明文標的欄位:bid/ask L1 快照 + 逐筆成交流;用途:touch-vs-cross 成交率實測 + 佇列位置模擬),入 closure |
| 樂觀格 med ≤ 0 | **R-TQ01 降級記錄** | maker 淨值不敵「touch 即成交」最寬鬆假設下的逆選擇 → R-TQ01 補注「執行層 OHLC proxy 首測負面」,經濟立案邊界收緊 |

- 任何分支**不自動重開 RL / sizing / 已關 13 軸**;立案升級分支的
  下一層(L2/live)須另案獨立立案。
- closure 必含:fill_rate × adv_sel × 三成本情境對照表 + 對
  L-CA03(breakeven ~2.5bps 零容忍)的並列刻度。

## 5. null、自檢與 bit-identical 錨(凍結)

- **bit-identical 錨**:(1) v3 C00 重生 8 cells score_ic 對第七輪
  TSV literal(§1)逐位;(2) 重生 test 側 (p, r, pos) 對第九輪 8 npz
  既有鍵逐位(npz 覆寫前 assert);(3) |score| 座標 frontier 在
  tau_q 三點對第九輪 `results_topq.tsv` v3 列逐位(零 fit)。
- **smoke 清單(全過才放行主程)**:
  1. 上列三錨;
  2. raw↔v3 對齊:Close 流求 Δ + 全 dev 段 bit-exact + fold 邊界
     Date 日曆 assert + npz `r` 對 raw 重算 max|diff|<1e-6;
  3. battery 純函式玩具例(手造 score/r/pos,p_side 與 |score|
     兩座標,hit/gross/叢集數逐位核對);
  4. **fill proxy 手算玩具例**:手造 6-bar OHLC + 2 筆掛單
     (1 買 1 賣),樂觀/悲觀格 fill 判定、filled-only net、
     worst-exit 重算全手核;
  5. 選點規則單元測試:手造 train-tail curve,驗 min{τ:…} 取點、
     無解 → NaN;
  6. 裁決點 C 校準讀數:τ*(train-tail)與同規則套 test 流所得
     門檻的錯位量(C00 h60 f0),入報告。
- **null**:零新 fit。GT-F 條件④引用第九輪 `results_null.tsv`
  (q̂ 配對欄 p95,§3.2);Phase 2 為執行層讀數、無標籤選擇自由度,
  不設 null(明文:fill proxy 無 fitting、無門檻搜索,評估點
  Phase 2 前已固定)。

## 6. 預算(零 fit 為主)

| 項 | fits | 投影 |
|---|---|---|
| Phase 1:v3 C00 重生(4 折 × h{30,60}) | 8 full | ~5–8min(第七輪實測 31s/fit) |
| Phase 1:frontier battery(雙座標 × 2h × 4 折 × ~158 τ) | 0 | ~2min numpy |
| Phase 2:fill proxy + 逆選擇 + taker stress | 0 | ~2min numpy |
| smoke 全清單 | 0(復用重生) | ~5min |

**全程投影 <30min 計算**(sequential;npy 不走 SQL)。

## 7. 執行紀律與輸出

- 執行順序:design FROZEN commit → /worktree 實作 + smoke → merge →
  Phase 1(重生 + npz 補鍵覆寫 + frontier + GT-F 裁決 + commit)→
  Phase 2(fill proxy + bracket 判定 + commit)→ report → closure →
  baseline.md §C/§D / research_tree / memory 同步。
- commit 分層:design / code / results(Phase 1 與 Phase 2 各自)/
  report / docs(autoresearch commit 衛生慣例)。
- 輸出:`autoresearch/btcusdt_1min_gbdt_execdom/{design.md,
  results_frontier.tsv, results_fill.tsv, reports/, closure.md,
  research_tree.md}`;npz 補 `p_tr/r_tr/pos_tr`(同檔覆寫,錨點
  限定,`autoresearch/btcusdt_1min_gbdt_topq/preds/` v3 8 件)。
- TSV 欄位:`results_frontier.tsv` 鍵 = (coord, h, fold, τ, split
  ∈{train_tail,test}),附 §2 全欄;`results_fill.tsv` 鍵 =
  (grid∈{opt,pess}, unit∈{clu,bar}, h, fold),附 fill_rate /
  n_filled / filled_net@maker2 / worst_exit_net / adv_sel /
  taker 兩情境。

## 8. 裁決點彙總(待用戶確認,預設可覆寫)

| # | 裁決點 | 預設 |
|---|---|---|
| A | 主座標 | p_side(交易方向類機率);\|score\| 同規則對照臂 |
| B | frontier 網格 | p_side 0.340–0.770 step 0.005;\|score\| 0.05–0.75 step 0.01;預登記不外推 |
| C | 選點規則 | τ* = min{τ: train-tail net@maker2 ≥ +10bps 且 n_live ≥ 500},per-fold;無解 → 該折 fail 不放寬 |
| D | h30 transfer | h30 自身 train-tail 同規則選 τ*₍h30₎ 為主;h60 τ* 套用為敏感度列;皆記錄不進 gate |
| E | Phase 2 交易單位 | 叢集去重首 bar 為主;全 bar 版輔助欄 |
| F | fill proxy | 限價 = Close_t、次 bar 單 bar 有效、未成交棄單;樂觀 = touch(≤/≥)、悲觀 = 穿價(</>) |
| G | 悲觀格出場 | worst-exit(多出 Low_{t+h} / 空出 High_{t+h});樂觀格 Close_{t+h} |
| H | 容量下限 | GT-F 條件③ test n_live ≥ 50/折;Phase 2 n_filled ≥ 30/折,否則 NaN/未決 |
| I | bracket 判定樹 | 悲觀格 Q1>0 → 立案升級;樂觀正悲觀 fail → 未決 + L2 規格書;樂觀 med≤0 → R-TQ01 降級 |
| J | GT-F 條件式 | §3.2 四條(①τ* 單點 Q1>0 ②taker10 med>0 ③n≥50 ④第九輪 null q̂ 配對欄 p95,換算 caveat 明文) |
| K | npz 覆寫 | v3 8 件補 p_tr/r_tr/pos_tr,既有鍵逐位不變 assert;v5 8 件不動 |
