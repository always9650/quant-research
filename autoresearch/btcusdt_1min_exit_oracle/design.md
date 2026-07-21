# design.md — BTCUSDT 1MIN 出場自由度 oracle 預檢(exit_oracle,gated executor 前置)

**狀態:FROZEN(2026-07-21,用戶確認,裁決點 A–L 全數採預設
(含 K1 受控 test 唯讀例外);episode 母體、rule 網格 literal、
A/B 切割、null 構造、bracket 寬度定義、判定樹不可事後修改)**

> 本輪 = RL 重啟方向(角色 2 gated executor:僅在 R-TH01 選出的
> 叢集內做出場決策)投任何訓練算力前的**零 fit 零訓練 oracle 預檢**。
> 回答三問:Q1 出場自由度上界(ORACLE_max)/Q2 簡單 rule 家族吃掉
> 多少/Q3 null 校正後剩多少。**RL 存在理由 := Q1−Q2 的 gap,且
> gap 須大於 OHLC 計價噪音**。三分支(出場軸死/rule 勝出/RL 立案)
> 皆為明確產出。消費 [[project-btc-gbdt-tau-heldout-closure]] R-TH01
> 選點 + 第九輪 npz 三面 p 流 + v3 npy OHLC 欄;訊號層零新 fit。

## 0. 目的與前情

- **R-TH01(第十一輪)**:v3_C00 h60 p_side inner-val 選點
  τ* = [0.700, 0.480, 0.620, 0.600] GT-F′ 4/4 = saga 首次部署誠實
  選點 gate 通過;但叢集去重會計僅 2/4 折正(net_clu [+24.72,
  −1.45, −1.97, +3.04] Q1 −1.58)= 部署單位下顯著弱化。
- **R-XD01(第十輪)**:進場端良性(fill 89–99%/逆選擇 med
  −0.48bps);**出場腿 = 全部剩餘不確定性**(worst-exit 計價退化
  −6.3~−8.6bps/折,bar 單邊振幅 ≈ edge 尺度)。
- **L-TT01 疫苗(第五輪)**:oracle-exit 恆正 = 噪音 selection
  premium(E[max] ~ σ√(2W/π));oracle 讀數**只可當 kill switch
  與上界,絕非 upside 證據**——本輪 null(a) 即為此設計。
- **MCTS oracle 紅線**(feedback_mcts_oracle_design):oracle 值
  不得進任何未來訓練 observation;本輪 oracle 讀數只進報告與
  gate,npz/cache 不落任何 per-bar oracle 欄。
- **定位**:本輪不動訊號層、不動進場腿、不碰 sizing 決策/leverage
  (凍結決策 §凍-2);出場腿的 L2 計價縫隙以樂觀/悲觀 bracket
  上下界夾住(R-XD01 慣例),不假裝 OHLC 能解 bar 內順序。

## 凍結決策(2026-07-21 用戶定案,不再議)

1. **指標 = per-trade net bps(單位名目)**,與 battery 同幣別:
   maker2/taker10 雙成本 × 樂觀(Close 系)/悲觀(出場觸發 bar
   worst-in-bar)雙計價 bracket;彙總 = per-fold 叢集 med/Q1 →
   四折組合判準。**dollar PnL / CAGR / Sharpe 不進預檢。**
2. **sizing/leverage 雙凍結(size≡1)**:讀數 1–3 於單位名目量測;
   sizing 僅做讀數 4 資訊量測,不做決策;leverage 完全不進本輪。
3. **判定樹 = §7(主 gate = 絕對 gap 雙條件)**;capture ratio
   R=(rule_best−frozen)/(ORACLE_max−frozen) 與 70% 參考線 =
   輔助敘述,不 gate。

## 1. 載體與不變項(凍結沿用,零改動)

- **訊號層全凍結、零新 fit**:v3-94(`Datas/BTCUSDT_1min_v3.npy`)
  + C00 錨;fold 幾何第九/十/十一輪逐字(HEAD_DROP=5000/TRAIN=
  460000/PURGE=1440/TEST=115000/STRIDE=570262/4 折;inner 切割
  343,560/1,440/115,000)。
- **p 流消費面**:`autoresearch/btcusdt_1min_gbdt_topq/preds/`
  v3_C00 × h60 × f{0..3} 4 件的 **`p_iv/r_iv/pos_iv`**(held-out
  inner-val 流,第十一輪補鍵)。h30 流本輪不消費;v5 8 件不動;
  **test 面鍵(`p/r/pos`)除裁決點 K 限定讀數外零接觸**。
- **OHLC**:v3 npy 欄 1–4(O/H/L/C,絕對列座標 = npz `pos_iv`);
  raw↔v3 對齊協定沿第十輪(Δ=100,Close 流 bit-exact + `r_iv`
  對 raw 重算 max|diff|<1e-6)。npy 不走 SQL。
- **episode 母體錨(τ* literal)**:h60 per-fold τ* =
  **[0.700, 0.480, 0.620, 0.600]**(R-TH01 選點,不重選);
  inner-val 全段叢集數錨 n_clu = **[417, 6231, 517, 1144]**、
  battery net_clu@mk2 錨 = **[+4.13, +6.97, +7.61, +5.31]**
  (第十一輪 `results_frontier.tsv` heldout 面 literal,smoke 用)。
- **frozen rule 基線 = h60 Close 出場**(entry+60 bar 之 Close;
  即 R-TH01 會計的出場腿),per-episode 與所有讀數同 bracket 計價。
- **工具紀律**:新檔 `tools/feature_diagnostics/gbdt_exitoracle_probe.py`
  (+ `gbdt_exitoracle_gate.py`);import 復用凍結工具鏈(叢集抽取
  /battery 會計)零改動;tools/ 在 gitignore 須 `git add -f`。
  /worktree 實作;sequential;零 fit 零訓練。

## 2. episode 母體與會計(全讀數共用)

### 2.1 episode 定義【裁決點 B】

- 選中 bar:inner-val 流上 `p_side_t ≥ τ*_f`(p_side 定義逐字沿
  第十/十一輪:side=sign(score)、score=0 排除);
- 叢集 = 連續選中 bar 段(凍結工具鏈同定義);**entry = 叢集首
  bar t 之 Close_t**(進場計價兩格皆 Close_t——進場端已由 R-XD01
  證良性,本輪不重開);side 取 entry bar 的 sign(score);
- episode 窗 = [t, t+W](W 見裁決點 A);**窗允許延伸出 inner-val
  段尾進入相鄰 PURGE 區**(僅作 OHLC 計價,非訊號;W_max=240 <
  PURGE=1440 → **數學上不可能觸及 test bar**,assert 明文);
- A/B 內部切割(§4.2)下,窗同理不可能跨 A→B(內部 PURGE 1440)。

### 2.2 計價 bracket【裁決點 C】

兩格共用觸發判定(Close 系),只差出場計價:

| 格 | 觸發判定 | 出場計價 |
|---|---|---|
| **樂觀** | Close 序列(bar u 收盤越過水位即觸發) | Close_u |
| **悲觀** | 同左(同一觸發 bar) | 觸發 bar worst-in-bar(多單出場 Low_u/空單出場 High_u) |

- net(bps)= side·log(P_exit/Close_t)×1e4 − cost;cost ∈
  {maker2=2, taker10=10}(RT 一次計);
- ORACLE 同語意:樂觀格在 Close 序列上取事後最優出場 bar;悲觀格
  對**同準則選出的每個候選出場 bar 以 worst-in-bar 計價後取 max**
  (oracle 知悲觀計價,對其最優化——上界誠實性);
- **限制明文**:OHLC 無法解 bar 內先後(SL 與 TP 同 bar 同觸 →
  凍結為 **SL 優先**,悲觀保守);Close 系觸發會低估 bar 內 stop
  實際觸發頻率,由悲觀格 worst-in-bar 出場計價補償,兩格合為
  上下界 bracket,不宣稱點估計。

### 2.3 彙總(凍結決策 1)

per-episode net → per-fold 叢集 **med**(輔 Q1)→ 四折組合
(med₄ = 4 折 med 的 median;Q1₄ = 4 折 med 的 25 分位)。
**配對 premium 座標**:oracle/rule 對 frozen 的比較一律取
per-episode 差(同 episode 配對)再彙總,削減跨 episode 波動噪音。

### 2.4 容量下限【裁決點 L】

per-(fold × A/B 半段) n_clu < 50 → 該 cell 經濟欄 NaN;gate 統計量
有效折 < 3 → 該 gate 判 fail(記錄,不放寬)。(實測全段 n_clu
[417, 6231, 517, 1144],對半後最緊 f0 ≈ 200,預期全過。)

## 3. 讀數一:ORACLE_max(出場自由度上界)

**【裁決點 A】W=60 主 / W=240 敏感度;universe 對齊**:
- **主 universe(W=60)**:oracle 窗 [t+1, t+60];rule 家族僅含
  horizon ≤ 60 之檔位(§4.1 標 U60)——oracle 與 rule 同窗,gap
  比較公平;
- **敏感度 universe(W=240)**:oracle 窗 [t+1, t+240] + U240 檔位;
  記錄件,判定樹僅用主 universe(W=240 若翻轉結論,closure 明文
  並留給 env 設計輪裁決)。

讀數:`ORACLE_premium` = per-episode(oracle_net − frozen_net)
(同格配對)→ §2.3 彙總;兩格 × 兩成本全報。**上界,不當判準**
(L-TT01);其角色僅:前置 guard(§7)與 gap 的被減數。

## 4. 讀數二:rule 家族(預登記網格,literal 隨 design 凍結)

### 4.1 網格【裁決點 D】(92 檔;U60=46 / U240=46)

所有水位以 log-bps 對 entry Close 定義(hit 條件:
side·log(P/P₀)×1e4 越過水位);終端 = terminal bar Close 系出場
(悲觀格照 §2.2 worst-in-bar):

| 家族 | 參數 | U60 檔 | U240 檔 |
|---|---|---|---|
| F1 time-stop | k ∈ {30, 60} / {120, 240}(k=60 ≡ frozen,自檢列) | 2 | 2 |
| F2 trailing stop | δ ∈ {10, 20, 30, 50, 75, 100} bps(有利方向 Close 峰值回撤 ≥ δ 出場)× terminal {60 / 240} | 6 | 6 |
| F3 TP/SL bracket | TP ∈ {20, 35, 50, 75, 100, ∞} × SL ∈ {15, 25, 40, 60, 100, ∞} 去 (∞,∞) = 35 對 × terminal {60 / 240};同 bar 同觸 SL 優先 | 35 | 35 |
| F4 breakeven-stop | 有利 ≥ b ∈ {15, 30, 50} bps 後停損上移至 entry × terminal {60 / 240} | 3 | 3 |

**SL 子家族(具名,供 SL-f1 讀數)**:F3 中 SL<∞ 的 30×2 檔 +
F2 全部 + F4 全部(即所有含向下保護腿者)。

### 4.2 選/驗分離(held-out 流內部 A/B)【裁決點 E】

- **切割 literal**:inner-val 115,000 bars → **A = [0, 56,780) /
  PURGE 1,440 / B = [58,220, 115,000)**(對半;叢集依 entry bar
  歸屬;窗不跨界見 §2.1);
- **rule_best 選擇(A 面)**:全折共同單一 rule = 於 A 面最大化
  「per-fold 叢集 med premium@maker2(樂觀格)」的 **med₄**,
  tie-break Q1₄;per-universe 各選一支(U60 主);
- **per-fold rule_best 對照臂**:同式 per-fold 各選 → B 面驗證,
  僅記錄(量測 rule 選擇端的 in-sample 收縮,junk 對稱協定精神);
- **B 面驗證**:rule_best 的全部讀數(兩格 × 兩成本 × per-fold
  分解)以 B 面為準進判定樹;A 面數字雙報作偏置刻度;
- **test 面零接觸**(除裁決點 K 限定讀數)。

## 5. 讀數三:null 兩支

### 5.1 null(a) off-signal 叢集 null(本輪新建,零 fit)【裁決點 F】

- 母體:同折同半段(B 面)**非選中** bar(p_side < τ* 或無訊號);
- 每 draw 抽 n_clu^(f,B) 個 entry(容量 matched);side 按該折
  real episodes 的多空比隨機指派;**vol-matched 分層**:以 entry
  前 trailing 60-bar realized vol 十分位分層抽樣,匹配 real entry
  的 vol 分佈(signal bar 偏高 vol,不匹配則 null 帶人為偏窄 =
  假 GO 方向誤差;L-TT01 疫苗的本輪強化);
- 每 draw 計算與 real 完全同會計的三個統計量:ORACLE_premium、
  rule_best premium(套用 §4.2 已凍結之 rule_best,零重選)、
  gap = 前二者之差;N_DRAWS = 200/折,seed = 20260721(凍結,
  重跑 bit-identical);
- null 帶 = 四折組合統計量的 draw 分佈 → **p95**;
- **capacity-only(無 vol 分層)對照臂**同跑,記錄件(兩帶差 =
  vol selection 的 premium 貢獻,直接量化 L-TT01 機制)。

### 5.2 null(b) 第九輪 offset null(引用件)【裁決點 G】

第九輪 `results_null.tsv`(label-roll 20 offsets,f0 net1_maker2
p95 +3.09)為 refit 型 null,本輪零 fit **只引用並列**(報告中與
null(a) 帶同表對照),不重跑、不進 gate。

## 6. 讀數四:sizing 先驗(僅資訊,不決策)【裁決點 J】

B 面、樂觀格、maker2、per-fold:
1. **單調性**:episode 按 entry p_side 於 [τ*_f, max] 內五等分位
   分箱,報 E[net|bin] 與 bin 序的 Spearman ρ(per-fold + med₄);
2. **同總預算 Δbps**:w_i ∝ (p_side_i − τ*_f)(歸一化)加權
   mean net vs 等權 mean net 之差(單位名目總預算不變);
活/死只記錄,供未來 gated-episode env 的動作維度設計參考;
**不觸發任何本輪分支**。

## 7. 判定樹(預登記;主 universe U60、B 面、med₄)【裁決點 H/I】

記 `G_g` = med₄(ORACLE_premium_g) − med₄(rule_best premium_g)
(g ∈ {樂觀, 悲觀},maker2);**bracket 寬度 B_w = |G_opt − G_pess|**。

1. **前置 guard(出場軸紙上死)**:樂觀格(最寬鬆)
   med₄(ORACLE_premium_opt) ≤ null(a) p95(oracle premium 帶)
   → **出場軸死 = RL 第三度 NoGo,零算力結案**(連完美事後出場
   都在噪音帶內,任何 executor 無地盤);
2. **主 gate(RL exit agent 立案)**:
   **min(G_opt, G_pess) > B_w 且 min(G_opt, G_pess) > null(a)
   gap 帶 p95(各自格)** → **RL 立案,進 gated-episode env 設計
   輪**(那一輪才談 reward=相對 rule 增量/sizing 動作維度/D3
   eval 同質性);
3. **否則 → rule 勝出分支**:
   - 升級條件:rule_best premium(B 面 maker2 med₄)> 0 **且**
     其 null(a) 對應帶 p95 之上,tk10 med₄ 同報 → **rule 升級為
     新出場基線**(R-TH01 會計的 h60 Close 出場退役為對照),
     RL 暫無地盤;
   - rule_best premium ≤ 0 或不過 null → frozen(h60 Close)維持
     基線,記錄件(出場自由度存在但 rule 與 RL 皆無證據吃到)。

任何分支不重開已關 13+ 軸/sizing 決策/leverage;capture ratio R
與 70% 參考線只入報告敘述。per-fold 分解 + Q1₄ 全分支必報。

## 8. 具名讀數 SL-f1【裁決點 K —— 本設計唯一涉及 test 面之處】

**背景**:R-TH01 f1 test(2019-08-07→10-26,崩跌段)net −1.29
(hit 72% 但肥尾 miss);**日曆事實(本輪查核):崩跌段完全落在
f1 test 面,f1 inner-val 止於 2019-08-06** → 「SL 能否救回 −1.29」
嚴格 test 零接觸下不可回答。裁決:

- **預設(K1,受控 test 唯讀例外)**:判定樹(§7)與所有選擇
  100% 在 held-out B 面完成並凍結**之後**,對 test 面做**一次性
  唯讀分解**:僅限 {frozen, rule_best, SL 子家族預登記檔位,
  ORACLE_max} × 4 折 test,per-fold 全欄入報告;**零選擇回饋**
  (任何檔位不因 test 讀數改選)、不入 gate、closure 明文 test
  消耗範圍。回答:(i) SL 檔位能否把 f1 從 −1.29 救回正值而不傷
  f0/f2/f3;(ii) 若 SL 救不了但 ORACLE 顯示 f1 內有 headroom =
  RL 專屬地盤的直接證據;
- **替代(K2,嚴格零接觸)**:SL-f1 改於 B 面回答並明文「崩跌段
  不在 B 面,僅部分回答」;test 留全新鮮。
- (K1 理由:test 面 τ* 單點讀數已於第十一輪消耗;本輪新增消耗
  限定於預登記 literal 檔位的唯讀分解,與 GT-F′「單點驗證」同
  誠實等級;未來 RL 最終 gate 的 test 新鮮度所受影響 = 已明文的
  記錄件範圍。)

## 9. smoke 與 bit-identical 錨(全過才放行主程)

1. **raw↔v3 對齊**:Δ=100、Close 流全 dev 段 bit-exact、fold 邊界
   Date 日曆 assert、npz `r_iv` 對 raw 重算 log(C[t+60]/C[t])
   max|diff| < 1e-6;
2. **叢集抽取錨**:τ* 套 `p_iv` 流,全段 n_clu 對 [417, 6231,
   517, 1144] 逐一;battery 會計(mean 式)復算 net_clu@mk2 對
   [+4.13, +6.97, +7.61, +5.31] 逐位(第十一輪 TSV literal);
3. **rule 引擎手算玩具例**:手造 ~10-bar OHLC + 多/空各一 entry,
   TP/SL(含同 bar 同觸 SL 優先)/trailing/breakeven/time-stop
   × 樂觀/悲觀兩格全手核;ORACLE_max 玩具例(兩格各自 argmax)
   手核;
4. **frozen 同一性**:rule=time-stop k=60(樂觀格)之 per-episode
   net 必須與 `r_iv` 直算 battery 淨值逐位重合(出場腿即 r 的
   出場);
5. **A/B 與窗界 assert**:窗不跨 A→B、不觸 test(§2.1);A/B
   叢集數相加 + 邊界叢集歸屬計數表入報告;
6. **null 可重現**:seed 固定重跑 draw 統計量 bit-identical;
   vol-matched 分層的 real vs null vol 分佈 KS 距離入報告(匹配
   品質證據)。

## 10. 預算(零 fit 零訓練,numpy 為主)

| 項 | fits | 投影 |
|---|---|---|
| 叢集抽取 + episode 母體(4 折) | 0 | <1min |
| ORACLE_max(W60+W240 × 兩格) | 0 | ~1min(~8.3k episodes × 240 bar 向量化) |
| rule 網格 92 檔 × 兩格 × A/B | 0 | ~3–5min |
| null(a) 200 draws × 4 折 ×(oracle+rule_best) | 0 | ~5–10min |
| sizing 讀數 + SL-f1 分解 | 0 | <1min |
| smoke 全清單 | 0 | ~5min |

**全程投影 <1 小時計算、<1 天含報告**(sequential;npy 不走 SQL)。

## 11. 執行紀律與輸出

- 順序:design FROZEN commit → /worktree 實作 + smoke → merge →
  主程(oracle/rules/null/sizing 各自 commit)→ SL-f1 唯讀分解
  (K1 時,獨立 commit 明文)→ report → closure → baseline.md
  §C **一行索引**(瘦身慣例)/research_tree/memory 同步。
- commit 分層:design / code / results / report / docs。
- 輸出:`autoresearch/btcusdt_1min_exit_oracle/{design.md,
  results_oracle.tsv, results_rules.tsv, results_null.tsv,
  reports/, closure.md, research_tree.md}`。
- TSV 鍵:`results_oracle.tsv` = (universe, grid∈{opt,pess}, cost,
  fold, half∈{A,B});`results_rules.tsv` = (rule_id, universe,
  grid, cost, fold, half)附家族/參數欄;`results_null.tsv` =
  (null_type∈{volmatch,capacity}, statistic∈{oracle_prem,
  rule_prem, gap}, universe, grid, fold ∪ 組合列)附 p50/p95/p99
  與 real 值並列。
- **oracle 紅線遵守**:oracle 值僅存於 results TSV(episode 彙總
  層),不落任何 per-bar cache/npz;未來 env 設計輪引用本輪結論
  時亦不得將 oracle 量放入 observation。

## 12. 裁決點彙總(待用戶確認,預設可覆寫)

| # | 裁決點 | 預設 |
|---|---|---|
| A | oracle 窗 / universe | W=60 主(rule 限 U60 同窗)/ W=240 敏感度記錄;判定樹僅用 U60 |
| B | episode 母體 | τ* literal [0.700,0.480,0.620,0.600];entry=叢集首 bar Close;窗可延伸入 PURGE(≤240≪1440,永不觸 test);A/B 窗不跨界 |
| C | bracket 語意 | 兩格共用 Close 系觸發;悲觀=觸發 bar worst-in-bar 出場;entry 恆 Close_t;同 bar TP/SL 同觸 → SL 優先;oracle 悲觀格對 worst-in-bar 計價最優化 |
| D | rule 網格 | §4.1 literal 92 檔(F1×4/F2×12/F3×70/F4×6);SL 子家族具名 |
| E | 選/驗分離 | A=[0,56780)/PURGE 1440/B=[58220,115000);rule_best=全折共同、A 面樂觀格 mk2 med₄ 最大 tie-break Q1₄;per-fold 對照臂僅記錄 |
| F | null(a) | off-signal、容量 matched、vol-matched 十分位分層(主)+capacity-only 對照;N=200/折、seed 20260721;統計量三支(oracle_prem/rule_prem/gap) |
| G | null(b) | 第九輪 results_null.tsv 引用並列,不重跑不進 gate |
| H | 主 gate | guard:樂觀 oracle premium ≤ null(a) p95 → 出場軸死;主:min(G_opt,G_pess) > B_w=\|G_opt−G_pess\| 且 > null(a) gap p95(各格)→ RL 立案 |
| I | rule 勝出升級 | rule_best premium(B 面 mk2 med₄)>0 且 >null(a) 帶 p95 → 升級新基線;否則 frozen 維持,記錄件 |
| J | sizing 讀數 | 五分位分箱 Spearman + w∝(p_side−τ*) 加權 vs 等權 Δbps;僅記錄 |
| K | SL-f1 面向 | **K1(預設)**:B 面判定全凍結後,test 一次性唯讀分解(限 frozen/rule_best/SL 子家族/ORACLE 預登記檔位,零選擇回饋不入 gate);K2 替代:嚴格零接觸、B 面部分回答 |
| L | 容量下限 | per-(fold×半段) n_clu≥50 否則 NaN;gate 有效折 <3 → fail 不放寬 |
