# btcusdt_1min_label_redesign — design

**狀態:FROZEN 2026-07-27(用戶確認裁決點 A–M 全數採草案建議)。凍結後不可事後改。**
方向 2:label engineering 軸。campaign 名稱 `btcusdt_1min_label_redesign`。
產出物與 R-DC01 是競爭關係;加冕條件 R1 預註冊於 §7,凍結後不可事後改。

---

## 0. 前情(引用,不重述)

| 來源 | 消費內容 |
|---|---|
| `btcusdt_1min_gbdt_tau_heldout/closure.md`(R-TH01) | fold 幾何、inner 切割、三面同框協定、τ*_TH literal、GT-F′ 四條模板 |
| `btcusdt_1min_l2_exec/closure.md`(R-L201) | maker-chain tape 會計引擎(`l2_exec_pilot.py`)、R-DC01 tape 目標數字 |
| `btcusdt_1min_portfolio_div/closure.md`(L-PD01) | 日淨值相關 + worst-decile 共尾 vs circular-shift null 模板(`gbdt_portfolio_div_probe.py`) |
| `btcusdt_1min_exit_oracle/closure.md`(L-XO01) | 出場軸死(conditional on R-TH01 母體);`trailing_rv` 定義復用;R2 條件式後續掛此 harness |
| 記憶 `project_ic_label_cost_vol_validation` | cost/vol label 日頻邊際 NoGo、明文留給 1-min——本 campaign 即該開放縫隙 |

**動機(目視審計三型態,±60 bar 窗)**:R-TH01 進場母體混雜——
(a) 方向先錯、熬過波動、h60 僥倖為正(路徑風險補償 = chain_q1 肥左尾成因);
(b) 波動前數 kline 進場(真 anticipatory alpha);
(c) 高波動點多空訊號交叉翻轉(延遲敏感、執行脆弱)。
h60 固定出場標籤看不見路徑,把 (a) 誤計為好進場。本 campaign 用標籤層改變進場母體定義:
(a) 由 SL barrier 在標籤層殺掉、(b) 保留、(c) 由 hysteresis 抑制。

---

## 1. 凍結載體(逐字沿用,零重選)

- **npy**:`Datas/BTCUSDT_1min_v3.npy` + `.txt`(欄 0–4 = Date,O,H,L,C;欄 5: 起 94 特徵)。**不走 SQL**。
- **fold 幾何**(第九/十/十一輪 literal):HEAD_DROP=5000 / TRAIN=460000 / PURGE=1440 / TEST=115000 / STRIDE=570262 / 4 折;DEV_END=2292228(frozen test 2022+ 零接觸不變)。
- **inner 切割**(第七輪 literal,沿第十一輪):inner-train 343,560 / PURGE 1,440 / inner-val 115,000(貼 TRAIN 尾;`ival[-1]==tr[-1]` assert)。
- **模型**:HGB C00 凍結 `HGB_KW`(depth4 / iter400 / lr0.03 / l2=5 / min_leaf40 / early_stopping=False / rs42;`max_leaf_nodes` 預設 31 陷阱已知)。**本 campaign 不動模型軸**——唯一新自由度在標籤/抽樣/加權/進場定義。
- **成本常數**:標籤門檻 c=10bps;會計 `net@mk2 = gross − 2`、`net@tk10 = gross − 10`;tape 會計 MAKER_RT=2 / MIXED_RT=6(`l2_exec_pilot.py` literal)。
- **座標機制**:score = p₊₁ − p₋₁;sgn = sign(score);p_side = where(score>0, p₊₁, p₋₁);live = (p_side ≥ τ) ∧ (sgn ≠ 0)。逐字沿 `gbdt_execdom_probe.coord_masks`。
- **TAU_GRID**(12 點 literal):`[0.40,0.45,0.48,0.50,0.52,0.55,0.58,0.60,0.62,0.65,0.68,0.70]`。

---

## 2. Phase 0 — 機率校準讀數(零 HGB fit,先跑先報,獨立 commit)

**消費**:`autoresearch/btcusdt_1min_gbdt_topq/preds/v3_C00_h60_f{0..3}.npz` 的
`p_iv/r_iv/pos_iv`(heldout 面)與 `p_tr/r_tr/pos_tr`(insample 面,同段 bars 逐位配對)。
全 repo 經查零 isotonic/Platt/Brier 先行讀數——此為空白,Phase 0 補上。

**問題**:f1 型 τ* 折間不穩定(`[0.700, 0.480, 0.620, 0.600]`)有多少可歸因於跨 regime 校準漂移?

**方法(每折獨立,零 HGB fit;isotonic 僅為診斷刻度,不部署)**:
1. inner-val 上取 live 母體(sgn≠0),outcome **y = 1[3C₁₀ᵦₚₛ(r_iv) == side]**
   (裁決點 A:與標籤/τ 語意一致——「選對含成本方向」的勝率)。
2. 擬合 isotonic:p_side → P̂(y)(sklearn `IsotonicRegression`, `out_of_bounds='clip'`)。
3. **讀數 1(主)**:π*_f = iso_f(τ*_f)——把四折 τ* literal 映到校準機率座標,
   報 π* 四折值與 spread(max−min)vs τ* spread 0.220。
4. **讀數 2**:取 π̄ = median(π*_f),各折反演 τ_f(π̄) = min{p: iso_f(p) ≥ π̄},
   報 τ_f(π̄) 與 τ*_f 之差、及 inner-val net@mk2@τ_f(π̄)(單一校準門檻能否複製折別 τ*)。
5. **讀數 3**:heldout vs insample 面 reliability(10-bin ECE,同段 bars 配對)——
   in-sample 校準偏置的逐折刻度(與第十一輪 Δnet 偏置刻度 +8.79→+63.10 對照)。
6. 池退化診斷(L-XO01 稽核附錄疫苗):各折 live n、各 bin n、p_side 支撐範圍是否覆蓋 τ*。

**預註冊解讀(讀數非 gate)**:若 π* spread < 0.05(τ* spread 0.220 的 <1/4)→
τ* 折間不穩定主要是校準漂移 → 方向 2 的 regime 風險先驗下修,入報告。反之亦如實記錄。

**產出**:`results_phase0_calib.tsv` + 報告節;獨立 commit(`results(label_redesign): phase0 …`);
結果入報告後才進 Phase 1 實作。

---

## 3. Phase 1 — 標籤引擎規格

### 3.1 波動刻度
σ̂_t = trailing RV60:過去 60 bar 的 1-bar log close return std(ddof=1),
定義逐字復用 `gbdt_exitoracle_probe.trailing_rv`(valued AT bar t,零 look-ahead)。

### 3.2 Triple-barrier 標籤(裁決點 B/C)
對每個抽樣 bar t(§3.3),於 log 空間設三道障礙,T=60(與 h60 會計同尺,唯一時間障礙):
```
w_j(t) = max(k_j · σ̂_t · √T, c)          j ∈ {TP, SL}(下限 = c = 10bps)
upper  = C_t · exp(+w_TP);lower = C_t · exp(−w_SL)     (方向對稱鏡像)
```
掃描 u ∈ (t, t+T],以 High_u / Low_u 判觸(intrabar 保守判定):
- upper 先觸 → y = +1;lower 先觸 → y = −1;
- **同一 bar 雙觸(High≥upper 且 Low≤lower)→ y = 0**(路徑不可分,棄權);
- 到期未觸 → y = sign(r_T) if |r_T| > c else 0(r_T = log(C_{t+T}/C_t))。

保持 3-class {−1,0,+1} → p_side/τ 機制逐字沿用。
**退化極限性質(smoke 錨)**:k_j→∞ 且 CUSUM off 且 uniqueness off 時,
標籤向量與既有 3C h60(`gbdt_wf_probe` 定義)bit-identical。

型態對應:(a) 方向錯先觸 SL → 標籤層直接判 −1/0,不再靠 h60 僥倖轉正;(b) 觸 TP → +1 保留。

**barrier 網格(5 點,含 SL 緊的不對稱臂)**:
(k_TP, k_SL) ∈ {(1,1), (1.5,1.5), (2,2), (2,1), (3,1.5)}。

### 3.3 CUSUM event filter 抽樣(裁決點 D)
對 log Close 跑對稱 CUSUM(López de Prado filter):
S⁺ = max(0, S⁺ + r_t)、S⁻ = min(0, S⁻ + r_t);S⁺ ≥ θ 或 S⁻ ≤ −θ → event、雙邊歸零。
θ 網格:**{OFF, 1c=10bps, 2c=20bps}**(OFF = 每 bar 皆樣本,對照臂)。

**語意(訓練與部署同框,誠實紀律)**:event bars 同時是
(i) 訓練樣本列、(ii) 部署允許出手的 bar(τ 選點的 n_live 與會計進場皆只在 event bar 上計)。
不允許「訓練抽樣、部署全 bar」的不對稱(那會使選點母體與訓練母體脫鉤)。

### 3.4 Uniqueness 加權(裁決點 E)
label i 的存活窗 = [t_i, t_i + T_actual](T_actual = 首觸時刻或 T);
concurrency c_u = 覆蓋 bar u 的存活窗數;ū_i = mean_{u∈窗}(1/c_u);
HGB `sample_weight = ū_i`。臂 {on, off}(off = 等權對照)。

### 3.5 Hysteresis 進場確認(裁決點 F,零 fit 部署層軸)
在部署 p 流上(event bars,依時序):進場叢集要求**連續 k 個 live 且同 sgn 的 event bar**,
進場於第 k 個 bar 之 Close(k=1 = 既有叢集首 bar 會計,bit-identical 對照)。
k ∈ {1, 2, 3},於 heldout 面與 config 聯合命名(不增 fit)。壓制型態 (c) 交叉翻轉。

### 3.6 τ 選點(裁決點 H,literal 沿用)
τ*_f = min{τ ∈ TAU_GRID: inner-val net_clu@mk2(τ, k) ≥ +10bps 且 n_live(τ) ≥ 200}
(R-TH01 規則逐字;n_live 於 event-bar 母體上計——event 抽樣使 n 縮水屬真實容量代價,
floor 綁死不放寬;某折選不出 τ → 該折 NaN,有效折 < 3 → 該 config 出局)。

### 3.7 會計(裁決點 M)
**進場母體變、出場不變**:hysteresis 後叢集去重進場、**h60 Close 固定出場**、
net@mk2 主報 / net@tk10 副報——與 R-DC01 完全同尺,R1 是純進場母體比較。
barrier-exit(標籤自身的 TP/SL 出場)會計**僅描述性記錄**,不進 gate、不重開出場軸
(L-XO01;出場軸重測屬 R2 條件式後續,本 campaign 不執行)。

---

## 4. 三面同框協定(套用到標籤選擇)

| face | p 流 | fit 樣本 | 角色 |
|---|---|---|---|
| heldout | 新 inner fits(fit inner-train 343,560 event 子集 → predict inner-val) | inner-train | **標籤族選擇唯一來源** |
| insample | 冠軍 full-TRAIN 模型 predict train-tail 115k | 全 TRAIN(含評估段) | **永久偏置對照臂,不當選點來源** |
| test | 冠軍 full-TRAIN 模型 predict TEST 115k | 全 TRAIN | 單一具名冠軍消費(§6) |

標籤族參數(barrier k_j / CUSUM θ / uniqueness / hysteresis k)全部是選擇維度,
只在 heldout 面選;test 面消費清單 §6 明文,除此零接觸。

---

## 5. 階段與 fits 預算(預登記)

| 階段 | 內容 | HGB fits |
|---|---|---|
| smoke | 零 fit 錨(§5.1),全過才消費任何預算 | 0 |
| Phase 0 | isotonic 校準讀數(§2) | 0 |
| Stage A | 全網格 barrier(5) × CUSUM(3) × uniq(2) = 30 config × **fold0 inner** | 30 |
| Stage B | Stage A top-4(heldout net_clu@mk2@τ*,k 聯合)× fold 1–3 inner | 12 |
| 冠軍 | 單一具名 config × 4 折 full-TRAIN(同時產 test 面 + insample 面) | 4 |
| **合計** | | **46** |

CUSUM 抽樣使訓練列縮至全量 5–20%,單 fit 遠低於 C00 全量 85s;
上界估 46 × 85s ≈ 65min,實際預期 < 30min。null/校準零 refit。
**冠軍命名判準(heldout 面,預註冊)**:med₄(net_clu@mk2)最大者,
且 4/4 折 n_clu ≥ 50、有效折 = 4;tie-break Q1₄。命名後不得回頭改網格。

### 5.1 smoke 錨(bit-identical,全過才開跑)
1. **raw↔v3 對齊**:npz `pos` 座標處 v3 npy 欄 1–4 = raw OHLC(第十輪協定重 assert)。
2. **退化極限錨**:k_j=∞ / CUSUM off / uniq off 之標籤向量,於 fold0 TRAIN 段與
   `gbdt_wf_probe` 既有 3C h60 標籤 **bit-identical**(np.array_equal)。
3. **標籤引擎手算玩具例**:≈20 bar 合成 OHLC,TB 首觸/同 bar 雙觸/到期三分、
   CUSUM event 時點、uniqueness 權重,均對 hard-coded 手算 literal assert。
4. **會計回歸錨**:k=1 hysteresis 會計程式跑 R-TH01 heldout 流(p_iv, τ*_TH literal),
   重現 net_clu 錨 `[+4.13, +6.97, +7.61, +5.31]`(tol 0.006)與 n_clu 錨
   `{417, 6231, 517, 1144}`(精確)。
5. **null 可重現性**:共尾 null 同 seed 兩次 draw np.array_equal(L-PD01 慣例)。
6. Phase 0 isotonic 單調性與 clip 行為 sanity(合成資料)。

---

## 6. test 面消費清單(裁決點 L,明文,僅此三項)

僅對**單一具名冠軍**(config + 每折 τ* + k*,heldout 面命名後凍結):
1. **bar 會計 battery**:test 面 net_clu@mk2/tk10 於 τ* 單點 + τ* ±一格鄰點
   (GT-F′ ④ 模板;n_live<50 折不入鄰點 med)。
2. **tape 會計**:冠軍 test 事件 → `l2_exec_pilot` plan/fetch/metrics2 三段
   (aggTrades 逐日 zip,增量下載限冠軍事件所涉日;不入 git)。
3. **競爭描述面**:冠軍 vs R-DC01 test 面日淨值相關(描述性,不進 gate;
   競爭 gate 在 heldout 面,§7 R1-c)。

---

## 7. 預註冊判準 R1(加冕條件,凍結後不可事後改)

冠軍加冕為 **R-LR01** 需同時通過三組:

**R1-a bar 會計健全(test 面,GT-F′ analog 四條)**:
① net_clu@mk2 Q1₄ > 0;② net_clu@tk10 med₄ > 0;③ 4/4 折 n_clu ≥ 50;
④ τ* ±一格鄰點 med₄ 與 τ* 同號(端點只檢存在側;鄰點有效折 ≥ 2)。

**R1-b tape 打敗 R-DC01(maker-chain,R-L201 會計逐字)**:
① med₄(chain_med) > **+7.481**(R-DC01 對應值);
② med₄(chain_mean) > **+2.651**;
③ chain_mean **4/4 折 > 0**(不得劣於 R-DC01 唯一雙正性質);
④ 4/4 折 n_ev ≥ 100(R-L201 floor)。

**R1-c 競爭檢定非同因子(heldout 面,L-PD01 模板逐字:200 draws /
seed 家族 / shift∈[7, n−7] / union-active / worst-decile)**:
① 冠軍 vs R-DC01 日淨值 pearson_act med₄ < **0.7**;
② 冠軍-DC pair 共尾 exceed(obs > null p95)折數 ≤ **1**(pair-EXCEED 判準反向)。

**判定樹(預註冊)**:
- R1-a 未過 → **NoGo**(heldout→test 泛化破裂,標籤軸記 L-LR01)。
- R1-a 過、R1-b 未過 → **GREY**(統計面活、tape 打不過現任;R-DC01 基線不動)。
- R1-a/b 過、R1-c 未過 → **GREY**(方向單因子第四種取樣,不加冕;共尾細節入 closure)。
- 三組全過 → **加冕 R-LR01**,取代 R-DC01 為 tape 基線;條件式後續 R2–R4 立案
  (closure 記錄即可,本 campaign 不執行):
  R2 = exit_oracle harness 原樣重跑新 episode 母體;R3 = sizing 序列性檢驗
  (靜態 f(特徵) 歸監督式,僅序列殘差立案 RL);R4 = oracle-MI ≥ 0.3 gate。
  全過才進 gated-episode sizing PPO 設計輪。

**橋接讀數(描述性,連回動機)**:heldout 面上,R-TH01 選中叢集中被冠軍標籤
判為 SL-first(型態 a 代理)/ TP-first(型態 b 代理)/ 0 的比例;入報告不進 gate。

---

## 8. 工程與紀律

- 程式:`tools/feature_diagnostics/gbdt_labelcalib_probe.py`(Phase 0)、
  `tools/feature_diagnostics/gbdt_labelredesign_probe.py`(Phase 1,
  import 復用 g3/h7/t9/x10 鏈與 `l2_exec_pilot`、`gbdt_portfolio_div_probe` 共尾函式)。
- 實作走 `/worktree`;**sequential 不並行**(一次一個 stage,fits 依序)。
- commit 分層:design(FROZEN)→ phase0(code+results 獨立)→ code(flag-gated)→
  results(per-stage TSV)→ report → docs(closure + baseline.md 一行索引 +
  research_tree + memory 同步,索引瘦身慣例)。
- 產出目錄:`autoresearch/btcusdt_1min_label_redesign/`
  (`design.md`、`results_phase0_calib.tsv`、`results_stageA.tsv`、`results_heldout.tsv`、
  `results_test.tsv`、`results_tape.tsv`、`results_cotail.tsv`、`reports/`、`closure.md`)。
- 新 npz:冠軍 p 流存 `autoresearch/btcusdt_1min_label_redesign/preds/`
  (不覆寫 gbdt_topq 既有 npz;三面 key 命名沿 `p_iv/p_tr/p` 慣例 + meta 註記)。

## 9. 風險(誠實登記)

1. **選擇多重性**:30 config × 3 k × 12 τ 在 heldout 面選——緩解 = 單一具名冠軍 +
   test 單讀 + 鄰點同號 + tape/競爭雙重外部 gate;heldout 面數字本身不作宣稱。
2. **event 抽樣容量縮水**:n_live floor 200 可能在 θ=2c 臂大面積 binding →
   該臂自然出局,屬真實容量代價,如實記錄不放寬。
3. **標籤更難 ≠ 模型學得會**:SL-first 樣本改判 −1 可能只是把 p 流整體壓低
   (校準位移不帶資訊,L-3C05)——R1-b tape 絕對值 gate 即防此(打不過 R-DC01 就 GREY)。
4. **f2 折 n 稀薄**(DC 自身 n_ev=114):冠軍事件更少時 tape n_ev floor 可能 fail →
   如實 NoGo/GREY,不降 floor。
5. aggTrades 增量下載量未知:以冠軍事件所涉日為上限,fetch 前印 manifest 規模再執行。
