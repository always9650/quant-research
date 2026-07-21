# design.md — BTCUSDT 1MIN 持出段 p_side 經濟門檻 frontier(gbdt 監督 probe 系列第十一輪)

**狀態:FROZEN(2026-07-21,用戶確認,裁決點 A–J 全數採預設;
座標定義、三面定義、選點規則、GT-F′ 條件式、fail 分支不可事後修改)**

> 本輪 = 第十輪 L-XD01([[project-btc-gbdt-execdom-closure]])的處方
> 執行:in-sample 選點偏置已證**雙向**(第九輪 train-tail 過信過緊
> /第十輪過鬆塌底),「train 側門檻」唯一誠實定義 = **與 fit 樣本
> 零重疊的持出段** = 第七輪凍結 inner 切割的 inner-val。**Phase 1**
> = 三面 frontier 同框(held-out / in-sample / test),描述性主命題
> :「train 資料下 p_side 的經濟門檻在哪」;**Phase 2** = L-XD01
> 修正版選點 gate(GT-F′:inner-val 選點 → test 單點驗證)。載體
> 固定 v3_C00 錨,訊號層零需求;新 fits 僅 8(inner 重生)。

## 0. 目的與前情

- **L-XD01(第十輪)**:train-tail(in-sample)面選點 GT-F 1/4
  FAIL——整條 curve 幾乎處處 ≥+10bps → min-τ 塌到網格底(τ*
  0.340–0.455,覆蓋 79–99% test bar),test 單點 ±1.5bps;與
  L-TQ01(過信→過緊,test 入選僅名目 21–46%)合併 = **in-sample
  選點偏置雙向、方向不可先驗預測**。處方:選點段必與 fit 零重疊。
- **R-TQ01 維持立案**(v3_C00 h60 深尾 maker 域 GT-E 4/4);第十輪
  邊界精修:進場端良性(fill 89–99%/逆選擇 med −0.48bps),風險
  定位**出場腿**(worst-exit Q1 −1.48)→ 屬 L2 範圍,本輪不碰。
- **前情數字(post-hoc test 面;gate 禁用,僅當先驗)**:p_side
  med 轉正 ≈0.50、四折全正(含 f1)≈0.65(+20.84/+17.75/+29.30/
  +19.29,Q1 +18.91,容量 231–1,902 筆/折);p_side 分佈 p99≈0.665
  /max≈0.765。
- **幾何巧合 = 本輪最強設計性質**:第七輪 inner-val(TRAIN 460k 尾段
  115k)與第十輪 train-tail(TAIL_LEN=115000)為**同一段 bars**
  (343,560 + 1,440 + 115,000 = 460,000)。三面同框中 ①vs② 是
  **逐 bar 配對**:同段 bars、僅 fit 樣本不同(inner-train 343k
  vs 全 TRAIN 460k 含該段)→ in-sample 偏置量測零混淆(首次直測)。
- **Phase 2 先驗中性**:L-XD01 只證 in-sample 面壞;held-out 面
  能否選點是開放問題。GT-F′ fail + 映射誤差大 = L-XD02(絕對座標
  軸關閉)亦是明確產出。

## 1. 載體與不變項(凍結沿用,零改動)

- **訊號層全凍結**:載體 v3-94(`Datas/BTCUSDT_1min_v3.npy`)+ C00
  凍結 HGB_KW(depth4 / iter400 / lr0.03 / l2=5 / min_leaf40;
  `max_leaf_nodes` 預設 31 陷阱已知);標籤 3C c=10bps W0 自然分佈,
  h ∈ {60,30}(主 h60 / h30 transfer);score = p₊₁ − p₋₁;
  p_side 定義逐字沿用第十輪裁決點 A(side=sign(score),score=0 排除)。
  **不開新 config、不動 v5/junk、不重開已關 13 軸+選點軸(train-tail
  面)。**
- **fold 幾何**(第九/十輪 design §1 逐字):v3 HEAD_DROP=5000 /
  DEV_END=2292228;TRAIN=460000 / PURGE=1440 / TEST=115000 /
  STRIDE=570262 / 4 折;frozen test 2022+ 零接觸(本輪 test 面全部
  來自既有 npz,零新接觸)。
- **inner 切割**(第七輪 design 逐字凍結):每折 TRAIN 460000 內
  inner-train 343,560 / PURGE 1440 / inner-val 115,000(尾段)。
- **npz 引用面**:`autoresearch/btcusdt_1min_gbdt_topq/preds/`
  v3_C00 × h{30,60} × f{0..3} 8 件:
  - test 面(③):既有 `p / r / pos`(第九輪);
  - in-sample 面(②):既有 `p_tr / r_tr / pos_tr`(第十輪補存,
    train-tail 115k = inner-val 同段);
  - v5 側 8 件不消費。
- **fits 面**:唯一新 fits = **v3 C00 × 4 折 × h{60,30} inner 8 件**
  (fit 於 inner-train 343,560、predict inner-val 115,000)。
  bit-identical 錨:h60 inner score_ic 對第七輪 `results_inner.tsv`
  C00 行 literal(f0 = stage a **+0.12039**;f1–3 = stage b
  **+0.11639 / +0.08588 / +0.04861**)。
  **h30 inner 無前輪 literal**(第七輪調參目標 = h60 單 h,h30
  inner 從未 fit)→ h30 inner score_ic 為**本輪新建錨**,記入
  results 供未來輪引用(裁決點 H)。
- **工具紀律**:新檔 `tools/feature_diagnostics/gbdt_tauheldout_probe.py`
  (+ `gbdt_tauheldout_gate.py`);import 復用凍結工具鏈零改動。
  tools/ 在 gitignore 須 `git add -f`。/worktree 實作;sequential;
  npy 不走 SQL。

## 2. 三面定義與 frontier battery(Phase 1 主命題)

**【裁決點 A】三面(face)定義(p_side 座標,per-fold × h)**:

| face | p 流來源 | fit 樣本 | 與評估段重疊 | fits |
|---|---|---|---|---|
| `heldout` | 本輪 inner 重生(predict inner-val) | inner-train 343,560 | **零重疊**(PURGE 1440)= 部署可得誠實面 | 8 新 |
| `insample` | npz `p_tr`(第十輪) | 全 TRAIN 460k(含評估段) | 完全 in-sample | 0 |
| `test` | npz `p`(第九輪) | 全 TRAIN 460k | 零重疊(外層 PURGE) | 0 |

- `heldout` 與 `insample` 為**同段 bars 逐 bar 配對**(pos 逐位
  assert 相等);兩面差 = 純 fit-樣本重疊效應 = L-XD01 偏置首次
  直測。
- `heldout` 與 `test` 之差 = 門檻映射的跨期泛化誤差(部署誠實面
  能否代表未來)。

**【裁決點 B】門檻網格(預登記 literal,12 點,不掃描外推)**:

```
TAU_GRID = [0.40, 0.45, 0.48, 0.50, 0.52, 0.55, 0.58,
            0.60, 0.62, 0.65, 0.68, 0.70]
```

(非等距;「±一格」= 此列表中的相鄰元素。全部落在第十輪 87 點
網格上 → insample/test 兩面可對第十輪 TSV 逐位 assert。)

**battery 會計**(逐字沿用第九/十輪):per-(h, fold, face, τ) 報
`n_total / n_sel / n_live / hit / hit_c / gross_bps / net_taker10 /
net_maker2 / net_maker4 / n_clu / clu_med_len / net_clu_maker2`
(叢集去重 = 每叢集首 bar 單筆);n_live < 50 → 經濟欄 NaN。
全部入 `results_frontier.tsv`(face 欄 ∈ {heldout, insample, test})。

**Phase 1 主命題讀數(描述性,無 gate)**:
1. **held-out 面經濟門檻**:per-h 報(a)med(4 折)轉正的最小 τ;
   (b)四折 Q1 > 0 的最小 τ;(c)net ≥ +10bps(med)的最小 τ。
2. **①vs③ 門檻映射泛化誤差**:per-fold τ†_f(face) = min{τ ∈ 網格:
   net@maker2(τ) ≥ +10bps 且 n_live ≥ 200}(與 §3 選點規則同式)
   ,E_f = τ†_f(test) − τ†_f(heldout);報 E_f 逐折 + med|E_f|。
3. **①vs② in-sample 偏置量**:同段 bars 配對,per-fold × τ 報
   Δnet@maker2(insample − heldout)與 τ† 錯位;L-XD01 偏置的
   首次三面同框刻度。

## 3. Phase 2:修正版選點 gate(GT-F′)

### 3.1 預登記選點規則(literal,per-fold,h60 主)

```
τ*_f = min{ τ ∈ TAU_GRID :
    inner-val net@maker2(τ) ≥ +10bps 且 inner-val n_live(τ) ≥ 200 }
```

- 選點面 = `heldout`(inner-val)——與 fit 零重疊(inner PURGE
  1440),與 test 驗證零重疊(外層 PURGE 既有)→ L-XD01 處方;
- 「min」= 容量優先(尖點選擇 = L-TQ01 curse 入口,沿用第十輪
  裁決);
- 某折無解 → 該折 τ* = NaN → GT-F′ 條件①③該折 fail(記錄,
  不回頭放寬);
- inner-val 與 test 兩側分位/讀數雙報(第九輪慣例)。

### 3.2 GT-F′ 預登記 gate(h60,c10,p_side;四條全過 =
「持出段選點可部署」立案,升級 R-TQ01 operating point 定義)

1. **τ* 單點 test per-fold net@maker2 的 Q1 > 0**(4 折 25 分位;
   bar 單位主判定,叢集去重欄同報——裁決點 E);
2. **同點 test net@taker10 的 4 折 median > 0**;
3. **per-fold test n_live ≥ 50**(4 折全數);
4. **選點穩健性(鄰點同號)**:τ* 在 TAU_GRID 的 ±一格鄰點,其
   test net@maker2 的 4 折 median 與 τ* 點同號(排除選點貼懸崖)。
   邊界情形:τ* 為網格端點 → 只檢存在的一側;鄰點某折 n_live<50
   → 該折不入 median(鄰點 med 至少須 2 折有效,否則條件④ fail)。

**全過 = 立案**(僅升級 operating point 定義為「inner-val 選點
+ p_side 絕對座標」;不加冕、不觸發 RL/sizing、出場腿 L2 風險
不因此解除)。**無論結果**,f1 單列全欄 + 三面 τ† 錯位表入報告。

### 3.3 fail 分支(預登記)

- **fail 且映射誤差大**:med|E_f|(§2 讀數 2)**> 折間 IQR of
  τ†_f(heldout)**(有效折 <3 時改用全距;test 面 ≥2 折無解亦視同
  誤差大)→ **L-XD02 = 「門檻座標本身跨期不穩,絕對座標選點軸
  關閉」**(train-tail 面 + 持出段面雙雙關閉 = 選點軸終局);
- **fail 但映射誤差小、僅 margin 不足**:記錄件(R-TQ01 邊界
  收緊,不另立 lesson)。

### 3.4 h30 transfer(記錄,不進 gate)

h30 自身 inner-val 同規則選 τ*₍h30₎ → test 同點讀數;另附
「h60 τ* 套用 h30 流」敏感度列。皆記錄件。

## 4. null、自檢與 bit-identical 錨(凍結)

- **bit-identical 錨(全過才放行主程)**:
  1. h60 inner score_ic 4 折對第七輪 `results_inner.tsv` literal
     (+0.12039 / +0.11639 / +0.08588 / +0.04861)逐位;
  2. inner-val pos 對 npz `pos_tr` 逐位相等;inner-val r 對 npz
     `r_tr` max|diff| < 1e-6(float32 容差)——確認同段 bars;
  3. `insample` 面 battery 12 τ 行對第十輪 `results_frontier.tsv`
     (split=train_tail,pside)逐位;
  4. `test` 面 battery 12 τ 行對第十輪同檔(split=test)逐位
     (第八度 bit-identical 慣例,零 fit 自檢)。
- **smoke 清單**:上列四錨 + battery 純函式玩具例(手造 p/r/pos,
  12 τ 逐位核對)+ 選點規則單元測試(手造 curve 驗 min{τ:…}、
  無解→NaN、n_live 門檻)+ 鄰點同號判定玩具例(端點/鄰點 NaN
  兩情形)。
- **null**:零新 fit、零新 null。第九輪 null 帶(f0 net1_maker2
  p95 +3.09)作記錄件並列不入 gate(GT-F′ 條件④以鄰點穩健性
  取代第十輪條件④的 null 換算——換算 caveat 已在第十輪明文,
  本輪 test 面讀數與其同源可直接並列)。
- **npz 補鍵(裁決點 F)**:inner 重生同時把 `p_iv / r_iv / pos_iv`
  (inner-val p 流)補存入 v3 8 npz(同檔覆寫,既有鍵逐位不變
  assert;沿第十輪 p_tr 慣例)→ 三面 p 流齊備,未來選點研究
  零 fit。

## 5. 預算

| 項 | fits | 投影 |
|---|---|---|
| inner 重生(4 折 × h{60,30},fit 343k) | 8 full | ~4–6min(第七輪實測 24s/inner fit) |
| 三面 frontier battery(2h × 4 折 × 3 面 × 12 τ) | 0 | ~1min numpy |
| GT-F′ + 映射誤差讀數 | 0 | <1min |
| smoke 全清單 | 0(復用重生) | ~5min |

**全程投影 <30min**(sequential;npy 不走 SQL)。

## 6. 執行紀律與輸出

- 順序:design FROZEN commit → /worktree 實作 + smoke → merge →
  Phase 1(重生 + npz 補鍵 + 三面 frontier + commit)→ Phase 2
  (GT-F′ 裁決 + commit)→ report → closure → baseline.md §C/§D
  / research_tree / memory 同步。
- commit 分層:design / code / results / report / docs。
- 輸出:`autoresearch/btcusdt_1min_gbdt_tau_heldout/{design.md,
  results_frontier.tsv, reports/, closure.md, research_tree.md}`;
  npz 補 `p_iv/r_iv/pos_iv`(v3 8 件,同檔覆寫)。
- TSV 鍵 = (h, fold, face ∈{heldout,insample,test}, τ),附 §2
  全欄;h30 inner score_ic 新錨另存 `results_inner_h30.tsv`
  (stage=iv,供未來輪 literal 引用)。

## 7. 裁決點彙總(待用戶確認,預設可覆寫)

| # | 裁決點 | 預設 |
|---|---|---|
| A | 三面定義 | heldout=inner-val 新 fits/insample=npz p_tr/test=npz p;heldout↔insample 同段逐 bar 配對 |
| B | 門檻網格 | 12 點 literal {0.40,0.45,0.48,0.50,0.52,0.55,0.58,0.60,0.62,0.65,0.68,0.70};「±一格」=列表相鄰元素 |
| C | 選點規則 | τ* = min{τ: inner-val net@maker2 ≥ +10bps 且 n_live ≥ 200},per-fold;無解→該折 fail 不放寬 |
| D | GT-F′ 條件④ | 鄰點(±一格)test net@maker2 4 折 med 與 τ* 點同號;端點只檢一側;鄰點 med 須 ≥2 折有效否則 fail |
| E | gate 判定單位 | bar 單位 net@maker2 主判定(與第十輪 GT-F 同型);叢集去重 net_clu 同報記錄 |
| F | npz 補鍵 | v3 8 件補 p_iv/r_iv/pos_iv,既有鍵逐位不變 assert;v5 8 件不動 |
| G | L-XD02 觸發式 | GT-F′ fail 且 med\|E_f\| > 折間 IQR(τ†heldout)(<3 有效折改全距;test 面 ≥2 折無解視同誤差大)→ 絕對座標選點軸關閉 |
| H | h30 inner 錨 | 無第七輪 literal(當年僅 h60 調參)→ 本輪新建錨存 results_inner_h30.tsv;h30 全程 transfer 讀數不進 gate |
| I | 映射誤差定義 | τ†_f(face) = 選點規則同式 per-face 求解;E_f = τ†_f(test) − τ†_f(heldout);報逐折 + med\|E_f\| |
| J | null | 零新 null;第九輪 null 帶(f0 +3.09)記錄並列不入 gate;條件④(鄰點穩健)取代第十輪 null 換算式 |
