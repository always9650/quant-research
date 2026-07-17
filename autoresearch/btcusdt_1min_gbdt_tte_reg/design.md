# design.md — BTCUSDT 1MIN 極值時點回歸(time-to-extremum regression)probe(gbdt 系列第六輪)

**狀態:FROZEN(2026-07-17,用戶確認;標籤定義、c-過濾、loss 臂、gate、判定樹、fold 幾何、超參數、E2 語意不可事後修改)**

> 本輪為第五輪 gbdt_tte(NoGo K2,L-TT01/02)的**用戶指示定向重開**,僅改
> 「通道結構」與「標籤形態」兩軸,其餘凍結沿用。定位=否證性 probe。

## 0. 目的與先驗預測

第五輪判定的死因機制(L-TT01)= U 型條件分佈下的期望值收縮:序數 5-bin
score(Σp_k·m_k)是期望值型點估計,τ̂ std 2.9 vs τ* std 20.3,IC 排序資訊
(GT1/GT2 6/6、partial IC +0.085)轉不成出場決策離散度。本輪檢驗一個明確
假說:**收縮是否部分源於「標籤形態(序數分類→期望值消費)與通道結構(雙
通道)」的設計選擇,而非條件分佈本身高熵。**

**先驗預測(要被證偽的)**:

1. **squared 臂 = L-TT01 複製對照**:L2 最優預測=條件均值,與序數期望值
   score 理論同構 → τ̂ 離散度應仍 ≈ 0.15 級 span ratio,GT-D fail。
2. **absolute 臂 = 唯一有理論機制的解鎖路徑**:U 型條件分佈下條件中位數
   隨兩峰質量傾斜跳變,離散度可 ≫ 條件均值。若它也 fail GT-D → 標籤形態
   假說整體否證,L-TT01 加固。
3. 單通道 τ*_u(主導極值)的 oracle headroom 與進場方向正確率耦合:
   E[oracle net] ≈ (2·DA−1)·E[max|dev|] − cost,粗算 ~2bps − 5bps < 0
   → **G0_single 有實質機率 fail**;該 K0 = 「第五輪 +29bps oracle headroom
   全靠 side-matching 撐起」的上界面回答,本身有資訊價值。
4. 經濟層第十次死先驗;兩種失敗模式(GT-D fail vs GT-D pass 但 GT3 fail)
   由判定樹(§7)預先劈開,結案零語意糾紛。
5. **c-過濾歸因預登記**:c-過濾(§1)剔除平坦窗的 arcsine 噪音質量,
   本身會被動壓尖條件分佈。若 squared 臂 span ratio 已 ≫ 0.17(第五輪值)
   → 離散度開啟主因=**樣本過濾**;若 squared ≈ 0.17 而 absolute 開 →
   主因=**標籤形態(loss)**。lesson 措辭依此分流,兩軸不混談。

## 1. τ 標籤定義(凍結)

**兩種通道結構並行雙臂**,標籤一律正規化 **y = τ/W ∈ (0,1]**;
**W ∈ {30, 60}**(用戶指示:分母 30/60 比較,觀察有無顯著差異;W240 砍)。

- **雙通道臂(2.1)**:沿用第五輪定義,τ*₊(t) = 未來窗內最高 close 最早
  位置、τ*₋(t) = 最低 close 最早位置;**各自獨立回歸兩個模型**
  (ŷ₊、ŷ₋ ∈ (0,1])。E2 消費 side-matched:多倉用 τ̂₊、空倉用 τ̂₋。
  = 第五輪雙通道 × 回歸形態的直接對照(隔離「標籤形態」軸)。
- **單通道臂(2.2)**:**τ*_u(t) = argmin { k : |C[t+k]−C[t]| =
  max_{1≤j≤W} |C[t+j]−C[t]| }**(窗內對進場價絕對偏離最大處的最早位置
  =「主導行情走完」的方向不可知平倉鐘)。多空共用同一 τ̂_u
  (隔離「通道結構」軸)。ties 取最早。
- 有號標量編碼(±τ/W 擇一、每 bar 雙樣本、(τ₊−τ₋)/W)**全數設計層否決**:
  由 cosource 幾何(corr(τ₊,r_W)=+0.70 / corr(τ₋,r_W)=−0.70 /
  corr(τ₊,τ₋)=−0.48)可推三者一階全部塌縮為方向重推導(L-AL01/L-TT02)
  或消費語意破產;cosource 表留 corr((τ₊−τ₋)/W, r_W) 一行零 fit 否決證據
  (預測 |corr| ≈ 0.8+)。
- **c-過濾(用戶 1.1 指示,凍結)**:三個 τ 標籤(τ₊/τ₋/τ_u)一致地
  **僅在 3C 進場標籤 y≠0 的 bar 上定義與訓練**——即
  |ln(C[t+W]/C[t])| > c=10bps,W 與 τ 分母同窗(W30↔h30、W60↔h60,
  與進場標籤完全同構)。用意=剔除平坦窗(其極值時點≈純反正弦噪音),
  對條件分佈做**樣本端壓尖**,直攻 L-TT01 高熵機制。此為**幅度事件
  條件化**(|r_W|>c),非第五輪否決的「方向條件化」;方向洩漏仍由 GT2
  雙分層把守。raw τ* 幾何量每 bar 皆存在——過濾只限「訓練與統計評估
  母體」:E2 的 ORACLE 臂用 raw τ*(全 entry bar 有定義)、TAU 臂預測
  由特徵算出(全 bar 有定義)。coverage(y≠0 佔比)per fold 入報表。
- 極值以 close 定義;尾端 t+W 超界 → NaN(finite-mask 慣例);標籤永不跨
  dev_end;W ≤ PURGE=1440,fold 幾何零改動。
- 進場流不變(用戶 1.1 確認):**3C 標籤 y ∈ {−1,0,+1}、c=10(|r_h| 門檻
  10bps)、entry_h ∈ {30,60}、v3、凍結 HGB**——與第五輪 stage 0 全同。
  τ 窗 W 與 entry_h 於 GT3 錨定面對齊配對(§6)。
- 第五輪 5-bin 切點降級為**分層報表欄**(τ̂/τ* 落 bin 佔比,供與第五輪
  數字對照),不再是標籤形態、不進 gate。

## 2. 標籤形態與模型(凍結)

**HistGradientBoostingRegressor**,超參數對應沿用凍結件:max_depth=4,
max_iter=400, learning_rate=0.03, l2_regularization=5.0,
min_samples_leaf=40, random_state=42。W0 自然分佈 only(L-3C02/05)。

**loss ∈ {squared_error, absolute_error} 雙臂,各為獨立 gate cell**
(這不是加面,是本輪假說本體;見 §0 先驗 1/2)。

**選配 quantile 診斷臂(非 gate,2 fits)**:loss="quantile" q∈{0.25,0.75},
(v3, W60, τ₊, fold 0)。讀數:predicted IQR 分佈 vs 邊際 IQR——若處處
≈ 邊際 IQR → 條件分佈≈邊際分佈,直接測得「本身高熵」(L-TT01 機制的最
便宜直接證據),寫入報告。

## 3. 評估指標、null、posctrl 與同源檢查(凍結)

**主判準全部 rank-based;MI 類讀數全刪**(回歸無 CE/H(y),L-AL02 負帶
問題根除)。每 stat cell = (label ∈ {τ₊, τ₋, τ_u}) × W × pv × loss,
fold 為重複:

1. **rank_ic_tau(主)**= Spearman(ŷ, y),**filtered test bars**
   (y≠0 母體;統計評估母體與訓練母體一致)
2. **strat_ic 雙分層(主,較第五輪 A1 更嚴、免記名修訂)**:
   **有號 r_W 五分位** 與 **|r_W| 五分位** 兩組分層 IC(per-fold 分位點,
   各取 5 分位 median),**兩組皆須**> 各自 null p95 才算 GT2 過。
   RV_trail 分層為第三描述欄不進 gate。
3. **dispersion(GT-D 載體)**:filtered test bars 的 p5–p95(ŷ) /
   p5–p95(y) 跨度比,per fold;std 比為次要描述欄
4. 5-bin 落點分佈、mean_pred、median_pred——描述用

**同源基線表 cosource.tsv(零 fit,stage 0 先量、開跑前登錄)**:
per (label ∈ {τ₊, τ₋, τ_u}, W ∈ {30,60}, fold) 列
Spearman(τ*, 有號 r_W)、(τ*, |r_W|)、(τ*, RV_trail)、(τ₊, τ₋);
**filtered 與 unfiltered 兩母體各列一份**(過濾對同源結構的影響本身
是讀數);外加否決證據行 corr((τ₊−τ₋)/W, r_W) 與 entry score 相關
(descriptive)。**預登記預測**:τ_u 的主同源 = |r_W|(顯著正)、
corr(τ_u, r_W) ≈ 0——與雙通道恰好翻面;W30 幾何全新必看;filtered
母體下 |r_W| 相關預期進一步走高(過濾即以 |r_W| 為門檻)。

**τ 標籤邊際分佈(filtered vs unfiltered,per W)**:直方圖 + p5–p95
入報告——過濾的「壓尖」效果量本身是 §0 先驗 5 歸因的分母。

**Null(per stat-cell 組逐組重校準,18 組)**:label-roll × 20(滾連續
y_train 序列,**標籤與 c-過濾遮罩以同 offset 聯動平移**,保持
標籤-遮罩對應結構),fast-HGB cap 120k,fold 0;
組 = (pv, label, W, loss):v3 3×2×2=12 + v5 3×1×2=6。同批取
|rank_ic| p95、兩組 strat_ic p95(零成本副產品)。GT-D 無需 null
(null 模型輸出近常數,機械讀數配固定門檻)。

**Posctrl 回歸版(新設計,4 fits,fold 0)**:strict 隨機特徵矩陣 +
洩漏列 rank(y)+1.0·ε;組合 (v3,W60,sq)、(v3,W60,abs)、(v3,W30,sq)、
(v5,W60,sq),label 用 τ₊。**雙讀數預登記**:
(i) rank IC ≥ 0.5(≫ null p95)→ probe powered;
(ii) **posctrl dispersion span ratio ≥ 0.5** → 離散度讀數在訊號存在時
打得開,GT-D 的 fail 才可歸因於訊號而非讀數(第五輪缺此 power check)。

## 4. G0 oracle 先行 gate(凍結;per-arm 重構)

零 τ-訓練成本必要條件檢查。進場流 = 3C W0 模型(v3、凍結 HGB、c=10、
entry_h ∈ {30,60})per-fold 重 fit argmax pred(第五輪未持久化 pred 流,
重 fit 8 fits,spec 全同、L-3C05 先驗 bit-identical)。

**G0 按 (通道結構臂 × W) 各自評估,4 組**(dual×{30,60}、single×{30,60}),
每組三臂(numpy):

| 臂 | 出場 |
|----|------|
| FIXED | t_entry + entry_h |
| MARG | dual:t_entry + median(τ*_side, **filtered** train);single:t_entry + median(τ*_u, **filtered** train) |
| ORACLE | dual:t_entry + τ*_side(t_entry)(= 第五輪 oracle,W60 應與前輪 TSV 重合,交叉驗證);single:t_entry + τ*_u(t_entry) |

**判準(錨定 aligned 配對 h30↔W30 / h60↔W60;每組兩配對任一過即算過)**:
- **G0a**:ORACLE rt_net median(4 折)> 0 且全 finite
- **G0b**:per-fold(ORACLE − FIXED)Q1 > 0

**Kill 語意**:某 (arm, W) 組 G0 fail → 該組 GT3 面自動死(上界死),
判詞預登記——G0_single fail =「單通道平倉編碼連 IC=1 上界都無經濟餘量,
side-matching 是第五輪 headroom 的全部來源」(L-TT01 加固素材)。
**四組全 fail → 全案 K0,零 τ 訓練結案**;任一組過 → Stage 1 統計層
照全網格跑(W 比較是註冊問題,§8 Q-A)。G0 通過不構成任何 GO 證據
(L-TT02:oracle = 噪音 selection premium,只可當 kill switch)。

## 5. 網格與預算(凍結)

**v5 縮面沿用第五輪先例**:v5 只跑統計層錨定 W=60(三 label × 雙 loss);
E2 面 v3-only。c 面維持砍除(c=10 唯一,第五輪已證進場密度飽和)。

| 面 | fits |
|----|------|
| Stage 0(G0):entry 3C v3 c10 × h{30,60} × 4 折 | 8 full |
| Stage 0:cosource + G0(4 組 × 3 臂) | 0(numpy) |
| Stage 1 統計 v3:{τ₊,τ₋,τ_u} × W{30,60} × loss{sq,abs} × 4 折 | 48 full |
| Stage 1 統計 v5:{τ₊,τ₋,τ_u} × W60 × loss{sq,abs} × 4 折 | 24 full |
| quantile 診斷:(v3,W60,τ₊) × q{25,75} × fold 0 | 2 full |
| null:18 組 × 20(fast cap 120k) | 360 fast |
| posctrl 回歸版 | 4 fast |
| Stage 1 E2:重用 entry fits + v3 τ̂ 流,numpy 後處理 | 0 |

**stat gate cells = 18**(v3 12 + v5 6);GT3 面見 §6。
預估:82 full × ~85s ≈ 2h + 364 fast ≈ 45–60min + numpy 即時
→ **全程 ~3h**(G0 先行 ~15min,四組全 fail 即 K0 早停)。

## 6. E2 出場語意(凍結)

純出場擇時隔離設計逐字沿用第五輪(flat + pred≠0 開倉、持倉忽略一切訊號、
t_e 歸零次一 bar 可再進、成本 5bps×|Δpos|、r_1 流、窗末強平、
pos[t] 於 [t,t+1) 生效)。

**臂(per aligned 配對)**:FIXED / MARG_dual / MARG_single /
TAU_dual_sq / TAU_dual_abs / TAU_single_sq / TAU_single_abs /
ORACLE_dual / ORACLE_single(共 9 臂)。

- **τ̂ → 出場映射:τ̂_exit = clip(round(ŷ·W), 1, W)**;TAU_dual 為
  side-matched(多倉 ŷ₊、空倉 ŷ₋),TAU_single 多空共用 ŷ_u
  (在 τ_u 定義下語意自洽:「主導行情走完的時點」不分側;其經濟代價已由
  G0_single 的 ORACLE 上界誠實計價)
- **母體錯配(記錄不迴避)**:E2 進場 bar = pred≠0,含真 y=0 的 bar
  (τ 模型在其訓練母體外外插);此為任何條件標籤方案的固有錯配,
  以 per-fold entry precision(pred≠0 ∩ y≠0 / pred≠0)量化入報表(Q-G)
- **GT3 錨定面 = aligned 配對**:(entry_h=30, W=30) 與 (entry_h=60, W=60);
  crossed 配對(h30×W60 / h60×W30)為描述欄不進 gate
- 第五輪 hysteresis E2 與 side-matched ORACLE@W60 自前輪 TSV 引用作
  脈絡對照;本輪 ORACLE_dual@W60 重算值須與其重合(bit-identical 交叉驗證)
- 新欄沿用:n_rt、mean_hold、e2_rt_net

## 7. 預登記 gate 與判定樹(凍結)

**統計(per stat cell)**:
- **GT1**:rank_ic_tau median(4 折)> null p95 且 > 0
- **GT2**:有號 r_W 五分位分層 IC **與** |r_W| 五分位分層 IC 皆
  median(4 折)> 各自 null p95 且 > 0(雙分層並取,較第五輪嚴)
- **GT-D(新設正式 gate,L-TT01 明文要求)**:span ratio
  p5–p95(ŷ)/p5–p95(y) median(4 折)**≥ 0.4**(第五輪 fail 值 0.17 的
  2.4×;推導:TAU−MARG 差異量級近似隨跨度比線性,<0.4 時在 5bps 成本尺度
  不可見)。posctrl 讀數 (ii) 不過 → GT-D 判讀凍結待查,不得直接判 fail

**經濟**:
- **GT3**:TAU 臂 e2_rt_net median(4 折)> 0 且全 finite
  (任一 TAU 臂 × 任一 aligned 配對)

**GO 鏈**:dual 臂 = τ₊ 與 τ₋ 兩 cell(v3、對應 W、同 loss)**皆**過
GT1∧GT2∧GT-D,且對應 TAU_dual GT3 過;single 臂 = τ_u cell 過三統計 gate
且 TAU_single GT3 過。**GO = 任一臂全鏈過。**

**判定樹(與 L-TT01 終局判定的關係,預登記)**:

| 結果 | 判定 | 對 L-TT01 |
|---|---|---|
| G0 四組全 fail | **K0** | **加固**(通道側配=前輪全部 headroom;上界面關閉) |
| 全 stat cells fail GT1∨GT2 | **K1** | **加固**(獨立成分不 survive 回歸重編碼) |
| GT1∧GT2 有過、GT-D 全臂全 loss fail | **K2a** | **加固 + 軸終局二次確認**(收縮與標籤形態/通道無關,條件分佈本身高熵——本輪主先驗) |
| GT-D 有 cell 過、GT3 全死 | **K2b** | **機制精修不推翻**:死因從「期望值收縮」改判「離散度非瓶頸,進場流無 edge/成本結構」(第十次經濟死,根因 A/執行域);軸維持關閉 |
| 任一臂全鏈過 | **GO** | **唯一推翻 L-TT01 軸終局的結果** |

明文:任何 NoGo 分支下「單源 OHLCV 標籤軸關閉」維持,差別只在 closure
機制段措辭。附加機制發現預登記:**若 absolute 開 GT-D 而 squared 不開**
(不論 GT3)→ 記錄「標籤形態在離散度層面確有影響」為獨立 lesson
(L-TT03 候選),不改軸判定。
**結構讀數(記錄不立案)**:TAU vs MARG per-fold Δnet Q1 > 0 而
median ≤ 0 → 記「擇時方向性改善」,沿第五輪降級先例。

## 8. 回答性問題(非 gate)

- **Q-A(用戶指示)**:W=30 vs 60——時點可預測性(GT1)、離散度(GT-D)、
  同源結構(cosource)有無顯著差異?
- **Q-B**:squared vs absolute 的 τ̂ 分佈形狀差異(直方圖入報告)——
  條件中位數是否如理論預期跳變?
- **Q-C**:quantile 診斷:predicted IQR vs 邊際 IQR → 條件分佈高熵的
  直接量測
- **Q-D**:τ_u 的同源翻面預測(|r_W| 主導)驗證結果?
- **Q-E**:ORACLE_single − MARG_single vs ORACLE_dual − MARG_dual:
  side-matching 貢獻的 headroom 分解
- **Q-F**:v5 × τ 回歸有無交互(先驗 L-3C03 = 無,第五次檢驗)
- **Q-G**:c-過濾讀數三件組:coverage(y≠0 佔比)、entry precision
  (E2 母體錯配量化)、filtered vs unfiltered 標籤邊際壓尖效果量
  (§0 先驗 5 歸因的分母)

## 9. 凍結沿用 + 執行紀律

- fold 幾何逐字沿用:v3 HEAD_DROP=5000 / DEV_END=2292228;v5 3660 /
  2290888 / offset 1340 + `load_dev("v5")` 日曆 assert;TRAIN_LEN=460000 /
  PURGE=1440 / TEST_LEN=115000 / STRIDE=570262 / 4 折;frozen test 2022+
  零接觸;v5 = 139 特徵 vintage(2026-07-15)勿重建
- 工具:**新檔** `tools/feature_diagnostics/gbdt_tte_reg_probe.py` +
  `gbdt_tte_reg_gate.py`(import 復用 gbdt_tte_probe / gbdt_3class_probe
  凍結件:load_dev / fold 幾何 / HGB 凍結參數 / E2 引擎;**舊工具零改動**;
  tools/ 在 gitignore 須 `git add -f`)
- smoke 先行:RW 模擬 τ_u 邊際幾何(argmax|dev| 的 null 形狀,新定義必看)
  + τ±/τ_u 標籤與正規化手算 sanity(合成路徑)+ E2 手算對帳 +
  posctrl 雙讀數自檢
- 執行順序:design FROZEN commit → /worktree 實作 + smoke → merge →
  Stage 0(entry 8 fits + cosource + G0)→ G0 判讀 →(條件)Stage 1 →
  gate → report → closure(L-TT03 起編)→ baseline.md / research_tree /
  memory 同步
- npy 不走 SQL;單程序 sequential;commit 分層 design / code / results /
  report;引用數字先查 TSV
- 輸出:`autoresearch/btcusdt_1min_gbdt_tte_reg/{design.md, results_stat.tsv,
  results_econ.tsv, cosource.tsv, reports/, closure.md}`
