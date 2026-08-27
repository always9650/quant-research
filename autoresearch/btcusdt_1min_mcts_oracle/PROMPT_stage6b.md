# Stage 6b — 混合臂重設計（可觀測進場＋κ 路徑潔淨度濾波教 0＋構造化時點容錯）預註冊 spec

**定稿：2026-08-26（設計共識七點＋兩輪後續裁決凍結於記憶
project_stage6_ta_demo_design.md；四個殘項於本對話定案：密度 gate [30, 1200]、
engulf 納入首波、κ 擴充門檻 N=20、G2 對照 W300 主＋W60 次）。本檔於任何執行前
commit（L-S2-04 預註冊紀律）；kill 判準一經寫定不得因讀數回改；儀器修正（bug）
與判準回改嚴格區分（修正記錄入報告 §1）。**

**引用不複製**：G2 儀器協定與 G3 判準沿
[PROMPT_stage6_ta_demo.md](./PROMPT_stage6_ta_demo.md)（下稱 S6 spec）§4＋§8
逐字；本檔僅寫差異與新構造。

---

## §0 承接與定位

- **承接**：S6 G0' Track A 8/8 可執行 base 臂全滅＋Track B 0/36（L-S6-01）；
  G2' MI 期望反轉族分裂（donch_N20 mi_nat 0.347 超 oracle gate、zz 0.144；
  K 線族深負）＋配對鑑別四配置全可分＝教 0 有統計基礎（L-S6-02）。
  G3 裁決（2026-08-26）：不採三選項原案，**把 G3 通道 B（否決壞觸發）升級為
  標籤層構造**——可觀測進場、未來驗證分好/壞觸發、壞觸發積極教 0。
- **範圍（凍結）**：重建 demo 標籤 → G0 → G1 → G2 → **⛔STOP**。
  G1→G2 之間無中途裁決（G2 臂集規則預註冊於 §5）；G2 報告落盤即 STOP。
  **G3 判準 = S6 spec §4 G3 節凍結原文（引用不複製），本輪始終未啟動。**
- **定位聲明（L-LR01 碰撞沿用）**：demo＝行為先驗定位聲明，不宣稱監督可預測。
  教材臂全臂未來驗證（`future_gate=true`）不可入執行路徑；**B 非可執行報酬
  宣稱**——RL 實得＝B 已是極限（L-XO01/L-AA01 ~50× 落差）。
- **⚠κ 語意斷開聲明**：本檔 κ＝路徑潔淨度/風報比門檻（MAE ≤ κ·R ⟺
  賺賠比 ≥ 1/κ），**非** S6 之 κ·B 成本容忍。儀器欄名/臂名全面斷開：
  臂名前綴 `s6b_`、κ tag 用 `c##`（c=cleanliness，如 c40=0.40），
  不得與 S6 `k###` 系欄位混報。

## §1 臂宇宙

### 進場源（4，雙軌）

| src | 定義 | 屬性 |
|---|---|---|
| `donch` | A_donch_N20_15min canonical entries（S6 掃描器 `card_scan` 之 (TF bar, 方向) 事件列，次 1min bar 執行）| 可觀測；G2' mi_nat 0.347 首選 |
| `zz` | A_zz_kz3_15min canonical entries | 可觀測；mi_nat 0.144 次選 |
| `engulf` | A_kline_engulf_15min canonical entries | 可觀測；**obs 缺口對照**（G2' MI_LB 深負＝觸發不可由 1min v5 重建；用戶裁決納入，檢驗「觸發不可重建時教 0 是否仍可學」）|
| `demo` | S5 base 標籤（`s5_labels_*` 之 {he,mfe}_W{60\|20}_n{2,3,5}）貪婪段：進場＝段首、方向＝段向 | **future-defined 標註**（S5-demo 錨對照臂）|

規則源 entries 沿各卡 canonical 語義（含頻率座標與 S6 普查/G0' 一致：
donch 2.67、zz 2.33、engulf 1.52 /day）；不改寫規則以增觸發。

### 出場族（2）× (Δ,W)（凍結 2）× n × κ

- **he**：exit e = s + W（決策格時間出場）；R = v·(S[e] − S[s])。
- **mfe**：exit e = 窗 (s, s+W] 內 v·D 極值首現格；R = 該極值幅度；
  **`future_exit=true`**（教材紅線沿 S6 §6）。
- **(Δ,W) 凍結**：`d1W60`（Δ=1，W=60 bars=60min）、`d15W300`（Δ=15，
  W=20 blocks=300min，=S5 座標 d15W20）。**不做 S5 四交叉。**
- n ∈ {2, 3, 5}（n=2 重納）；B = n × c_rt，c_rt = 14 bp（成對計費沿
  `replay_1x`，7 bp/leg）。
- κ 主格點 {0.3, 0.4, 0.5}（⟺ 賺賠比 ≥ 3.3 / 2.5 / 2）；條件式擴充
  {0.4, 0.5, 0.6, 0.7}（觸發條件見 §4）。

**教材臂 = 4 src × 2 exit × 2 (Δ,W) × 3 n × 3 κ = 144。**
臂名 `s6b_{src}_{exit}_{d1W60|d15W300}_n{n}_c{30|40|50}`
（例 `s6b_donch_he_d1W60_n3_c40`）。

### 標籤編碼（int8）

| 值 | 語意 | 重放 | G3（未啟動）教材語意 |
|---|---|---|---|
| ±1 | 好觸發方向段 | ±1 | 教方向，bc_weight 全額 |
| 0 | 背景觀望 | 0 | 教 0，S5 §8 降權公式 |
| **3** | **active-0（壞觸發積極教 0）** | 0 | **教 0，bc_weight 全額**（G2' Part C AUC 0.69–0.80 統計基礎）|

（無 masked=2 語意——與 S6 Track B 斷開。）

### 可執行參考變體（成本閘 (a)；報告層，非 gate 對象）

`s6b_x_{src}_{d1W60|d15W300}_n{n}`＝3 規則源 × 2 (Δ,W) × 3 n = **18 個**：
觸發 bar 過可觀測 ATR 閘（§2 條件①-(a)）→ 進場 d 持 W 決策格出場，貪婪無重疊，
`replay_1x` costed replay。**用途＝G3 capture 分母預備與「ATR 閘是否救回規則」
讀數；無 kill**（L-S6-01 已判規則 base 負，此處負值為預期）。demo 源無
可觀測觸發，無 (a) 變體。

## §2 標籤構造（三條解耦條件；S6 複合不等式 n(1−2κ)>1 廢除）

**座標**：宇宙 gap-zeroed r 之 additive 前綴和 S（與 `replay_1x` 同會計）；
d15 = `block_reduce` 段首對齊（沿 S5），前綴和 Sg。規則源觸發 1min 執行 bar
e0 = cidx[k]+1；d15 座標 snap 至 e0 之後（含）首個 block 邊界
kb = ceil(e0/15)（保守延後 ≤14min，不早於 e0）。

對每個觸發（進場格 s、方向 v）依序驗三條件：

1. **① 成本（未來驗證，成本閘 (b)）**：R ≥ B = n×c_rt。R 依出場族定義（§1）；
   規則臂方向錯（R<0）亦落此。demo 源 R ≥ B 由 S5 構造保證恆成立。
2. **② 潔淨度**：MAE = max(0, −min_{u∈(s,e]} v·(S[u] − S[s])) ≤ **κ × R**
   （自進場錨之最大逆行；⟺ 賺賠比 ≥ 1/κ）。
3. **③ 持單下限**：e − s ≥ **L_min = 2×j_max+1 = 9 決策格**（d1=9 bars、
   d15=9 blocks；j_max=4 見 §4）。he 段長恆 = W（60/20 格）不 bind；
   mfe 短段違反（`n_short` 獨立計數）。

**裁定**：三條全過 → span [s, e) 標 v（好觸發）；任一違反 → **span 標 3
（active-0，壞觸發積極教 0）**——he 族 span = [s, s+W)；mfe 族壞觸發
（含出場未定義者）span = [s, s+W)。

**貪婪無重疊**：觸發依時序處理，落於已 claim span 內之觸發跳過（好/壞觸發
同一規則，避免選擇偏差）；尾端 s + W > n 之觸發丟棄不標。

**成本閘 (a) 可觀測（僅可執行參考變體）**：觸發 TF bar k 之 15min Wilder
ATR(20) 投影預期波幅 `ATR15[k]/C[k] × √(W_min/15) ≥ n×c_rt`
（backward-only，W_min ∈ {60, 300}）。教材臂不用 (a)。

**構造 assert（違反＝實作 bug 停工修復，非 kill）**：物化後每 ±1 段重驗
R ≥ B − 1e-9、MAE ≤ κR + 1e-12、len ≥ L_min；d1/d15 標籤 ts 與宇宙/block
grid 對齊 assert；`net(t±0) > 0`（由 R≥B > c_rt 保證）。

## §3 G0 — 構造檢查＋密度 gate（教材臂真 gate）

- **構造 assert 全過**（§2）。
- **K-6b-D（密度 kill，預註冊；2026-08-26 用戶定案）**：
  **密度 = pooled valid ±1 教材段數之 4-fold 平均（段/fold；active-0 不計）**，
  ∉ **[30, 1200]** → 臂關閉。下限 30 = BC 教材最低量；上限 1200 =
  L-S5-03 觸零帶（~510 段/fold）× 2.35（κ×R 寬容忍下給 demo 錨臂空間）。
- **報告層（非 kill）**：active-0 密度（教 0 樣本量，同座標計算）、
  n_short、壞觸發占比（per 違反條件分解 ①/②/③）、coverage、段長分佈、
  好/壞觸發比 per src、多空分解；18 個可執行參考變體 net0/gross/legs/多空
  （G3 capture 分母預備）。

## §4 G1 — 構造化時點容錯（真 gate；kill 凍結＝全深度規則）

**量測**：教材路徑（3→0 後）整體平移 ±j 決策格，j ∈ {1, 2, 3, 4}
（j_max=4，與 L_min=9 配對）；`replay_1x` pooled valid net(t±j)。
研究問題＝BC 可學性（標籤時點誤差韌性），非執行延遲。

**臂級 kill（凍結，全深度）**：**pooled valid net(t±j) > 0 須於全部
j ∈ {1..4} 成立，任一深度 ≤ 0 → 臂關閉。**

- **demo 錨臂**：每深度取 ±j 最壞側 `min(net(+j), net(−j))` 判定。
- **規則臂（donch/zz/engulf 源）**：kill 只掛 **+j**（延遲側）；
  **−j（提前側）入報告層＝G3 通道 A 離線量尺**（RL「提前」增量的天花板讀數）。

**報告層**：retention 曲線全深度 net(±j)/net(0)；**wall-clock 換算欄雙報**
（d1：j=1..4 ⟺ 1–4 min；d15 ⟺ 15–60 min）；另報 wall-clock
{15, 30, 60} min 整體平移（d1 = 15/30/60 bars；非 kill）供與 S5/S6 讀數
同座標比較。

**紅線豁免聲明（凍結）**：標籤擾動量測之 −j **不屬** lookahead 違規——
量測空間非規則/特徵空間；zero-lookahead 紅線（L-S3-01）照常約束規則訊號
與特徵計算。

**κ 條件式擴充（已預裁決；門檻 2026-08-26 定案 N=20）**：G1 存活教材臂
**< 20** → 全 cell 以 κ ∈ {0.4, 0.5, 0.6, 0.7} 重物化（新增 c60/c70）→
擴充臂重跑 G0＋G1（同 kill 判準，不回改）；報告分列首波/擴充波。

## §5 G2 — MI＋等量配對＋配對鑑別（儀器/協定沿 S6 spec §4＋§8 逐字；無臂級 kill）

**臂集規則（預註冊；本輪 G1→G2 無中途裁決）**：G0∩G1 存活臂中每
(src × exit × ΔW) cell 取代表 1 臂——(n=3, κ=0.4) 優先，缺格時取最近格點
（主序 |n−3|、次序 |κ−0.4|、再 tie 取 n 小者）→ ≤16 臂；另加
**κ-sweep 讀數**：donch × he × d1W60 cell 全存活 κ 格點（κ 格點間比較配
等量下採樣，沿 S6 §8 κ 控制）。存活 = 0 → G2 縮減為方法學代表集
（每 cell 密度帶內 pooled valid net0 最高臂各 1，標 `methodology_only`）
照跑後 STOP。

- **Part A — MI probe**：沿 `s5_g2_mi_probe`/`s6_g2_mi_probe` 協定逐字
  （HGB `GBDT_KW` seed 0、train fit / valid 評、MI_LB mi_nat/mi_bal 雙權重
  各配 20-offset circular-roll null、one-vs-rest AUC、balanced accuracy、
  交集統計 hit/capture/shift-null——demo=臂自身 target、capture 對臂自身
  replay）。**標籤取教材語意三類（3→0 collapse）**。obs：d1 = 1min v5
  139 特徵、d15 = 15min v5 cache（S5 G2 對齊協定）；ts join 覆蓋
  assert > 0.98。
- **Part B — 等量下採樣配對（可定位性 Δ 主測）**：**主對照
  he_d1W300_n3（全代表臂）；次對照 he_d1W60_n3（掛 d1W60 臂）**
  （2026-08-26 定案）。per (pair × fold × split) 各類
  n_c = min(count_A(c), count_ref(c)) deterministic 下採樣（seed 系列沿
  §8，保持時間序）、兩臂各自重 fit、讀數 = Δmi_nat = 6b臂 − ref 逐 fold。
- **Part C — 配對鑑別 probe（6b 自身基底；教 0 可學性直測）**：樣本＝
  好觸發（±1）vs 壞觸發（active-0）每觸發一列；取樣點＝**進場格**
  （決策點；d1 = exec bar、d15 = 進場 block）之 v5 特徵＋方向欄
  （＝觸發方向；規則臂可觀測、demo 臂兩類同源自 base scan 無差異洩漏，
  沿 L-S6-02 回收紀律）；GBDT 二分類 train 段 fit → valid AUC；
  null = label-shuffled 20 draws p95。**裁決規則沿 S6 spec §4 凍結原文：
  AUC > null p95 於 ≥3/4 folds → 可分 → G3 教材可積極教 0。**
  per 代表臂執行。
- **L-S6-02 方法學紀律照用**：circular-roll null 對長 run 標籤失鑑別力
  （量級比較才有意義）、capture 負/負＝正比值禁經濟解讀、MI_LB 深負＝
  校準崩壞非「負資訊」。
- 執行順序：smoke（stride 20）先行全過 → 全量 nohup 離線（預估 ~4–7h）。

**⛔ G2 報告落盤後 STOP——G3 是否啟動、以何臂啟動，待用戶裁決。**

## §6 P-S6b 預測預登記（執行前寫死）

- **P-S6b-1（G1 存活面）**：d1 教材臂（±4 grid = ±4min 淺容錯）存活率
  >80%；d15 臂（±60min）存活集中 he 族；κ 擴充不觸發（存活 ≥ 20）。
- **P-S6b-2（密度側翻轉）**：κ×R 容忍遠寬於 S6 κ·B → S6 Track B「太疏」
  死因不復現；demo 錨 d1W60 臂至少 1 臂密度 > 1200 上限出局（回「太密」側）；
  規則臂密度全落帶內（觸發頻率 1.5–2.7/day 錨定）。
- **P-S6b-3（MI 分層）**：donch/zz 教材臂 mi_nat ∈ (0.065, 0.35)——
  低於同 entry 之 S6 base 讀數（未來驗證濾波稀釋可重建性）、高於 S5
  純未來定義水位；engulf 教材臂 MI_LB 深負沿 G2'（obs 缺口不因標籤層改變）；
  demo 錨臂 ≈ S5 水位 ≪ 0.3。全臂不宣稱監督可預測。
- **P-S6b-4（Part B Δ）**：donch/zz 教材臂 vs he_d1W300_n3 Δmi_nat > 0 於
  ≥3/4 folds；engulf 與 demo 錨臂 Δ ≤ 0。
- **P-S6b-5（Part C 雙臂對照）**：donch 基底好/壞觸發可分（≥3/4 folds）；
  engulf 基底**不可分**——「教 0 可學性需觸發可重建」假說的預註冊對照；
  κ 越鬆（c50）可分性越弱；vol-regime caveat 沿 G2' 預先揭露。

## §7 紅線與紀律

- **zero-lookahead（L-S3-01）**：規則訊號與特徵禁未來 pivot／禁重繪；
  smoke 必含**截斷不變性**（規則 entries 於 ≥3 隨機截點逐位一致）＋
  標籤獨立重算抽查（隨機段重驗 R/MAE/len）。−j 量測豁免聲明見 §4。
- **frozen test**：ts ≥ 2022-01-01 不讀（全階段硬性 clamp）。
- **教材紅線**：教材臂全臂 `future_gate=true`；mfe 臂另 `future_exit=true`；
  不可入執行路徑、不得作執行宣稱；B 非可執行報酬宣稱。
- **欄名/臂名斷開**：`s6b_` 前綴、κ tag `c##`；不與 S6 `k###` 混報。
- **無訓練階段**：全離線；禁並行訓練紀律無涉但沿用（單進程 nohup）。
- commit 分層（spec / code / report 拆開）；程式碼變更走 worktree、
  不觸訓練路徑；kill 判準寫定不回改。

## §8 資料、工具與產出

- **資料**：宇宙 = `oracle_signals/BTCUSDT_1min_D60_{train,valid}.parquet`
  （dev < 2022-01-01）；fold = `wf_folds.json`（F1–F4）；OHLC =
  `Datas/BTCUSDT_1min_raw.npy`（S6 spec §0 join 協定）；S5 標籤 =
  `Datas/s5_labels_{fold}_{split}_d{1,15}.parquet`（demo 錨基底＋G2 對照）；
  obs = 1min v5 / 15min v5 cache。
- **新工具（`tools/mcts_oracle/`）**：`s6b_labels.py`（144 教材臂＋18
  可執行參考變體物化；規則 entries 復用 `s6_ta_scanner` 之
  `card_scan`/`tf_resample`/`wilder_atr`/`load_ohlc_aligned`）、
  `s6b_g01_replay.py`（G0/G1 裁決儀，複用 `replay_1x`）、
  `s6b_g2_mi_probe.py`（沿 `s6_g2_mi_probe` 改基底）、
  `test_s6b_smoke.py`（含截斷不變性）。
- **產出**：`Datas/s6b_labels_{fold}_{split}_d{1,15}.parquet`、
  `Datas/s6b_exec_{fold}_{split}.parquet`、`reports/stage6b_g0g1.md`、
  `stage6b_g0g1.tsv`、`stage6b_g1_shift.tsv`、`stage6b_verdicts.tsv`、
  `stage6b_survivors.json`、`stage6b_g2_mi.md`、`stage6b_g2_mi.tsv`、
  `stage6b_g2_pairtest.tsv`、`stage6b_g2_pairdisc.tsv`；
  research_tree.md 節點＋baseline.md lesson 索引＋記憶檔狀態同步更新。

---

## §9 G3 執行 addendum（2026-08-27，用戶裁決啟動；本節於任何訓練前 commit）

**裁決紀錄**：用戶 2026-08-27 裁決——(a) 18 demo d1W60 臂特許跳過 K-6b-D
上限（G2 補跑已完成，報告 §8 addendum，結論不變）；(b) G3 啟動，臂集採
**4 臂最小集**（假設載體制，非 cell 完備制）；(c) timesteps 不壓縮、維持
3M；(d) 新增 **BC 退火段 vs 弱錨段相位比較**報告層讀數（用戶假設預登記於
P-6bG3-4）；(e) 擴臂條件寫死於 §9.5。

### §9.1 臂集（預註冊排序鍵；執行序即下表序）

| # | 臂 | 假設載體 | 選臂鍵（既有離線讀數） |
|---|---|---|---|
| 1 | `s6b_donch_he_d1W60_n3_c40` | 通道 A（提前）主載體 | r_m4=1.07>1；G2 hit 4/4 超 null；G2' 系 mi 0.347 pedigree |
| 2 | `s6b_zz_he_d1W60_n3_c40` | 通道 A 次載體 | r_m4=1.08>1；hit 4/4 |
| 3 | `s6b_engulf_he_d1W60_n3_c40` | 通道 B（否決）唯一弱可分規則載體 | Part C 3/4、AUC 0.593；r_m4=0.97（無提前空間對照） |
| 4 | `s6b_demo_he_d1W60_n3_c40` | S5 錨對照（特許臂） | 對照職責=連續性，故取 he 非 Part C 最高之 mfe（避免揀好看讀數之選擇偏差）；密度 1897.5 落 L-S5-03 破產帶 |

全臂 he 族（無 mfe → future_exit 紅線本輪不涉入場路徑爭議）；(Δ,W)=d1W60
（現行 1min env，d15W300 遞延——工程投資跟讀數走）；F3 seed 42 先行，
過 gate 才 F4＋seed 複製（S6 spec §4 凍結配方沿用）。

### §9.2 判準（S6 spec §4 G3 凍結原文，引用不複製）＋絕對 net 重述紀律

- 主判準 capture>1 嚴格版＋A/B 通道歸因＋教 0 vs 遮罩消融＋position 消融
  ＋L-S2-04 三件套＋集中度<50%，全套沿 S6 spec §4 凍結原文。
- **絕對 net 重述（L-S6-02 紀律，前置聲明）**：規則臂 capture 分母（規則
  base costed replay）為負（G0' 8/8＋6b exec 變體 18/18），capture 比值
  負/負禁經濟解讀——**經濟裁決一律以絕對量陳述：RL pooled valid net>0
  且 > 規則 base net 且超 circular-shift null p95**。demo 錨臂無規則
  base，分母改用 S5 G3 同構讀數（AL/TSMOM 對照沿 S6 spec §4 第二對照組）。
- 消融與歸因儀器於 gate 讀數後依序執行（先 gate 後歸因；全負則歸因僅作
  報告層描述）。通道 A 歸因=進場延遲分佈 vs 觸發表 `s6b_trigs_*`（負質量
  =提前）；通道 B 歸因=RL 跳過觸發之規則重放符號。儀器沿 `s5_g3_intersect`
  轉接（gate 全負時轉接可簡化為描述統計，不另立 kill）。

### §9.3 demo 物化（`s6b_make_demo.py`；4 值標籤 → bc_weight）

- 映射沿 `s5_make_demo` 逐字（bar_close backward lookup、cover>0.99、
  類分佈 assert），標籤源改 `Datas/s6b_labels_{fold}_train_d1.parquet`
  欄 `{src}_{exit}_n{n}_c{k}`。
- **demo_action**：{−1,0,+1,3} 之 3→0 collapse 後 +1 → {0,1,2}。
- **bc_weight（§1 標籤編碼表的公式化）**：t∈{−1,+1,3} → w=1（教材全額；
  active-0 積極教 0）；t=0 → S5 §8 降權公式，其中教材質量計數
  n_teach = |{±1,3}|（取代 S5 之 n_dir；轉折鄰域 ±2 bar w=1 沿用）。
- σ̂ 欄 schema 相容填 0/1（G3 shaping off 不讀，沿 S5）。
- 輸出 `Datas/s6b_demo_{fold}_{armcol}_d1.parquet`（欄同 s5_demo）。

### §9.4 相位比較讀數（報告層，非 kill；用戶假設 2026-08-27 預登記）

- ckpt 帶（18 顆/3M）按 λ_BC 時程切兩相：**退火段** ck≤1,474,560
  （λ_BC 1.0→0.1 進行中）vs **弱錨段** ck>1.5M（λ_BC=0.1 恆值——
  非零 BC，「純 RL」措辭不精確，記為弱錨段）。
- 讀數：per 相 best/median pooled valid net、best-on-valid ckpt 落點相位、
  demo 一致率三點（mid/tail/final 沿 S5）。
- **P-6bG3-4（用戶假設）**：弱錨段收益不優於退火段（reward 幾何死板，
  BC 錨撤除後行為劣化）；佐證先例 L-S2-05（best-on-valid 反前移退火
  早段）。若反轉（弱錨段顯著更優）＝RL 增量正讀數，升級通道歸因檢查。

### §9.5 擴臂條件（寫死）與收口形狀

- 任一臂過 econ gate → 該臂 F4＋seed 複製＋同 cell 鄰格（n/κ）擴臂；
  屆時臂數上兩位數才引入 Screen(1.5M)/Full(3M) 分層漏斗（Screen 只作
  排序淘汰不作宣稱）。
- 4 臂全負 → **假設層完備性論證收口**：通道 A 最強載體負 → donch/zz he
  36 臂族預測同負；通道 B 唯一弱可分載體負 → 12 不可分臂預測同負；
  demo 錨負（密度帶預測破產）→ S5 連續性收口。d15W300/15min env 擴充
  永久遞延。
- 後續放寬條件增臂（用戶保留選項）：須新 addendum 預註冊排序鍵後執行。

### §9.6 P-6bG3 預測預登記（訓練前寫死）

- **P-6bG3-1**：4/4 臂 econ gate 不過（G2 統計層四面圍死之先驗）；demo
  臂終態落破產帶（密度 1897.5 > L-S5-03 he_d1W60 1058 破產實測點）。
- **P-6bG3-2**：克隆率 ≥90%（S4/S5 98–99% 前例）——「教得會」不是問題。
- **P-6bG3-3**：通道 A 若有非零增量，呈現為進場延遲分佈負質量，量級
  ≤ r_m4 幅度（6–8%），不足以翻正規則 base 負值。
- **P-6bG3-4**：見 §9.4（弱錨段不優於退火段）。
- **P-6bG3-5**：engulf 臂 RL 否決集合與壞觸發集合重疊 ≈ 隨機水位
  （AUC 0.593 弱可分不足變現為行為層否決）。

### §9.7 紅線沿用

frozen test（ts≥2022-01-01 不讀）；禁並行訓練（4 臂 sequential）；
教材紅線（future_gate=true 不入執行路徑、B 非可執行報酬宣稱）；demo 臂
future-defined 進場——通道 B 命題不適用聲明沿報告 §8；commit 分層
（spec／code／report 拆開）；程式碼走 worktree。
