# design.md — BTCUSDT 1MIN 極值時點預測（time-to-extremum, τ）× 特徵集 probe（gbdt 系列第五輪）

**狀態：FROZEN（2026-07-16，開跑前凍結；τ 定義、bins、gate、fold 幾何、超參數、E2 出場語意不可事後修改）**

> **記名修訂 A1（2026-07-16，Stage 0 之後、Stage 1 任何 τ fit 之前）**：
> 預登記的 stage-0 同源基線（§3 第 4 項，其明文用途即「供 GT2 詮釋」）實測
> corr(τ*₊, r_W) = **+0.70** 而 corr(τ*₊, |r_W|) ≈ 0——τ 的同源通道是
> **方向**（窗內漲→峰靠後）而非幅度。原凍結 GT2 以 |r_W| 分層擋不住方向
> proxy（τ̂ 可由方向 score 白拿 IC ≈ 0.7 × 方向IC，即 L-AL01 型重推導）。
> 修訂：**GT2 分層變數改為有號 r_W 五分位**（同時控方向與幅度 proxy，
> 更嚴），|r_W| 分層版降為次要描述欄（strat_ic_abs，帶自己的 null p95）。
> 本修訂只依 label 端統計（零模型 fit），無 peeking；gate 方向為收緊。

## 0. 目的與先驗預測

第四輪（actionlabel）以 score_ic_full 逐折同值鐵證證明：「出場與否」的類別資訊
= 進場資訊（同一 r_h）在更低門檻的重推導（L-AL01），r_h 單源的類別工程窮盡。
本輪改攻 **出場時點**：τ* = 未來窗 W 內 close 極值出現的位置，是路徑泛函
（path functional）而非端點泛函，與 r_h 門檻化非同構——L-AL01 未覆蓋的最後
一塊標籤資訊面。

**先驗預測（要被證偽的）**：

1. τ* 主要由波動幅度驅動（τ* 與 |r_W| / trailing RV 高相關），路徑時點的
   「獨立可預測成分」≈ 0——root cause A 下 τ̂ 的 rank IC 落 null 帶，或
   GT2（幅度分層 IC）死
2. G0 oracle 上界大概率為正（在窗內 W 個 noisy close 上取極值 = 對噪音做
   selection，E[max] ~ σ√(2W/π) 天然為正，**與可預測性無關**）——故 G0 只是
   必要條件 kill switch，經濟判準永遠是 τ̂-E2（GT3），不是 oracle-E2
3. 經濟層九連敗先驗；統計層若有 cell 過而 GT3 死 = 第 N 次「統計活經濟死」

## 1. τ 標籤定義（議定項 #1，凍結）

**選定：無條件雙通道**（非條件於 y）。對每個 bar t（t+W 在 dev 內）：

- **τ*₊(t) = argmin { k : C[t+k] = max_{1≤j≤W} C[t+j] }**（多頭側：未來窗內
  最高 close 的最早位置）
- **τ*₋(t) = argmin { k : C[t+k] = min_{1≤j≤W} C[t+j] }**（空頭側）

理由：(a) 條件於 y 的版本在執行時錯配——出場時點該條件於「持有的倉位」
（來自 pred）而非真 y；(b) 無條件通道對所有 bar 有定義，無 flat-bar 選樣
偏誤，樣本最大化；(c) **τ 標籤與 c 完全解耦**（無門檻參與），c 軸退出統計
層網格（重大瘦身，見 §5）；(d) E2 消費直接：多倉用 τ̂₊、空倉用 τ̂₋。
ties（極值出現多次）取最早（argmax/argmin 預設語意）。

**W ∈ {60, 240}，錨定 W=60**。W=240 只跑 v3 統計層（回答「更長窗時點是否
更可預測」）；E2 面只用 W=60（若 W=240 統計 gate 過才預登記延伸）。兩者皆
≤ PURGE=1440，fold 幾何零改動；標籤永不跨 dev_end（尾端 t+W 超界 → NaN，
沿用 finite-mask 慣例）。極值以 **close** 定義（非 High/Low），與四輪 r_h
的 close-to-close 會計一致。

## 2. τ 標籤形態與模型（議定項 #2，凍結）

**5-bin 序數分類**（非回歸；L-3C01 離散 robust label 勝連續回歸的先驗 +
K 類 posctrl/null 骨架直接重用 + 右截斷有自然表達）。回歸臂剔除。

隨機漫步下 argmax 位置服從反正弦律（U 型、兩端重），bins 依此取近平衡：

| bin | W=60 | W=240 | 語意 |
|-----|------|-------|------|
| 0 | 1–2 | 1–8 | 立即極值（進場即峰） |
| 1 | 3–12 | 9–48 | 早段 |
| 2 | 13–36 | 49–144 | 中段 |
| 3 | 37–58 | 145–232 | 晚段 |
| 4 | 59–60 | 233–240 | **窗端 = right-censored**（真極值大概率在 W 外） |

（反正弦律下五 bin 質量約 0.12/0.18/0.27/0.32/0.12；實際分佈入報告。）

**序數 score：τ̂_score = Σ_k p_k · m_k**，bin 中點 m = (1.5, 7.5, 24.5,
47.5, 59.5)（W=60）/ (4.5, 28.5, 96.5, 188.5, 236.5)（W=240）。E2 消費：
**τ̂ = clip(round(τ̂_score), 1, W)**（期望值型，對 U 型邊際比 argmax-bin
穩健）。模型 = HGB classifier 凍結超參數同四輪（max_depth=4, max_iter=400,
lr=0.03, l2=5.0, min_samples_leaf=40, seed=42），W0 自然分佈 only（L-3C02/05）。

## 3. 評估指標、null 與資訊同源檢查（議定項 #3，凍結）

**主判準全部 rank-based（L-AL02 教訓前置入設計）**；MI 類讀數降為次要，
且解讀前必查 null 帶符號，遇負帶只作描述不進 gate。

每 cell（= channel × W × pv，fold 為重複）：

1. **rank_ic_tau（主）**= Spearman(τ̂_score, τ*)，全 valid test bars
2. **strat_ic（同源控制，主）**：test bars 依 |r_W|（r_W = ln(C[t+W]/C[t])）
   分五分位（per-fold 分位點），各分位內 IC，取 5 分位 median。若 τ̂ 只是
   幅度/波動代理，控制 |r_W| 後 IC 塌陷至 null
3. mi_lb（5 類 H(y)−CE）、macro-AUC（OvR）、per-bin 邊際、censor_frac
   （bin 4 佔比）——描述用
4. **同源基線表（零 fit，stage 0 先量）**：per fold test 段
   Spearman(τ*₊, |r_W|)、(τ*₊, r_W)、(τ*₊, RV_trail)（trailing W-bar r_1
   std，僅用過去資料）、(τ*₊, τ*₋)。開跑前登錄，供 GT2 詮釋

**Null（per (pv, channel, W) 逐組重校準，6 組）**：label-roll × 20（滾
5-bin τ_train，保邊際），fast-HGB cap 120k，fold 0。同批 null fits 同時取
|rank_ic_tau| p95、strat_ic p95、mi p95（零成本副產品）。
**Posctrl**：隨機特徵 5-quantile 洩漏（`posctrl_mi(n_classes=5)` 既有路徑，
--posctrl-strict），期望收回 ≈ ln5 ≈ 1.609；(v3,W60)/(v3,W240)/(v5,W60)
× fold 0 各一。

## 4. G0 oracle 先行 gate（議定項 #4，凍結）

**零 τ-訓練成本的必要條件檢查，G0 不過 → 全案終局（K0）。**
MCTS oracle 教訓的正確姿勢：oracle 只做離線上界，V*/oracle 量絕不餵訓練。

進場流 = 3C W0 模型（v3、凍結 HGB、c=10、entry_h ∈ {30,60}）per-fold 重
fit 的 argmax pred（前輪 TSV 無 pred 流，必須重 fit；spec 與 round-1 全同，
8 fits）。G0 三臂（同一進場邏輯，只差出場）：

| 臂 | 出場 |
|----|------|
| FIXED | t_entry + entry_h（四輪 argmax 會計的倉位化對照） |
| MARG | t_entry + median(τ*_side, train 段)（無資訊的「該尺度任意出場」對照） |
| ORACLE | t_entry + τ*_side(t_entry)（**刻意洩漏**，上界） |

**G0 判準（錨定 c=10、W=60；h∈{30,60} 任一組通過即算過）**：
- **G0a**：ORACLE e2_net median（4 折）> 0 且全 finite
- **G0b**：per-fold（ORACLE − FIXED）Q1 > 0（oracle 擇時確有 headroom）

G0 全 fail → 完美擇時出場都救不了進場流的經濟 → 出場時點軸經濟上界死，
直接結案（K0），τ 模型零訓練。G0 過 → 進 Stage 1，**但 G0 通過不構成任何
GO 證據**（先驗 #2：oracle 含噪音 selection premium，τ̂ 拿不到）。

## 5. 網格（議定項 #5，凍結；相對任務草稿大幅砍面）

**砍 c 面**：τ 標籤與 c 無關（§1），c 只透過進場流密度影響 E2 →
**c ∈ {5,7,15,20} 全剔、3C backfill（c=15/20）全免**（round-1 實測 h30/60
c=10 argmax 幾乎每 bar 非 0，n_trades ≈ 82k–115k / 115k bars，進場密度已飽
和，加 c 值只是重複測進場軸——那是前四輪的軸）。錨定 c=10 唯一。
**v5 縮面**（L-3C03/04 先驗）：v5 只跑統計層錨定 (W=60) 兩通道；E2 面
v3-only。**h 與 W 解耦確認**：entry_h ∈ {30,60} 只屬 E2 進場流；τ 的 W
獨立取 {60,240}。

| 面 | fits |
|----|------|
| Stage 0（G0）：entry 3C v3 c10 × h{30,60} × 4 折 | 8 |
| Stage 1 統計：τ± × {(v3,W60),(v3,W240),(v5,W60)} × 4 折 | 24 |
| Stage 1 E2：重用 stage 0 entry fits + (v3,W60) τ fits，TAU 臂 numpy 後處理 | 0 |
| null 6 組 × 20（fast）+ posctrl 3 | ~123 fast |

**gate cells = 6**（statistical：channel × {(v3,W60),(v3,W240),(v5,W60)}）
+ **E2 face = entry_h{30,60} × 臂{FIXED,MARG,TAU,ORACLE}**（TAU 為 G3 載體）。
預估 32 full fits × ~85s ≈ 45min + null/posctrl ≈ 15min + E2 numpy ≈ 即時
→ **全程 ~1.2h**（G0 先行 ~15min）。

## 6. E2 出場語意（議定項 #6，凍結）

**純出場擇時隔離設計**——四臂只差出場時點,持倉期間一切訊號忽略：

- flat 且 pred ≠ 0 → 開倉（方向 = sign(pred)，|pos|=1，無槓桿）
- 持倉中：**忽略所有進出訊號**（不翻倉、不加碼、pred=0 無 hysteresis 語意），
  直到排定出場 bar t_e = t_entry + τ_arm；τ_arm 依臂 = entry_h / median /
  τ̂ / τ*。理由：允許翻倉會讓稠密 pred 流支配出場,τ 軸讀數被稀釋;隔離後
  臂間差異=純出場擇時
- t_e 到 → 歸零；**最早次一 bar** 可再進場（pred≠0 即進）
- 窗末強平照舊；成本 5bps × |Δpos| 照舊；P&L 走 r_1 流照舊
- pos[t] 於 [t, t+1) 生效（沿用 pos·r_1 慣例）→ t_e 歸零 = 以 C[t_e] 出場
  = ORACLE 臂恰在極值 bar close 出場 ✓
- TAU 臂：entry bar t 的 τ̂ 由對應方向通道模型在 t 的特徵算出（零洩漏）；
  ORACLE 臂刻意洩漏（上界）；新欄 n_rt、mean_hold、e2_rt_net
- 3C hysteresis E2（永不出場、翻倉驅動）自 round-1 TSV 讀作第三對照，不重跑

## 7. 預登記 gate

**統計（per gate cell，6 cells）**：
- **GT1（τ 可預測性）**：rank_ic_tau median（4 折）> ic_null_p95 且 > 0
- **GT2（獨立成分，本輪假說主判準）**：strat_ic median（4 折）>
  strat_null_p95 且 > 0——殺「τ = 幅度/波動代理」
**經濟**：
- **GT3**：TAU 臂 e2_net median（4 折）> 0 且全 finite（entry_h 任一）
- **GO = 任一 cell GT1 ∧ GT2，且 GT3**

**Kill criteria（凍結）**：
- **K0**：G0 fail → 出場時點軸經濟上界死，零訓練結案
- **K1（先驗 #1 確認）**：GT1 0/6，或 GT1 有過而 GT2 0/6 → τ 不可預測/
  與幅度同源 → **r_h 端點 + 路徑時點雙面窮盡，標籤資訊軸整體終局**
  （L-TT01）
- **K2**：GT1∧GT2 有 cell 過而 GT3 死 → 統計活經濟死（第 N 次），監督
  工具性結論（τ 通道供 sizing/監督工作流），RL NoGo 不變
- **結構讀數（記錄不立案）**：TAU vs FIXED per-fold Δnet Q1 > 0 而 median
  net ≤ 0 → 記錄「擇時方向性改善」，依前輪降級先例不立案

## 8. 回答性問題（非 gate）

- **Q-A**：τ*₊ 與 |r_W| / RV_trail 的同源基線量級多大？strat_ic 相對
  unconditional IC 衰減幾成？
- **Q-B**：W=60 vs 240——時點可預測性隨窗長的變化方向？censor_frac 差異？
- **Q-C**：τ₊ vs τ₋ 對稱嗎（BTC 上下行不對稱先驗）？
- **Q-D**：ORACLE−MARG（selection premium）vs ORACLE−FIXED（總 headroom）
  分解：留給模型的理論空間實際多大？
- **Q-E**：v5 × τ 有無交互（先驗 L-3C03 = 無）？

## 9. 凍結沿用 + 執行紀律

- fold 幾何逐字沿用：v3 HEAD_DROP=5000 / DEV_END=2292228；v5 3660 /
  2290888 / offset 1340 + `load_dev("v5")` 日曆 assert；TRAIN_LEN=460000 /
  PURGE=1440 / TEST_LEN=115000 / STRIDE=570262 / 4 折；frozen test 2022+
  零接觸；v5 = 139 特徵 vintage（2026-07-15）勿重建
- 工具：**新檔** `tools/feature_diagnostics/gbdt_tte_probe.py`（import 復用
  gbdt_3class_probe 的 load_dev / fold 幾何 / HGB 凍結參數 / posctrl；
  **舊工具零改動 = 預設 byte-identical 自動滿足**）+ `gbdt_tte_gate.py`
- 執行順序：design commit → worktree 實作 + smoke → merge → Stage 0（G0）
  → gate 判讀 →（條件）Stage 1 → gate → report → closure（**L-TT 系列**）
  → baseline.md / research_tree / memory 同步
- npy 不走 SQL；單程序 sequential；commit 分層 design / code / results /
  report；引用數字先查 TSV
- 輸出：`autoresearch/btcusdt_1min_gbdt_tte/{results_stat.tsv,
  results_econ.tsv, reports/, closure.md}`
