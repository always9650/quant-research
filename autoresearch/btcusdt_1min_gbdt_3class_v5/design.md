# design.md — BTCUSDT 1MIN 3-class × processor v5 監督 probe（gbdt_3class 續作）

**狀態：FROZEN（2026-07-15，開跑前凍結；gate、fold 幾何、超參數、指標定義不可事後修改）**

## 0. 目的與先驗預測

前輪 `btcusdt_1min_gbdt_3class`（0/15 NoGo，但 G1+G2 15/15：L-3C01 robust-label
統計增益真實）確立 3-class score 為監督 probe 新排序基準。本輪唯一操作變因 =
**特徵集：dataprocess_v5（139 特徵）取代 v3（94 特徵）**，檢驗「3-class robust
label × v5 增量特徵（MTF×7 / Signed×8 / Ehlers×3 / Spectral×1 / Wavelet×9 /
Residual×17 / HLC3-stat×6 / MSRange×10 接回）」能否破前輪統計天花板
（**W0/h30/c10 score_ic median = 0.1263**）。

**先驗預測（要被證偽的）**：

1. G1/G2 統計層可能小幅改善——MTF 是 saga 唯一驗證能抬 IC/MI 的槓桿（L-MO08/09）
2. G3 經濟層必死——per-trade edge ~1bp vs 10bps 是資訊量級問題（五次「統計活
   經濟死」；v5_bigwindow 已證 v5 全特徵方向天花板 ~54% dir_hit、edge≪成本、
   leverage-invariant）
3. v5 表面增益可能是高維假象——L-KEMB-03：垃圾維度因隱性正則化虛漲 OOS MI_LB，
   故增設 junk-dimension 對照臂

**交付物定位 = 統計層窄問題**（監督 probe 排序基準工具鏈是否升級 v5），不是翻案嘗試。

## 1. 特徵集（本輪唯一自變數）

| 臂 | 特徵集 | 維度 | 來源 |
|----|--------|------|------|
| v3-94 基準 | V3 全集 | 94 | **不重跑**——直接讀前輪 `../btcusdt_1min_gbdt_3class/results.tsv` W0 臂 per-(h,c,fold) score_ic |
| **V5** | v5 全聯集（2026-07-15 新 vintage） | **139** | `Datas/BTCUSDT_1min_v5.npy` 重建版 |
| **JUNK** | v3 94 真欄 + 45 個 roll/shuffle 假欄 | 139 | v3 cache + `default_rng(42)` 生成（偶數 idx=roll 大偏移、奇數 idx=permutation；全 dev 段變換，train/test 一致、零新資訊） |

**死欄剔除決策（凍結）**：`multi_tf_broadcast.py` DEFAULT_SPECS 的 2 個確認死欄
（`MTF_BB_Width_HLC3_20_1D`、`MTF_Hurst_100_6h`）**剔除不替換**（使用者 2026-07-15
指示）→ MTF 9→7 條、v5 = **139 特徵**（非任務初稿的 141）。junk 假欄數同步 = 139−94 = 45。

標籤、臂設計沿用前輪：W0-only（L-3C02 已關閉不平衡軸，無 W1/W2）；
y ∈ {−1,0,+1}，r_h = ln(C[t+h]/C[t])，h ∈ {1,5,30,60,240}，c ∈ {5,7,10} bps
（等號歸 0）；HGB 超參數凍結同前輪（max_depth=4, max_iter=400, lr=0.03,
l2=5.0, min_samples_leaf=40, early_stopping=False, seed=42），不調參。

## 2. 凍結資料與 fold 幾何（Date 重對齊）

v5 warmup 裁 1440、v3 裁 100 → 恆定 row offset **1340**（已實測：兩 cache 列數
差恰 1340、首列時間差恰 80400s 連續無縫）。幾何常數：

- V5：`HEAD_DROP=3660`、`DEV_END=2290888`（= v3 的 5000/2292228 − 1340）
- TRAIN_LEN=460000、PURGE=1440、TEST_LEN=115000、STRIDE=570262、4 折 rolling 不變
- **載入時硬性 assert**（probe `load_dev("v5")`）：(a) DEV_END 列 = 首根
  2022-01-01 UTC bar；(b) HEAD_DROP 列日曆時間 = v3 anchor 同刻；(c) 四折
  train 起點 / test 起點 / test 終點 epoch 逐一與 v3 相等。任一失敗即中止。
- frozen test（2022+）零接觸；標籤不跨 DEV_END。

**主網格**：V5 臂 1 × 5 h × 3 c × 4 折 = 60 cell；JUNK 臂代表性 cell =
**c=10 × 5 h × 4 折 = 20 cell**（gate 錨定面全覆蓋，c=5/7 不跑 junk）。

## 3. 預登記 caveat：MTF 1D 欄 fold 0 頭部零值區

MTF 1D 欄頭部 ~144k rows 為填充零（1D 子 processor 100 日 warmup），與 fold 0
train 窗（v5 rows 3660–463660）前 ~1/3 重疊。**幾何不動**（同折配對優先）；
**詮釋規則（凍結）**：fold 0 的 v5−v3 差值視為 MTF 通道部分失能下的下界估計，
解讀時打折；若 G1/G2 的通過與否**僅**取決於 fold 0，須在報告中標註並以
folds 1–3 的一致性為主要敘事。

## 4. 指標（沿用前輪 §4，W0 下 corrected ≡ raw）

score = P(+1) − P(−1) 對 r_h 的 Spearman rank IC（主橋接指標）；MI_LB
（H(y)−CE，nats）；macro-AUC + per-class recall/precision；類別分佈。
W0 無加權 → prior correction 為恒等，corrected = raw（雙報欄照寫）。
TSV 欄位 `prior_rank_ic` 在本輪語意 = **前輪 W0 同 (h,c,fold) 的 score_ic**。

## 5. 經濟讀數（三種會計逐字沿用前輪 §5）

5.1 argmax 逐筆固定 h 出場（G3 主讀數；10bps RT；n_trades<50 → NaN=fail）；
5.2 top-q 同額度（非 gate）；5.3 E2 倉位跟隨 hysteresis（非 gate；5bps×|Δpos|，
r_1 流，窗末強平；跨 c 比較為核心問題）。
**E2 預登記詮釋規則逐字沿用**：E2 median > 0 而 G3 < 0 → 本輪仍 NoGo，但自動
立案執行層 follow-up。另預登記檢視前輪邊界觀察格（W0/h1/c10 E2 2/4 折正）在
v5 下是否複現（僅記錄，不改 gate）。

## 6. Null 與 positive control（v5 X 上重校準；過了才有資格解讀）

- **Null**：label-roll × 20（滾 3-class y_train）、fast-HGB（cap 120k）、
  **V5 × fold 0** 重跑全 (h,c) 格——null 帶依特徵集規格，前輪 v3 年代數字
  不可沿用；MI_LB 與 |score IC| 各取 p95
- **Posctrl**：tercile 洩漏、full-spec HGB、須收回 ≈ ln3；**修正**：欄位抽樣
  重試至 tercile 非退化（q1<q2，修前輪 3/15 ties-NaN）
- JUNK 臂不另跑 null/posctrl（其本身即對照）

## 7. 預登記三重 gate（錨定 c=10；cell = (V5, h)，共 5 cell）

GO 需三條全過：

- **G1**：V5 score_ic median（跨 4 折）> 前輪 W0 同 (h,c=10) 同折 score_ic median
- **G2**：per-fold 差值（V5 − 前輪 W0）的 Q1 > 0（跨折一致）
- **G3**：V5 across-fold median net_bps（§5.1）> 0；NaN = fail

前輪 W0 c=10 基準 median（自 TSV 計算，供對照）：h1 0.0768 / h5 0.1032 /
**h30 0.1263（天花板）** / h60 0.1121 / h240 0.0643。
c=5/7 所有指標照報列為次要比較（多重比較面不擴張）。

**Kill criteria（凍結）**：

- **K1（高維假象）**：V5 增益 ≤ JUNK 對照增益（per h：median Δ_V5 ≤ median
  Δ_JUNK，Δ = score_ic − prior）→ 該 h 的統計增益判為高維假象，不得宣稱訊號；
  若全 5 h 皆如此 → campaign 以「v5 = 高維假象」關閉
- **K2（統計贏經濟死）**：G1+G2 過而 G3 死 → 只更新工具性結論「監督 probe
  排序基準改用 v5」，**不重開 RL**（根因 A 不變）

## 8. 回答性問題（非 gate）

- **Q-A**：v5 增量集中在哪些 h？與 MTF 假說（長 horizon 受益於高 TF 通道）一致嗎？
- **Q-B**：Δ_V5 − Δ_JUNK 的量級 vs 折間 IQR——增益是「訊號」還是「維度」？
- **Q-C**：HGB feature importance / permutation 上 v5 新家族是否實際被使用
  （事後診斷，非 gate）？
- **Q-D**：E2 邊界格（h1/c10）在 v5 下的 2/4 折正是否複現？

## 9. 執行紀律

- 不動 frozen test；不調參；W0-only；npy 不走 SQL；單一程序 sequential
- 工具：`tools/feature_diagnostics/gbdt_3class_probe.py --pv v5|junk`
  （flag-gated，預設 v3 行為不變；commit 7435aa5）+ `gbdt_3class_gate.py`
  （junk kill-criterion 段）
- 前置 gate（全過才開跑主網格）：cache 重建 139 欄逐欄核對 spec + NaN/inf/恆零
  掃描 → fold 幾何日曆 assert → Layer 1 QA（`run_all.py`，定位 pipeline QA，
  no_power → flag 不 auto-drop）
- commit 分層：code / design / results / report 拆開
- 產出：results.tsv → report → closure（lessons 續 L-3C 系列）→ baseline.md
  與 Research_Tree 同步更新
