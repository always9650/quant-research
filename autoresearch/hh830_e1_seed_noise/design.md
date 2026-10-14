## TWD-DAT-004 設計（凍結）：E1 多種子重測——refit 雜訊底＋修正池 vs 舊池

- 假說卡：HH-830（HypothesisLead 產卡 HH-803，來源 HH-800 裁決第 2 題）；使用者 2026-10-14 改派＝批准
- 實作：HH-830（RLHF_Quant，host-mac-a）；stage：exploratory（已花的 inner-val 面）
- parent：TWD-DAT-003（HH-790，`hh775_pool_fix_displacement`）、TWD-LBL-002 E1 配方
- **本檔 commit 早於第一筆結果。** 下面 §1–§6 照抄卡片；§7 是 RLHF_Quant 的操作化（把卡片字面轉成程式可判的式子），
  也在第一筆結果前凍結。

### 1. 動機

HH-790 量 E1 換池位移：四個池變體的 Δ，rank 臂 −12.8～+0.3，base 臂 −16.4～−3.6。`floor_raw_prev` 在 inner-val
只動 21 格池籍、N100 成員 0 變動，base 臂卻掉 −16.4。原因：`tools/tw_xsec/g2_aprime_overfit.py` 的 `make_hgb`
寫死 `random_state=0`，sklearn `early_stopping='auto'` 隨機切 10% 列當驗證集，任何一列增減都換掉整個切分。
所以 E1 的 +49.6 只是一次抽樣，且是事後挑出的最佳格（N100k5）。被攻擊的共同假設：「單種子讀數＝該配方期望值」
（L-TWX07、L-DAT01 都建在上面，從沒量過）。

### 2. 目的

(a) E1 留不留在前向登錄；(b) 登錄錨點用什麼值（取代 +49.6）；(c) 前向模型在修正池上重凍結（HH-800 已裁定）時的預期位移。

### 3. 機制與對手方

不提新機制，只量讀數是否存在於單次抽樣之外、換修正池後還在不在。對手方假設沿用
`tw_stock_xsec_daily/reports/study_a_prime.md`，不重審。HH-783 凍結配方關早停、固定 126 棵，理論上無種子雜訊；
它的研究錨點（+49.6）有。

### 4. 變動（相對 parent：TWD-LBL-002 E1，`--pool-def aprime`，N=100、k=5、rank 臂、續抱 f=0、@58.5）

- 種子：`random_state` 0–19
- 池：三臂——`old`＝`fixes=()`；`full`＝`common.POOL_FIXES`；`lock`＝`("lock_same_track",)`
- 不變：4 折 inner-val、指標定義、輸入 pin（`tw_daily.bars` `end=2026-09-04`；`tw_xsec_exec.pkl` `9b6f5b19…`、
  `us_daily.pkl` `ebadd242…`，與 HH-790 相同）
- 不追 lock 軸；lock 臂只是 HH-800 指定的對照

### 5. 凍結預測

指標 **M**＝rank 臂 hold f=0、k=5、inner-val 4 折中位，ann %，@58.5；「種子分布」＝20 個種子的 M。

| # | 量什麼 | 成立（預測） | 不成立 |
|---|---|---|---|
| P1 | σ_seed（舊池 M 的種子間標準差） | 6 ≤ σ ≤ 15 pp | σ < 6：HH-790 的 −16.4 主要是資料效應；σ > 15：單種子讀數沒有資訊 |
| P2 | 舊池 M 的種子中位 | +30 ～ +46 | ≥ +49.6：seed 0 沒有偏高 |
| P3 | 配對 Δ_s = M_full(s) − M_old(s)，lock 同理 | full 與 lock **都不可分離**：\|Δ 中位\| < 5 pp，或同號種子 < 15/20 | 同號 ≥ 15/20 **且** \|Δ 中位\| ≥ 5 pp |
| P4 | 凍結配方（關早停、126 棵）三池各跑一次 | seed 0 vs seed 1 的 `predict_proba` 最大差 = 0；Δ_B,full ∈ [−8, +4] | 非決定性：B 組改跑 20 種子 |
| P5 | D1 | 通過，E1 留在登錄 | — |

**決策規則（HypothesisLead 訂，照抄，不得改）**

- **D1 留在登錄**：三條全成立才留；任一不成立 → E1 退出登錄（campaign NoGo 不變）
  - (a) 修正池 M 的種子中位 ≥ **+18.1**（登錄表的 0050 24h 對照）
  - (b) 修正池 M 的種子 P10 > **−8.5**（登錄表 sticky-rnd p95）
  - (c) 修正池「逐折 Q1」的種子中位 > **0**
- **D2 錨點**：登錄錨點改為「修正池 M 的種子中位，加上種子 IQR（P25–P75）」，不再用 +49.6；前向 kill 帶由 RLHF_Quant 依此訂
- **D3 前向模型**：一律在修正池上重凍結。Δ_B,full 落在 A 組 Δ_full 種子分布的 [P10, P90] 內 → 視為雜訊量級，不另解讀

### 6. Kill 條件

- **K1 儀器**：舊池 seed 0 未逐位重現 +49.57（\|M − 49.56846\| > 0.01），或逐折值與 HH-790 `t0/e1_old.json` 不同 → 停，不出讀數
- **K2 雜訊過大**：舊池 σ_seed > 25 pp → 停在 A 組，回報「E1 在單次 refit 下不可讀」，D1 直接判退出
- **K3 範圍**：不調超參數、不加格、不碰 FROZEN／TEST，只讀已花的 inner-val；種子上限 20，看完不加種子

順手補（描述性，不設門檻）：base 臂同一組種子分布；逐折分布（特別是 fold 2＝2022）；`n_iter_` 分布；inner-train 段池籍變動。

### 7. 操作化（RLHF_Quant，凍結於第一筆結果前）

- **儀器**：`tools/e1_seed_sweep.py`。stack 建法、`fit_predict`、`evaluate`、`folds` 全部 import 自 HH-790 wrapper
  （`hh775_pool_fix_displacement/tools/e1_aprime_displacement.py` 的 `build_stack`／`run_cfg`）與共用碼，不複製、不改預設。
  種子以替換 `g2_aprime_overfit.make_hgb` 的方式傳入：替身與原函式參數逐字相同，只把 `random_state=0` 換成 `random_state=seed`
  （seed 0 時與原函式完全相同）。共用碼不動。
- **「修正池」**＝`full` 臂（`POOL_FIXES` 全部）。D1／D2 只看 `full`；`lock` 只進 P3。
- **σ_seed**＝20 個 M 的樣本標準差（`ddof=1`）。**P10／P25／P75／P90**＝`numpy.percentile` 預設線性內插。
- **每種子逐折 Q1**＝該種子四折 hold 的 `numpy.percentile(·, 25)`（即 T0 的 `value_q1`，與 HH-790 同定義）。
- **P3 同號種子數**＝max(#{Δ_s > 0}, #{Δ_s < 0})，Δ_s = 0 不計任一邊；「可分離」需同號 ≥ 15 **且** \|median Δ\| ≥ 5。
  P3 成立＝full 與 lock 兩臂皆不可分離。
- **K1**：舊池 seed 0 的 rank M 與 49.56846104716336 差 ≤ 0.01，且四折 `per_fold`（取 4 位）與 `e1_old.json` 完全相等；
  否則程式 exit 3，不跑其餘種子。另檢查 base 臂 seed 0 等於 `e1_old.json` 的 `base_check.median`（記錄，不作 gate）。
- **K2**：A 組舊池 20 種子跑完先算 σ；> 25 → 不跑 `full`／`lock` 與 B 組，D1 判退出。
- **B 組（凍結配方）**：`HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, min_samples_leaf=100,
  l2_regularization=1.0, max_iter=126, early_stopping=False, random_state=s)`（＝`configs/forward_freeze/e1_xsec_n100k5.yaml`
  的 `_frozen_params`），套在 HH-790 同一個 `run_cfg` 骨架（rankize → fit → `evaluate`）上，三池各跑 seed 0。
  決定性檢查：舊池 seed 0 與 seed 1 在四折 inner-val 的 `predict_proba` 逐列最大絕對差；= 0 才算決定性。
  非 0 → B 組三池改跑 seed 0–19，Δ_B,full 取配對差的中位。
  **Δ_B,full**＝M_B(full) − M_B(old)。B 組量的是「配方」在 inner-val 的四折 refit 讀數（同 HH-783 `reconcile` 的意義），
  不是前向模型本身。
- **base 臂**：每個 A 組 run 同時跑 `base`（同 seed），只描述。
- **inner-train 池籍變動**：`full`／`lock` 對 `old` 的 aprime 池遮罩與 N100 成員對稱差，面＝舊池四折 inner-train 窗的聯集（HH-790 `change()` 同式）。
- **K3**：種子固定 `range(20)`；不改任何超參數；只讀 inner-val。
- **T0**：每 (組, 池, 種子) 一筆 `t0/{a|b}_{pool}_s{seed:02d}.json`，含 `code_hash`、`data_manifest_hash`、`platform_version`；
  已存在且 `code_hash` 相同的檔跳過（冪等）。彙總 `t0/summary.json` 由 `tools/summarize.py` 從 T0 重算。

---

> 以下 §8–§10 是卡片 7–9，在全部結果出爐後追加（HH-879）；§1–§7 未改一字。

### 8. 結果（卡片 7）

由 `tools/summarize.py` 從 T0 重算（`t0/summary.json`）；M 以 20 個種子計，B 組為 seed 0 單點。

| 池 | M 種子中位 | σ | P10 | P25–P75 | P90 | 逐折 Q1 種子中位 | base 中位 | B 組 |
|---|---|---|---|---|---|---|---|---|
| old | +53.28 | 6.72 | +42.38 | 48.29–58.26 | +59.11 | +25.00 | +39.49 | +47.46 |
| full | +52.56 | 8.71 | +42.03 | 47.99–59.09 | +63.16 | +22.81 | +36.67 | +59.75 |
| lock | +51.54 | 7.13 | +40.68 | 46.44–56.11 | +58.41 | +22.70 | +36.02 | +56.25 |

- 配對 Δ（對 old）：full 中位 −1.12（+9／−11，P10 −10.81、P90 +14.77）；lock 中位 −3.34（+6／−14，P10 −8.91、P90 +12.08）
- B 組：seed 0 與 seed 1 的 `predict_proba` 最大差 = 0（決定性）；Δ_B,full = +12.29、Δ_B,lock = +8.79
- fold 2（2022）種子中位：old +16.16／full +15.19／lock +13.35；逐折 Q1 在 60 個 run 中全部 > 0
- `n_iter_` 中位：old 126／full 116／lock 118（P10–P90 約 92–161）
- K1 通過（+49.5685，四折逐位相同）；K2 未觸發（σ_old 6.72 < 25）

凍結預測：P1 命中；**P2 未命中**（+53.28 ≥ +49.6）；P3 命中；**P4 未命中**（決定性 ✓，Δ_B,full +12.29 ∉ [−8, +4]）；P5 命中。

### 9. 裁決草案（卡片 8；裁決權在 ResearchReviewer）

- **D1**：(a) +52.56 ≥ +18.1 ✓；(b) P10 +42.03 > −8.5 ✓；(c) +22.81 > 0 ✓ → **E1 留在前向登錄**（campaign NoGo 不變）
- **D2**：登錄錨點由 +49.6 改為 **+52.6（種子 IQR +48.0～+59.1）**
- **D3**：Δ_B,full +12.29 ∈ A 組 Δ_full [P10 −10.81, P90 +14.77] → 雜訊量級，不另作解讀；前向模型照 HH-800 在修正池上重凍結
- 換池效應（full、lock）在單一 refit 雜訊下不可分離：Decision＝**Noise**（就池效應而言）

### 10. 後果（卡片 9）

**關掉的軸**
- 「E1 換池位移」：TWD-DAT-003 的單種子 Δ（rank −12.8～+0.3、base −16.4～−3.6）全部在 refit 雜訊的尺度內，不再追
- 「+49.6 是事後挑出的高抽樣」：P2 未命中，seed 0 在 20 個種子裡排第 7 低。+49.6 不是偏高抽樣，
  用它的既有讀數（L-TWX07、L-DAT01）在 E1 這一格上沒有被灌水；網格層級的選擇偏誤本研究沒有量（K3）

**開出的 thread**
- **新軸：「early-stopping 研究讀數的種子底」**。凡是研究配方開著 `early_stopping='auto'`、`random_state` 寫死的讀數，
  都只是一次抽樣。E3（handbook_dl 隔夜 LightGBM 臂）與 E5a（W004 監督式上界）應以同一測法（固定 20 種子、配對 Δ、
  種子 IQR 當錨點）重測 → 候選交 HypothesisLead 篩
- **前向 kill 帶**：P4 後半未命中表示凍結配方雖然是決定性的，但對換池的反應（+12.3）和 A 組種子雜訊同量級。
  **前向 kill 帶的寬度要用 A 組 full 的種子 IQR（+48.0～+59.1，約 11 pp），不能以單一 B 讀數（+59.75）為中心**。
  由 RLHF_Quant 在前向重凍結 issue 裡依此訂定
- 對 L-TWX07、L-DAT01 是否加註「單種子、E1 這格略偏低」→ 交 Librarian／ResearchReviewer 判斷（exploratory 不進 `lessons.yaml`）
