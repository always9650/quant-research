# Reward Dist v3 — Walk-Forward 分割 + 遲滯門檻選模 + 監督臂 WF 復測

> 立案：2026-08-05。前作：`reports/reward_dist_5arm.md`（v1）、`reports/reward_dist_5arm_v2.md`（v2）
> 及 v2 追問輪（遲滯門檻 rollout、純監督 MSE 臂——工具已在 worktree commit `2c9eaa1`）。
> 執行位置：**續用既有 worktree `worktree-target-state-v2`**（含 target-state env/mask v2、
> `threshold_hysteresis_rollout.py`、`pure_vstar_supervised.py`、worktree 內重生的 v3_mtf cache）。

## 1. 動機（v2 追問輪留下的三個開口）

1. v2 全部結果建立在**單一固定切分**（train ≤2020-09 / valid 2020-09→2021-12）上；監督臂的
   SHORT 偏置（47%）正是 train regime 印記——需 walk-forward 驗證「anti-transfer 是切分運氣還是結構」。
2. 遲滯門檻實驗用的是 **argmax 目標下選出的 best checkpoint**（off-label 使用）；「best 不是為
   MSP 設計」的疑慮要正面回答：把遲滯執行器放進 **eval/選模迴路**重訓，看選出來的 checkpoint 是否不同。
3. 純監督 MSE 臂單切分 anti-transfer（train 0.147 / valid 2.32、gross −0.343）；WF 復測看
   fold 間偏置是否隨各自 train regime 移動、WF 平均是否改變結論。

## 2. Walk-Forward 分割設計（test 2022+ 凍結不碰）

K=4 expanding-window folds，valid 各 6 個月，全部落在 2022 之前：

| Fold | train_end_date | valid 區間 | 備註 |
|---|---|---|---|
| F1 | 2019-12-31 | 2020-01-01 → 2020-06-30 | 含 2020-03 崩盤 |
| F2 | 2020-06-30 | 2020-07-01 → 2020-12-31 | 含原始切分縫（見下） |
| F3 | 2020-12-31 | 2021-01-01 → 2021-06-30 | 牛市頂 + 5 月崩跌 |
| F4 | 2021-06-30 | 2021-07-01 → 2021-12-31 | 與 v2 valid 尾段重疊 |

- 實作：per-fold CLI 覆寫 `--data.train_end_date` / `--data.test_start_date`（fold valid 結束次日）。
  先驗證 `DataLoader` 的 valid 區間語義 =（train_end, test_start）再開跑；fold valid 之後、2022 之前
  的資料視同凍結（不讀不評）。
- **Oracle label 不需重解 DP**：V*/best_target 只依賴未來 D=60 bars 價格路徑，與切分無關。
  fold labels 從 `concat(D60_train, D60_valid)` parquet 聯集切片。**縫隙檢查（硬 gate）**：
  原始 train parquet 尾端 D 根為 −1 無效——聯集後在 2020-09 縫處允許 ≤60 bar 空洞，這些 bar
  一律剔除於 fold 指標之外（落在 F2 valid 內）；其餘 fold 必須零空洞，違反即停。
- 編碼備忘：parquet `best_target_*` ∈ {0:SHORT,1:FLAT,2:LONG}，−1=尾端無效；
  `V_short/V_flat/V_long` 為原值。npz step 序列單位是小數（×1e4 = bps）。

## 3. 臂 A — RL walk-forward 重訓 + 遲滯門檻進 eval 選模

- Config：`btcusdt_1min_target_state.yaml`（a′ 臂）+ 冠軍 CLI 須補項（lr 3e-4 / clip 0.10 /
  vf 0.3 / ff 256 / dropout 0.2 / v2 cache / 3M steps / noES）。**seed 42 單 seed**（預算控制），
  per fold 重訓，sequential。
- **新 flag（參數化，預設關）**：`run.eval_hysteresis_n: float = 0.0`。>0 時 eval callback 的
  valid rollout 改用遲滯執行器（進場 `p_dir > n`、持有至 `p_dir < n`、mask fallback 沿
  `threshold_hysteresis_rollout.desired_action` 語義），metric 計算在執行後軌跡上；
  train env 不動。本輪基準 **n=0.60**。
- Smoke 硬 gate（開訓前）：flag=0 時 50K 短訓 tfevents 位元級回歸不變；flag=0.6 時 eval
  trade 序列與 `threshold_hysteresis_rollout.py` 同 checkpoint 同段重放一致；狀態機單元測試
  （進場/續持/出場/反手/mask fallback ≥12 cases）。
- 產出 per fold：best + final checkpoint；fold valid 全段 dump ×2（argmax 與 hysteresis n=0.6
  各一）；統一引擎重放統計；post-hoc n∈{0.60,0.65,0.70} sweep（沿用既有 rollout 工具，
  ~2K bars/s 便宜）。
- 判讀座標：50 trades guard；任何正讀數必配 **always-long + circular-shift null 雙對照**
  （L-RD-V2：遲滯=hold 型 fallback，天然帶 beta）。

## 4. 臂 B — 純監督 MSE 臂 walk-forward 復測

- 工具：`pure_vstar_supervised.py` 加 fold 參數（train/valid 日期由 CLI 注入，其餘不動：
  8,000 steps / batch 1024 / lr 3e-4 / grad-clip 0.5 / seed 20260805）。
- Per fold 記錄：valid MSE 曲線（每 500 步）、**best-agree 早停點與 final 雙讀數**、
  argmax 預測分佈（SHORT/FLAT/LONG）、統一引擎重放（gross/net/dir_hit）、
  margin 分位門檻 sweep（q∈{0,.5,.75,.9,.95,.99}，FLAT-fallback）。
- 對照組：v2 單切分讀數（valid MSE 2.32 / agree 0.375 / SHORT 47.2% / gross −0.343 /
  dir_hit 沿 margin 平坦 ≈0.50）。
- 核心問題：fold 間預測偏置是否追著各自 train regime 跑（記錄方向）；四 fold 有無任一
  agree/gross 顯著改善；WF 平均 vs 單切分是否同量級。

## 5. 紀律（全部沿用）

- **test 2022+ 凍結不碰**；fold 設計已保證不越界。
- **不並行訓練**（同時只跑一個 main.py / 訓練腳本；fold sequential）。
- `trade.leverage` 不動；資料一律 npy（worktree 內 cache 原樣用，不覆寫主 repo）。
- 背景訓練每 30 分鐘自行監控，不請示。
- Commit 分層：code（flag-gated 預設關）/ config / report 各自獨立 commit，於 worktree 內。
- 引用數字以 TSV 為準；縫隙/caveat 誠實記錄（含 position-feedback 污染：遲滯執行下
  p_dir 會被持倉維度自我強化——v2 追問輪已證，讀數解讀時須引用）。

## 6. 預登記預測（先押注後對答案）

1. 臂 A：各 fold best 仍收斂 FLAT 點質量或極少交易 ≈ 0；遲滯選模改變的是「選哪個
   checkpoint」，不改「無可交易訊號」的終態。
2. 臂 A 遲滯執行全 fold 無過 guard 正帶；**若任一 fold 正且過 guard 且過雙對照 →
   登記重開條款**（本輪唯一 Go 訊號）。
3. 臂 B：每 fold 仍 anti-transfer（valid MSE > mean-baseline、agree ≈ 1/3 量級、
   gross ≈ 0 或負）；預測偏置隨 fold train regime 移動；WF 平均不改結論。
4. 臂 B 若任一 fold agree > 0.55 **且** gross 過 guard 顯著正 → 登記檢視（配 fold 內
   shift-null）。
5. 判定基線：除非 2 或 4 觸發，不改 mcts_oracle 結案結論；本輪定位為
   「切分穩健性 + 選模對齊」的封口輪。

## 7. 產出

- `reports/reward_dist_wf_hysteresis.md`（含 v2 單切分 ↔ WF 對照表、fold×臂總表、
  預測對照）+ per-fold TSV（`wf_{fold}_{arm}_*.tsv`）+ 疊圖。
- 時間預算：臂 A 4 folds × ~82 min + 臂 B 4 folds × ~25 min + dump/重放 ≈ 7–8 小時，
  全程 sequential。
