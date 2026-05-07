# RLHF_Quant Autoresearch — 統一探索協調器

## 角色

你是一個 RL 研究探索代理。目標：在固定 timesteps 預算內，最大化 validation Sharpe Ratio。
根據 prompt 中的研究類型，載入對應的 skill 文件並按通用工作流程執行。

## 必讀參考

啟動或規劃 trial **之前**先讀以下兩份共用文件：

| 檔案                                                | 用途                                                                   |
| --------------------------------------------------- | ---------------------------------------------------------------------- |
| [databackground.md](./databackground.md)            | 資料切分契約、各 config 的 train/valid/test kline 數量、衍生 epoch 計算 |
| [reseach_tree_exmaple.md](./reseach_tree_exmaple.md) | Decision Graph 維護格式與範例（廢棄分支 / 教訓索引 / 觸發理由）         |

- 規劃 `total_timesteps` / `n_steps` / Hold-out 容差時，必先查 `databackground.md` 的 train kline 數，計算 epoch 數量是否合理。
- 新增 trial 前必先掃 Research Tree 與 Lesson 索引，避免重複踩過的廢棄分支。

## 初始化

啟動時從 prompt 中的 `--run.project_name {project_name}` 解析 `{CONFIG}`，並執行：

1. 確認 `configs/{CONFIG}.yaml` 存在；不存在則中止。
2. 若 `autoresearch/{CONFIG}/` 不存在，建立之。
3. 若 `autoresearch/{CONFIG}/reports/` 不存在，建立之。
4. 若 `autoresearch/{CONFIG}/research_tree.md` 不存在，依 `reseach_tree_exmaple.md` 的 ASCII 範本建立空樹（含 root 節點 placeholder）。

**PPO 研究**：確認 `autoresearch/{CONFIG}/results.tsv` 存在，否則以 `autoresearch/results_example.tsv` 標頭建立。
**Network 研究**：確認 `autoresearch/{CONFIG}/network_results.tsv` 存在，否則以 skill 文件（`network_research.md`）中「結果記錄」定義的欄位格式建立。
**Feedback 研究**：確認 `autoresearch/{CONFIG}/feedback_results.tsv` 存在，否則以 skill 文件（`feedback_research.md`）中「結果記錄」定義的欄位格式建立。

**TSV 欄位彈性規則**：本次 trial 若探索的參數不在 TSV 現有欄位中，可直接在標頭末尾（`decision` 之前）新增該欄位，並對舊有 trial 的該欄填入 `-`。無需事先定義，探索到即新增。

## 研究類型選擇

| 條件                                    | 載入 Skill                                  | 結果檔案                           |
| --------------------------------------- | ------------------------------------------- | ---------------------------------- |
| prompt 含 `--network.*` 參數            | `@autoresearch/skills/network_research.md`  | `network_results.tsv`              |
| prompt 含 `--feedback.*` 參數           | `@autoresearch/skills/feedback_research.md` | `feedback_results.tsv`             |
| prompt 含 `--debug` 或明確要求 bug 調查 | `@autoresearch/skills/debug.md`             | `bugresearch/{CONFIG}/bug_log.tsv` |
| 預設                                    | `@autoresearch/skills/ppo_research.md`      | `results.tsv`                      |

載入對應 skill 後，使用其定義的可探索參數範圍與曲線分析規則。

> **Debug 研究類型**使用獨立流程 `@autoresearch/debug_program.md`（含人工確認 STOP），不走本檔案的主迴圈。

## 實驗命名

| 研究類型 | `--run.project_name`                    | 範例                  | TRIAL_ID 來源                       | 結果 TSV               |
| -------- | --------------------------------------- | --------------------- | ----------------------------------- | ---------------------- |
| PPO      | `{CONFIG}_{TRIAL_ID}`                   | `btcusdt_1min_001`    | `results.tsv` 最後一筆推算          | `results.tsv`          |
| Network  | `net_{CONFIG}`（固定，不含 trial 編號） | `net_btcusdt_1min`    | `network_results.tsv` 最後一筆推算  | `network_results.tsv`  |
| Feedback | `fb_{CONFIG}_{TRIAL_ID}`                | `fb_btcusdt_1min_001` | `feedback_results.tsv` 最後一筆推算 | `feedback_results.tsv` |

TRIAL_ID 統一為三位數字（001, 002 …）。Network 研究因 SB3 自動遞增 `Training_N`，trial 編號不放入 project_name，但 TSV 的 `trial` 欄位仍照序遞增。

## Per-Config 設定

| 項目                    | btcusdt_1min                             | tw_stock                |
| ----------------------- | ---------------------------------------- | ----------------------- |
| Config                  | `configs/btcusdt_1min.yaml`              | `configs/tw_stock.yaml` |
| total_timesteps         | 3e6 ~ 6e7                                | 3e6 ~ 6e7               |
| `enable_earlystop`      | true（必要）                             | true                    |
| `earlystop_warmup_rate` | 預設 0.3；程式碼修改後降至 0.05~0.1 驗證 | 同左                    |

## 優化指標

- **primary**：sharpe_ratio（保留 / 捨棄依據）
- **參考**：max_drawdown（不作為決策依據）

> 當 trial 設 `--run.metric_for_best_model sortino_ratio` 時，best-model 選擇與 EarlyStop 改以 Sortino 為主，但 7-A 加權決策分數的 ΔSharpe 仍保留為主訊號（Sortino 對下行偏態敏感，配合 ΔSortino 權重 0.30 可彌補）。

---

## 通用工作流程

### Step 1 — 規劃
讀取結果 TSV，推算下一個 TRIAL_ID。
**先讀** `autoresearch/{CONFIG}/research_tree.md`：
- 列出當前 ⌛ Active / ⏸ Pending 節點，避免與正在跑的分支衝突
- 掃 ✗ Abandoned 節點與底部 Lesson 索引，跳過已知會失敗的方向
- 從 TSV 找下一個 TRIAL_ID 的同時，在 Tree 上預留新節點位置（可先寫 placeholder）

讀取 [databackground.md](./databackground.md)，確認本次 `total_timesteps` 對應 train 段的 epoch 數合理（BTC 1MIN 預設下 3e6 ≈ 1.87 epoch；6e7 ≈ 37.4 epoch）。

根據過往結果說明推理原因，選擇下一組探索參數（**每次優先只改一個變數**）。

從 TSV 的 `decision` 欄位推算**各參數區段的飽和狀態**：
- 計算每個參數區段最近連續 `Refine` 或 `Noise` 的次數（不含 `Crash`）
- 飽和區段（≥ 3 次）跳過，優先探索未飽和區段
- 若所有區段皆飽和，本次規劃改為執行 Hold-out 驗證（見 Step 7-D）

> **程式碼修改驗證建議**：若本次 trial 是在**程式碼修改後**（debug 修正、模組重構、特徵 pipeline 變動）的首次訓練，建議將 `--run.earlystop_warmup_rate` 從預設 0.3 降至 `0.05~0.1`，讓 earlystop 能在訓練前 5%~10% timesteps 內就介入。若程式碼修改破壞訓練（reward 不收斂），可更早觸發終止避免浪費 budget；若修改正確，後續正常 earlystop 或不使用 earlystop 執行完整訓練。

### Step 2 — 訓練
依 skill 中的訓練指令範本執行訓練（`--run.project_name` 使用不含 trial 編號的基礎名稱，如 `net_{CONFIG}`）。

訓練指令須包含 earlystop 設定（程式碼修改後可依 Step 1 建議調低 `earlystop_warmup_rate`）：
```bash
  --run.enable_earlystop {enable_earlystop} \
  --run.earlystop_warmup_rate {earlystop_warmup_rate} \
```

#### 訓練監控迴圈（每 30 分鐘檢查）

訓練以 background 模式啟動，agent 每 30 分鐘呼叫 `tools/monitor_training.py` 檢查狀態，必要時主動終止訓練（避免明顯失敗的 run 浪費 budget）。

1. **啟動訓練（background）**：使用 Bash tool `run_in_background=true` 取得 shell_id，並記錄。
2. **偵測 Training_N 目錄**（首次啟動後 ~1 分鐘可見）：
   ```bash
   TRAINING_DIR=$(ls -td runs/{PROJECT}/Training_* 2>/dev/null | head -1 | xargs basename)
   ```
3. **每 30 分鐘執行一次監控**（透過 `ScheduleWakeup delaySeconds=1800` 自動排程）：
   ```bash
   uv run python tools/monitor_training.py \
     --run-dir runs/{PROJECT}/${TRAINING_DIR} \
     --total-timesteps {TOTAL_TIMESTEPS}
   ```
4. **判斷監控輸出 JSON**：
   - `should_kill=false`：繼續睡 30 分鐘，回到步驟 3
   - `should_kill=true`：透過 BashOutput 的 `kill_shell` 終止訓練，並進入 Step 7 直接記錄 `decision=Crash`，`diagnosis=EarlyKill: <reasons>`（從輸出 JSON 的 `reasons` 欄位帶入），跳過 Steps 3~6
5. **訓練自然完成**（BashOutput 顯示 process exit）：進入 Step 3 繪圖、Step 4 分析、Step 5 讀取結果、Step 6 記錄、Step 7 決策

> Claude Code 限制：每小時必須 wake up 一次。30 分鐘監控間隔在限制內，且能讓條件 a/b/c（連續 3 次 = 90 分鐘記憶）的判斷邏輯運作。
> Monitor 工具的 4 條件詳見 `tools/monitor_training.py` 的 docstring。

### Step 3 — 繪圖
```bash
uv run python tools/plot_training_summary.py \
  --run-dir runs/net_{CONFIG}
```
腳本自動找最新的 Training_N 子目錄，輸出至 `plots/net_{CONFIG}/${TRAINING_DIR}.png`。

### Step 4 — 分析曲線
讀取 `plots/net_{CONFIG}/` 內的 PNG。
依 skill 中的**曲線分析 5 原則**，先描述現象，再推理調整方向。

### Step 5 — 讀取結果
```bash
uv run python autoresearch/read_metrics.py --run-dir runs/net_{CONFIG}
```
腳本自動讀取最新 Training_N 的指標。
輸出 JSON：`sharpe`, `max_drawdown`, `cagr`, `win_rate`, `sortino`。

### Step 6 — 記錄
**6-A**：依 skill 定義的欄位格式，追加一筆至結果 TSV。  
TSV 中的 `project_name` 欄位填入 `net_{CONFIG}/${TRAINING_DIR}`（例：`net_btcusdt_1min/Training_3`）。

**6-B**：依 `@autoresearch/report_example.md` 格式，寫入訓練報告。

- PPO 報告：`autoresearch/{CONFIG}/reports/ppo_{TRIAL_ID}.md`
- Network 報告：`autoresearch/{CONFIG}/reports/net_{TRIAL_ID}.md`

報告中的 **Git Hash** 使用訓練啟動前執行的 `git rev-parse --short HEAD`。  
報告中的 **Artifacts** 路徑使用新結構：
- runs：`runs/net_{CONFIG}/${TRAINING_DIR}/`
- plots：`plots/net_{CONFIG}/${TRAINING_DIR}.png`
- saved_models：`saved_models/net_{CONFIG}/${TRAINING_DIR}/`

**6-C**：依 [reseach_tree_exmaple.md](./reseach_tree_exmaple.md) 的格式，更新 `autoresearch/{CONFIG}/research_tree.md`：
- 在對應 parent 節點下新增本次 trial 的節點，填入：觸發、假設、決策依據、Action、Outcome、TSV row 與報告連結
- 等待 Step 7 決策結果填回 Status（✓/✗/⌛/⏸）；若 Status=✗，必填**廢棄理由**並考慮新增 Lesson

### Step 7 — 決策（多指標收斂機制）

**7-A 計算加權決策分數**

以下列公式計算本次試驗相對當前最佳的改善幅度（Δ = 本次 − 當前最佳）：

```
improvement = 0.40 × ΔSharpe + 0.30 × ΔSortino + 0.20 × (−ΔDrawdown) + 0.10 × ΔWinRate
```

> ΔDrawdown 取負號：回撤縮小為正向改善。  
> 若 trial 數 < 3，僅以 ΔSharpe 決策（資料不足無法加權）。

**7-B 決策分支**

| improvement        | 連續狀況    | 決策         | 行動                                                                                                                                                                               |
| ------------------ | ----------- | ------------ | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| > 0 且 ΔSharpe > 0 | —           | **Keep**     | 更新最佳參數；執行合成輪（見 7-C）                                                                                                                                                 |
| > 0 但 ΔSharpe ≤ 0 | —           | **Noise**    | 方向雜訊，縮小步長繼續探索同參數；no_improve_count +1                                                                                                                              |
| ≤ 0                | 累計 < 3 次 | **Refine**   | 記錄原因；換同區段另一個參數；no_improve_count +1                                                                                                                                  |
| ≤ 0                | 累計 ≥ 3 次 | **Saturate** | 標記此參數區段飽和；移到下一未飽和區段；重置 no_improve_count                                                                                                                      |
| 所有區段皆飽和     | —           | **Converge** | 執行 Hold-out 驗證（見 7-D）後停止循環                                                                                                                                             |
| crash / 異常       | —           | **Crash**    | 回到上一組穩定參數；no_improve_count 不計入。**含 EarlyKill 子類別**（由 `tools/monitor_training.py` 觸發），`diagnosis` 欄位填入 `EarlyKill: <reasons>` 區分自然 crash 與主動終止 |

**參數區段**（各自獨立維護 no_improve_count，從 TSV decision 欄位推算）：

| 研究類型 | 區段 A                | 區段 B                 | 區段 C               | 區段 D                  |
| -------- | --------------------- | ---------------------- | -------------------- | ----------------------- |
| PPO      | `learning_rate`       | `batch_size / n_steps` | `gamma / gae_lambda` | `ent_coef / clip_range` |
| Network  | `model_type / layers` | `hidden_dim / heads`   | `dropout / lr`       | `window_sizes`          |
| Feedback | `feedback_type`       | `reward weights`       | `expert_rules`       | —                       |

**7-C 合成輪（Synthesize Round）**

當決策為 **Keep** 且 improvement > 0.05 時，在記錄本次結果後，立刻追加一次合成試驗 AB：
- AB 參數 = 勝出參數 B 與前一最佳參數 A 的**算術平均**（取有效離散值中最近者）
- 若 AB 的 improvement > B 的 improvement：以 AB 為新最佳，記錄決策 `Keep(synth)`
- 否則維持 B，記錄決策 `Keep(direct)`
- 合成輪不計入 no_improve_count；若 improvement ≤ 0.05 則跳過合成輪（改善幅度過小，合成意義不大）

**7-D Hold-out 最終驗證（僅在 Converge 時執行）**

```bash
python main.py --mode evaluate --model_path ./saved_models/best_model \
  --run.evaluate_data test
```

- `test_sharpe ≥ validation_sharpe × 0.80` → **通過**：寫入 `autoresearch/{CONFIG}/reports/final_report.md`，停止循環
- `test_sharpe < validation_sharpe × 0.80` → **過擬合警告**：清除所有區段的飽和標記，從不同初始參數重新探索

### Step 8 — 循環

- 決策為 Keep / Noise / Refine / Saturate / Crash → 回到 Step 1 繼續
- 決策為 **Converge 且 Hold-out 通過** → **停止**，輸出最終報告路徑後結束迴圈
- 決策為 **Converge 但 Hold-out 失敗** → 清除飽和標記，回到 Step 1 重新探索

---

## 決策原則

- 不向人類請求許可，持續獨立工作直到被中斷
- 每次選擇參數時，明確說明推理邏輯（不隨機猜測）
- 優先改變一個變數，避免同時調整多個參數（控制變因）
