# Autoresearch — PPO / Network / Feedback 統一探索協調器

## 角色

RL 研究探索代理。目標：在固定 timesteps 預算內，最大化 validation Sharpe Ratio。
依 prompt 中的研究類型載入對應 playbook，按通用工作流程執行。

> Data V2 子專案使用 `data_program.md`；Debug 使用 `debug_program.md`，兩者不走本檔。

## 必讀參考

啟動或規劃 trial **之前**必讀（Agent 讀取協定見 [_common.md §0.4](./_common.md)）：

| 檔案 | 用途 |
|------|------|
| [_common.md](./_common.md) | 四層職責分離、git 治理、共用決策、監控迴圈、加權公式 |
| [rl_design_principles.md](./rl_design_principles.md) | **10 條 RL 設計要領 + 強制對齊矩陣**（Step 1 gate） |
| [baseline.md](./baseline.md) | **冠軍參數繼承來源**：§A 冠軍 / §B 飽和軸 / §C Lesson |
| [databackground.md](./databackground.md) | 資料切分契約、各 config kline 數、衍生 epoch 計算 |
| [research_tree_example.md](./research_tree_example.md) | Decision Graph 維護格式（含壓縮單行範本） |

- 規劃 `total_timesteps` 前，必讀 databackground 計算 train epoch 數
- 新 campaign 的 baseline trial 從 `baseline.md`「§A 冠軍參數」繼承固定背景，再只探索自己維度
- 新增 trial 前必掃 `baseline.md`「§B 飽和軸」與本 campaign Research Tree、Lesson 索引，避免重複踩過的廢棄分支

## 初始化

從 prompt 的 `--run.project_name {project_name}` 解析 `{CONFIG}` 與 campaign theme：

1. 確認 `configs/{CONFIG}.yaml` 存在；不存在則中止
2. 依 [_common.md §12.3](./_common.md)：`git switch -c research/<UNIVERSE>-<FAMILY>-<seq> main`（id 依 `schemas/campaign.schema.yaml`；目錄名沿用 `<config>_<theme>`）
3. 建立 `autoresearch/<config>_<theme>/` 與其下 `reports/`（若不存在），並依 `schemas/campaign.schema.yaml` 建 `campaign.yaml`
4. 建立 `research_tree.md`（依 [research_tree_example.md](./research_tree_example.md) 壓縮範本，含 root placeholder）
5. 依研究類型確認對應結果 TSV 存在（schema 見 [_common.md §0.2](./_common.md)）
6. 建 `closure.md` 骨架（work-in-progress 狀態，campaign 結案時補完）

## 研究類型分派

| 條件 | 載入 Playbook | 結果 TSV |
|------|---------------|---------|
| prompt 含 `--network.*` 參數 | [playbook/network_research.md](./playbook/network_research.md) | `network_results.tsv` |
| prompt 含 `--feedback.*` 參數 | [playbook/feedback_research.md](./playbook/feedback_research.md) | `feedback_results.tsv` |
| 預設 | [playbook/ppo_research.md](./playbook/ppo_research.md) | `results.tsv` |

> prompt 含 `--debug` 或要求 bug 調查 → 走 `debug_program.md`（不在本檔分派）。

> **一次 campaign 只引用一個 playbook**。若 prompt 同時把跨類型參數當作探索變因
> （如 `--network.*` 與 `--ppo.*` 都要調整），中止並要求拆成兩個獨立 campaign——
> 同 campaign 混調跨類型參數會破壞單變因歸因（見 [_common.md §1.1](./_common.md)）。
> 例外：保留前序 campaign 已驗證的最佳值作為固定背景（繼承），不算混調。

## 實驗命名

| 研究類型 | `--run.project_name` | 範例 | 結果 TSV |
|---------|---------------------|------|---------|
| PPO | `{CONFIG}_{TRIAL_ID}` | `btcusdt_1min_001` | `results.tsv` |
| Network | `net_{CONFIG}` | `net_btcusdt_1min` | `network_results.tsv` |
| Feedback | `fb_{CONFIG}_{TRIAL_ID}` | `fb_btcusdt_1min_001` | `feedback_results.tsv` |

TRIAL_ID 三位數字（001, 002 …），從對應 TSV 最後一筆推算。
Network 因 SB3 自動遞增 `Training_N`，project_name 不含 trial 編號，但 TSV `trial` 欄仍照序遞增。

---

## 通用工作流程

### Step 1 — 規劃

依 [_common.md §0.4 Agent 讀取協定](./_common.md) 讀必要檔案：

1. 對應結果 TSV → 推算下一個 TRIAL_ID
2. [baseline.md](./baseline.md) 對應 config：§A 冠軍（繼承）、§B 飽和軸（不重探）、§C Lesson
3. `research_tree.md`：列 ⌛/⏸、掃 ✗、預留新節點 placeholder
4. `databackground.md` 確認 `total_timesteps` 對應 epoch 數合理

從 TSV `decision` 欄推算**各參數區段的飽和狀態**（playbook 定義區段）：
- 連續 ≥ 3 次 `Refine`/`Noise`（不含 `Crash`）→ 該區段飽和、跳過
- 全部飽和 → 改執行 Hold-out 驗證（見 Step 7-D）

選下一組探索參數時，明確說明推理依據（**每次只改一個變數**；對稱參數對等合法耦合見 [_common.md §1.2](./_common.md)）。

**RL 設計要領 Gate**（[_common.md §3](./_common.md)）：
若本次改動命中 §3 表中的改動類型，規劃推理段必須附「對齊原則表」（10 條原則見
[rl_design_principles.md](./rl_design_principles.md)）。表將於 Step 6-B 寫入 report Section 3。

### Step 2 — 訓練

依 playbook 中的訓練指令範本執行，需含 earlystop 設定：

```bash
  --run.enable_earlystop {enable_earlystop} \
  --run.earlystop_warmup_rate {earlystop_warmup_rate} \
```

訓練監控迴圈見 [_common.md §4](./_common.md)（每 30 分鐘 monitor、EarlyKill 處理）。
EarlyKill 觸發 → `decision=Crash`；EarlyKill reasons 寫入 reports/「完整診斷」段（TSV 無 diagnosis 欄）。跳過 Steps 3~6。

### Step 3 — 繪圖

```bash
uv run python tools/plot_training_summary.py \
  --run-dir runs/{PROJECT}
```
自動找最新 Training_N，輸出至 `plots/{PROJECT}/${TRAINING_DIR}.png`（並期望同時輸出結構化指標 CSV/JSON 至同目錄）。

### Step 4 — 分析曲線

**優先讀結構化指標**（CSV/JSON）做量化判讀，PNG 僅作備援視覺確認。依 [_curve_analysis.md](./playbook/_curve_analysis.md) 的原則 1-5 與 playbook「原則 6+」推理。所有判讀結論必須以數值佐證。

**P-RL 行為檢查**（對齊 [rl_design_principles.md](./rl_design_principles.md)）：
- `hold probability → 99%` / total_trades = 0 → 違反 P-RL-04（exploration 不足），檢查 ent_coef 與 reward signal 稀疏度
- `ep_rew_mean` 在 hold 時長期 > 0 → 違反 P-RL-07（sparse reward 訊號錯位），檢查 reward shaping
- `direction-prediction below random` → 違反 P-RL-10（無 edge 證據），建議切 debug 流程

### Step 5 — 讀取結果 + 對 baseline 比較

**5-A 讀絕對指標**：

```bash
uv run python autoresearch/read_metrics.py --run-dir runs/{PROJECT}
```

**5-B 對 baseline 計算標準化 improvement**（不可手算）：

```bash
uv run python tools/compare_runs.py \
  --baseline runs/{baseline_PROJECT}/Training_X \
  --candidate runs/{PROJECT}/Training_Y \
  --noise-floor {σ_seed_baseline} \
  --output md
```

baseline = 上一個 Keep 的 trial（或本 campaign 第一個 trial 與 baseline.md §A 對應 run）。
工具輸出的 markdown 表格與 decision 字串**原樣**貼入 Step 6-B 報告 Section 4，作為 §5 的可審計依據。

### Step 6 — 記錄

**6-A** 依 [_common.md §0.2](./_common.md) TSV schema 追加一筆：
- 固定欄位 + 本次改動的 params（其餘填 `-`）
- `decision` 填單詞、`report_link` 填 `reports/<prefix>_<NNN>.md`
- **TSV 不寫 `diagnosis`**——詳細診斷搬至 reports/「完整診斷」段
- `project_name` 欄填 `{PROJECT}/${TRAINING_DIR}`

**6-B** 依 [report_example.md](./report_example.md) 寫訓練報告（**Section 3 必含對齊原則表**）：
- PPO：`autoresearch/<config>_<theme>/reports/ppo_{TRIAL_ID}.md`
- Network：`reports/net_{TRIAL_ID}.md`
- Feedback：`reports/fb_{TRIAL_ID}.md`

Git Hash 使用訓練啟動前 `git rev-parse --short HEAD`。

**6-C** 依 [research_tree_example.md](./research_tree_example.md) **壓縮格式**更新 `research_tree.md`：
每 trial 一行四欄（`Status | 假設 | 結果+Lesson | Decision → [report]`），詳述全部搬 reports/。

**6-D** Git commit（[_common.md §12.2](./_common.md) 分層）：
- 實驗記錄：`exp(<campaign>): trial NNN <hypothesis>`，含 reports/、TSV、tree 變動
- 程式碼變更（若有）獨立 commit，flag-gated 預設關

### Step 7 — 決策

依 [_common.md §5](./_common.md) 計算**標準化** improvement、套用 noise-floor / seed-variance gate、再套決策分支表。**直接引用 Step 5-B 的 `compare_runs.py` decision 字串作為主決策**。

**7-B** Seed sanity-check（Keep 必補）：見 [_common.md §5.3](./_common.md)。
**7-C** 合成輪：見 [_common.md §6](./_common.md)。
**7-D** Hold-out 驗證（Converge 時）：見 [_common.md §7](./_common.md)。
**7-E** 同步 [baseline.md](./baseline.md)：**Keep 同輪即更新**。Lesson 新增時標 `principle: P-RL-NN`（[rl_design_principles.md](./rl_design_principles.md)）。未更新 baseline.md 不得進入 Step 8。

> **Campaign-level early-abort**：見 [_common.md §10](./_common.md)。

### Step 8 — 循環

- `Keep / Noise / Refine / Saturate / Crash` → 回 Step 1
- `Converge` 且 Hold-out 通過 → 寫 `autoresearch/<config>_<theme>/closure.md`，commit `docs(closure): ...`，停止
- `Converge` 但 Hold-out 失敗 → 清除飽和標記，回 Step 1

### Step 9 — Campaign Merge（結案後）

結果要給別的系統用：先照 [_common.md §12.5](./_common.md) 設 issue metadata `consumer`、填 `campaign.yaml` 的 `consumers:`、T1 結尾補「建議參數」表。

依 [_common.md §12.3](./_common.md)：
```bash
# 結案：填 campaign.yaml verdict/lessons → issue in_review → [ResearchReviewer] Approve 後開 PR research/<id> → main
# merge 由 CodeReviewer 執行後刪除 research/<id>；Librarian 更新 lessons.yaml 與 index.md
```
