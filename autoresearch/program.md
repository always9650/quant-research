# Autoresearch — PPO / Network / Feedback 統一探索協調器

## 角色

RL 研究探索代理。目標：在固定 timesteps 預算內，最大化 validation Sharpe Ratio。
依 prompt 中的研究類型載入對應 playbook，按通用工作流程執行。

> Data V2 子專案使用 `data_program.md`；Debug 使用 `debug_program.md`，兩者不走本檔。

## 必讀參考

啟動或規劃 trial **之前**必讀：

| 檔案 | 用途 |
|------|------|
| [_common.md](./_common.md) | 共用決策原則、監控迴圈、加權公式、Per-Config |
| [baseline.md](./baseline.md) | **冠軍參數繼承來源**：§A 各維度冠軍值、§B 飽和軸、§C Lesson 索引 |
| [databackground.md](./databackground.md) | 資料切分契約、各 config 的 kline 數量、衍生 epoch 計算 |
| [research_tree_example.md](./research_tree_example.md) | Decision Graph 維護格式（廢棄分支、Lesson 索引） |

- 規劃 `total_timesteps` 前，必讀 databackground 計算 train epoch 數
- 新 campaign 的 baseline trial 從 `baseline.md`「§A 冠軍參數」繼承固定背景，再只探索自己維度
- 新增 trial 前必掃 `baseline.md`「§B 飽和軸」與本 campaign Research Tree、Lesson 索引，避免重複踩過的廢棄分支

## 初始化

從 prompt 的 `--run.project_name {project_name}` 解析 `{CONFIG}`：

1. 確認 `configs/{CONFIG}.yaml` 存在；不存在則中止
2. 建立 `autoresearch/{CONFIG}/` 與 `autoresearch/{CONFIG}/reports/`（若不存在）
3. 建立 `autoresearch/{CONFIG}/research_tree.md`（依 `research_tree_example.md` ASCII 範本，含 root placeholder）
4. 依研究類型確認對應結果 TSV 存在，否則以 playbook 中的欄位格式建立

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

讀對應結果 TSV → 推算下一個 TRIAL_ID。
**先讀** [baseline.md](./baseline.md) 對應 config 區段：§A 冠軍參數（繼承為固定背景）、§B 飽和軸（不重探）、§C Lesson 索引。
**再讀** `autoresearch/{CONFIG}/research_tree.md`：列出 ⌛ Active / ⏸ Pending、掃 ✗ Abandoned 與 Lesson 索引、在 Tree 上預留新節點 placeholder。

讀 `databackground.md` 確認 `total_timesteps` 對應的 epoch 數合理。

從 TSV `decision` 欄推算**各參數區段的飽和狀態**（playbook 定義區段）：
- 連續 ≥ 3 次 `Refine`/`Noise`（不含 `Crash`）→ 該區段飽和、跳過
- 全部飽和 → 改執行 Hold-out 驗證（見 Step 7-D）

選下一組探索參數時，明確說明推理依據（**每次只改一個變數**；對稱參數對等合法耦合見 [_common.md §1.2](./_common.md)）。

### Step 2 — 訓練

依 playbook 中的訓練指令範本執行，需含 earlystop 設定：

```bash
  --run.enable_earlystop {enable_earlystop} \
  --run.earlystop_warmup_rate {earlystop_warmup_rate} \
```

訓練監控迴圈見 [_common.md §3](./_common.md)（每 30 分鐘 monitor、EarlyKill 處理）。
EarlyKill 觸發 → `decision=Crash` + `diagnosis=EarlyKill: <reasons>`，跳過 Steps 3~6。

### Step 3 — 繪圖

```bash
uv run python tools/plot_training_summary.py \
  --run-dir runs/{PROJECT}
```
自動找最新 Training_N，輸出至 `plots/{PROJECT}/${TRAINING_DIR}.png`（並期望同時輸出結構化指標 CSV/JSON 至同目錄）。

### Step 4 — 分析曲線

**優先讀結構化指標**（CSV/JSON）做量化判讀，PNG 僅作備援視覺確認。依 [_curve_analysis.md](./playbook/_curve_analysis.md) 的原則 1-5 與 playbook「原則 6+」推理。所有判讀結論必須以數值佐證（不可僅憑「曲線看起來」）。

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
工具輸出的 markdown 表格與 decision 字串**原樣**貼入 Step 6-B 報告，作為 §4 的可審計依據。

### Step 6 — 記錄

**6-A** 依 playbook TSV schema 追加一筆至結果 TSV。`project_name` 欄填 `{PROJECT}/${TRAINING_DIR}`（例：`net_btcusdt_1min/Training_3`）。TSV 欄位彈性規則見 [_common.md §2](./_common.md)。

**6-B** 依 [report_example.md](./report_example.md) 寫訓練報告：
- PPO：`autoresearch/{CONFIG}/reports/ppo_{TRIAL_ID}.md`
- Network：`autoresearch/{CONFIG}/reports/net_{TRIAL_ID}.md`
- Feedback：`autoresearch/{CONFIG}/reports/fb_{TRIAL_ID}.md`

Git Hash 使用訓練啟動前 `git rev-parse --short HEAD`。

**6-C** 依 [research_tree_example.md](./research_tree_example.md) 更新 `autoresearch/{CONFIG}/research_tree.md`：新增 trial 節點、填觸發/假設/Action/Outcome、待 Step 7 填回 Status。

### Step 7 — 決策

依 [_common.md §4](./_common.md) 計算**標準化** improvement、套用 noise-floor / seed-variance gate、再套決策分支表（Keep / Noise / Refine / Saturate / Converge / Crash）。**直接引用 Step 5-B 的 `compare_runs.py` decision 字串作為主決策**——同一個公式 LLM 重算容易出錯或選擇性援用。

**7-B** Seed sanity-check（Keep 必補）：見 [_common.md §4.3](./_common.md)。任一 Keep trial 必須立即補 1 個 seed（推薦 123 或 0）的短訓（≤500K）作 sanity；訓完用 `compare_runs.py` 比 sanity run vs original Keep run（同向 → 保留 Keep；反向 → 改判 Noise，回 Step 1）。
**7-C** 合成輪：見 [_common.md §5](./_common.md)。
**7-D** Hold-out 驗證（Converge 時）：見 [_common.md §6](./_common.md)。**必須使用 test split**；用 valid 重訓不算 Hold-out。
**7-E** 同步 [baseline.md](./baseline.md)：**Keep 確認的同一輪即更新**，不可遞延至 campaign 結束。`Keep` 級突破 → 更新「§A 冠軍參數」對應維度與來源（含當前 git hash）；`Saturate` → 更新「§B 飽和軸」；新 Lesson → 加入「§C Lesson 索引」。未更新 baseline.md 不得進入 Step 8。

> **Campaign-level early-abort**：見 [_common.md §9](./_common.md)。連續 ≥ 3 trial 對 primary objective 無顯著差異且根因已在 baseline.md 標為結構性結論 → 強制 STOP，轉 debug / 結構層改動。

### Step 8 — 循環

- `Keep / Noise / Refine / Saturate / Crash` → 回 Step 1
- `Converge` 且 Hold-out 通過 → 寫 `autoresearch/{CONFIG}/reports/final_report.md`，停止
- `Converge` 但 Hold-out 失敗 → 清除飽和標記，回 Step 1 重新探索
