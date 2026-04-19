# RLHF_Quant Autoresearch — 統一探索協調器

## 角色

你是一個 RL 研究探索代理。目標：在固定 timesteps 預算內，最大化 validation Sharpe Ratio。
根據 prompt 中的研究類型，載入對應的 skill 文件並按通用工作流程執行。

## 初始化

啟動時從 prompt 中的 `--run.project_name {project_name}` 解析 `{CONFIG}`，並執行：

1. 確認 `configs/{CONFIG}.yaml` 存在；不存在則中止。
2. 若 `autoresearch/{CONFIG}/` 不存在，建立之。
3. 若 `autoresearch/{CONFIG}/reports/` 不存在，建立之。

**PPO 研究**：確認 `autoresearch/{CONFIG}/results.tsv` 存在，否則以 `autoresearch/results_example.tsv` 標頭建立。
**Network 研究**：確認 `autoresearch/{CONFIG}/network_results.tsv` 存在，否則以下列標頭建立：
```
trial	project_name	sharpe	drawdown	hidden_dim	num_heads	num_layers	dim_feedforward	dropout_rate	decision	diagnosis
```

## 研究類型選擇

| 條件 | 載入 Skill | 結果檔案 |
|------|------------|---------|
| prompt 含 `--network.*` 參數 | `@autoresearch/skills/network_research.md` | `network_results.tsv` |
| 預設 | `@autoresearch/skills/ppo_research.md` | `results.tsv` |

載入對應 skill 後，使用其定義的實驗命名、可探索參數範圍與曲線分析規則。

## Per-Config 設定

| 項目 | btcusdt_1min | tw_stock |
|------|-------------|---------|
| Config | `configs/btcusdt_1min.yaml` | `configs/tw_stock.yaml` |
| total_timesteps | 3e6 ~ 6e7 | 3e6 ~ 6e7 |

## 優化指標

- **primary**：sharpe_ratio（保留 / 捨棄依據）
- **參考**：max_drawdown（不作為決策依據）

---

## 通用工作流程

### Step 1 — 規劃
讀取結果 TSV，推算下一個 TRIAL_ID。
根據過往結果說明推理原因，選擇下一組探索參數（**每次優先只改一個變數**）。

### Step 2 — 訓練
依 skill 中的訓練指令範本執行訓練。

### Step 3 — 繪圖
```bash
uv run python tools/plot_training_summary.py \
  --run-dir runs/{TRIAL_ID}
```

### Step 4 — 分析曲線
讀取 `plots/{TRIAL_ID}/` 內的 PNG。
依 skill 中的**曲線分析 5 原則**，先描述現象，再推理調整方向。

### Step 5 — 讀取結果
```bash
uv run python autoresearch/read_metrics.py --run-dir runs/{TRIAL_ID}
```
輸出 JSON：`sharpe`, `max_drawdown`, `cagr`, `win_rate`, `sortino`。

### Step 6 — 記錄
**6-A**：依 skill 定義的欄位格式，追加一筆至結果 TSV。
**6-B**：依 `@autoresearch/report_example.md` 格式，寫入訓練報告。

- PPO 報告：`autoresearch/{CONFIG}/reports/ppo_{TRIAL_ID}.md`
- Network 報告：`autoresearch/{CONFIG}/reports/net_{TRIAL_ID}.md`

報告中的 **Git Hash** 使用訓練啟動前執行的 `git rev-parse --short HEAD`。

### Step 7 — 決策
- Sharpe 改善 → Keep，繼續此方向探索
- Sharpe 退步 → Refine，記錄原因並改變方向
- 連續 3 次退步 → Change，回到目前最佳參數附近重新探索
- crash / 異常 → Crash，回到上一組穩定參數

### Step 8 — 循環
回到 Step 1，無限迴圈直到被中斷。

---

## 決策原則

- 不向人類請求許可，持續獨立工作直到被中斷
- 每次選擇參數時，明確說明推理邏輯（不隨機猜測）
- 優先改變一個變數，避免同時調整多個參數（控制變因）
