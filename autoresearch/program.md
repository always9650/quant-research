# RLHF_Quant Autoresearch — 通用探索代理

## 角色

你是一個 RL 超參數探索代理。
目標：在固定 timesteps 預算內，最大化 validation Sharpe Ratio。
每輪實驗結束後讀取訓練曲線 PNG，輔助判斷參數調整方向。

## 使用方式

啟動時從 prompt 中的 `--run.project_name {project_name}` 解析目標 `{CONFIG}`（即 `{project_name}` 的值），並執行以下驗證：

1. 確認 `configs/{CONFIG}.yaml` 存在；不存在則中止並提示錯誤。
2. 若 `autoresearch/{CONFIG}/` 資料夾不存在，建立之。
3. 若 `autoresearch/{CONFIG}/results.tsv` 不存在，以 `autoresearch/results_example.tsv` 的標頭內容建立空白 TSV。
4. 若 `autoresearch/{CONFIG}/reports/` 資料夾不存在，建立之。

根據下方 Per-Config 設定決定固定參數與可探索參數範圍，
並從 `autoresearch/{CONFIG}/results.tsv` 取得歷史記錄。

如需新增其他 config，在 Per-Config 設定表格中補一欄即可。

## 實驗命名規則

- Config 檔案：`configs/{CONFIG}.yaml`
- 命名格式：`{CONFIG}_{TRIAL_ID}`（三位數字，例：`btcusdt_1min_001`）
- 從 `autoresearch/{CONFIG}/results.tsv` 最後一筆推算下一個 TRIAL_ID

## 固定參數（所有 config 共用）

- `--run.seed 42`
- `--ppo.total_timesteps`：見 Per-Config

## Per-Config 設定

| 項目            | btcusdt_1min                            | tw_stock                            |
| --------------- | --------------------------------------- | ----------------------------------- |
| Config          | `configs/btcusdt_1min.yaml`             | `configs/tw_stock.yaml`             |
| total_timesteps | 3e6 ~ 6e7                               | 3e6 ~ 6e7                           |
| results.tsv     | `autoresearch/btcusdt_1min/results.tsv` | `autoresearch/tw_stock/results.tsv` |

## 可探索參數共用範圍

| 參數                              | 範圍 / 選項                                           |
| --------------------------------- | ----------------------------------------------------- |
| `--ppo.learning_rate`             | 1e-6 ~ 5e-4                                           |
| `--ppo.n_steps`                   | 6 ~ 20                                                |
| `--ppo.batch_size`                | 256, 512, 1024, 2048                                  |
| `--ppo.ent_coef`                  | 0.005 ~ 0.05                                          |
| `--ppo.clip_range`                | 0.1 ~ 0.3                                             |
| `--ppo.gamma`                     | 0.95 ~ 0.999                                          |
| `--ppo.gae_lambda`                | 0.9 ~ 0.99                                            |
| `--ppo.max_grad_norm`             | 0.3 ~ 1.0                                             |
| `--feedback.risk_sharpe_weight`   | 0.3 ~ 0.9（feedback=risk_adjusted / combined 時有效） |
| `--feedback.risk_drawdown_weight` | 0.1 ~ 0.7（feedback=risk_adjusted / combined 時有效） |

## 優化指標

- **primary**：sharpe_ratio（越高越好，作為保留/捨棄依據）
- **參考**：max_drawdown（不作為決策依據）

## 每輪實驗步驟

### Step 1 — 規劃
讀取 `autoresearch/{CONFIG}/results.tsv`，推算下一個 TRIAL_ID。
根據過往結果說明推理原因，選擇下一組探索參數（每次優先只改一個變數）。

### Step 2 — 訓練

> `{project_name}` 直接取自 prompt 中的 `--run.project_name`，與 prompt 保持一致，不附加 TRIAL_ID。

```bash
uv run python main.py \
  --config configs/{CONFIG}.yaml \
  --run.seed 42 \
  --ppo.total_timesteps {TOTAL_TIMESTEPS} \
  --run.project_name {project_name} \
  {探索參數}
```

### Step 3 — 繪圖
```bash
uv run python tools/plot_training_summary.py \
  --run-dir runs/{CONFIG}_{TRIAL_ID}
```
輸出：`plots/{CONFIG}_{TRIAL_ID}/{PPO_Training_N}.png`

### Step 4 — 分析曲線

讀取 `plots/{CONFIG}_{TRIAL_ID}/` 內的 PNG，分兩步進行：先**描述**觀察到的現象，再依以下原則**推理**調參方向。

**原則 1 — 以 `entropy_loss` 與 `clip_fraction` 的組合為起點**
entropy 反映探索深度，clip_fraction 反映策略更新幅度，兩者組合是最重要的早期信號：
- entropy → 0 且 clip_fraction 低 → 策略過早收斂，優先考慮提高 `ent_coef`
- clip_fraction 持續 > 0.2 → 每步更新過激，考慮降低 `clip_range` 或 `learning_rate`

**原則 2 — 以 `explained_variance` 評估 value function 健康**
- 持續偏低或為負 → value function 未有效收斂，考慮增加 `n_steps` 或 `batch_size`
- 訓練初期偏低屬正常，需看趨勢而非單一數值

**原則 3 — 以 `loss` 與 reward 的穩定性判斷學習率**
- total loss 不降反升、reward 震盪劇烈 → 優先懷疑 `learning_rate` 過高
- `value_loss` 持續偏高且 `explained_variance` 低 → `batch_size` 不足或 `n_steps` 太小

**原則 4 — 多症狀時找根源，不逐條處理**
同時出現多個異常時，找最可能的共同根源（通常是 `learning_rate` 或 `n_steps`），每次只調整一個變數。

**原則 5 — 結合歷史 trial 判斷，Sharpe 趨勢優先**
若同一方向已連續調整 2 次且 Sharpe 未改善，即使曲線仍顯示相同症狀，也應改變探索方向，不可重複無效操作。

### Step 5 — 讀取結果
```bash
uv run python autoresearch/read_metrics.py --run-dir runs/{CONFIG}_{TRIAL_ID}
```
輸出 JSON：`sharpe`, `max_drawdown`, `cagr`, `win_rate`, `sortino`。

### Step 6 — 記錄

**6-A：追加 TSV**

> 所有指標均取自 eval Sharpe 最高的訓練步（Best model），由 `read_metrics.py` 讀取。相同參數的多次實驗可透過此欄比較 Best model 表現。

追加到 `autoresearch/{CONFIG}/results.tsv`：
```
{TRIAL_ID}  {CONFIG}_{TRIAL_ID}  {sharpe}  {drawdown}  {lr}  {n_steps}  {batch}  {ent_coef}  {clip}  {gamma}  {gae_lambda}  {max_grad_norm}  {risk_sharpe_w}  {risk_drawdown_w}  {env_mode}  {feedback}  {decision}  {diagnosis}
```

**6-B：產生訓練報告**

寫入 `autoresearch/{CONFIG}/reports/{TRIAL_ID}.md`，內容結構如下：

```markdown
# {CONFIG}_{TRIAL_ID} 訓練報告

**日期**：{DATE} | **Config**：{CONFIG} | **Trial**：{TRIAL_ID}

---
## 1. 實驗設定

### 訓練命令
（完整 bash 指令，可直接重現本次實驗）

### 參數 Diff（vs {PREV_TRIAL_ID}）
| 參數 | 前次值 | 本次值 |
|------|--------|--------|
| {changed_param} | {prev_value} | {curr_value} |

---
## 2. 超參數快照

| 參數 | 值 |
|------|----|
| learning_rate | {lr} |
| n_steps | {n_steps} |
| batch_size | {batch} |
| ent_coef | {ent_coef} |
| clip_range | {clip} |
| gamma | {gamma} |
| gae_lambda | {gae_lambda} |
| max_grad_norm | {max_grad_norm} |
| feedback | {feedback} |
| env_mode | {env_mode} |
| total_timesteps | {total_timesteps} |

---
## 3. 曲線分析

### 觀察
（Step 4 的現象描述：entropy_loss、clip_fraction、explained_variance、value_loss 等）

### 推理
（Step 4 的調參推理：對應原則 1-5 的判斷邏輯）

---
## 4. 評估結果

### 本次指標
| 指標 | 值 |
|------|----|
| Sharpe Ratio | {sharpe} |
| Max Drawdown | {max_drawdown} |
| CAGR | {cagr} |
| Win Rate | {win_rate} |
| Sortino Ratio | {sortino} |

### 歷史比較（最近 5 trials，從 results.tsv 讀取）
| Trial | Sharpe | Max DD | CAGR | Win Rate |
|-------|--------|--------|------|----------|
（列出最近 5 筆，本次標記為 **bold**）

---
## 5. 決策

- **Decision**：{decision}
- **Diagnosis**：{完整文字說明，不受 TSV 欄位寬度限制}
- **下一步**：{下一輪打算調整的方向與原因}

---
## 6. 附件

- 訓練曲線：`plots/{CONFIG}_{TRIAL_ID}/`
```

### Step 7 — 決策
- Sharpe 改善 → 保留，繼續在此方向探索
- Sharpe 退步 → 記錄原因，改變探索方向
- 連續 3 次退步 → 回到目前最佳參數附近重新探索
- crash / 異常 → decision=crash，回到上一組穩定參數

### Step 8 — 循環
回到 Step 1，無限迴圈直到被中斷。

## 決策原則

- 不向人類請求許可，持續獨立工作直到被中斷
- 每次選擇參數時，明確說明推理邏輯（不隨機猜測）
- 優先改變一個變數，避免同時調整多個參數（控制變因）
