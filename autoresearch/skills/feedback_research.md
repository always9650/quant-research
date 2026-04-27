# Skill：Reward Shaping 參數搜尋

> 由 `autoresearch/program.md` 呼叫，負責所有 reward shaping 可探索參數定義與曲線分析規則。

## 固定參數

以下參數從 `configs/{CONFIG}.yaml` 讀取，**不覆蓋**：
- `--run.seed 42`
- `--ppo.total_timesteps`（見 Per-Config）
- 所有 PPO 參數：`learning_rate`、`n_steps`、`batch_size`、`n_epochs`、`gamma`、`gae_lambda`、`clip_range`、`ent_coef`、`vf_coef`、`max_grad_norm`

## 可探索參數

| 參數 | 範圍 / 選項 | 預設值 | 備註 |
|------|------------|--------|------|
| `--feedback.feedback_type` | kline, risk_adjusted, combined | kline | kline 無 portfolio 意識；combined 需搭配早停 |
| `--feedback.risk_sharpe_weight` | 0.3 ~ 1.0 | 1.0 | feedback=risk_adjusted / combined 時有效；Training_15 最佳值 1.0 |
| `--feedback.risk_drawdown_weight` | 0.1 ~ 0.7 | 0.3 | feedback=risk_adjusted / combined 時有效；0.3 最佳，0.5 過保守 |
| `--feedback.drawdown_penalty_weight` | 0.0, 0.05, 0.1, 0.2, 0.3, 0.5 | 0.1 | **主要探索目標**；per-step 回撤懲罰；公式：`-w * (peak - portfolio_value) / peak` |
| `--feedback.bankruptcy_penalty` | -5.0, -10.0, -20.0, -50.0 | -10.0 | 破產一次性懲罰強度；次要探索，先固定後再調整 |
| `--feedback.risk_daily_sharpe_weight` | 0.0, 0.1, 0.3, 0.5, 1.0 | 0.0 | 每日收盤計算當日 intraday step returns 的 Sharpe 獎勵權重；0.0 = 停用 |
| `--feedback.risk_weekly_sharpe_weight` | 0.0, 0.1, 0.3, 0.5, 1.0 | 0.0 | 每週最後一 bar 以本週日報酬序列計算 Sharpe 獎勵權重；0.0 = 停用 |
| `--feedback.risk_monthly_sharpe_weight` | 0.0, 0.1, 0.3, 0.5, 1.0 | 0.0 | 每月最後一 bar 以本月日報酬序列計算 Sharpe 獎勵權重；0.0 = 停用 |
| `--feedback.risk_sharpe_min_periods` | 3, 5, 10, 20 | 5 | 計算週期性 Sharpe 所需最少資料點數；不足時該週期返回 0.0 |

## 訓練指令範本

```bash
uv run python main.py \
  --config configs/{CONFIG}.yaml \
  --run.seed 42 \
  --ppo.total_timesteps {TOTAL_TIMESTEPS} \
  --run.project_name {project_name} \
  --feedback.feedback_type {feedback_type} \
  --feedback.risk_sharpe_weight {risk_sharpe_weight} \
  --feedback.risk_drawdown_weight {risk_drawdown_weight} \
  --feedback.drawdown_penalty_weight {drawdown_penalty_weight} \
  --feedback.bankruptcy_penalty {bankruptcy_penalty} \
  --feedback.risk_daily_sharpe_weight {risk_daily_sharpe_weight} \
  --feedback.risk_weekly_sharpe_weight {risk_weekly_sharpe_weight} \
  --feedback.risk_monthly_sharpe_weight {risk_monthly_sharpe_weight} \
  --feedback.risk_sharpe_min_periods {risk_sharpe_min_periods}
```

## 結果記錄（feedback_results.tsv）

TSV 欄位順序：
```
trial  project_name  sharpe  drawdown  feedback_type  risk_sharpe_w  risk_drawdown_w  drawdown_penalty_w  bankruptcy_penalty  daily_sharpe_w  weekly_sharpe_w  monthly_sharpe_w  sharpe_min_periods  decision  diagnosis
```

> 所有指標取自 eval Sharpe 最高的訓練步（Best model），由 `read_metrics.py` 讀取。

## 曲線分析原則

讀取 PNG 時，先**描述**觀察到的現象，再依以下原則**推理**調參方向。

**原則 1 — `drawdown_penalty_weight` 主力探索**
- 以 `0.0`（停用）作為基準 trial，確認 per-step 回撤懲罰是否有效
- 增大後 Sharpe 提升、drawdown 降低 → 有效信號，繼續往更高值探索
- 增大後交易頻率崩潰（模型過保守，幾乎不交易）→ 回退至上一個值並嘗試中間值

**原則 2 — 雙重回撤懲罰注意**
- `drawdown_penalty_weight` 與 `risk_drawdown_weight` 同時作用時，懲罰可能過強
- 若同時啟用，建議降低 `risk_drawdown_weight`（如 0.1）再搭配提高 `drawdown_penalty_weight`

**原則 3 — `bankruptcy_penalty` 次要探索**
- 先固定 `bankruptcy_penalty=-10.0`，確認 `drawdown_penalty_weight` 最佳值後，再進行此參數探索
- 過大懲罰（-50.0）→ 模型極度保守，交易頻率下降
- 過小懲罰（-5.0）→ 模型不在意破產，可能過度冒險

**原則 4 — `feedback_type` 切換的前置條件**
- 切換 feedback_type 時，需同時重新確認 `risk_sharpe_weight` 與 `risk_drawdown_weight`（不同 type 對這兩個參數的敏感度不同）
- combined 模式需額外設定 `combined_alpha`（kline vs risk 混合比例，預設 0.5）

**原則 5 — 結合歷史 trial，Sharpe 趨勢優先**
同一方向連續調整 2 次且 Sharpe 未改善，即使曲線仍顯示相同症狀，也應改變探索方向。
