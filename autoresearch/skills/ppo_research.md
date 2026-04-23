# Skill：PPO 超參數搜尋

> 由 `autoresearch/program.md` 呼叫，負責 PPO 可探索參數定義與曲線分析規則。

## 實驗命名

- 格式：`{CONFIG}_{TRIAL_ID}`（三位數字，例：`btcusdt_1min_001`）
- TRIAL_ID 從 `autoresearch/{CONFIG}/results.tsv` 最後一筆推算

## 固定參數

| 參數 | 值 |
|------|----|
| `--run.seed` | 42 |
| `--ppo.total_timesteps` | 見 Per-Config（3e6 ~ 6e7） |
| `--run.enable_earlystop` | true（btcusdt_1min 必要條件，50x 槓桿下不啟用必然後期崩潰） |

## 可探索參數

| 參數 | 範圍 / 選項 | 備註 |
|------|------------|------|
| `--ppo.learning_rate` | 1e-6 ~ 5e-4 | 對數尺度搜尋；已確認邊界：< 0.00003 不交易，> 0.0003 爆倉 |
| `--ppo.n_steps` | 4096, 8192, 16384, 32768 | 離散選項；8192 已確認短視，16384 為最佳 |
| `--ppo.batch_size` | 512, 1024, 2048, 4096, 8192 | 離散選項；2048 已確認不穩定，4096 為最佳 |
| `--ppo.ent_coef` | 0.005 ~ 0.05 | 已確認邊界：< 0.01 不交易，> 0.03 過擬合 |
| `--ppo.clip_range` | 0.1 ~ 0.3 | 已確認：0.15 最佳，0.2 後期不穩定 |
| `--ppo.gamma` | 0.95 ~ 0.999 | 已確認：0.97 短視，0.99 最佳 |
| `--ppo.gae_lambda` | 0.9 ~ 0.99 | 已確認：0.98 在高槓桿下偏差大，0.95 最佳 |
| `--ppo.max_grad_norm` | 0.3 ~ 1.0 | 已確認：0.2 削弱學習，0.5 最佳 |
| `--feedback.feedback_type` | kline, risk_adjusted, combined | kline 無 portfolio 意識；combined 最佳（需搭配早停） |
| `--feedback.risk_sharpe_weight` | 0.3 ~ 1.0 | feedback=risk_adjusted / combined 時有效；1.0 為 Training_15 最佳值 |
| `--feedback.risk_drawdown_weight` | 0.1 ~ 0.7 | feedback=risk_adjusted / combined 時有效；0.3 最佳，0.5 過保守 |

## 訓練指令範本

```bash
uv run python main.py \
  --config configs/{CONFIG}.yaml \
  --run.seed 42 \
  --ppo.total_timesteps {TOTAL_TIMESTEPS} \
  --run.project_name {project_name} \
  {探索參數}
```

## 結果記錄（results.tsv）

TSV 欄位順序：
```
trial  project_name  sharpe  drawdown  lr  n_steps  batch  ent_coef  clip  gamma  gae_lambda  max_grad_norm  risk_sharpe_w  risk_drawdown_w  env_mode  feedback  decision  diagnosis
```

> 所有指標取自 eval Sharpe 最高的訓練步（Best model），由 `read_metrics.py` 讀取。

## 曲線分析 5 原則

讀取 PNG 時，先**描述**觀察到的現象，再依以下原則**推理**調參方向。

**原則 1 — `entropy_loss` 與 `clip_fraction` 組合（最重要的早期信號）**
- entropy → 0 且 clip_fraction 低 → 策略過早收斂 → 提高 `ent_coef`
- clip_fraction 持續 > 0.2 → 更新過激 → 降低 `clip_range` 或 `learning_rate`

**原則 2 — `explained_variance` 評估 value function**
- 持續偏低或為負 → value function 未收斂 → 增加 `n_steps` 或 `batch_size`
- 訓練初期偏低屬正常，看趨勢而非單點

**原則 3 — loss 穩定性判斷學習率**
- total loss 不降反升、reward 震盪劇烈 → `learning_rate` 過高
- `value_loss` 持續偏高且 `explained_variance` 低 → `batch_size` 不足或 `n_steps` 太小

**原則 4 — 多症狀時找根源**
同時出現多個異常時，找最可能的共同根源（通常是 `learning_rate` 或 `n_steps`），每次只調整一個變數。

**原則 5 — 結合歷史 trial，Sharpe 趨勢優先**
同一方向連續調整 2 次且 Sharpe 未改善，即使曲線仍顯示相同症狀，也應改變探索方向。
