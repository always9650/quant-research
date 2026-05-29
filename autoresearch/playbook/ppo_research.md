# Playbook：PPO 超參數搜尋

> 由 `autoresearch/program.md` 引用。共用規則見 [_common.md](../_common.md)；曲線分析原則 1-5 見 [_curve_analysis.md](_curve_analysis.md)。

## 固定參數

| 參數 | 值 |
|------|----|
| `--run.seed` | 42 |
| `--ppo.total_timesteps` | 見 `_common.md` Per-Config |
| `--run.enable_earlystop` | true |
| `--run.earlystop_warmup_rate` | 0.3（預設）；程式碼修改後降至 0.05~0.1（不入 TSV） |

## 可探索參數

| 參數 | 範圍 / 選項 | 備註 |
|------|------------|------|
| `--ppo.learning_rate` | 1e-6 ~ 5e-4 | 對數尺度；邊界：< 3e-5 不交易、> 3e-4 爆倉 |
| `--ppo.n_steps` | 4096, 8192, 16384, 32768 | 8192 短視；16384 為最佳 |
| `--ppo.batch_size` | 512, 1024, 2048, 4096, 8192 | 2048 不穩定；4096 為最佳 |
| `--ppo.ent_coef` | 0.005 ~ 0.05 | < 0.01 不交易；> 0.03 過擬合 |
| `--ppo.clip_range` | 0.1 ~ 0.3 | 0.15 最佳；0.2 後期不穩定 |
| `--ppo.gamma` | 0.95 ~ 0.999 | 0.97 短視；0.99 最佳 |
| `--ppo.gae_lambda` | 0.9 ~ 0.99 | 0.98 高槓桿下偏差大；0.95 最佳 |
| `--ppo.max_grad_norm` | 0.3 ~ 1.0 | 0.2 削弱學習；0.5 最佳 |
| `--ppo.vf_coef` | 0.3, 0.5, 0.75, 1.0 | Critic 損失係數；過低 → value 欠擬合；過高 → policy 學習被壓制 |

## 訓練指令範本

```bash
uv run python main.py \
  --config configs/{CONFIG}.yaml \
  --run.seed 42 \
  --ppo.total_timesteps {TOTAL_TIMESTEPS} \
  --run.project_name {project_name} \
  {探索參數}
```

## 參數區段（飽和判定用）

| 區段 A | 區段 B | 區段 C | 區段 D |
|--------|--------|--------|--------|
| `learning_rate` | `batch_size / n_steps` | `gamma / gae_lambda` | `ent_coef / clip_range` |

## 結果記錄（results.tsv）

固定欄位見 [_common.md §0.2](../_common.md)；本 playbook 追加的可變欄位：

```
trial | project_name | sharpe | sortino | cagr | max_dd | win_rate | total_trades | \
  lr | n_steps | batch | ent_coef | clip | gamma | gae_lambda | max_grad_norm | vf_coef | \
  decision | report_link
```

> **無 `diagnosis` 欄**——詳細診斷搬至 `reports/ppo_{TRIAL_ID}.md`「完整診斷」段。
> 每 trial 只填改動相對 baseline 的欄位，其餘 `-`。

## 對齊 RL 設計要領

本 playbook 觸發的強制對齊（[rl_design_principles.md](../rl_design_principles.md)）：

| 改動 | 強制對齊 |
|---|---|
| `ent_coef` / `clip_range` | P-RL-04（exploration）|
| `learning_rate` / `batch_size` 大幅調整 | P-RL-04（避免 hold collapse）|

報告 Section 3 需附對齊原則表。

## 原則 6 — `vf_coef` 判斷 Critic 與 Actor 平衡（PPO 特有）

- `explained_variance` 持續偏低且 `value_loss` 高 → `vf_coef` 不足 → 提高至 0.75
- `policy_loss` 停滯不動但 reward 平坦 → `vf_coef` 過高壓制 Actor 梯度 → 降低至 0.3
