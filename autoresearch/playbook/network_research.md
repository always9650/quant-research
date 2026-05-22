# Playbook：Transformer 網路架構搜尋

> 由 `autoresearch/program.md` 引用。共用規則見 [_common.md](../_common.md)；曲線分析原則 1-5 見 [_curve_analysis.md](_curve_analysis.md)。

## 固定參數

- `--run.seed 42`、`--ppo.total_timesteps`、earlystop 設定見 [_common.md §1, §7](../_common.md)
- 本 campaign **不探索** `--ppo.*` 與 `--feedback.*`：固定為前序 campaign `summary.md` 的最佳值（無則 `configs/{CONFIG}.yaml` 預設），全 campaign 所有 trial 一致，避免成為混淆變因。

## 可探索參數

> **硬性約束**：`hidden_dim % num_heads == 0`，違反直接報錯。需一起調整視為單次合法的關聯變更。

| 參數 | 選項 | 預設 | 備註 |
|------|------|------|------|
| `--network.transformer_hidden_dim` | 64, 128, 256, 512 | 128 | 512 已確認 value_loss 巨型尖刺 |
| `--network.transformer_num_heads` | 2, 4, 8 | 4 | |
| `--network.transformer_num_layers` | 1, 2, 3, 4 | 2 | 1 容量不足；3 過深；4 未測試 |
| `--network.transformer_dim_feedforward` | 128 ~ 2048 | 512 | 建議 = hidden_dim × 4 |
| `--network.transformer_dropout_rate` | 0.0, 0.05, 0.1, 0.2 | 0.1 | 0.2 過度正則化（Sharpe=0） |
| `--network.pooling_mode` | mean, last, cls | mean | mean=平均；last=最後 step；cls=CLS token |
| `--network.transformer_norm_first` | False, True | False | Pre-LN（True, GPT-2 style，深層穩定）vs Post-LN（False, 原始 Transformer） |
| `--network.transformer_num_cross_layers` | 1, 2, 3 | 2 | 僅 multi_* env_mode 有效 |
| `--network.mlp_head_layers` | 1, 2, 3, 4 | 2 | |
| `--network.mlp_head_hidden_dim` | 64, 128, 256, 512 | 128 | 建議 = transformer_hidden_dim |

## 訓練指令範本

```bash
uv run python main.py \
  --config configs/{CONFIG}.yaml \
  --run.seed 42 \
  --ppo.total_timesteps {TOTAL_TIMESTEPS} \
  --run.project_name net_{CONFIG} \
  --network.transformer_hidden_dim {hidden_dim} \
  --network.transformer_num_heads {num_heads} \
  --network.transformer_num_layers {num_layers} \
  --network.transformer_dim_feedforward {dim_feedforward} \
  --network.transformer_dropout_rate {dropout_rate} \
  --network.pooling_mode {pooling_mode} \
  --network.transformer_norm_first {norm_first} \
  --network.mlp_head_layers {mlp_head_layers} \
  --network.mlp_head_hidden_dim {mlp_head_hidden_dim}
```

## 參數區段（飽和判定用）

| 區段 A | 區段 B | 區段 C | 區段 D |
|--------|--------|--------|--------|
| `model_type / layers` | `hidden_dim / heads` | `dropout / lr` | `window_sizes` |

## 結果記錄（network_results.tsv）

```
trial  project_name  sharpe  drawdown  hidden_dim  num_heads  num_layers  dim_feedforward  dropout_rate  pooling_mode  norm_first  mlp_head_layers  mlp_head_hidden_dim  decision  diagnosis
```

## 原則 6 — MLP head 與 Transformer extractor 容量平衡（Network 特有）

- `mlp_head_hidden_dim` 遠小於 `transformer_hidden_dim` → MLP head 為瓶頸 → 等比例放大或設相同值
- `mlp_head_layers` ≥ 3 但 Sharpe 無改善且 `value_loss` 反升 → MLP head 過深過擬合 → 縮減至 1~2 層
- 預設起點：`mlp_head_hidden_dim = transformer_hidden_dim`、`mlp_head_layers = 2`
