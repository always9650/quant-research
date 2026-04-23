# Skill：Transformer 網路架構搜尋

> 由 `autoresearch/program.md` 呼叫，負責 Transformer 架構可探索參數定義與曲線分析規則。

## 實驗命名

- 格式：`net_{CONFIG}_{TRIAL_ID}`（三位數字，例：`net_btcusdt_1min_001`）
- TRIAL_ID 從 `autoresearch/{CONFIG}/network_results.tsv` 最後一筆推算

## 固定參數

以下參數從 `configs/{CONFIG}.yaml` 讀取，**不覆蓋**：
- `--run.seed 42`
- `--ppo.total_timesteps`（見 Per-Config）
- 所有 PPO 參數：`learning_rate`、`n_steps`、`batch_size`、`n_epochs`、`gamma`、`gae_lambda`、`clip_range`、`ent_coef`、`vf_coef`、`max_grad_norm`

## 可探索參數

> **硬性約束**：`hidden_dim % num_heads == 0`，違反時訓練直接報錯。
> 調整 `hidden_dim` 時必須同步確認 `num_heads` 整除性，若需一起調整視為單次合法的關聯變更。

| 參數 | 選項 | 預設值 | 備註 |
|------|------|--------|------|
| `--network.transformer_hidden_dim` | 64, 128, 256, 512 | 128 | 512 已確認 value_loss 巨型尖刺，謹慎使用 |
| `--network.transformer_num_heads` | 2, 4, 8 | 4 | |
| `--network.transformer_num_layers` | 1, 2, 3, 4 | 2 | 1 容量不足；3 過深；4 未測試 |
| `--network.transformer_dim_feedforward` | 128, 256, 512, 1024, 2048 | 512 | 建議設為 hidden_dim × 4 |
| `--network.transformer_dropout_rate` | 0.0, 0.05, 0.1, 0.2 | 0.1 | 0.2 已確認過度正則化（Sharpe=0.0）；移除 0.3 |
| `--network.transformer_pooling_mode` | mean, last, cls | mean | 時序聚合方式：mean=平均池化；last=最後時間步；cls=CLS token |
| `--network.transformer_norm_first` | False, True | False | Pre-LayerNorm（True=GPT-2 style，深層穩定）vs Post-LayerNorm（False=原始 Transformer）|
| `--network.transformer_num_cross_layers` | 1, 2, 3 | 2 | 僅 multi_* env_mode 有效；single_* 模式可忽略 |
| `--network.mlp_head_layers` | 1, 2, 3, 4 | 2 | |
| `--network.mlp_head_hidden_dim` | 64, 128, 256, 512 | 128 | 建議設為 transformer_hidden_dim 相同值 |

**合法的 (hidden_dim, num_heads) 組合**：所有 64/128/256/512 均可搭配 2/4/8（皆整除）。

## 訓練指令範本

```bash
uv run python main.py \
  --config configs/{CONFIG}.yaml \
  --run.seed 42 \
  --ppo.total_timesteps {TOTAL_TIMESTEPS} \
  --run.project_name {project_name} \
  --network.transformer_hidden_dim {hidden_dim} \
  --network.transformer_num_heads {num_heads} \
  --network.transformer_num_layers {num_layers} \
  --network.transformer_dim_feedforward {dim_feedforward} \
  --network.transformer_dropout_rate {dropout_rate} \
  --network.transformer_pooling_mode {pooling_mode} \
  --network.transformer_norm_first {norm_first} \
  --network.mlp_head_layers {mlp_head_layers} \
  --network.mlp_head_hidden_dim {mlp_head_hidden_dim}
```

## 結果記錄（network_results.tsv）

TSV 欄位順序：
```
trial  project_name  sharpe  drawdown  hidden_dim  num_heads  num_layers  dim_feedforward  dropout_rate  pooling_mode  norm_first  mlp_head_layers  mlp_head_hidden_dim  decision  diagnosis
```

> 所有指標取自 eval Sharpe 最高的訓練步（Best model），由 `read_metrics.py` 讀取。

## 曲線分析 5 原則

讀取 PNG 時，先**描述**觀察到的現象，再依以下原則**推理**調整架構方向。

**原則 1 — `explained_variance` 與 reward 趨勢判斷模型容量**
- `explained_variance` 持續偏低（< 0.3）且 reward 無成長趨勢 → 容量不足 → 增加 `hidden_dim` 或 `num_layers`
- `explained_variance` 快速收斂後停滯但 reward 仍震盪 → policy 跟不上 → 考慮增加 `dim_feedforward`

**原則 2 — `value_loss` 穩定性判斷過擬合**
- `value_loss` 先降後升（訓練中後期反彈）→ 模型過大 → 減小 `hidden_dim` 或增加 `dropout_rate`
- `value_loss` 持續高且 reward 不穩 → 容量不足 → 加深 `num_layers`

**原則 3 — `entropy_loss` 判斷架構對探索的影響**
- entropy 快速趨近 0 → 模型過快收斂至次優策略 → 增加 `dropout_rate`（正則化）
- entropy 長期維持高位但 reward 不成長 → 無法有效提取特徵 → 增加 `hidden_dim`

**原則 4 — `dim_feedforward` 獨立調整**
- 通常設為 `hidden_dim × 4`
- 遠小於 `hidden_dim × 4` → FFN 成為瓶頸 → 等比例放大
- 過大但 Sharpe 不改善 → 邊際效益遞減，不需繼續放大

**原則 5 — 結合歷史 trial，Sharpe 趨勢優先**
同一方向連續調整 2 次且 Sharpe 未改善，即使曲線仍顯示相同症狀，也應改變探索方向。

**原則 6 — MLP head 與 Transformer extractor 的容量平衡**
- `mlp_head_hidden_dim` 遠小於 `transformer_hidden_dim` → MLP head 成為容量瓶頸 → 等比例放大或設為相同值
- `mlp_head_layers` ≥ 3 但 Sharpe 無改善且 `value_loss` 反升 → MLP head 過深過擬合 → 縮減至 1~2 層
- 預設起點建議：`mlp_head_hidden_dim = transformer_hidden_dim`，`mlp_head_layers = 2`
