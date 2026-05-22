# Trial 001 — V2 default baseline

**Date**: 2026-05-05 → 2026-05-06
**Git Hash**: 7561afd
**Decision**: `Crash`

## V2 Δ
- 首個 V2 trial，所有探索維度採 default 起點
- `processor_version=v2`, `normalize_method=zscore`, `clip_strategy=hard`
- `enable_regime=true, enable_multi_scale=true, enable_data_volume=false, enable_micro=N/A`
- `window_sizes=[20,50,100]`, `multi_scale_periods=[1,5,30,240,1440]`, `regime_atr_q=0.66`

## Layer 1 報告
[autoresearch/feature_diag/btcusdt_1min_realtime_dataprocessor_v2/data_001.md](../../feature_diag/btcusdt_1min_realtime_dataprocessor_v2/data_001.md)

通過：mean |IC| 強訊號（V2 Regime/MS_Return 進 Top 20）、unstable=26、clip_loss=0、over_normalized=0。

## Phase B 訓練命令（noES 3M）
```bash
uv run python main.py \
  --config configs/btcusdt_1min.yaml \
  --data.processor_version v2 \
  --data.enable_data_process false \
  --run.seed 42 \
  --ppo.total_timesteps 3000000 \
  --run.enable_earlystop false \
  --run.project_name btcusdt_1min_realtime_dataprocessor_v2_001_seed42_noES \
  --ppo.learning_rate 0.0003 --ppo.clip_range 0.10 --ppo.gae_lambda 0.95 \
  --ppo.vf_coef 0.3 --ppo.ent_coef 0.05 --ppo.batch_size 2048 \
  --ppo.n_steps 16384 --ppo.n_epochs 6 \
  --feedback.feedback_type risk_adjusted \
  --feedback.enable_risk_reward_only_on_close true \
  --feedback.risk_return_scale 0.05 \
  --feedback.risk_sharpe_weight 1.0 --feedback.risk_drawdown_weight 1.0 \
  --network.transformer_hidden_dim 128 --network.transformer_num_heads 4 \
  --network.transformer_num_layers 2 --network.transformer_dim_feedforward 256 \
  --network.transformer_dropout_rate 0.2 \
  --network.pooling_mode mean --network.transformer_norm_first false
```

整合來源：Network3 Trial 013（latest summary）；Network2 衝突項以 Network3 為準。

## 結果（單 seed=42，noES 跑滿 3M）

| metric | value | vs Network3 Trial 013 |
|---|---:|---|
| read_metrics Sharpe (best single-eval) | **+3.77** | +1.186（單 seed best） |
| read_metrics Drawdown | **0.99** | 0.243（爆倉退步） |
| read_metrics CAGR | **0.0** | +4.185（崩潰） |
| read_metrics WinRate | 0.41 | 0.575 |
| read_metrics Sortino | 16.54 | — |
| best model 檔（mean Sharpe） | +1.886 @ step 1.97M | +1.186 |
| 多次 eval mean CAGR | **−0.5 ~ −1.0** | +4.185 |
| 多次 eval mean DD | ≥ 0.87 | 0.243 |

## 訓練動態觀察

| step | best eval Sharpe | 訓練狀態 |
|---:|---:|---|
| 163K | −5.281 | 早期負值 |
| 327K | −3.521 | 緩慢改善 |
| 491K | −0.189 | 接近 0 |
| 655K | 0.000 | Hold collapse |
| **1.97M** | **+1.886** ⭐ | 偶然撞 sweet spot |
| 至 3M | 無新 best | 後段 plateau |

`ep_rew_mean` 從 −17.9 → +51.6 → +154 → +459 → +631（爆衝），`entropy_loss` 從 −0.64 → −0.069（**接近完全 collapse**），`value_loss` 4.86 → 80（追不上 reward）。

## 加權 improvement（依 Step 7-A）

```
ΔSharpe   = +1.886 − 1.186 = +0.70   (best single)
−ΔDrawdown = −(0.99 − 0.243) = −0.75
ΔWinRate  ≈ 0
ΔCAGR    = -1.0 − 4.185 = -5.185

improvement(Sharpe-only) ≈ +0.13
但 mean CAGR = -1 → trading 意義崩潰
```

## 決策：`Crash`

雖然 best-single Sharpe 提升，但：
1. **mean CAGR = -1**（多數 evals 爆倉）→ 等同訓練失敗
2. **DD 0.99 vs Network3 0.243** → 風險指標重度退步
3. **entropy 完全 collapse** → policy deterministic，後續無學習空間
4. 1.886 best Sharpe 是**單一 lucky episode**，與 Network3 Trial 013 多 seed robust 不同

V2 79 features 提供更強訊息密度（best Sharpe ↑），但 Network3 PPO sweet spot 在 V2 觀察空間下不適用，導致 risk-aware metrics 全面崩盤。

## 下一步

依 data_research.md 預設探索順序：**Trial 002 試 `clip_strategy=soft`**（`3*tanh(x/3)` 保留 fat-tail 排序），假設部分 V2 fat-tail 訊號被 hard clip 噪訊化。
