# Trial 003 — PPO batch_size 2048 → 4096 ✗ Smoke-fail

**Date**: 2026-05-08
**Git Hash**: 43ee885
**Decision**: `Crash`（smoke-fail；單 seed kill）

## Δ from Trial 002 baseline

僅變更：`ppo.batch_size: 2048 → 4096`
依據：[ppo_research.md] 明文「2048 已確認不穩定，4096 為最佳」
其餘沿用 Trial 002 配置（Sortino + sortino_ratio metric + V2 cache）

## Smoke-fail 結果（seed=42, killed at 2.24M / 3M）

| 指標 | Trial 002 (batch=2048) 同 seed | Trial 003 (batch=4096) | 結論 |
|---|---:|---:|---|
| eval Sharpe @ 1.24M | 5.55 | **0.00** | 大幅倒退 |
| eval Sharpe @ 2.24M | rising | **0.00** | 持續 0 |
| ep_rew_mean @ 2.24M | ~574 | 332 | 學習較慢 |
| value_loss @ 2.24M | 75.7 | 124.9 | critic 學得更差 |
| entropy_loss @ 2.24M | -0.092 | -0.102 | 同樣 collapse |
| best_file Sortino | 1.533 @ 1.97M | **0.000 @ 163K** | 無 positive eval |
| read_metrics 全部 | (Sharpe 8.08...) | **all zeros** | hold-collapse from start |

**通過條件未達**：Step 4 smoke 要求 best_Sharpe ≥ baseline × 0.9 = 8.08 × 0.9 = 7.27。Trial 003 best = 0.00。

## 失敗模式分析

batch=4096 在 V2 + Sortino + clean split 配置下產生新失敗模式：**從訓練開始就 hold-collapse**（never had sweet spot）。可能機制：
1. 大 batch → policy gradient 估計變異變小 → 早期就鎖定 hold（最低風險動作）
2. larger batch + ent_coef=0.05 + clip_range=0.10 配合下，update step 太保守，沒能探索出 trading policy
3. skill 「4096 為最佳」結論來自不同配置（可能 Sharpe + V1 + leaked split）；當前 Sortino + V2 + clean split 不成立

→ **L-D08**：skill ppo_research.md 的「4096 > 2048」結論在 Sortino + V2 + clean split 下不成立；batch_size 維持 2048。

## 處置

- 不續跑 seed=123 / seed=0（單 seed 結果已絕對 0）
- 還原 batch_size 2048（不寫入 yaml，CLI 沿用既有值）
- 推進 Trial 004：`ppo.vf_coef: 0.3 → 0.5`（critic 學習加強，回應 value_loss 持續 100+ 的觀察）
