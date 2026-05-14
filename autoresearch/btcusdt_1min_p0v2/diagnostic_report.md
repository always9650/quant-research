# BTCUSDT 1MIN P0+V2 Diagnostic Report

**Date**: 2026-05-14
**Worktree**: `worktree/p0-bugfix-v2` (commit d9e7478)
**Config**: `configs/btcusdt_1min_p0v2.yaml`

## 變更內容

1. **P0 bug fix**: `modules/env/single_target_env.py` + `multi_target_env.py` — 將 `_get_observation()` 移到 `current_step += 1` 之前，消除 look-ahead bias
2. **新增 reward 機制**: `FeedbackConfig.risk_lock_in_bonus`（預設 0.2），在 `RiskAdjustedSortinoFeedback` 平倉獲利時加成
3. **V2 cache 重建**: `Datas/BTCUSDT_1min_v2.npy` (4M rows × 79 features)
4. **Config 差異 vs baseline**: leverage 50→10, ent_coef 0.05→0.01, bankruptcy_penalty -10→-1, drawdown_penalty 0.1→0, total_timesteps 3M→500K（試跑）

## Layer 1 Feature Diagnostics（V2 cache）

| Flag | Count |
|------|---:|
| ok | 184 |
| no_power | 124 |
| **strong_test** | **55** |
| regime_flipped | 7 |

- Top features by |Test IC|: `RSI_100, RSI_50, Regime_Trend_100, Regime_Quadrant_100, MS_Return_1440, MS_Return_240`
- Info loss: all 74 features ok（無 over-clip / over-normalize）
- **結論**: V2 表徵層通過 gate，瓶頸不在特徵

## 500K Training Results

### Validation Eval Trajectory

| Checkpoint | Sortino | CAGR | MDD | Total Assets | Trades | Win Rate |
|---|---:|---:|---:|---:|---:|---:|
| 163K | -2.02 | -0.999 | 0.824 | $1883 | 385 | 0.46 |
| 327K (best) | -2.01 | -0.963 | 0.827 | $1976 | 162 | 0.37 |
| ~500K | -4.77 | -1.000 | 0.809 | $1995 | 156 | 0.36 |

**Gate FAIL**: 5/6 期望指標未達標。Sortino 在 327K 到頂後快速退化。

### Best Model (327K) Trade Log Analysis

`logs/btcusdt_1min_p0v2_500k/trade_log_BTCUSDT.csv`（942 steps）:

| 指標 | 值 | 期望 | 判定 |
|---|---|---|---|
| Turnover (action 0 or 1) | **43.31%** | < 30% | ❌ |
| Action 切換次數 | 431 / 942 | — | 高頻 |
| 平均連續 hold | 23.2 步 | > 5 | ✓ |
| 最長連續 hold | 232 步 | — | 有耐心 |
| 持倉時間比例 | 73.4% | — | 大部分時間曝險 |
| Max position | 8.32（leverage 10 ≈ 滿倉） | — | 高曝險 |
| reward mean | **-0.111** | > 0 | ❌ 持續負獎勵 |
| reward < -5 | **0 次** | 0 | ✓（但 = bankruptcy_penalty 沒生效）|
| Failed trades | 0 | 0 | ✓ |
| PV 起始 → 末端 | $9958 → $1997 | > $8000 | ❌ |
| Min PV 發生位置 | step 941 / 942 | — | **末端低點 = slow-bleed** |

## 關鍵發現

### 1. `$1995` 不是 liquidation ceiling

先前 memory `project_btcusdt_50x_liquidation.md` 主張「leverage 50 × position_ratio 0.85 = 42.5× 曝險物理上限」。

**本實驗反證**：leverage **10** × 同 position_ratio 仍收斂同一點 ($1997)。且：
- `reward < -5` 出現 0 次 → 無單次 bankruptcy 事件
- failed trades = 0 → 無 margin call rejection
- Min PV 在最後一步 → slow grind 軌跡，非 cliff drop

**修正結論**：$1990 是「BTC 1MIN data + initial $10000 + 過擬合方向錯誤 + 高曝險」的**策略性虧損收斂終態**，與 leverage 解耦。

### 2. 真正的失敗模式：方向預測 < random

- Win rate **0.36** < BTC random baseline ~0.50
- Buy/Sell 完整對稱（204/204）= agent 學會交易節奏
- 但**每筆平均虧損** → 累積成 -80% PV
- 反映 V2 特徵的 IC ~0.05 雖然 strong_test，**signal-to-noise 過低不足以支持高頻交易**

### 3. P0+V2 變更的個別評價

| 變更 | 評價 | 證據 |
|---|---|---|
| Look-ahead obs fix | 必要 ✓ | 無 regression 證據；correct-by-construction |
| V2 processor | 中性 ~ | Layer 1 全通過但 IC ~0.05 對 1MIN 交易不夠 |
| lock_in_bonus 0.2 | 失敗 ❌ | reward mean 仍 -0.11，0.2 被淹沒 |
| bankruptcy_penalty -1 | 失敗 ❌ | slow-bleed 下完全不觸發 |
| leverage 10 | 失敗 ❌ | 仍滿倉，未改善方向預測 |
| ent_coef 0.01（無 early stop） | 失敗 ❌ | Sortino 327K 後快速退化 |

## 結論與下次方向

1. **保留**: P0 obs fix + V2 processor（無害且修正一個真實 bug）
2. **重設計**: reward shaping —
   - lock_in_bonus → 改 `bonus × realized` 線性 scaling，或廢除
   - bankruptcy_penalty → 改 `step_pv_loss_penalty`（每步 PV 下降比例 × λ）
   - 加 **win rate gate / direction accuracy reward**（核心：解決方向預測比隨機差）
3. **重啟 early stop**: `enable_earlystop: true` + `earlystop_warmup_rate: 0.3`
4. **不要再 leverage 探索**：已驗證 leverage 10 / 50 同收斂點，這條維度耗盡

## Artifacts

- Code commit: `d9e7478` (worktree/p0-bugfix-v2)
- V2 cache: `Datas/BTCUSDT_1min_v2.npy`
- Layer 1 report: `autoresearch/feature_diag/btcusdt_1min/feature_diag_report.md`
- Best model: `saved_models/btcusdt_1min_p0v2_500k/Training_1/BestTraining_1_Sortino_Ratio_-2.006_timesteps_327680/`
- Trade log: `logs/btcusdt_1min_p0v2_500k/trade_log_BTCUSDT.csv`
