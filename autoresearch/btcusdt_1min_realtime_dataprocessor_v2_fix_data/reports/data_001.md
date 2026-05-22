# Trial 001 — Sharpe baseline 重建（fixed split）

**Date**: 2026-05-07
**Git Hash (start)**: bbc7d9a (post v2.4.1 / split fix 59cc184)
**Decision**: `Crash`（3 seeds 皆 EarlyKill；無 trading-real positive 結果）

## 動機

舊 V2 子專案 Trial 001-005 的 valid 段 100% 是 train 子集（commit < 59cc184），所有 valid_sharpe / read_metrics 數字被 leak 污染。本 trial 在乾淨 split 下重跑舊 Trial 002 best 配置，量化 leak 修正後的真實泛化表現。

## 配置

- **V2 cache**: `Datas/BTCUSDT_1min_v2.npy`（zscore + soft + regime + multi_scale, vol off, 79 cols）— 沿用，cache 內容不受 split fix 影響
- **PPO**: lr=3e-4, clip_range=0.10, gae_lambda=0.95, vf_coef=0.3, ent_coef=0.05, batch=2048, n_steps=16384, n_epochs=6
- **Network**: Transformer hidden=128, heads=4, layers=2, ff=256, dropout=0.2, pooling=mean
- **Feedback**: `risk_adjusted` (Sharpe), enable_risk_reward_only_on_close=true, risk_return_scale=0.05, sharpe/drawdown weights=1.0
- **Run**: noES, total_timesteps=3M, seeds=[42, 123, 0]

## 結果（3 seeds 皆 EarlyKill 觸發 d_eval_sharpe_regression）

| seed | best step | best file Sharpe | read_metrics Sharpe | DD | CAGR | WR | Sortino | EarlyKill 時點 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 42  | 1.47M | 2.773 | 5.546 | 0.982 | **-1.000** | 0.448 | NaN | 1.67M |
| 123 |   491K | -2.520 | 2.585 | 1.156 | **-1.000** | 0.533 | 4.048 | 1.31M |
| 0   |   819K |  2.186 | 4.373 | 0.960 |  0.000 | 0.500 | 58.755 | 1.49M |
| **mean** | — | — | **4.17** | **1.03** | **-0.67** | **0.49** | — | — |

> read_metrics 取訓練過程 eval Sharpe 最高那一筆。所有三 seed 皆呈 Sharpe-trap：高 eval Sharpe（>2）但 trading-real 結果為爆倉（CAGR=-1，DD≈1）或 hold-collapse（CAGR=0）。

## 對比舊 Trial 002（leaked valid）

| metric | 舊 Trial 002（leak valid） | Trial 001（fix_data, clean valid） | Δ |
|---|---:|---:|---|
| 3-seed mean Sharpe | 2.42 | 4.17 | +1.75（Sharpe 數字提高，但無意義） |
| 3-seed mean CAGR | +1020.48（seed=42 主導 +3062） | **-0.67** | **−1021** ⛔ |
| 3-seed mean DD | 0.86 | 1.03 | +0.17 |
| 3-seed mean WR | 0.59 | 0.49 | -0.10 |
| trading-real positive seed 數 | 1/3（seed=42） | **0/3** | -1 |

**結論**：舊 Trial 002 唯一的 trading-real positive 結果完全來自 train/valid leak。clean split 下，本 V2 配置的 Sharpe-trap 是普遍現象，無法產生獲利策略。

## 加權 improvement（vs 舊 baseline）

```
ΔSharpe       = 4.17 - 2.42 = +1.75（但 Sharpe-trap，數字無意義）
ΔSortino      = 不可比（舊報告未填）
−ΔDrawdown    = -(1.03 - 0.86) = -0.17
ΔWinRate      = 0.49 - 0.59 = -0.10
ΔCAGR (新引入指標) = -0.67 - 1020.48 = -1021（trading-real 崩盤）

improvement < 0；CAGR 全面為負 → decision = Crash
```

實際上「Crash」描述失誤——3 seeds 各自的訓練曲線是 EarlyKill 而非異常 crash，但 trading-real outcome 是全面失敗。資料切分修正後，此配置已不可作為 baseline。

## Layer 1 Gate

沿用舊 Trial 002 報告（zscore+soft 不影響 IC 結構）。Gate 通過。

## 學到（Lessons）

- **L-D05**：舊 V2 子專案的「Trial 002 Keep」結論 invalid；唯一 trading-real positive 結果來自 valid 包含於 train 的 leak。**任何 commit < 59cc184 的 V2 baseline 必須丟棄**。
- **L-D06**：Sharpe-trap 在 clean valid 下對 V2 + zscore + soft + risk_adjusted Sharpe 配置是 **universal failure mode**（3/3 seeds），不再是 seed sensitivity 議題。需要結構性對策（feedback 改 Sortino？提早 ent decay？降 leverage？）。

## 下一步

- **Trial 002**：feedback 切 `risk_adjusted_sortino` + `metric_for_best_model=sortino_ratio`（commit 4a75c42）。Sortino 只懲罰下行波動 → 預期可抑制 DD≈1 的爆倉路徑。
- 若 Trial 002 仍 3/3 Sharpe-trap → 結構性問題不在 reward 形式，須往 PPO 探索 / 槓桿 / 早期 ent_coef schedule 方向走。
