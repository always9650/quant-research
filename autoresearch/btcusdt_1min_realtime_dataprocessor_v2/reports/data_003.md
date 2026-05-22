# Trial 003 — V2 + percentile_rank + soft clip ❌ Crash

**Date**: 2026-05-07
**Git Hash**: 86d4f5b
**Decision**: `Crash`

## V2 Δ
從 Trial 002 baseline 改 1 個變數：
- `normalize_method: zscore → percentile_rank` (5000-bar rolling rank)
- 保留 Trial 002 的 `clip_strategy=soft` (avoid 同時改兩個變數)

**Hypothesis**：percentile_rank 設計緩解 cross-regime distribution shift，可能改善 seed sensitivity。

## Phase B 訓練（noES，killed at 720K）

| step | best Sharpe | 觀察 |
|---:|---:|---|
| 163K | **−3.370** | vs Trial 002 +2.003 → **首步即顯著退步** |
| 491K | −0.637 | 改善但仍負 |
| 655K | 0.000 | hold-collapse plateau |
| 720K | killed | entropy −0.13（崩潰），ep_rew +395（嚴重 overfit）|

## 結果（read_metrics）

| metric | Trial 003 | Trial 002 (3-seed mean) | Trial 001 |
|---|---:|---:|---:|
| Sharpe | 3.79 (trap) | 2.42 | 3.77 (trap) |
| **CAGR** | **−1.0**（爆倉）| +1020 | 0.0 |
| **DD** | **0.960** | 0.86 | 0.99 |
| WinRate | 0.28 | 0.59 | 0.41 |
| Sortino | 18.7 | — | 16.5 |

## 加權 improvement vs Trial 002 baseline

```
ΔSharpe   = 3.79 - 2.42 = +1.37  (formal +)
ΔCAGR    = -1.0 - 1020 = -1021    (catastrophic)
−ΔDD     = -(0.96 - 0.86) = -0.10
ΔWR      = 0.28 - 0.59 = -0.31

improvement (Sharpe-only) ≈ +0.55
但 CAGR=-1 = 完全爆倉，trading 意義崩盤
→ decision = Crash
```

## 根因分析

**Sweet spot 與 normalize 分布形狀綁定**：
- Trial 002 zscore + soft clip: step 163K Sharpe +2.003（軌跡 transient sweet）
- Trial 003 percentile_rank + soft clip: step 163K Sharpe −3.370（無 sweet spot）

percentile_rank 把特徵壓到 [-1, 1] 均勻分布，破壞了 V2 79 features 的尾部不對稱性。
PPO 的 Lucky Early Breakthrough 機制顯然依賴 zscore 的 fat-tail 結構（即使 soft clip 後）。

**cross-regime stability 假設未驗證**：
percentile_rank 的設計目的是長視窗穩定性，但 single seed=42 結果顯示它連 sweet spot 都觸發不了，談不上 stability 改善。需先 multi-seed 驗證才能推翻 hypothesis，但 single seed 已 Crash level。

## 下一步

依 data_research.md 預設順序，clip_strategy 還有 `winsorize` (±2.5) / `none` 未測。
**Trial 004 = `clip_strategy: soft → winsorize`**（保留 Trial 002 zscore baseline，僅換 clip 維度第三個值）。

Hypothesis：winsorize 介於 hard (±3) 與 soft (`3*tanh(x/3)`) 之間，可能找到更精細的 fat-tail 保留平衡點。
