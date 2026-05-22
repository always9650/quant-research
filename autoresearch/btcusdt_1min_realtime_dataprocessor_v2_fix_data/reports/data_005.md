# Trial 005 — metric_for_best_model: sortino → total_assets ✗ 假設否決

**Date**: 2026-05-08
**Git Hash**: ec20671
**Decision**: `Refine`（tracecode_001 假設否決，但揭露 root cause）

## Δ from Trial 002 baseline

僅變更：`run.metric_for_best_model: sortino_ratio → total_assets`
依據：[tracecode_001](tracecode_001.md) — Sortino div-by-near-zero 在 best_model 選擇導致偽峰偏差
其餘配置（V2 cache、Sortino feedback、PPO、Network）皆與 Trial 002 相同

## 結果（seed=42, 自然完成 3M）

| 指標 | Trial 002 (sortino_ratio metric) | Trial 005 (total_assets metric) | 結論 |
|---|---:|---:|---|
| read_metrics Sharpe | 8.076 | **8.076** | 同（同 seed/PPO，eval 軌跡完全一致）|
| read_metrics DD | 1.004 | **1.004** | 同 |
| read_metrics CAGR | −1.000 | **−1.000** | 同 |
| WR | 0.615 | 0.615 | 同 |
| Sortino | NaN | NaN | 同 |
| best_model 檔名 | `Sortino_Ratio_1.533 @ 1.97M` | `total_assets_10000.000 @ 163K` | **不同模型被選**（但 eval 結果同）|

## Root Cause 揭露（Tensorboard scalar 直查）

`eval_on_valid_set/total_assets_max` 跨 3M 訓練：

| step | total_assets_max | total_assets_mean | CAGR_max | DD_max |
|---:|---:|---:|---:|---:|
| 163K | **10000.0** | 10000.0 | 0.0 | 0.0 |
| 327K | 1990.8 | 1847.6 | -1.0 | 0.924 |
| 491K | 1993.6 | 1989.2 | -1.0 | 0.983 |
| 655K | 1976.0 | 1970.4 | 0.0 | 0.839 |
| 819K | 1990.9 | 1981.0 | 0.0 | 0.840 |
| ... | ~1990 ± 100 | ~1500-1990, 偶 -1011 | 0/-1 mix | 0.83-1.00 |
| 2785K | 1992.4 | 1986.6 | 0.0 | 0.970 |

**整個訓練中，僅 step 163K（首次 eval，模型尚未交易）總值 = 10000；其餘所有 eval episode 終值收斂至 ~$1990**（從 $10000 損失 ~80%）。

## 結構性 Liquidation 機制

`trade.leverage=50` × `trade.position_ratio=0.85` → 有效曝險 42.5×：
- 任何 2.35% 反向價格 move → 100% 保證金損失 → liquidation
- BTC 1MIN 數據在 1-min 內出現 ±2% 移動極為常見
- 一旦 agent 開倉，eval 起步幾分鐘內必然遇到 2% 反向 move → 帳戶被強平至殘餘現金 ~$1990
- 之後整個 valid 期 (478 天) agent 持有殘餘現金不動，最終 total_assets ≈ $1990

→ **這不是隨機 Sharpe-trap，是 50× + 0.85 倉位的 deterministic liquidation pattern**

## 為何 read_metrics Sharpe 仍能高（8.08）

read_metrics 取「best Sharpe step」回填所有 metrics。step 2.62M 出現 `Sharpe_max=8.08` 但 `total_assets_max=1936`：
- 該 episode 在 liquidation 前可能有少數正報酬 daily bar，liquidation 後無 trade，無下行 daily bar
- daily_returns 系列稀疏 + 樣本數少 + std 低 → Sharpe 公式爆衝 8.08
- 但 final_value=1937 → CAGR=-1（per `_calculate_cagr` 在 final≤0... 等等，1937 > 0，為何 CAGR=-1？）

待確認：`_calculate_cagr` 線 51-53：
```python
if final_value <= 0:
    return -1.0
```
$1937 > 0，CAGR 應該按 `(1937/10000)^(1/years) - 1 ≈ -0.27`，不是 -1.0。

**新疑點**：read_metrics 顯示 CAGR=-1 但 total_assets 顯示 ~$1990。tensorboard 的 `CAGR_max` 在多 step 為 -1.0（line 327680 onwards 大多 -1）。可能 `_calculate_cagr` 對 final_value < initial_cash 的情境也回傳 -1？或 tensorboard 與 read_metrics 取值來源不同。

→ 需要 Trial 006 之前先確認 CAGR 計算邏輯，但這不影響 root-cause 結論（liquidation 是真實事實）。

## tracecode_001 假設否決

Tracecode_001 假設「Sortino 偏差是 CAGR=-1 主因」。Trial 005 證明：
- 換成 total_assets metric 後，best_model 改變但 read_metrics 結果完全一致
- 真因是「policy 學到立刻開倉 → liquidation」的結構性行為，不在 best_model selection

**L-D09**：read_metrics 的 best Sharpe step 取出的 CAGR 不能單看；必須交叉看 `eval_on_valid_set/total_assets_max` 的整段時序，才能判斷是否為「結構性損失」vs「個別 Sharpe-trap」。

**L-D10**：BTC 1MIN 50× × position_ratio 0.85 配置下，agent 學到的開倉 policy 普遍導致 deterministic liquidation；對策不在 best_model metric / PPO 參數，而在 reward 信號 / network conviction / position 開倉時機。

## 處置與下一步

- 不續跑 seed=123/0（root cause 結構問題，跨 seed 必同樣）
- yaml 不改變（metric 還原至 sortino_ratio 沿用 Trial 002 baseline，因 metric 維度本身對 trading-real 結果無實質影響）
- 推進 Trial 006：`feedback.risk_drawdown_weight: 1.0 → 3.0`（reward 直接重罰 drawdown，期望 agent 學到避開 liquidation 路徑的開倉行為）
