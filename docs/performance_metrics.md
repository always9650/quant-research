# 績效指標規則（`modules/performance_metrics.py`）

> 文中以反引號標示的路徑一律以 repo 根為基準。以下各節由 `tests/test_performance_metrics.py` 以合成數字逐條鎖住。

`PerformanceMetrics.calculate_metrics(trade_log, portfolio_value_history)` 是無狀態的：不改 `self` 的任何屬性，同一輸入兩次輸出相同。

## §M1 年化因子

- `periods_per_year > 0` 時直接使用；為 0 時依 `symbols` 判斷：任一代號以 `USDT` 結尾 → 365，否則 252
- CAGR 用日曆年（`(最後日期 − 最早日期).days / 365.25`），不受年化因子影響

## §M2 報酬與回撤

- 日報酬：淨值依日期取當日最後一筆，再取 `pct_change`
- CAGR：少於 2 點、期間 ≤ 0 天或初始現金 ≤ 0 → 0；期末淨值 ≤ 0 → −1
- 最大回撤 = `max((peak − v) / peak)`，以正數表示；Ulcer Index = 回撤深度的均方根
- 少於 2 點 → 回撤、Ulcer、Sharpe、Sortino 皆為 0

## §M3 比率上限（不回傳 inf）

- Sortino：沒有下檔報酬或下檔標準差為 0 → 平均超額報酬 > 0 時回 `ratio_cap`（預設 100），否則 0；其餘夾在 `±ratio_cap`
- Calmar = CAGR / 最大回撤；最大回撤 ≤ 1e-6 → CAGR > 0 時回 `ratio_cap`，否則 0；其餘夾在 `±ratio_cap`
- Sharpe：超額報酬標準差為 0 → 0

## §M4 交易配對與勝率

- 以 `current_position` 的變化配對往返交易：0 → 非 0 開倉；非 0 → 0 平倉（含強平）；正負號直接翻轉 → 先結算舊倉再開新倉
- 損益 = 方向 × (出場價 − 進場價) × 數量；勝率 = 損益 > 0 的往返數 / 往返總數，沒有往返 → 0

## §M5 方向診斷

- 未來報酬 `r_t = (p_{t+h} − p_t) / p_t`；最後 h 步丟棄；`trade_log` 長度 ≤ h → 中性值
- 方向準確率：只看 Buy／Sell；Buy 且 r > 0、或 Sell 且 r < 0 算對；資料不足或沒有方向性動作 → 0.5
- Reward–Return 相關：先丟掉 reward 恰為 0 的列，剩下少於 `min_corr_samples`（預設 30）→ 0；
  Spearman 係數為 NaN（例如 reward 全相同）→ 0；`spearmanr` 拋出數值類例外（`ValueError`、`FloatingPointError`）→ 記 warning log 後回 0，其餘例外照常往外拋
- 第二道防線覆寫率：`predict_action != action_type` 的比例，排除強平事件（`action_type == 3`）
