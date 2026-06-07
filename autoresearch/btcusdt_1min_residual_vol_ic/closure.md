# Closure — btc1m-residual_vol_ic（WIP，Layer-1 結論已定）

## Verdict
filter 殘差**是強波動訊號、弱方向訊號**：對未來 realized-vol Spearman IC 0.6–0.8（vol_strong），
對方向 IC≈0.01（no_power）。先前「殘差=noise」判定是**標的近視**（只測有號 return）。
→ 推翻措辭，但**不推翻可行性結論**：

- **零增量**：殘差對 vol 不優於最樸素的 `Trailing_RV_30`（0.798 > 殘差 0.696）；filter 步驟無加值。
- **不解根因 A**：vol 可測 ≠ 方向 edge，全 vol 特徵 |IC_dir| ≤ 0.04，DA=0.50 原封不動。

## 飽和軸
- 「重建 filter 殘差為特徵以求方向 alpha」→ 永久封死（dir IC≈0.01，且 vol 面被 trailing RV 支配）。

## Open threads
- **T002（唯一活路）**：vol-aware position sizing——用 `Trailing_RV` 反向縮放 position_ratio，
  測 risk-adjusted 報酬（Sharpe/Sortino）能否在 DA=0.50 下轉正。觸發重開的 sizing 軸 + P-RL-02/P-RL-08。

## baseline.md diff（待整合）
- §C 新增 **L-MO19**（見 reports/resid_001.md §6）。
- §B 飽和軸新增：filter-residual-as-directional-alpha。

## 可重用資產
- `tools/feature_diagnostics/_lib.py::compute_realized_vol()` — forward RV 標的。
- `tools/feature_diagnostics/residual_vol_ic.py` — 殘差雙標的（dir/vol）IC/MI 探針。
- `autoresearch/feature_diag/btcusdt_1min/residual_vol_ic.tsv` — 完整數據（156 feature×horizon 列）。
