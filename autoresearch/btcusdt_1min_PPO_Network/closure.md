# Closure — btcusdt_1min / PPO_Network

**Status**: Closed（已失效 — combined+Sharpe regime，後續切到 risk_adjusted+cagr）
**期間**: 2026-04-23（baseline.md §D #2）

## 知識去向
hidden=256/ff=1024/dropout=0.1 結論在當前 reward regime 已**失效**（見 `_common.md §11` 失效傳播 + baseline.md「待解問題」Network arch 矛盾）。
保留 `network_results.tsv` + `reports/` 作審計；歷史敘事搬 [_archive/](./_archive/)。

## baseline 對應
- §A-2 注記「hidden_dim 在當前 reward regime 從未重搜」低信心
- §D #2 標 ⚠ combined regime 已失效
- 待解問題：Network arch 矛盾條目

升級時間：commit `66f290b`（2026-05-29）。
