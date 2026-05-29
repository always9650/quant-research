# Closure — btcusdt_1min / nocost

**Status**: Closed STOP（L-NC09 — cv2/sortino CAGR ≤ 0 ceiling 跨軸跨 seed 確診）
**期間**: 2026-05-27 ~ 2026-05-28（baseline.md §D #9）

## 知識去向
trading_cost=0 + 5 reward shaping 軸掃描全失敗，根因確認為 L-D12 direction-prediction collapse（非 cost / reward 形式）。
保留 `feedback_results.tsv` + `research_tree.md` + `reports/` 作審計（本目錄無 summary/final_report 需要 archive）。

## baseline 對應
- §A-3：lock_in_bonus=0.2 / only_on_close=true / drawdown_weight=1.0 三項採納
- §B：lock_in_bonus / only_on_close / hold_decay / trading_cost / drawdown_weight 雙向 五軸飽和
- §C-1：L-NC09 reward shaping 維度全部窮盡；L-D11 補測 0.5 雙向飽和
- §D #9

升級時間：commit `66f290b`（2026-05-29）治理重構。
