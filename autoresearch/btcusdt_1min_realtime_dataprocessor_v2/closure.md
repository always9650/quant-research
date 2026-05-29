# Closure — btcusdt_1min / realtime_dataprocessor_v2

**Status**: Closed（已失效 — L-D05 valid leak，舊 valid 100% 是 train 子集）
**期間**: 2026-05-05 ~ 2026-05-07（baseline.md §D #4）

## 知識去向
本 campaign 所有 valid_sharpe 數字為 leak artifact，**任何 commit < 59cc184 的 V2 baseline 須丟棄**（見 L-D05）。
真實 V2 結論由後續 fix_data campaign（§D #5）重建。
保留 `data_results.tsv` + `Research_Tree.md` + `reports/` 作審計；`summary.md` 搬 [_archive/](./_archive/)。

## baseline 對應
- §A-4：v2 Trial 002 (clip_strategy=soft) / Trial 003 (zscore vs percentile_rank)
- §B：clip_strategy / normalize_method 軸飽和來源
- §C-4：L-D05 valid leak 結構性問題
- §C-5：v2-F1 fat-tail 統計量保留條件
- §D #4 ⚠ 已失效

升級時間：commit `66f290b`（2026-05-29）治理重構。
