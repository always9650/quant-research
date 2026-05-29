# Closure — btcusdt_1min / tagV2_5_1_baseline

**Status**: Closed（確認 fix_data 結論 — L-V01~V04）
**期間**: 2026-05-12 ~ 2026-05-13（baseline.md §D #6）

## 知識去向
baseline 重建 campaign，主要產出 best-model selection 結構偏 Hold-bias 等 meta-lesson。
保留 `feedback_results.tsv` / `network_results.tsv` / `results.tsv` / `research_tree.md` / `reports/` 作審計；`final_report.md` 搬 [_archive/](./_archive/)。

## baseline 對應
- §C-3：L-V01 Sortino+50× 結構偏 Hold-bias / L-V03 hold_decay dead code
- §C-4：L-V04 短訓 EarlyStop warmup 0.1 不適合 baseline / L-V02 Lucky-early 部分推翻
- §D #6
- 待解問題：Trial 008 未評 test split

升級時間：commit `66f290b`（2026-05-29）治理重構。
