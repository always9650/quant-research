# Closure — btcusdt_1min / longShort

**Status**: Closed（reward 軸窮盡 — L01~L18）
**期間**: 2026-05-14 ~ 2026-05-20（baseline.md §D #8）

## 知識去向
Phase 1-4 reward shaping 全軸驗證已沉澱。
保留 `feedback_results.tsv` + `research_tree.md` + `reports/` 作審計；`summary.md` 搬 [_archive/](./_archive/)。

## baseline 對應
- §B：reward shaping 全軸（L01-L18）、drop_column 特徵剪枝（L16）、Combined kline shaping（L17/L18）
- §C-2：L14 risk_return_scale / L09 tanh 雙向張力 / L17/L18 kline shaping = 噪音 / L01 bankruptcy_penalty 量級
- §C-5：A1 h30 horizon 甜蜜點
- §D #8

升級時間：commit `66f290b`（2026-05-29）治理重構。
