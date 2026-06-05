# Campaign Closure — btcusdt_1min_prefilter_ic

**Branch**: `exp/btc-prefilter_ic` | **Verdict**: NoGo (deployable TFs) | **Closed**: 2026-06-04

## Question
Does causally denoising the price *before* feature computation raise IC/oracle-MI
of the standard (V2) feature set? Full filter menu (11 causal families) × params ×
kline_freq (1MIN/6H/1D). Layer-1 only — no RL (honors L-MO16 gate).

## Result
- **1MIN / 6H (deployable): NoGo.** All 11 denoisers leave oracle-MI below the 0.05
  Go gate (1MIN best butter_0.05=0.025 vs none 0.016; 6H best ema_5=0.043 vs none
  0.039) and mostly *degrade* max|IC| (low-pass strips Hurst/RSI structure).
- **1D: Stage-1 headline (zlema_10 MI=0.104, wavelet_4=0.101, ~2× baseline) is a
  small-sample (n_valid=478) artifact** — collapses to ≤ baseline on the independent
  test split (zlema_10 test=0.032, wavelet_4 test=0.037 vs none test=0.040). Only long
  low-pass (butter_0.05 / hp_129600 / ema_30) shows a *marginal robust* test-MI
  ~0.051-0.065 (1.3-1.6×) with **no IC gain**, and 1D RL is independently non-viable
  (L-MO14). Not actionable.

## Why (root cause)
Confirms+extends L-MO12/L-MO17: causal pre-filtering does not recover missing
directional signal — "noise is embedded in the 1MIN sequence; post-hoc filtering
can't recover it." At 1D, long low-pass marginally cleans the *categorical* regime/vol
oracle-MI but not the *directional* forward-IC; the headline IC/MI spikes were the
small-sample artifacts. Signal lives in the TF axis (L-MO13/16/18), not in a
denoising preprocessing layer.

## New Lesson (→ baseline.md §C-5)
**L-MO20**: causal price pre-filter (denoise input → standard features) NoGo on
deployable TFs; 1D apparent lift = n=478 small-sample artifact (test-split refutes);
only long low-pass gives marginal robust 1D MI lift without IC gain, untradeable.

## Addendum (2026-06-05) — definitive walk-forward per-column re-run

Per user methodology review, re-ran with: (1) physical-time filter params
(decoupled from window_sizes); (2) contiguous K-fold cross-regime OOS on
**full-4M 1MIN** (no slab — `StatisticalFeatures` vectorized 50×, exact); (3) TF
axis +15min +1h; (4) **per-column** IC/MI output; (5) window_sizes robustness.

**Verdict unchanged but sharper + mechanistically explained:**
- **All 5 TFs NoGo.** Best MI anywhere = 1D hp_3d 0.0346±0.0165 (mean−std 0.018)
  ≪ 0.05 gate. The Stage-1 1D "GO" (zlema/wavelet ~0.10) was single-split
  small-sample inflation — dissolves under cross-regime K-fold.
- **Per-column mechanism (new)**: denoising is a **zero-sum redistribution of
  conserved signal** — RSI/Return/BB MI ↑, Regime/Autocorr/Kurt MI ↓, net ΔMI ≈ 0
  on every TF (1min −0.00004 … 1D −0.0005); no column under any filter on any TF
  crosses 0.05.
- **window_sizes-robust**: 1h NoGo under [5,20,100]/[20,50,100]/[50,100,200].

Reports: `reports/prefilter_002_walkforward_percol.md`, `reports/percol_filter_effect.md`.
New assets: `fast_stat_features.py` (vectorized exact StatFeatures 50×),
`prefilter_walkforward.py`, `prefilter_percol_analysis.py`.

## Open threads
- 1D long-low-pass marginal MI lift (test ~0.05-0.065) is real but untradeable under
  current leverage-50 / n_train~1100. Would only matter if (a) leverage red line
  lifted, or (b) a multi-asset 1D/12H campaign solves the sample-size problem (OQ-31).
- `prefilter_cols='ohlc'` mode (filter O/H/L/C jointly) untested — Close-only used.
  Low expected value given Close-only NoGo, but a one-shot check is cheap if revisited.

## Reusable assets (flag-gated, safe for main)
- `modules/processors/core/prefilter.py` (11 causal filters + leakage gate;
  `DataConfig.enable_prefilter` default False → zero regression; V2/V3 hook, V4 inherits)
- `tools/mcts_oracle/prefilter_oracle_mi_tf.py`, `prefilter_stage2_1d.py`
- TSVs: `prefilter_results.tsv` (75 cells), `prefilter_stage2_1d_results.tsv`
- Full diagnosis: `reports/prefilter_001_stage1_stage2.md`
