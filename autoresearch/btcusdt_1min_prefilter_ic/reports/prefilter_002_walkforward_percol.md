# Prefilter Walk-Forward Per-Column Study (definitive) — BTC all-TF

**Campaign**: `exp/btc-prefilter_ic` | **Date**: 2026-06-04/05
**Question (refined by user review)**: under **walk-forward / multi-window OOS**,
how does each causal filter change **every feature column's** oracle-MI and
forward-IC, vs no filter? Replaces the earlier single-fixed-split Stage-1/2.

## 1. Methodology upgrades (three user points, all addressed)

1. **Filter params decoupled from `window_sizes`** (which is itself a research
   axis). All 11 families parameterized by a **physical smoothing horizon**
   {2h,8h,1d,3d,1w,1mo} → bars per TF; each family maps that horizon to its
   native param (butter cutoff=2/w, kalman Q/R from EMA-equiv span, HP λ=w⁴,
   wavelet level=log₂w, fft keep=2/w). Comparable across TFs; auto-fixes the
   Stage-1 FFT-W / HP-λ TF-scaling defects.
2. **Contiguous K-fold OOS + horizon purge** (replaces the single fixed split),
   aggregated **per feature** across folds (mean±std). Principled generalization
   of the ad-hoc Stage-2 check: a small-sample artifact shows as high cross-fold
   std. K per TF: 1min/15min K=6-8, 6h K=5, 1D K=3.
3. **TF axis = {1min, 15min, 1h, 6h, 1D}** — adds the deployable sweet spot
   (15min/1h: more samples than 6h/1D).

Plus: **`StatisticalFeatures` vectorized 50×** (it was 98% of build cost; exact
for Autocorr/Hurst, ~99% for Skew/Kurt) → **full-4M 1MIN with no slab**, so the
K-folds span 2017–2024 (**cross-regime**), removing the Stage-1/2 slab caveat.
RED LINES unchanged: oracle target (DP V*, D=20) + forward-IC use RAW close.

## 2. Cell-level result (max over features per cell, mean±std across folds)

| TF | baseline `none` MI | best filter | Δ | crosses 0.05 Go (mean−std)? |
|----|------|------|------|------|
| 1min  | 0.0152 | wavelet_1mo 0.0217±0.0066 | +0.0065 | **No** |
| 15min | 0.0162 | wavelet_1mo 0.0170±0.0075 | +0.0008 | **No** |
| 1h    | 0.0099 | hp_3d 0.0136±0.0059 | +0.0036 | **No** |
| 6h    | 0.0218 | median_1d 0.0220±0.0163 | +0.0003 | **No** |
| 1D    | 0.0235 | hp_3d 0.0346±0.0165 | +0.0111 | **No** (mean−std=0.018) |

**Every TF NoGo.** The single best MI anywhere (1D hp_3d 0.0346) is < the 0.05 Go
gate and ≪ the ~0.3 signal-reconstruction threshold. The Stage-1 1D "GO"
(zlema/wavelet ~0.10) was single-split small-sample inflation — it does not
survive cross-regime K-fold.

## 3. Per-column mechanism — the key finding: signal is REDISTRIBUTED, not created

The per-column view (`prefilter_walkforward_percol.tsv`, 19,369 rows;
`reports/percol_filter_effect.md`) reveals what the cell-max hides. On every TF:

- **Denoising RAISES MI of momentum / oscillator / return columns** — RSI_{20,50,100},
  Return_N, BB_Width, BB_Position, MS_Return. (RSI on a smoothed price is less
  whipsawed.) E.g. 1min RSI_20 0.0022→0.0206 (+0.018) under wavelet; 1D Return_1
  0.0109→0.0346 under hp_3d.
- **Denoising DESTROYS MI of regime / autocorrelation / state columns** —
  Regime_Quadrant, Kurt_State, **Autocorr_State** (1D 0.0235→0.0042; the
  autocorrelation structure lives entirely in the high-freq detail that gets
  smoothed away).
- **Net ≈ zero on every TF**: mean ΔMI over all (filter×column) pairs =
  1min −0.00004, 15min −0.0008, 1h ~0, 6h −0.0012, 1D −0.0005; improved columns ≈
  degraded columns. **No column, under any filter, on any TF, crosses 0.05.**

> Interpretation: a causal linear/quasi-linear filter cannot create directional
> information; it only moves a **conserved** quantity of signal between feature
> families (high-frequency regime/vol structure → low-frequency momentum). The
> ceiling is set by the data's sampling rate (L-MO13/18), not by feature noise.

## 4. window_sizes robustness (user-requested; single-variable)

1h, full filter sweep, three window_sizes — conclusion unchanged:

| window_sizes | 1h none MI | best filter MI | verdict |
|---|---|---|---|
| [20,50,100] (default) | 0.0099 | hp_3d 0.0136 | NoGo |
| [5,20,100] | 0.0145 | kama_8h 0.0131 (**no filter beats none**) | NoGo |
| [50,100,200] | 0.0088 | fft_3d 0.0129 | NoGo |

The NoGo + redistribution pattern is not an artifact of the default window_sizes.

## 5. Verdict

**Causal price pre-filtering NoGo on every BTC TF, under cross-regime walk-forward,
per-column, robust to window_sizes.** It is a zero-sum redistribution of conserved
signal (RSI/Return ↑, Regime/Autocorr/Kurt ↓), never lifting any column past the
0.05 oracle-MI gate. Confirms + mechanistically explains L-MO12/L-MO17: post-hoc
filtering cannot recover the missing directional edge — signal lives in the TF
(sampling-rate) axis, not in a denoising preprocessing layer. **No RL launched**
(gate not passed). Scope: v2 standard features; v4 freq families excluded by design
(prefilter+wavelet = double-filtering) and intractable at 1MIN (35min/cell).

## 6. Reusable assets
- `modules/processors/core/prefilter.py` (11 causal filters + leakage gate, flag-gated)
- `tools/mcts_oracle/fast_stat_features.py` (vectorized exact StatisticalFeatures, 50×)
- `prefilter_walkforward.py` (physical-time params, K-fold OOS, per-column, --window-sizes)
- `prefilter_percol_analysis.py` (per-column filter-effect report)
- TSVs: `prefilter_walkforward_results.tsv` (cell-level), `prefilter_walkforward_percol.tsv` (19k per-column rows)
