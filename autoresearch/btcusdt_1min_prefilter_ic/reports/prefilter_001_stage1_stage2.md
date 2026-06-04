# Prefilter Layer-1 IC/MI Study — Stage 1 + Stage 2 (BTC all-TF)

**Campaign**: `exp/btc-prefilter_ic` | **Date**: 2026-06-03/04
**Question**: Does causally denoising the price series *before* feature computation
raise the IC / oracle-MI of the standard (V2) feature set? Tested across the full
filter menu × params × kline_freq (1MIN / 6H / 1D).

## 1. Setup

- **Filters (11 families, all strictly causal)**: sma, ema, zlema, kama, butter
  (causal IIR low-pass), supersmoother (Ehlers 2-pole), median, kalman (local-level),
  hp (one-sided HP via local-linear-trend Kalman filter), wavelet (causal à-trous
  soft-threshold denoise), fft (trailing-window rFFT low-pass). 25 (method, param)
  cells incl. baseline `none`.
- **Leakage gate**: `prefilter.self_test_leakage()` — perturbing future samples never
  changes past outputs; **all 11 pass (past-max-diff = 0)**. Re-run at the head of
  every sweep. The 1D lift below is therefore NOT a look-ahead artifact.
- **Processor**: V2 (standard TA features). V4 frequency families (spectral/wavelet
  *features*) are themselves filters → prefilter+wavelet = double-filtering, off scope.
  V2 is the standing baseline and carries the IC ceiling (RSI_100).
- **RED LINES**: oracle target (DP V*, D=20) and forward-return IC use the **RAW**
  resampled close; features are built on the **filtered** close. Denoise feeds
  features only.
- **TF sampling**: 1MIN = 500k contiguous slab (2020-03-01..2021-02-11, rate-split
  70/15/15) for tractability (full-4M V4 build = 35 min/cell); 6H / 1D = full series.
- **Validation of wiring**: baseline `none` reproduces established ceilings —
  1MIN full-4M max|IC|=0.0577 (=L-MO18), 6H max|IC|=0.1530 Hurst_100 (=L-MO13),
  6H oracle-MI=0.0390 (=L-MO13).

## 2. Stage-1 result (full matrix, oracle-MI on valid split)

| TF | baseline none MI | best filter MI | crosses 0.05 Go? | max\|IC\| behavior |
|----|------|------|------|------|
| **1MIN slab** | 0.0157 | butter_0.05 **0.0250**, ema_60 0.0244, hp_129600 0.0216 | **No** (all < 0.05) | mostly drops / flat |
| **6H** | 0.0390 | ema_5 **0.0428**, kalman_0.01 0.0371 | **No** (all < 0.05) | mostly drops (filters destroy Hurst_100) |
| **1D** | 0.0466 | zlema_10 **0.1038**, wavelet_4 0.1009, butter_0.05 0.0753 | **apparently Yes** (several) | several rise (wavelet_4 max\|IC\|=0.3206) |

The 1D column looked like a breakthrough — multiple independent filter families
pushing oracle-MI to ~2× baseline, above the 0.05 Go gate. **This triggered
Stage-2 validation** (n_valid=478 is the small-sample regime L-MO13 flagged).

## 3. Stage-2 result (1D, MI on VALID *and* independent TEST split)

n_valid=478, n_test=1218. A real effect must lift MI on **both** splits.

| filter | MI_valid | MI_test | max\|IC\|_test | verdict |
|--------|------:|------:|------:|------|
| none (baseline) | 0.0466 | 0.0403 | 0.1761 | — |
| **zlema_10** (S1 headline) | 0.1038 | **0.0317** | 0.2385 | **valid-only artifact** |
| **wavelet_4** (S1 headline) | 0.1009 | **0.0373** | 0.3206 | **valid-only artifact** |
| zlema_20 | 0.0527 | 0.0352 | 0.3856 | valid-only |
| wavelet_5 | 0.0525 | 0.0389 | 0.3592 | valid-only |
| butter_0.05 | 0.0753 | 0.0508 | 0.1679 | **ROBUST** |
| hp_129600 | 0.0625 | 0.0652 | 0.1679 | **ROBUST** |
| ema_30 | 0.0543 | 0.0538 | 0.1679 | **ROBUST** |

**The Stage-1 headline (zlema_10 / wavelet_4 ~0.10) is a small-sample artifact** —
it collapses to ≤ baseline on the independent test split. The high-max\|IC\| cells
(wavelet_5, zlema_20 → IC 0.36-0.39) are exactly the valid-only artifacts.

Only 3 **long-effective-window low-pass** filters (butter cutoff 0.05, HP λ=129600,
EMA span 30) lift MI consistently on both splits — to a **marginal** test-MI
~0.051-0.065 (1.3-1.6× baseline), and they **do NOT raise max\|IC\|** (it drops to
0.168 < baseline 0.176). Their mutual consistency (3 independent long low-pass filters
converging to the same ~0.05-0.065) suggests a real but small 1D regime-smoothing
effect on the *categorical* oracle-MI, not on the *directional* forward-IC.

## 4. Verdict & decision

- **1MIN / 6H (the deployable TFs): NoGo.** Every causal denoiser leaves oracle-MI
  below the 0.05 Go gate and mostly degrades max\|IC\| (low-pass strips the Hurst /
  RSI structure the features key off). `decision = GateFail`.
- **1D: the dramatic apparent lift is a small-sample (n=478) artifact** (Stage-2).
  A marginal robust MI lift survives only for long low-pass (test-MI ~0.05-0.065,
  no IC gain) — and **1D RL is independently non-viable** (L-MO14: always-hold,
  n_train~1100, leverage-50 liquidation tail). Not actionable.
- **No RL training launched** (gate not robustly passed on any deployable TF; honors
  L-MO16 roadmap "pass offline oracle-MI ~0.1 before RL").

This **confirms and extends L-MO12 / L-MO17**: causal pre-filtering of the price
before standard features does not recover the missing directional signal —
"noise is embedded in the sequence; post-hoc filtering can't recover it." New nuance:
at 1D, long low-pass marginally cleans the *regime/vol* oracle-MI (categorical) but
not the *directional* forward-IC, and only in the small-sample, non-tradeable regime.

## 5. RL design-principle alignment (P-RL-02)

Observation/feature change → P-RL-02. The prefilter rewrites the price feeding
features but is flag-gated (default off → zero regression); position / unrealized_pnl
/ entry_price / holding_duration observation channels are untouched (this study is
Layer-1 only, no env/obs change reached RL). The denoise never touches the
trade-execution price or the forward-return target (RED LINES §1).

## 6. Reusable assets

- `modules/processors/core/prefilter.py` — 11 causal filters + leakage self-test
  (flag-gated via `DataConfig.enable_prefilter`; wired into V2/V3 process(); V4 inherits).
- `tools/mcts_oracle/prefilter_oracle_mi_tf.py` — cross-TF prefilter sweep (V2/V3/V4,
  slab, raw-target oracle/IC).
- `tools/mcts_oracle/prefilter_stage2_1d.py` — valid+test MI small-sample stress test.
- TSVs: `prefilter_results.tsv` (Stage-1 75 cells), `prefilter_stage2_1d_results.tsv`.
