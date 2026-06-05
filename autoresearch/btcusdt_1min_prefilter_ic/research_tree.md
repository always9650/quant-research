# Research Tree — btcusdt_1min_prefilter_ic

Root: inherit baseline.md §A (V2 standard features). Hypothesis: causal price
pre-filter (denoise input before features) raises IC/oracle-MI. Layer-1 only.

```
● ROOT | causal pre-filter → standard-feature IC/MI lift? | full menu × param × TF
├─✓ infra | prefilter.py 11 causal filters + leakage gate (all pass, diff=0) | features=filtered, oracle/IC=raw close → [report](reports/prefilter_001_stage1_stage2.md)
├─✗ S1 1MIN slab | 11 families × params, n_valid=75k | all MI < 0.05 (best butter_0.05 0.025 vs none 0.016); max|IC| degrades | GateFail
├─✗ S1 6H | full series, n_valid=1915 | all MI < 0.05 (best ema_5 0.043 vs none 0.039); low-pass kills Hurst | GateFail
├─◐ S1 1D | full series, n_valid=478 | APPARENT GO: zlema_10 0.104 / wavelet_4 0.101 (~2× none 0.047) | → Stage-2 verify (small-sample suspect)
├─✗ S2 1D valid+test | headline filters on independent test split | zlema_10 test 0.032 / wavelet_4 0.037 ≤ none test 0.040 → SMALL-SAMPLE ARTIFACT | Refute
└─◐ S2 1D robust | long low-pass only (butter_0.05/hp_129600/ema_30) | test-MI 0.051-0.065 (1.3-1.6×), NO IC gain, untradeable (L-MO14) | Marginal/NoGo
```

## Walk-forward per-column re-run (2026-06-05, definitive)

```
● WF-ROOT | physical-time params + K-fold cross-regime OOS (full-4M) + per-column + 50x vec stats
├─✗ cell-level 5 TF | best MI = 1D hp_3d 0.0346±0.017 (mean-std 0.018) << 0.05 | all NoGo
├─◆ per-column mechanism | denoise = ZERO-SUM redistribution: RSI/Return/BB ↑, Regime/Autocorr/Kurt ↓ | net ΔMI≈0 every TF; no col crosses 0.05
├─✗ Stage-1 1D "GO" refuted | zlema/wavelet ~0.10 was single-split small-sample; dissolves under K-fold | Refute
└─✓ window_sizes robust | 1h NoGo under [5,20,100]/[20,50,100]/[50,100,200] | conclusion not a default artifact
```
→ reports/prefilter_002_walkforward_percol.md + percol_filter_effect.md

**Verdict**: NoGo on ALL TFs (cross-regime, per-column, window_sizes-robust). Denoise
redistributes conserved signal, never creates edge. 1D headline = small-sample artifact.
New Lesson **L-MO20** → baseline.md §C-5. No RL launched (gate not robustly passed).
Confirms+extends L-MO12/L-MO17 (post-hoc filtering can't recover embedded-noise signal).
```
✓=confirmed ✗=NoGo/refuted ◐=partial/marginal
```
