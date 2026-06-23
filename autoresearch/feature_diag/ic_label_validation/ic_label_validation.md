# Feature Diagnostics Report

_Generated at: 2026-06-23T17:26:23_

## IC Label Validation — cost-aware / vol-normalized / bounded

Pooled Spearman IC per feature (processor V3), per market × horizon × label variant. `n_strong` = #features with |IC| ≥ 0.02. `rank_corr` = Spearman corr of the per-feature IC vector vs L0_baseline (1.0 ⇒ ordering unchanged). `ratio` = mean_abs_ic / baseline.

### US  (25 symbols, 152249 pooled bars, 109 features)
params: cost=0.0010, hard_limit=0.20, vol_week=5, vol_long=60

**horizon = 5 bars**

| variant | mean\|IC\| | median | max | n_strong | top feature (IC) | rank_corr | ratio |
|---|---:|---:|---:|---:|---|---:|---:|
| L0_baseline | 0.0153 | 0.0111 | 0.0429 | 45 | MS_BodyRatio_5 (-0.043) | nan | nan |
| L1_cost | 0.0153 | 0.0111 | 0.0429 | 45 | MS_BodyRatio_5 (-0.043) | 1.000 | 1.000 |
| L2_userspec | 0.0134 | 0.0132 | 0.0379 | 29 | MS_BodyRatio_5 (-0.038) | 0.877 | 0.877 |
| L3_principled | 0.0149 | 0.0101 | 0.0426 | 43 | MS_BodyRatio_5 (-0.043) | 0.967 | 0.972 |

**horizon = 20 bars**

| variant | mean\|IC\| | median | max | n_strong | top feature (IC) | rank_corr | ratio |
|---|---:|---:|---:|---:|---|---:|---:|
| L0_baseline | 0.0145 | 0.0117 | 0.0456 | 35 | Regime_VolHigh_50 (0.046) | nan | nan |
| L1_cost | 0.0145 | 0.0117 | 0.0456 | 35 | Regime_VolHigh_50 (0.046) | 1.000 | 1.000 |
| L2_userspec | 0.0159 | 0.0146 | 0.0477 | 35 | MS_Range_5 (-0.048) | 0.612 | 1.093 |
| L3_principled | 0.0169 | 0.0158 | 0.0452 | 37 | Regime_VolHigh_20 (0.045) | 0.949 | 1.164 |

### TW  (12 symbols, 40968 pooled bars, 92 features)
params: cost=0.0060, hard_limit=0.10, vol_week=5, vol_long=60

**horizon = 5 bars**

| variant | mean\|IC\| | median | max | n_strong | top feature (IC) | rank_corr | ratio |
|---|---:|---:|---:|---:|---|---:|---:|
| L0_baseline | 0.0159 | 0.0134 | 0.0426 | 30 | MS_Return_30 (-0.043) | nan | nan |
| L1_cost | 0.0157 | 0.0132 | 0.0418 | 29 | MS_Return_30 (-0.042) | 0.998 | 0.988 |
| L2_userspec | 0.0142 | 0.0127 | 0.0384 | 24 | MS_Return_1440 (-0.038) | 0.971 | 0.893 |
| L3_principled | 0.0144 | 0.0132 | 0.0397 | 26 | MS_Return_30 (-0.040) | 0.983 | 0.906 |

**horizon = 20 bars**

| variant | mean\|IC\| | median | max | n_strong | top feature (IC) | rank_corr | ratio |
|---|---:|---:|---:|---:|---|---:|---:|
| L0_baseline | 0.0217 | 0.0177 | 0.0764 | 41 | MS_Return_30 (-0.076) | nan | nan |
| L1_cost | 0.0217 | 0.0178 | 0.0765 | 41 | MS_Return_30 (-0.076) | 1.000 | 0.999 |
| L2_userspec | 0.0205 | 0.0170 | 0.0632 | 42 | MS_Return_30 (-0.063) | 0.947 | 0.943 |
| L3_principled | 0.0187 | 0.0160 | 0.0717 | 41 | MS_Return_30 (-0.072) | 0.974 | 0.861 |

### CRYPTO  (9 symbols, 24298 pooled bars, 109 features)
params: cost=0.0010, hard_limit=0.00, vol_week=7, vol_long=60

**horizon = 5 bars**

| variant | mean\|IC\| | median | max | n_strong | top feature (IC) | rank_corr | ratio |
|---|---:|---:|---:|---:|---|---:|---:|
| L0_baseline | 0.0212 | 0.0194 | 0.0696 | 52 | BB_Width_100 (0.070) | nan | nan |
| L1_cost | 0.0212 | 0.0194 | 0.0696 | 52 | BB_Width_100 (0.070) | 1.000 | 1.000 |
| L2_userspec | 0.0222 | 0.0199 | 0.0669 | 54 | BB_Width_100 (0.067) | 0.975 | 1.046 |
| L3_principled | 0.0228 | 0.0208 | 0.0716 | 57 | BB_Width_100 (0.072) | 0.981 | 1.077 |

**horizon = 20 bars**

| variant | mean\|IC\| | median | max | n_strong | top feature (IC) | rank_corr | ratio |
|---|---:|---:|---:|---:|---|---:|---:|
| L0_baseline | 0.0337 | 0.0312 | 0.1211 | 69 | BB_Width_100 (0.121) | nan | nan |
| L1_cost | 0.0337 | 0.0312 | 0.1211 | 69 | BB_Width_100 (0.121) | 1.000 | 1.000 |
| L2_userspec | 0.0325 | 0.0278 | 0.1165 | 71 | BB_Width_100 (0.117) | 0.985 | 0.965 |
| L3_principled | 0.0351 | 0.0317 | 0.1177 | 72 | BB_Width_100 (0.118) | 0.982 | 1.042 |

