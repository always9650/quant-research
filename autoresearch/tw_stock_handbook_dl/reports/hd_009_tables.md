# HD009 tables (auto-generated 2026-09-19 09:06)

> HD002 scores re-evaluated with the theta target f ∈ (5, 20) (K_max 10 unchanged); model-side arms inherited from HD002.

## HD009-f5 — overnight τ=13:00 repr=A label=cls38 k_target=5 (theta target 5/day) (79 features; reported seed 2; seeds net@38 [34.4, 35.6, 35.4])

- TEST face net@38 folds [37.5, 72.0, 33.4, 31.3] med **+35.4** Q1 +33.4 | gross +73.4 | @58.5 +14.9 | @47.1 +26.3 | **slip -19.2** | minfee +33.4 | top-10 (no abstention) +28.7
- rank-IC med +0.1271 Q1 +0.1251 (IR +0.626) | MI lb 0.0058 vs null95 0.0039 | prec@10 0.075 | AUC 0.700 | ECE 0.020
- abstention: θ [0.623, 0.429, 0.494, 0.458] | f 2.83/day (folds [1.29, 1.03, 4.37, 7.63]) | actions 2505 | win 0.546
- capital-neutral (K_max 10): ann +28.38% Sharpe +3.06 maxDD -4.85% | %days>0 0.39 | years +/++/++/+
- nulls: random-k p50 -8.4 p95 -3.4 | same-f abstain p95 +6.0 (Sharpe p95 +0.18) | roll p95 +27.2 | 0050 24h +12.7
- controls: junk p95 IC +0.0061 net -2.6 | shuffle IC +0.0115 | poscontrol IC +0.876 | fixed-epoch net +24.5 | A-layer (HD002 scores on this leg) net +nan IC +nan | W4 anchor net +30.2 (IC +0.1232)
- stability: unseen−seen +17.7 | Study B Δ +24.5 (actions 181) | inner-val net med +46.2 | pseudo-test same(+38.0)
- diagnostics: vol20 rank 0.871 | amp30 rank 0.862 | LU-entry 0.0000 | hold_min 1265
- ladder (design §6): {'stage1': True, 'stage2': None, 'stage3': False} → stage 1
- **vs HD002 (f 10)**: net@38 +35.4 vs +28.5 | slip -19.2 vs -24.6 | cn Sharpe +3.06 vs +3.44 | maxDD -4.85 vs -5.63 | f 2.83 vs 6.70 | vol20 rank 0.871 vs 0.862

**HD009-f5 — test face, cost 38, selection theta**

| fold | days | rank_ic | ir | mi_lb | mi_null95 | ece | f | gross | net@58.5 | net@47.1 | net@38 | slip | minfee | cn_sharpe | cn_maxdd% | randk_p50 | randk_p95 | randabst_p95 | roll_p95 | 0050_24h | vol20_rk | unseen−seen | prec10 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 175 | 0.125 | 0.5 | 0 | 0.001 | 0.027 | 1.29 | 75.5 | 17 | 28.4 | 37.5 | -13.3 | 35.3 | 1.37 | -6.13 | -26.9 | -22.1 | 12.7 | 23 | -20.2 | 0.816 | 26.5 | 0.074 |
| 2 | 175 | 0.177 | 0.975 | 0.014 | 0.009 | 0.017 | 1.03 | 110 | 51.5 | 62.9 | 72 | 16 | 70.5 | 3.1 | -1.6 | -3.7 | 1.2 | 7.3 | 46 | 15.8 | 0.898 |  | 0.077 |
| 3 | 175 | 0.129 | 0.696 | 0.005 | 0.004 | 0.022 | 4.37 | 71.4 | 12.9 | 24.3 | 33.4 | -25 | 31.6 | 3.23 | -3.57 | -7.1 | -2 | 4.6 | 23.5 | 11.2 | 0.883 | -25.1 | 0.077 |
| 4 | 175 | 0.117 | 0.556 | 0.006 | 0.004 | 0.015 | 7.63 | 69.3 | 10.8 | 22.2 | 31.3 | -28.1 | 29.9 | 3.01 | -8.85 | -9.7 | -4.7 | -3.3 | 30.9 | 14.1 | 0.86 | 17.7 | 0.073 |

**HD009-f5 — inner_val face, cost 38, selection theta**

| fold | days | rank_ic | ir | mi_lb | mi_null95 | ece | f | gross | net@58.5 | net@47.1 | net@38 | slip | minfee | cn_sharpe | cn_maxdd% | randk_p50 | randk_p95 | randabst_p95 | roll_p95 | 0050_24h | vol20_rk | unseen−seen | prec10 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 174 | 0.153 | 0.729 | 0.009 | 0.004 | 0 | 1.79 | 173.1 | 114.6 | 126 | 135.1 | 73.1 | 131.9 | 4.78 | -3.01 | 3.1 | 8.7 | 38.4 | 56.3 | 3.1 | 0.774 | -82.7 | 0.06 |
| 2 | 175 | 0.1 | 0.395 | 0.001 | 0.001 | 0 | 3.39 | 44.7 | -13.8 | -2.4 | 6.7 | -48.2 | 3.6 | 1.23 | -6.92 | -24.4 | -19.7 | -9.1 | -1.9 | -11.2 | 0.859 | -16.2 | 0.074 |
| 3 | 175 | 0.169 | 0.801 | 0.01 | 0.006 | 0 | 4.85 | 71.2 | 12.7 | 24.1 | 33.2 | -15.9 | 31.7 | 2.65 | -7.68 | -9.4 | -5.2 | 0.1 | 24 | 6.4 | 0.853 | 40.1 | 0.065 |
| 4 | 175 | 0.147 | 0.772 | 0.007 | 0.005 | 0 | 4.23 | 97.1 | 38.6 | 50 | 59.1 | 3.3 | 57.6 | 5.01 | -2.65 | -8.7 | -3.3 | 1.1 | 25.4 | 6.7 | 0.895 | -38.6 | 0.077 |

### reliability (TEST, pooled over folds; p̂ = isotonic(score) fitted on inner-val)

| bin | n | p_hat | realised |
|---|---|---|---|
| 0 | 6990 | 0.056 | 0.063 |
| 1 | 19196 | 0.157 | 0.165 |
| 2 | 32584 | 0.257 | 0.257 |
| 3 | 80116 | 0.357 | 0.359 |
| 4 | 24340 | 0.435 | 0.417 |
| 5 | 2536 | 0.526 | 0.494 |
| 6 | 887 | 0.637 | 0.488 |
| 7 | 6 | 0.7 | 0.667 |
| 8 | 153 | 0.874 | 0.477 |
| 9 | 16 | 1 | 1 |

### pseudo-test 2025-01-02..2026-08-06 (read once)

- net@38 +38.0 | gross +76.0 | slip -23.6 | rank-IC +0.0860 | f 3.82 | random-k p50 +0.1 p95 +5.1 | same-f p95 +14.1 | cn Sharpe +2.17 | vol20 rank 0.825 | 0050 24h +21.3 | years ++

### per-seed TEST net@main

| seed | net@38 |
|---|---|
| 0 | 34.4 |
| 1 | 35.6 |
| 2 | 35.4 |

## HD009-f20 — overnight τ=13:00 repr=A label=cls38 k_target=20 (theta target 20/day) (79 features; reported seed 0; seeds net@38 [28.5, 27.8, 31.6])

- TEST face net@38 folds [11.8, 38.7, 24.5, 32.5] med **+28.5** Q1 +24.5 | gross +66.5 | @58.5 +8.0 | @47.1 +19.4 | **slip -25.8** | minfee +26.8 | top-10 (no abstention) +28.5
- rank-IC med +0.1262 Q1 +0.1233 (IR +0.618) | MI lb 0.0057 vs null95 0.0039 | prec@10 0.074 | AUC 0.699 | ECE 0.021
- abstention: θ [0.501, 0.386, 0.43, 0.416] | f 9.99/day (folds [4.89, 10.0, 10.0, 9.97]) | actions 6101 | win 0.545
- capital-neutral (K_max 10): ann +71.61% Sharpe +3.61 maxDD -7.98% | %days>0 0.58 | years +/++/++/+
- nulls: random-k p50 -8.2 p95 -2.9 | same-f abstain p95 -3.4 (Sharpe p95 -0.55) | roll p95 +16.2 | 0050 24h +12.7
- controls: junk p95 IC +0.0061 net -2.6 | shuffle IC +0.0115 | poscontrol IC +0.876 | fixed-epoch net +21.5 | A-layer (HD002 scores on this leg) net +nan IC +nan | W4 anchor net +30.2 (IC +0.1232)
- stability: unseen−seen +7.0 | Study B Δ +15.1 (actions 521) | inner-val net med +25.7 | pseudo-test same(+37.0)
- diagnostics: vol20 rank 0.859 | amp30 rank 0.853 | LU-entry 0.0000 | hold_min 1265
- ladder (design §6): {'stage1': True, 'stage2': None, 'stage3': False} → stage 1
- **vs HD002 (f 10)**: net@38 +28.5 vs +28.5 | slip -25.8 vs -24.6 | cn Sharpe +3.61 vs +3.44 | maxDD -7.98 vs -5.63 | f 9.99 vs 6.70 | vol20 rank 0.859 vs 0.862

**HD009-f20 — test face, cost 38, selection theta**

| fold | days | rank_ic | ir | mi_lb | mi_null95 | ece | f | gross | net@58.5 | net@47.1 | net@38 | slip | minfee | cn_sharpe | cn_maxdd% | randk_p50 | randk_p95 | randabst_p95 | roll_p95 | 0050_24h | vol20_rk | unseen−seen | prec10 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 175 | 0.123 | 0.489 | 0 | 0.002 | 0.029 | 4.89 | 49.8 | -8.7 | 2.7 | 11.8 | -40.9 | 9.7 | 0.91 | -10.82 | -26.7 | -21.5 | -18.9 | 3 | -20.2 | 0.84 | 21.3 | 0.075 |
| 2 | 175 | 0.175 | 0.963 | 0.013 | 0.009 | 0.018 | 10 | 76.7 | 18.2 | 29.6 | 38.7 | -9.9 | 37.2 | 5.33 | -6 | -4 | 0 | 0.9 | 16.9 | 15.8 | 0.871 | -7.3 | 0.073 |
| 3 | 175 | 0.129 | 0.688 | 0.005 | 0.004 | 0.024 | 10 | 62.5 | 4 | 15.4 | 24.5 | -27.7 | 22.8 | 3.65 | -6.61 | -6.8 | -1.9 | -1.6 | 15.6 | 11.2 | 0.865 | -10.8 | 0.077 |
| 4 | 175 | 0.115 | 0.548 | 0.006 | 0.004 | 0.014 | 9.97 | 70.5 | 12 | 23.4 | 32.5 | -23.9 | 30.9 | 3.58 | -9.36 | -9.6 | -3.8 | -5.1 | 19.5 | 14.1 | 0.852 | 22.8 | 0.068 |

**HD009-f20 — inner_val face, cost 38, selection theta**

| fold | days | rank_ic | ir | mi_lb | mi_null95 | ece | f | gross | net@58.5 | net@47.1 | net@38 | slip | minfee | cn_sharpe | cn_maxdd% | randk_p50 | randk_p95 | randabst_p95 | roll_p95 | 0050_24h | vol20_rk | unseen−seen | prec10 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 174 | 0.146 | 0.702 | 0.009 | 0.004 | 0 | 8.01 | 98.1 | 39.6 | 51 | 60.1 | 1.9 | 57.1 | 5.77 | -12.56 | 3.5 | 8.8 | 10.4 | 31.9 | 3.1 | 0.785 | 12.1 | 0.055 |
| 2 | 175 | 0.098 | 0.388 | 0.001 | 0.001 | 0 | 9.96 | 37.2 | -21.3 | -9.9 | -0.8 | -50.6 | -3.4 | -0.09 | -16.42 | -24.1 | -19.8 | -19.9 | -5.5 | -11.2 | 0.846 | -16.3 | 0.073 |
| 3 | 175 | 0.168 | 0.785 | 0.009 | 0.006 | 0 | 9.88 | 61.3 | 2.8 | 14.2 | 23.3 | -23.3 | 21.8 | 2.97 | -10.48 | -9.1 | -4.5 | -4.1 | 11.2 | 6.4 | 0.847 | 18.8 | 0.062 |
| 4 | 175 | 0.148 | 0.78 | 0.007 | 0.004 | 0 | 9.35 | 66 | 7.5 | 18.9 | 28 | -23.3 | 26.3 | 4.14 | -5.85 | -7.6 | -2.2 | -3.8 | 21.5 | 6.7 | 0.871 | -21.6 | 0.075 |

### reliability (TEST, pooled over folds; p̂ = isotonic(score) fitted on inner-val)

| bin | n | p_hat | realised |
|---|---|---|---|
| 0 | 6779 | 0.055 | 0.06 |
| 1 | 19578 | 0.157 | 0.163 |
| 2 | 30840 | 0.256 | 0.258 |
| 3 | 79438 | 0.354 | 0.356 |
| 4 | 27391 | 0.433 | 0.42 |
| 5 | 2010 | 0.54 | 0.459 |
| 6 | 451 | 0.621 | 0.577 |
| 7 | 151 | 0.731 | 0.45 |
| 8 | 185 | 0.856 | 0.443 |
| 9 | 1 | 0.994 | 1 |

### pseudo-test 2025-01-02..2026-08-06 (read once)

- net@38 +37.0 | gross +75.0 | slip -19.7 | rank-IC +0.0860 | f 8.85 | random-k p50 +0.1 p95 +4.8 | same-f p95 +4.8 | cn Sharpe +2.67 | vol20 rank 0.833 | 0050 24h +21.3 | years ++

### per-seed TEST net@main

| seed | net@38 |
|---|---|
| 0 | 28.5 |
| 1 | 27.8 |
| 2 | 31.6 |

(785s)