# HD003 tables (auto-generated 2026-09-18 15:58)

## HD003 — overnight τ=13:00 repr=A label=reg (79 features; reported seed 0; seeds net@38 [28.5, 29.0, 24.4])

- TEST face net@38 folds [29.3, 48.1, 27.6, 26.6] med **+28.5** Q1 +27.6 | gross +66.5 | @58.5 +8.0 | @47.1 +19.4 | slip -24.1 | minfee +26.3 | top-10 (no abstention) +28.9
- rank-IC med +0.1296 Q1 +0.1279 (IR +0.658) | MI lb 0.0077 vs null95 0.0085 | prec@10 0.063 | AUC 0.674 | ECE 0.028
- abstention: θ [0.562, 0.357, 0.44, 0.42] | f 4.10/day | actions 3235 | win 0.551
- capital-neutral: ann +35.72% Sharpe +2.48 maxDD -5.28% | %days>0 0.47 | years +/−+/++/+
- nulls: random-k p50 -8.3 p95 -2.8 | same-f abstain p95 -2.9 (Sharpe p95 -0.23) | roll p95 +27.9 | 0050 24h +12.7
- controls: junk p95 IC +0.0070 net -4.1 | shuffle IC +0.0229 | poscontrol IC +0.875 | fixed-epoch net +28.8 | **W4 anchor net +30.2 (IC +0.1232)**
- stability: unseen−seen -2.5 | Study B Δ +11.4 (actions 221) | inner-val net med +30.7 | pseudo-test same(+37.1)
- diagnostics: vol20 rank 0.852 | amp30 rank 0.862 | LU-entry 0.0000 | best_iter [171, 32, 64, 56]
- ladder (design §6): {'stage1': False, 'stage2': None, 'stage3': False} → stage 0
- feature gain top-15: w2_amp30 16.7%, w2_us_prevnight 10.4%, w2_ind_ret5_t1 10.1%, w2_gap_0915 7.0%, w2_over_t1 6.3%, w2_ret_0915_1000 4.4%, w2_fin_util_t1 3.8%, ret_tau 3.3%, w2_dt_share_t1 2.7%, p_vs_hi 2.4%, dir_eff 2.4%, w2_rs_t1 2.2%, w2_ret1_t1 1.7%, w2_ret60_t1 1.3%, w2_intra_t1 1.3%

**HD003 — test face, cost 38, selection theta**

| fold | days | rank_ic | ir | mi_lb | mi_null95 | ece | f | gross | net@58.5 | net@47.1 | net@38 | slip | minfee | cn_sharpe | cn_maxdd% | randk_p50 | randk_p95 | randabst_p95 | roll_p95 | 0050_24h | vol20_rk | unseen−seen | prec10 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 175 | 0.128 | 0.608 | 0.008 | 0.003 | 0.043 | 2.58 | 67.3 | 8.8 | 20.2 | 29.3 | -24.5 | 26.8 | 1.58 | -7.37 | -26.9 | -21.2 | -11.2 | 16 | -20.2 | 0.822 | -6.8 | 0.069 |
| 2 | 175 | 0.179 | 0.979 | 0.015 | 0.014 | 0.038 | 1.47 | 86.1 | 27.6 | 39 | 48.1 | -4.1 | 46.1 | 2.27 | -2.71 | -4.4 | 0.5 | 10.9 | 36.3 | 15.8 | 0.837 | 46.3 | 0.057 |
| 3 | 175 | 0.131 | 0.707 | 0.007 | 0.011 | 0.018 | 5.63 | 65.6 | 7.1 | 18.5 | 27.6 | -23.6 | 25.8 | 4.17 | -3.2 | -7 | -1.7 | -1.7 | 29.6 | 11.2 | 0.874 | -17 | 0.078 |
| 4 | 175 | 0.121 | 0.59 | 0.006 | 0.006 | 0.011 | 8.81 | 64.6 | 6.1 | 17.5 | 26.6 | -27.9 | 24.9 | 2.68 | -9.69 | -9.6 | -3.9 | -4.2 | 26.3 | 14.1 | 0.867 | 1.8 | 0.055 |

**HD003 — inner_val face, cost 38, selection theta**

| fold | days | rank_ic | ir | mi_lb | mi_null95 | ece | f | gross | net@58.5 | net@47.1 | net@38 | slip | minfee | cn_sharpe | cn_maxdd% | randk_p50 | randk_p95 | randabst_p95 | roll_p95 | 0050_24h | vol20_rk | unseen−seen | prec10 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 174 | 0.155 | 0.803 | 0.013 | 0.006 | 0 | 4.01 | 118.9 | 60.4 | 71.8 | 80.9 | 20.3 | 77.2 | 4.32 | -14.5 | 3.3 | 8.6 | 16.4 | 49.9 | 3.1 | 0.813 | 9.5 | 0.059 |
| 2 | 175 | 0.101 | 0.432 | 0.006 | 0.003 | 0 | 6.93 | 36.9 | -21.6 | -10.2 | -1.1 | -48.1 | -4 | -0.3 | -17.38 | -24.5 | -19.6 | -14.6 | 2.1 | -11.2 | 0.813 | -7.8 | 0.057 |
| 3 | 175 | 0.168 | 0.856 | 0.015 | 0.008 | 0 | 6.87 | 65.4 | 6.9 | 18.3 | 27.4 | -18.3 | 25.5 | 2.5 | -10.88 | -9.3 | -4.7 | -2.9 | 11 | 6.4 | 0.821 | 21.8 | 0.057 |
| 4 | 175 | 0.145 | 0.802 | 0.008 | 0.011 | 0 | 7.96 | 72 | 13.5 | 24.9 | 34 | -16.1 | 32.2 | 4.72 | -5.48 | -7.9 | -3.1 | -1.1 | 28.5 | 6.7 | 0.863 | -32.4 | 0.076 |

### reliability (TEST, pooled over folds; p̂ = isotonic(score) fitted on inner-val)

| bin | n | p_hat | realised |
|---|---|---|---|
| 0 | 3399 | 0.1 | 0.106 |
| 1 | 26347 | 0.153 | 0.194 |
| 2 | 41318 | 0.259 | 0.275 |
| 3 | 74198 | 0.351 | 0.363 |
| 4 | 17928 | 0.423 | 0.404 |
| 5 | 2995 | 0.531 | 0.453 |
| 6 | 202 | 0.62 | 0.475 |
| 7 | 310 | 0.733 | 0.474 |
| 8 | 107 | 0.873 | 0.449 |
| 9 | 20 | 0.994 | 0.2 |

### pseudo-test 2025-01-02..2026-08-06 (read once)

- net@38 +37.1 | gross +75.1 | slip -20.3 | rank-IC +0.0891 | f 5.29 | random-k p50 +0.1 p95 +4.1 | same-f p95 +12.3 | cn Sharpe +1.99 | vol20 rank 0.842 | 0050 24h +21.3 | years ++

### per-seed TEST net@main

| seed | net@38 |
|---|---|
| 0 | 28.5 |
| 1 | 29 |
| 2 | 24.4 |

(6205s)