# HD004 tables (auto-generated 2026-09-18 21:24)

## HD004 — overnight τ=13:00 repr=A label=multi (79 features; reported seed 0; seeds net@38 [27.6, 27.1, 29.1])

- TEST face net@38 folds [25.8, 45.0, 22.2, 29.4] med **+27.6** Q1 +25.8 | gross +65.6 | @58.5 +7.1 | @47.1 +18.5 | slip -27.1 | minfee +25.8 | top-10 (no abstention) +27.3
- rank-IC med +0.1279 Q1 +0.1261 (IR +0.622) | MI lb 0.0055 vs null95 0.0039 | prec@10 0.075 | AUC 0.693 | ECE 0.021
- abstention: θ [0.552, 0.395, 0.447, 0.454] | f 6.66/day | actions 4454 | win 0.558
- capital-neutral: ann +55.95% Sharpe +3.36 maxDD -6.30% | %days>0 0.55 | years +/++/++/+
- nulls: random-k p50 -8.5 p95 -3.5 | same-f abstain p95 -2.5 (Sharpe p95 -0.23) | roll p95 +22.2 | 0050 24h +12.7
- controls: junk p95 IC +0.0061 net -2.6 | shuffle IC +0.0115 | poscontrol IC +0.876 | fixed-epoch net +28.7 | **W4 anchor net +30.2 (IC +0.1232)**
- stability: unseen−seen +26.4 | Study B Δ +23.8 (actions 364) | inner-val net med +36.2 | pseudo-test same(+41.3)
- diagnostics: vol20 rank 0.864 | amp30 rank 0.861 | LU-entry 0.0000 | best_iter [80, 33, 78, 86]
- ladder (design §6): {'stage1': False, 'stage2': None, 'stage3': False} → stage 0
- feature gain top-15: w2_amp30 19.3%, amp_tau 15.9%, w2_vol20_t1 6.4%, w2_us_prevnight 6.0%, w2_ind_ret5_t1 4.8%, w2_rs_t1 4.3%, w2_gap_0915 3.2%, w2_over_t1 2.6%, w2_dt_share_t1 2.6%, w2_fin_util_t1 2.4%, dir_eff 1.7%, ret_tau 1.7%, w2_ret60_t1 1.4%, w2_ret_0915_1000 1.3%, w2_rs_c01 1.2%

**HD004 — test face, cost 38, selection theta**

| fold | days | rank_ic | ir | mi_lb | mi_null95 | ece | f | gross | net@58.5 | net@47.1 | net@38 | slip | minfee | cn_sharpe | cn_maxdd% | randk_p50 | randk_p95 | randabst_p95 | roll_p95 | 0050_24h | vol20_rk | unseen−seen | prec10 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 175 | 0.126 | 0.514 | 0 | 0.001 | 0.031 | 2.9 | 63.8 | 5.3 | 16.7 | 25.8 | -26.4 | 23.8 | 1.98 | -6.22 | -26.6 | -21.5 | -4.2 | 9.6 | -20.2 | 0.836 | 42.6 | 0.075 |
| 2 | 175 | 0.176 | 0.958 | 0.013 | 0.009 | 0.02 | 5.03 | 83 | 24.5 | 35.9 | 45 | -6.4 | 43.6 | 4.34 | -4.05 | -4.2 | 1.3 | 2.2 | 31 | 15.8 | 0.879 | 27.8 | 0.075 |
| 3 | 175 | 0.13 | 0.689 | 0.005 | 0.004 | 0.023 | 8.29 | 60.2 | 1.7 | 13.1 | 22.2 | -31.6 | 20.5 | 3.58 | -6.38 | -7.3 | -1.8 | -0.8 | 18.2 | 11.2 | 0.87 | -23.7 | 0.077 |
| 4 | 175 | 0.117 | 0.556 | 0.006 | 0.004 | 0.01 | 9.24 | 67.4 | 8.9 | 20.3 | 29.4 | -27.8 | 27.8 | 3.13 | -9.36 | -9.6 | -5.2 | -4.3 | 26.2 | 14.1 | 0.858 | 25.1 | 0.067 |

**HD004 — inner_val face, cost 38, selection theta**

| fold | days | rank_ic | ir | mi_lb | mi_null95 | ece | f | gross | net@58.5 | net@47.1 | net@38 | slip | minfee | cn_sharpe | cn_maxdd% | randk_p50 | randk_p95 | randabst_p95 | roll_p95 | 0050_24h | vol20_rk | unseen−seen | prec10 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 174 | 0.151 | 0.733 | 0.009 | 0.004 | 0 | 4.77 | 115.6 | 57.1 | 68.5 | 77.6 | 19.8 | 74.7 | 4.77 | -11.98 | 3.8 | 8.9 | 19.1 | 38.4 | 3.1 | 0.787 | 17.7 | 0.055 |
| 2 | 175 | 0.098 | 0.395 | 0 | 0.001 | 0 | 6.82 | 34.8 | -23.7 | -12.3 | -3.2 | -55.5 | -5.9 | -0.44 | -17.95 | -24.6 | -19.4 | -17.1 | 1.4 | -11.2 | 0.85 | -18.9 | 0.072 |
| 3 | 175 | 0.169 | 0.794 | 0.009 | 0.006 | 0 | 7.82 | 72.1 | 13.6 | 25 | 34.1 | -13.7 | 32.6 | 3.06 | -8.79 | -8.5 | -4.4 | -1.7 | 18 | 6.4 | 0.852 | 23 | 0.063 |
| 4 | 175 | 0.148 | 0.782 | 0.006 | 0.004 | 0 | 6.81 | 76.3 | 17.8 | 29.2 | 38.3 | -15.3 | 36.7 | 4.83 | -3.09 | -7.9 | -2.4 | 0.4 | 26.9 | 6.7 | 0.879 | -32.2 | 0.078 |

### reliability (TEST, pooled over folds; p̂ = isotonic(score) fitted on inner-val)

| bin | n | p_hat | realised |
|---|---|---|---|
| 0 | 6779 | 0.055 | 0.06 |
| 1 | 19543 | 0.156 | 0.163 |
| 2 | 31134 | 0.257 | 0.26 |
| 3 | 85365 | 0.355 | 0.361 |
| 4 | 21229 | 0.439 | 0.417 |
| 5 | 1995 | 0.539 | 0.457 |
| 6 | 442 | 0.621 | 0.568 |
| 7 | 151 | 0.734 | 0.45 |
| 8 | 185 | 0.856 | 0.443 |
| 9 | 1 | 0.994 | 1 |

### pseudo-test 2025-01-02..2026-08-06 (read once)

- net@38 +41.3 | gross +79.3 | slip -18.1 | rank-IC +0.0875 | f 6.11 | random-k p50 -0.1 p95 +4.5 | same-f p95 +8.5 | cn Sharpe +2.63 | vol20 rank 0.831 | 0050 24h +21.3 | years ++

### per-seed TEST net@main

| seed | net@38 |
|---|---|
| 0 | 27.6 |
| 1 | 27.1 |
| 2 | 29.1 |

(19595s)