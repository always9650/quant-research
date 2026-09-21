# HD002 tables (auto-generated 2026-09-18 14:14)

## HD002 — overnight τ=13:00 repr=A label=cls38 (79 features; reported seed 2; seeds net@38 [27.8, 28.7, 28.5])

- TEST face net@38 folds [24.8, 41.7, 22.7, 32.3] med **+28.5** Q1 +24.8 | gross +66.5 | @58.5 +8.0 | @47.1 +19.4 | slip -24.6 | minfee +26.8 | top-10 (no abstention) +28.7
- rank-IC med +0.1271 Q1 +0.1251 (IR +0.626) | MI lb 0.0058 vs null95 0.0039 | prec@10 0.075 | AUC 0.700 | ECE 0.020
- abstention: θ [0.622, 0.398, 0.441, 0.445] | f 6.70/day | actions 4400 | win 0.553
- capital-neutral: ann +57.98% Sharpe +3.44 maxDD -5.63% | %days>0 0.55 | years +/++/++/+
- nulls: random-k p50 -8.4 p95 -3.2 | same-f abstain p95 +1.3 (Sharpe p95 -0.18) | roll p95 +19.6 | 0050 24h +12.7
- controls: junk p95 IC +0.0061 net -2.6 | shuffle IC +0.0115 | poscontrol IC +0.876 | fixed-epoch net +29.1 | **W4 anchor net +30.2 (IC +0.1232)**
- stability: unseen−seen +15.4 | Study B Δ +26.7 (actions 346) | inner-val net med +33.7 | pseudo-test same(+44.4)
- diagnostics: vol20 rank 0.862 | amp30 rank 0.854 | LU-entry 0.0000 | best_iter [80, 33, 78, 86]
- ladder (design §6): {'stage1': True, 'stage2': None, 'stage3': False} → stage 1
- feature gain top-15: w2_amp30 19.3%, amp_tau 15.9%, w2_vol20_t1 6.4%, w2_us_prevnight 6.0%, w2_ind_ret5_t1 4.8%, w2_rs_t1 4.3%, w2_gap_0915 3.2%, w2_over_t1 2.6%, w2_dt_share_t1 2.6%, w2_fin_util_t1 2.4%, dir_eff 1.7%, ret_tau 1.7%, w2_ret60_t1 1.4%, w2_ret_0915_1000 1.3%, w2_rs_c01 1.2%

**HD002 — test face, cost 38, selection theta**

| fold | days | rank_ic | ir | mi_lb | mi_null95 | ece | f | gross | net@58.5 | net@47.1 | net@38 | slip | minfee | cn_sharpe | cn_maxdd% | randk_p50 | randk_p95 | randabst_p95 | roll_p95 | 0050_24h | vol20_rk | unseen−seen | prec10 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 175 | 0.125 | 0.5 | 0 | 0.001 | 0.027 | 1.87 | 62.8 | 4.3 | 15.7 | 24.8 | -24.3 | 22.9 | 1.89 | -6.31 | -27.2 | -21.9 | 3.8 | 7.1 | -20.2 | 0.818 | 31.9 | 0.074 |
| 2 | 175 | 0.177 | 0.975 | 0.014 | 0.009 | 0.017 | 4.84 | 79.7 | 21.2 | 32.6 | 41.7 | -8.3 | 40.3 | 4.84 | -3.4 | -4.3 | 1.1 | 3.6 | 33.3 | 15.8 | 0.871 | 20.6 | 0.077 |
| 3 | 175 | 0.129 | 0.696 | 0.005 | 0.004 | 0.022 | 8.55 | 60.7 | 2.2 | 13.6 | 22.7 | -30.6 | 20.9 | 3.32 | -4.95 | -7.1 | -1.8 | -1 | 19.4 | 11.2 | 0.873 | -16.8 | 0.077 |
| 4 | 175 | 0.117 | 0.556 | 0.006 | 0.004 | 0.015 | 9.87 | 70.3 | 11.8 | 23.2 | 32.3 | -24.8 | 30.7 | 3.55 | -9.24 | -9.7 | -4.6 | -5 | 19.8 | 14.1 | 0.852 | 10.2 | 0.073 |

**HD002 — inner_val face, cost 38, selection theta**

| fold | days | rank_ic | ir | mi_lb | mi_null95 | ece | f | gross | net@58.5 | net@47.1 | net@38 | slip | minfee | cn_sharpe | cn_maxdd% | randk_p50 | randk_p95 | randabst_p95 | roll_p95 | 0050_24h | vol20_rk | unseen−seen | prec10 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 174 | 0.153 | 0.729 | 0.009 | 0.004 | 0 | 2.76 | 143.8 | 85.3 | 96.7 | 105.8 | 45.6 | 102.7 | 4.22 | -9.27 | 3.5 | 9.7 | 28.2 | 75.7 | 3.1 | 0.783 | -48.7 | 0.06 |
| 2 | 175 | 0.1 | 0.395 | 0.001 | 0.001 | 0 | 6.58 | 44.6 | -13.9 | -2.5 | 6.6 | -46 | 4 | 0.43 | -12.59 | -24.5 | -19.9 | -16.6 | 4.2 | -11.2 | 0.851 | -14.3 | 0.074 |
| 3 | 175 | 0.169 | 0.801 | 0.01 | 0.006 | 0 | 8.04 | 68 | 9.5 | 20.9 | 30 | -17.8 | 28.7 | 2.92 | -8.43 | -9.5 | -4.4 | -1.9 | 13.5 | 6.4 | 0.848 | 31.4 | 0.065 |
| 4 | 175 | 0.147 | 0.772 | 0.007 | 0.005 | 0 | 8.65 | 75.4 | 16.9 | 28.3 | 37.4 | -14.9 | 35.6 | 5.11 | -4.94 | -8 | -2.2 | -2.2 | 20.9 | 6.7 | 0.877 | -9.8 | 0.077 |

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

- net@38 +44.4 | gross +82.4 | slip -14.3 | rank-IC +0.0860 | f 6.42 | random-k p50 -0.2 p95 +4.8 | same-f p95 +8.3 | cn Sharpe +2.77 | vol20 rank 0.832 | 0050 24h +21.3 | years ++

### per-seed TEST net@main

| seed | net@38 |
|---|---|
| 0 | 27.8 |
| 1 | 28.7 |
| 2 | 28.5 |

(10441s)