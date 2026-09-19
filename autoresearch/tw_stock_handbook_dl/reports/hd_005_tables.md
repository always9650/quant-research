# HD005 tables (auto-generated 2026-09-19 01:44)

## HD005 — overnight τ=13:00 repr=A+C label=cls38 (162 features; reported seed 0; seeds net@38 [40.0, 43.7, 37.7])

- TEST face net@38 folds [79.1, 48.8, 13.9, 31.1] med **+40.0** Q1 +31.1 | gross +78.0 | @58.5 +19.5 | @47.1 +30.9 | slip -14.9 | minfee +38.9 | top-10 (no abstention) +28.6
- rank-IC med +0.1271 Q1 +0.1221 (IR +0.596) | MI lb 0.0051 vs null95 0.0043 | prec@10 0.074 | AUC 0.695 | ECE 0.018
- abstention: θ [0.5, 0.425, 0.429, 0.421] | f 6.00/day | actions 3905 | win 0.534
- capital-neutral: ann +40.62% Sharpe +3.08 maxDD -5.14% | %days>0 0.52 | years +/++/++/+
- nulls: random-k p50 -8.5 p95 -3.2 | same-f abstain p95 +5.9 (Sharpe p95 -0.30) | roll p95 +24.6 | 0050 24h +12.7
- controls: junk p95 IC +0.0076 net -2.9 | shuffle IC -0.0033 | poscontrol IC +0.916 | fixed-epoch net +28.6 | **W4 anchor net +30.2 (IC +0.1232)** | A-layer (HD002) net +28.5 IC +0.1262
- stability: unseen−seen +1.4 | Study B Δ -16.2 (actions 367) | inner-val net med +32.3 | pseudo-test same(+51.7)
- diagnostics: vol20 rank 0.847 | amp30 rank 0.838 | LU-entry 0.0000 | best_iter [25, 44, 89, 44]
- ladder (design §6): {'stage1': False, 'stage2': None, 'stage3': False} → stage 0
- feature gain top-15: amp_tau 12.0%, w2_amp30 10.6%, pool_mean_amp_tau 7.8%, rk_hsB_flag 5.5%, pool_mean_ret_tau 5.0%, rk_w2_amp30 4.8%, pool_mean_cumv_ratio20 4.6%, rk_hsA_flag 3.9%, rk_w2_hsB_0930 3.5%, rk_w2_S_1300 3.3%, rk_w2_locked_up_t1 2.8%, rk_w2_hsA_0930 2.7%, w2_us_prevnight 2.5%, w2_rs_t1 2.2%, w2_vol20_t1 2.2%

**HD005 — test face, cost 38, selection theta**

| fold | days | rank_ic | ir | mi_lb | mi_null95 | ece | f | gross | net@58.5 | net@47.1 | net@38 | slip | minfee | cn_sharpe | cn_maxdd% | randk_p50 | randk_p95 | randabst_p95 | roll_p95 | 0050_24h | vol20_rk | unseen−seen | prec10 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 175 | 0.122 | 0.485 | -0.001 | 0.002 | 0.015 | 0.75 | 117.1 | 58.6 | 70 | 79.1 | 22.7 | 77.1 | 1.64 | -2.38 | -26.9 | -21.4 | 36.7 | 48.7 | -20.2 | 0.811 |  | 0.078 |
| 2 | 175 | 0.172 | 0.951 | 0.013 | 0.01 | 0.021 | 4.18 | 86.8 | 28.3 | 39.7 | 48.8 | -3.2 | 48 | 3.11 | -3.81 | -4.3 | 1.7 | 10.5 | 28.6 | 15.8 | 0.869 | -15.4 | 0.071 |
| 3 | 175 | 0.132 | 0.689 | 0.005 | 0.004 | 0.028 | 7.82 | 51.9 | -6.6 | 4.8 | 13.9 | -38.7 | 12.9 | 3.06 | -6.48 | -7.6 | -2.7 | 1.2 | 20.5 | 11.2 | 0.846 | 1.4 | 0.083 |
| 4 | 175 | 0.115 | 0.503 | 0.005 | 0.005 | 0.009 | 9.57 | 69.1 | 10.6 | 22 | 31.1 | -26.7 | 29.7 | 3.32 | -12.13 | -9.4 | -3.7 | -1.9 | 20.6 | 14.1 | 0.848 | 2.5 | 0.07 |

**HD005 — inner_val face, cost 38, selection theta**

| fold | days | rank_ic | ir | mi_lb | mi_null95 | ece | f | gross | net@58.5 | net@47.1 | net@38 | slip | minfee | cn_sharpe | cn_maxdd% | randk_p50 | randk_p95 | randabst_p95 | roll_p95 | 0050_24h | vol20_rk | unseen−seen | prec10 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 174 | 0.126 | 0.592 | 0.006 | 0.005 | 0 | 2.48 | 105 | 46.5 | 57.9 | 67 | 6.1 | 63 | 1.77 | -11.44 | 3.2 | 9.2 | 23.5 | 55.9 | 3.1 | 0.74 | -16.8 | 0.067 |
| 2 | 175 | 0.099 | 0.397 | -0 | 0.002 | 0 | 6.52 | 48.9 | -9.6 | 1.8 | 10.9 | -43.6 | 9.1 | 1.35 | -9.75 | -24.4 | -20 | -17.7 | -1 | -11.2 | 0.828 | -14.2 | 0.082 |
| 3 | 175 | 0.166 | 0.76 | 0.009 | 0.006 | 0 | 7.32 | 74.1 | 15.6 | 27 | 36.1 | -11.5 | 35.2 | 4.07 | -5.01 | -9 | -4.6 | -0.1 | 14.2 | 6.4 | 0.823 | -8.7 | 0.063 |
| 4 | 175 | 0.145 | 0.748 | 0.005 | 0.005 | 0 | 8.24 | 66.4 | 7.9 | 19.3 | 28.4 | -24.4 | 27.4 | 3.86 | -5.99 | -8 | -3.2 | -2.3 | 21.6 | 6.7 | 0.853 | 21.2 | 0.075 |

### reliability (TEST, pooled over folds; p̂ = isotonic(score) fitted on inner-val)

| bin | n | p_hat | realised |
|---|---|---|---|
| 0 | 7629 | 0.059 | 0.065 |
| 1 | 17275 | 0.157 | 0.158 |
| 2 | 29190 | 0.25 | 0.252 |
| 3 | 80483 | 0.349 | 0.352 |
| 4 | 31648 | 0.423 | 0.423 |
| 5 | 575 | 0.523 | 0.577 |
| 7 | 16 | 0.765 | 0.688 |
| 9 | 8 | 1 | 0.375 |

### pseudo-test 2025-01-02..2026-08-06 (read once)

- net@38 +51.7 | gross +89.7 | slip -7.7 | rank-IC +0.0910 | f 6.04 | random-k p50 +0.1 p95 +4.1 | same-f p95 +8.1 | cn Sharpe +2.97 | vol20 rank 0.823 | 0050 24h +21.3 | years ++

### per-seed TEST net@main

| seed | net@38 |
|---|---|
| 0 | 40 |
| 1 | 43.7 |
| 2 | 37.7 |

(15592s)