# HD010 tables (auto-generated 2026-09-19 12:13)

## HD010 — overnight_c02 τ=13:00 repr=A label=cls38 k_target=10 (exit c02) (79 features; reported seed 0; seeds net@38 [15.6, 14.1, 21.3])

- TEST face net@38 folds [42.2, 20.6, 7.2, 10.6] med **+15.6** Q1 +10.6 | gross +53.6 | @58.5 -4.9 | @47.1 +6.5 | **slip -26.3** | minfee +13.8 | top-10 (no abstention) +8.6
- rank-IC med +0.0640 Q1 +0.0578 (IR +0.288) | MI lb 0.0037 vs null95 0.0041 | prec@10 0.067 | AUC 0.704 | ECE 0.027
- abstention: θ [0.493, 0.4, 0.418, 0.419] | f 9.71/day (folds [1.29, 9.6, 9.91, 9.82]) | actions 5360 | win 0.492
- capital-neutral (K_max 10): ann +20.50% Sharpe +0.84 maxDD -12.13% | %days>0 0.54 | years +/++/++/+
- nulls: random-k p50 -13.7 p95 -7.1 | same-f abstain p95 -3.8 (Sharpe p95 -0.48) | roll p95 +14.5 | 0050 24h +12.7
- controls: junk p95 IC +0.0083 net -8.7 | shuffle IC +0.0215 | poscontrol IC +0.878 | fixed-epoch net +7.1 | A-layer (HD002 scores on this leg) net +12.3 IC +0.0616 | W4 anchor net +13.8 (IC +0.0616)
- stability: unseen−seen -5.5 | Study B Δ +20.8 (actions 352) | inner-val net med +11.9 | pseudo-test same(+17.2)
- diagnostics: vol20 rank 0.881 | amp30 rank 0.873 | LU-entry 0.0000 | hold_min 1280
- ladder (design §6): {'stage1': False, 'stage2': None, 'stage3': False} → stage 0
- **vs HD002** (TEST medians): net@38 +15.6 vs +28.5 | gross +53.6 vs +66.5 | **slip -26.3 vs -24.6** | minfee +13.8 vs +26.8 | rank-IC +0.0640 vs +0.1271 | cn Sharpe +0.84 vs +3.44 | f 9.71 vs 6.70 | vol20 rank 0.881 vs 0.862
- HD002 model scored on this leg (a_layer arm, top-10): net +12.3 IC +0.0616 | best_iter [79, 42, 67, 66]
- feature gain top-15: w2_amp30 25.4%, amp_tau 15.9%, w2_ind_ret5_t1 5.8%, w2_vol20_t1 5.7%, w2_rs_t1 4.8%, w2_us_prevnight 4.8%, w2_gap_0915 2.4%, w2_fin_util_t1 1.6%, w2_over_t1 1.5%, w2_ret60_t1 1.4%, ret_tau 1.4%, w2_ret_0915_1000 1.3%, ind_amt_share_z 1.3%, w2_dt_share_t1 1.2%, newhigh_vol_ratio 1.2%

**HD010 — test face, cost 38, selection theta**

| fold | days | rank_ic | ir | mi_lb | mi_null95 | ece | f | gross | net@58.5 | net@47.1 | net@38 | slip | minfee | cn_sharpe | cn_maxdd% | randk_p50 | randk_p95 | randabst_p95 | roll_p95 | 0050_24h | vol20_rk | unseen−seen | prec10 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 175 | 0.07 | 0.294 | -0.001 | 0.001 | 0.011 | 1.29 | 80.2 | 21.7 | 33.1 | 42.2 | -3.7 | 40.2 | 0.38 | -9.05 | -34 | -28.8 | 19.1 | 3.3 | -20.2 | 0.811 | -13.7 | 0.072 |
| 2 | 175 | 0.097 | 0.497 | 0.007 | 0.009 | 0.028 | 9.6 | 58.6 | 0.1 | 11.5 | 20.6 | -18.5 | 18.7 | 2.68 | -11.58 | -7.9 | -2.1 | 0 | 17.4 | 15.8 | 0.881 | 2.8 | 0.068 |
| 3 | 175 | 0.058 | 0.281 | 0.003 | 0.004 | 0.026 | 9.91 | 45.2 | -13.3 | -1.9 | 7.2 | -34.1 | 5.3 | 0.75 | -15.08 | -12.4 | -5.5 | -7.9 | 11.6 | 11.2 | 0.882 | -14.9 | 0.067 |
| 4 | 175 | 0.05 | 0.224 | 0.004 | 0.004 | 0.033 | 9.82 | 48.6 | -9.9 | 1.5 | 10.6 | -34.1 | 9 | 0.92 | -12.68 | -15 | -8.7 | -7.5 | 26.1 | 14.1 | 0.888 | 5.5 | 0.057 |

**HD010 — inner_val face, cost 38, selection theta**

| fold | days | rank_ic | ir | mi_lb | mi_null95 | ece | f | gross | net@58.5 | net@47.1 | net@38 | slip | minfee | cn_sharpe | cn_maxdd% | randk_p50 | randk_p95 | randabst_p95 | roll_p95 | 0050_24h | vol20_rk | unseen−seen | prec10 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 174 | 0.094 | 0.498 | 0.004 | 0.003 | 0 | 2.85 | 62.1 | 3.6 | 15 | 24.1 | -23 | 20.4 | 1 | -13.26 | 1.7 | 9.3 | 12 | 70.7 | 3.1 | 0.796 | 27.4 | 0.047 |
| 2 | 175 | 0.058 | 0.249 | 0 | 0.001 | 0 | 9.79 | 33.6 | -24.9 | -13.5 | -4.4 | -45.5 | -7.4 | -0.62 | -26.84 | -31.1 | -24.5 | -25.1 | -14.1 | -11.2 | 0.882 | -7.9 | 0.073 |
| 3 | 175 | 0.093 | 0.421 | 0.005 | 0.005 | 0 | 9.18 | 47.6 | -10.9 | 0.5 | 9.6 | -29 | 7.5 | 0.94 | -17.38 | -14.7 | -9.6 | -8.1 | 10.9 | 6.4 | 0.854 | 7.5 | 0.071 |
| 4 | 175 | 0.072 | 0.365 | 0.002 | 0.003 | 0 | 7.49 | 52.2 | -6.3 | 5.1 | 14.2 | -29.3 | 12.1 | 1.26 | -14.82 | -11.6 | -6.1 | -3.3 | 27 | 6.7 | 0.891 | -31.4 | 0.067 |

### reliability (TEST, pooled over folds; p̂ = isotonic(score) fitted on inner-val)

| bin | n | p_hat | realised |
|---|---|---|---|
| 0 | 5792 | 0.06 | 0.075 |
| 1 | 16392 | 0.157 | 0.174 |
| 2 | 33181 | 0.258 | 0.257 |
| 3 | 92712 | 0.361 | 0.349 |
| 4 | 18278 | 0.426 | 0.43 |
| 5 | 229 | 0.542 | 0.402 |
| 6 | 94 | 0.662 | 0.436 |
| 7 | 71 | 0.753 | 0.31 |
| 8 | 28 | 0.874 | 0.357 |
| 9 | 45 | 0.976 | 0.533 |

### pseudo-test 2025-01-02..2026-08-06 (read once)

- net@38 +17.2 | gross +55.2 | slip -28.8 | rank-IC +0.0425 | f 6.49 | random-k p50 -7.3 p95 -0.9 | same-f p95 -0.7 | cn Sharpe +1.32 | vol20 rank 0.857 | 0050 24h +21.3 | years ++

### per-seed TEST net@main

| seed | net@38 |
|---|---|
| 0 | 15.6 |
| 1 | 14.1 |
| 2 | 21.3 |

(10796s)