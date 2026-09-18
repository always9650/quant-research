# HD001 tables (auto-generated 2026-09-18 11:20)

## HD001 — overnight τ=13:00 repr=A label=tail2 (79 features; reported seed 2; seeds net@38 [27.2, 25.8, 26.1])

- TEST face net@38 folds [8.0, 40.9, 25.1, 27.1] med **+26.1** Q1 +25.1 | gross +64.1 | @58.5 +5.6 | @47.1 +17.0 | slip -34.7 | minfee +24.0 | top-10 (no abstention) +26.2
- rank-IC med +0.1264 Q1 +0.1250 (IR +0.641) | MI lb 0.0047 vs null95 0.0026 | prec@10 0.093 | AUC 0.731 | ECE 0.012
- abstention: θ [0.503, 0.37, 0.418, 0.432] | f 9.98/day | actions 6126 | win 0.514
- capital-neutral: ann +65.54% Sharpe +3.23 maxDD -6.92% | %days>0 0.61 | years +/++/++/+
- nulls: random-k p50 -8.3 p95 -3.0 | same-f abstain p95 -3.0 (Sharpe p95 -0.49) | roll p95 +14.7 | 0050 24h +12.7
- controls: junk p95 IC +0.0066 net -4.4 | shuffle IC +0.0036 | poscontrol IC +0.433 | fixed-epoch net +22.9 | **W4 anchor net +30.2 (IC +0.1232)**
- stability: unseen−seen -1.5 | Study B Δ -11.7 (actions 284) | inner-val net med +29.0 | pseudo-test same(+35.1)
- diagnostics: vol20 rank 0.852 | amp30 rank 0.832 | LU-entry 0.0000 | best_iter [80, 74, 59, 21]
- ladder (design §6): {'stage1': True, 'stage2': None, 'stage3': False} → stage 1
- feature gain top-15: w2_amp30 10.7%, w2_vol20_t1 9.9%, vmid_ratio 7.8%, w2_dt_share_t1 5.5%, amp_tau 4.8%, w2_ret60_t1 4.1%, w2_ret20_t1 3.5%, ret_tau 3.3%, cumamt_ratio20 2.9%, w2_fin_util_t1 2.7%, dist_early_lo 2.5%, trend_r2 2.5%, w2_short_ratio_t1 2.2%, w2_dfin5_t1 2.1%, w2_ret5_t1 1.7%

**HD001 — test face, cost 38, selection theta**

| fold | days | rank_ic | ir | mi_lb | mi_null95 | ece | f | gross | net@58.5 | net@47.1 | net@38 | slip | minfee | cn_sharpe | cn_maxdd% | randk_p50 | randk_p95 | randabst_p95 | roll_p95 | 0050_24h | vol20_rk | unseen−seen | prec10 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 175 | 0.128 | 0.56 | 0.004 | 0.002 | 0.02 | 5.05 | 46 | -12.5 | -1.1 | 8 | -54.7 | 4.4 | 1.24 | -5.07 | -27.2 | -22.1 | -16.3 | 9.8 | -20.2 | 0.856 | 13.4 | 0.091 |
| 2 | 175 | 0.168 | 0.993 | 0.007 | 0.004 | 0.009 | 10 | 78.9 | 20.4 | 31.8 | 40.9 | -12.1 | 38.8 | 5.87 | -5.81 | -4 | 1.3 | 1.2 | 15.9 | 15.8 | 0.847 | 6.7 | 0.095 |
| 3 | 175 | 0.125 | 0.721 | 0.005 | 0.003 | 0.016 | 9.99 | 63.1 | 4.6 | 16 | 25.1 | -32.3 | 22.8 | 3.63 | -8.03 | -7.4 | -1.8 | -2.1 | 13.5 | 11.2 | 0.851 | -9.8 | 0.099 |
| 4 | 175 | 0.102 | 0.504 | 0.005 | 0.003 | 0.007 | 9.96 | 65.1 | 6.6 | 18 | 27.1 | -37 | 25.2 | 2.82 | -14.18 | -9.3 | -4.2 | -3.8 | 23.5 | 14.1 | 0.852 | -37.4 | 0.091 |

**HD001 — inner_val face, cost 38, selection theta**

| fold | days | rank_ic | ir | mi_lb | mi_null95 | ece | f | gross | net@58.5 | net@47.1 | net@38 | slip | minfee | cn_sharpe | cn_maxdd% | randk_p50 | randk_p95 | randabst_p95 | roll_p95 | 0050_24h | vol20_rk | unseen−seen | prec10 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 174 | 0.141 | 0.702 | 0.006 | 0.003 | 0 | 8.63 | 93.9 | 35.4 | 46.8 | 55.9 | -15.7 | 52.4 | 5.4 | -16.01 | 2.9 | 9.2 | 9.9 | 30.4 | 3.1 | 0.845 | 0.2 | 0.1 |
| 2 | 175 | 0.103 | 0.468 | 0.005 | 0.002 | 0 | 10 | 40.8 | -17.7 | -6.3 | 2.8 | -54.3 | -0.8 | 0.39 | -14 | -24.7 | -19.2 | -19.6 | -2.6 | -11.2 | 0.832 | -14.8 | 0.09 |
| 3 | 175 | 0.149 | 0.743 | 0.006 | 0.003 | 0 | 9.94 | 65.3 | 6.8 | 18.2 | 27.3 | -24 | 24.9 | 3.66 | -9.35 | -9.6 | -4.5 | -4.3 | 14.6 | 6.4 | 0.868 | 9.1 | 0.088 |
| 4 | 175 | 0.143 | 0.827 | 0.005 | 0.003 | 0 | 9.55 | 68.6 | 10.1 | 21.5 | 30.6 | -26.3 | 28.2 | 4.29 | -8.63 | -8 | -2.5 | -2.4 | 10.4 | 6.7 | 0.852 | 4.5 | 0.105 |

### reliability (TEST, pooled over folds; p̂ = isotonic(score) fitted on inner-val)

| bin | n | p_hat | realised |
|---|---|---|---|
| 0 | 6350 | 0.068 | 0.084 |
| 1 | 18820 | 0.147 | 0.163 |
| 2 | 32575 | 0.253 | 0.26 |
| 3 | 76710 | 0.356 | 0.354 |
| 4 | 30629 | 0.427 | 0.413 |
| 5 | 1667 | 0.522 | 0.439 |
| 6 | 33 | 0.624 | 0.485 |
| 7 | 3 | 0.75 | 0.333 |
| 9 | 37 | 1 | 0.595 |

### pseudo-test 2025-01-02..2026-08-06 (read once)

- net@38 +35.1 | gross +73.1 | slip -28.8 | rank-IC +0.0668 | f 9.90 | random-k p50 +0.1 p95 +4.8 | same-f p95 +4.7 | cn Sharpe +2.84 | vol20 rank 0.835 | 0050 24h +21.3 | years ++

### per-seed TEST net@main

| seed | net@38 |
|---|---|
| 0 | 27.2 |
| 1 | 25.8 |
| 2 | 26.1 |

(5137s)