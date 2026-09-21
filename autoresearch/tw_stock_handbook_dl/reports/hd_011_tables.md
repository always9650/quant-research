# HD011 tables (auto-generated 2026-09-19 15:41)

## HD011 — overnight τ=13:00 repr=A label=cls38 k_target=10 (label net = R − slip − c) (79 features; reported seed 1; seeds net@38 [34.5, 33.2, 31.3])

- TEST face net@38 folds [38.5, 40.2, 22.8, 28.0] med **+33.2** Q1 +28.0 | gross +71.2 | @58.5 +12.7 | @47.1 +24.1 | **slip -18.2** | minfee +31.5 | top-10 (no abstention) +24.1
- rank-IC med +0.1217 Q1 +0.1188 (IR +0.608) | MI lb 0.0052 vs null95 0.0038 | prec@10 0.068 | AUC 0.689 | ECE 0.016
- abstention: θ [0.525, 0.411, 0.447, 0.444] | f 4.39/day (folds [2.07, 2.45, 6.33, 9.08]) | actions 3489 | win 0.553
- capital-neutral (K_max 10): ann +30.44% Sharpe +2.74 maxDD -5.59% | %days>0 0.47 | years +/++/++/+
- nulls: random-k p50 -8.6 p95 -3.1 | same-f abstain p95 +1.6 (Sharpe p95 -0.35) | roll p95 +19.9 | 0050 24h +12.7
- controls: junk p95 IC +0.0073 net -2.9 | shuffle IC -0.0097 | poscontrol IC +0.876 | fixed-epoch net +23.9 | A-layer (HD002 scores on this leg) net +28.7 IC +0.1271 | W4 anchor net +30.2 (IC +0.1232)
- stability: unseen−seen +23.5 | Study B Δ -3.6 (actions 305) | inner-val net med +34.9 | pseudo-test same(+43.9)
- diagnostics: vol20 rank 0.837 | amp30 rank 0.830 | LU-entry 0.0000 | hold_min 1265
- ladder (design §6): {'stage1': False, 'stage2': None, 'stage3': False} → stage 0
- **vs HD002** (TEST medians): net@38 +33.2 vs +28.5 | gross +71.2 vs +66.5 | **slip -18.2 vs -24.6** | minfee +31.5 vs +26.8 | rank-IC +0.1217 vs +0.1271 | cn Sharpe +2.74 vs +3.44 | f 4.39 vs 6.70 | vol20 rank 0.837 vs 0.862
- HD002 model scored on this leg (a_layer arm, top-10): net +28.7 IC +0.1271 | best_iter [85, 39, 117, 228]
- feature gain top-15: w2_amp30 15.5%, amp_tau 13.3%, w2_us_prevnight 7.1%, w2_ind_ret5_t1 5.3%, w2_vol20_t1 5.1%, w2_rs_t1 4.0%, w2_gap_0915 3.7%, w2_fin_util_t1 3.0%, w2_dt_share_t1 2.6%, w2_over_t1 2.2%, ind_amt_share_z 1.9%, dir_eff 1.7%, w2_ret60_t1 1.6%, ret_tau 1.5%, w2_hi20_prox_t1 1.3%

**HD011 — test face, cost 38, selection theta**

| fold | days | rank_ic | ir | mi_lb | mi_null95 | ece | f | gross | net@58.5 | net@47.1 | net@38 | slip | minfee | cn_sharpe | cn_maxdd% | randk_p50 | randk_p95 | randabst_p95 | roll_p95 | 0050_24h | vol20_rk | unseen−seen | prec10 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 175 | 0.119 | 0.481 | -0 | 0.001 | 0.022 | 2.07 | 76.5 | 18 | 29.4 | 38.5 | -9.9 | 36.4 | 1.79 | -6.3 | -26.9 | -22 | 2 | 9.1 | -20.2 | 0.812 | 29.1 | 0.069 |
| 2 | 175 | 0.172 | 0.966 | 0.013 | 0.009 | 0.013 | 2.45 | 78.2 | 19.7 | 31.1 | 40.2 | -10.2 | 38.7 | 3.24 | -3.26 | -4.4 | 0.2 | 9.2 | 30 | 15.8 | 0.874 | 45.9 | 0.075 |
| 3 | 175 | 0.125 | 0.673 | 0.005 | 0.004 | 0.019 | 6.33 | 60.8 | 2.3 | 13.7 | 22.8 | -27.2 | 21.5 | 2.6 | -4.89 | -7.5 | -2.4 | 1.1 | 22 | 11.2 | 0.851 | -15.9 | 0.065 |
| 4 | 175 | 0.11 | 0.544 | 0.005 | 0.004 | 0.013 | 9.08 | 66 | 7.5 | 18.9 | 28 | -26.1 | 26.7 | 2.88 | -8.4 | -9.6 | -3.8 | -3.7 | 17.7 | 14.1 | 0.822 | 17.9 | 0.067 |

**HD011 — inner_val face, cost 38, selection theta**

| fold | days | rank_ic | ir | mi_lb | mi_null95 | ece | f | gross | net@58.5 | net@47.1 | net@38 | slip | minfee | cn_sharpe | cn_maxdd% | randk_p50 | randk_p95 | randabst_p95 | roll_p95 | 0050_24h | vol20_rk | unseen−seen | prec10 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 174 | 0.143 | 0.685 | 0.009 | 0.004 | 0 | 3.48 | 119.3 | 60.8 | 72.2 | 81.3 | 19.3 | 78 | 3.76 | -14.63 | 3.2 | 9.2 | 21.6 | 62 | 3.1 | 0.797 | -18 | 0.063 |
| 2 | 175 | 0.097 | 0.39 | 0.001 | 0.001 | 0 | 5.01 | 49.9 | -8.6 | 2.8 | 11.9 | -41.5 | 9.2 | 0.51 | -12.44 | -24.1 | -18.5 | -10.4 | 0.9 | -11.2 | 0.847 | -0.7 | 0.071 |
| 3 | 175 | 0.167 | 0.815 | 0.009 | 0.006 | 0 | 7.1 | 73.1 | 14.6 | 26 | 35.1 | -12 | 33.7 | 3.23 | -10.78 | -8.5 | -5 | -3.2 | 16.5 | 6.4 | 0.807 | 14.8 | 0.065 |
| 4 | 175 | 0.145 | 0.764 | 0.006 | 0.004 | 0 | 6.46 | 72.8 | 14.3 | 25.7 | 34.8 | -15 | 33.5 | 3.34 | -6.39 | -8.5 | -3 | 0.8 | 28.7 | 6.7 | 0.851 | -23.5 | 0.063 |

### reliability (TEST, pooled over folds; p̂ = isotonic(score) fitted on inner-val)

| bin | n | p_hat | realised |
|---|---|---|---|
| 0 | 7595 | 0.055 | 0.064 |
| 1 | 16444 | 0.154 | 0.162 |
| 2 | 30025 | 0.252 | 0.249 |
| 3 | 77008 | 0.351 | 0.353 |
| 4 | 32999 | 0.424 | 0.409 |
| 5 | 2199 | 0.517 | 0.487 |
| 6 | 265 | 0.623 | 0.468 |
| 7 | 92 | 0.721 | 0.457 |
| 8 | 196 | 0.819 | 0.505 |
| 9 | 1 | 1 | 0 |

### pseudo-test 2025-01-02..2026-08-06 (read once)

- net@38 +43.9 | gross +81.9 | slip -13.2 | rank-IC +0.0902 | f 6.23 | random-k p50 +0.0 p95 +4.7 | same-f p95 +8.8 | cn Sharpe +2.35 | vol20 rank 0.826 | 0050 24h +21.3 | years ++

### per-seed TEST net@main

| seed | net@38 |
|---|---|
| 0 | 34.5 |
| 1 | 33.2 |
| 2 | 31.3 |

(12475s)