# HD012 tables (auto-generated 2026-09-20 05:00)

## HD012 — intraday_0930 τ=09:30 repr=A model=lgbm label=cls43.5 k_target=5 (buy vwap_c03 → sell vwap_c10) (66 features; reported seed 1; seeds net@43.5 [-68.7, -64.6, -64.2])

- TEST face net@43.5 folds [-73.1, -36.7, -56.1, -81.2] med **-64.6** Q1 -73.1 | gross -21.1 | @32.1 -53.2 | @23 -44.1 | **slip -107.7** | minfee -64.6 | top-5 (no abstention) -72.5
- rank-IC med -0.1213 Q1 -0.1271 (IR -0.653) | MI lb 0.0067 vs null95 0.0030 | prec@10 0.054 | AUC 0.689 | ECE 0.013
- abstention: θ [0.319, 0.303, 0.342, 0.257] | f 3.15/day (folds [4.09, 0.7, 2.21, 4.7]) | actions 2048 | win 0.360
- capital-neutral (K_max 5): ann -104.01% Sharpe -4.91 maxDD -72.64% | %days>0 0.29 | years −/−−/−−/−
- nulls: random-k p50 -61.8 p95 -53.7 | same-f abstain p95 -48.6 (Sharpe p95 -5.42) | roll p95 -48.6 | 0050 24h +12.7
- controls: junk p95 IC +0.0055 net -53.6 | shuffle IC -0.0358 | poscontrol IC +0.880 | fixed-epoch net -78.7 | A-layer (HD012) net +nan IC +nan | **W4 anchor net -92.7 (IC -0.1515)**
- stability: unseen−seen +20.7 | Study B Δ +26.0 (actions 226) | inner-val net med -63.4 | pseudo-test same(-76.5)
- diagnostics: vol20 rank 0.817 | amp30 rank 0.835 | LU-entry 0.0000 | hold_min 205
- ladder (design §6): {'stage1': False, 'stage2': None, 'stage3': False} → stage 0
- **vs W4 anchor (intra, top-5 tail q=2%)**: net@43.5 -64.6 vs -92.7 | rank-IC -0.1213 vs -0.1515 | slip -107.7
- best_iter [599, 358, 334, 470] | feature gain top-15: w2_amp30 18.9%, w2_us_prevnight 8.1%, w2_ind_ret5_t1 5.4%, amp_tau 4.9%, w2_rs_t1 4.4%, ind_amt_share_z 3.4%, w2_fin_util_t1 3.1%, w2_intra_t1 2.8%, w2_over_t1 2.5%, ret_tau 2.4%, w2_ret20_t1 2.4%, w2_gap_0915 2.0%, w2_vol20_t1 2.0%, w2_ret60_t1 1.8%, w2_short_ratio_t1 1.6%

**HD012 — test face, cost 43.5, selection theta**

| fold | days | rank_ic | ir | mi_lb | mi_null95 | ece | f | gross | net@43.5 | net@32.1 | net@23 | slip | minfee | cn_sharpe | cn_maxdd% | randk_p50 | randk_p95 | randabst_p95 | roll_p95 | 0050_24h | vol20_rk | unseen−seen | prec10 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 175 | -0.115 | -0.488 | 0.002 | 0.001 | 0.014 | 4.09 | -29.6 | -73.1 | -61.7 | -52.6 | -113.7 | -73.1 | -6.01 | -100.9 | -60.7 | -53 | -49.9 | -57.3 | -20.2 | 0.786 | 20.7 | 0.054 |
| 2 | 175 | -0.114 | -0.606 | 0.009 | 0.006 | 0.012 | 0.7 | 6.8 | -36.7 | -25.3 | -16.2 | -79.4 | -36.7 | -2.2 | -10.91 | -53.9 | -46.8 | -29 | 6.5 | 15.8 | 0.84 |  | 0.05 |
| 3 | 175 | -0.132 | -0.71 | 0.007 | 0.004 | 0.02 | 2.21 | -12.6 | -56.1 | -44.7 | -35.6 | -101.7 | -56.2 | -3.81 | -44.38 | -62.8 | -54.5 | -47.4 | -39.8 | 11.2 | 0.834 | 47.8 | 0.071 |
| 4 | 175 | -0.127 | -0.701 | 0.006 | 0.003 | 0.011 | 4.7 | -37.7 | -81.2 | -69.8 | -60.7 | -128 | -81.2 | -7.98 | -133.29 | -69.7 | -59.6 | -60.4 | -61.1 | 14.1 | 0.801 | -10.8 | 0.054 |

**HD012 — inner_val face, cost 43.5, selection theta**

| fold | days | rank_ic | ir | mi_lb | mi_null95 | ece | f | gross | net@43.5 | net@32.1 | net@23 | slip | minfee | cn_sharpe | cn_maxdd% | randk_p50 | randk_p95 | randabst_p95 | roll_p95 | 0050_24h | vol20_rk | unseen−seen | prec10 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 174 | -0.061 | -0.251 | 0.005 | 0.002 | 0 | 4.75 | -34 | -77.5 | -66.1 | -57 | -125.1 | -77.5 | -5.51 | -124.22 | -75.8 | -67.2 | -65 | -75.9 | 3.1 | 0.764 | -34.5 | 0.048 |
| 2 | 175 | -0.122 | -0.54 | 0.004 | 0.002 | 0 | 2.21 | -16.3 | -59.8 | -48.4 | -39.3 | -102.7 | -59.8 | -3.35 | -46.82 | -57.3 | -49 | -40.2 | -51.7 | -11.2 | 0.82 | 47.3 | 0.06 |
| 3 | 175 | -0.118 | -0.524 | 0.007 | 0.004 | 0 | 1.98 | 11.1 | -32.4 | -21 | -11.9 | -76.2 | -32.5 | -2.36 | -26.32 | -57.5 | -50.4 | -41.6 | -43.9 | 6.4 | 0.813 | -19.7 | 0.053 |
| 4 | 175 | -0.111 | -0.628 | 0.007 | 0.003 | 0 | 3.9 | -23.5 | -67 | -55.6 | -46.5 | -109.2 | -67 | -7.09 | -95.5 | -61.7 | -55.1 | -52.7 | -39.4 | 6.7 | 0.791 | 7.2 | 0.059 |

### reliability (TEST, pooled over folds; p̂ = isotonic(score) fitted on inner-val)

| bin | n | p_hat | realised |
|---|---|---|---|
| 0 | 15059 | 0.066 | 0.068 |
| 1 | 73708 | 0.157 | 0.152 |
| 2 | 71685 | 0.231 | 0.22 |
| 3 | 7122 | 0.318 | 0.309 |
| 4 | 923 | 0.446 | 0.493 |
| 5 | 53 | 0.536 | 0.377 |
| 6 | 11 | 0.657 | 0.455 |

### pseudo-test 2025-01-02..2026-08-06 (read once)

- net@43.5 -76.5 | gross -33.0 | slip -128.6 | rank-IC -0.0852 | f 1.67 | random-k p50 -65.3 p95 -59.3 | same-f p95 -44.8 | cn Sharpe -2.58 | vol20 rank 0.828 | 0050 24h +20.5 | years −−

### per-seed TEST net@main

| seed | net@43.5 |
|---|---|
| 0 | -68.7 |
| 1 | -64.6 |
| 2 | -64.2 |

(37522s)