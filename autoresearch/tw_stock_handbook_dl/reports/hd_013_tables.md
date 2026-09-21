# HD013 tables (auto-generated 2026-09-20 16:45)

## HD013 — intraday_1000 τ=10:00 repr=A model=lgbm label=cls43.5 k_target=5 (buy vwap_c04 → sell vwap_c10) (68 features; reported seed 0; seeds net@43.5 [-71.8, -67.6, -78.6])

- TEST face net@43.5 folds [-60.5, -80.9, -76.1, -67.4] med **-71.8** Q1 -76.1 | gross -28.3 | @32.1 -60.4 | @23 -51.3 | **slip -112.1** | minfee -71.9 | top-5 (no abstention) -71.7
- rank-IC med -0.1088 Q1 -0.1174 (IR -0.606) | MI lb 0.0064 vs null95 0.0034 | prec@10 0.055 | AUC 0.684 | ECE 0.013
- abstention: θ [0.332, 0.31, 0.306, 0.216] | f 2.79/day (folds [1.89, 2.11, 3.47, 3.89]) | actions 1988 | win 0.327
- capital-neutral (K_max 5): ann -102.24% Sharpe -7.37 maxDD -70.45% | %days>0 0.24 | years −/−−/−−/−
- nulls: random-k p50 -57.4 p95 -51.0 | same-f abstain p95 -47.8 (Sharpe p95 -6.90) | roll p95 -45.8 | 0050 24h +12.7
- controls: junk p95 IC +0.0078 net -51.9 | shuffle IC -0.0048 | poscontrol IC +0.878 | fixed-epoch net -77.9 | A-layer (HD013) net +nan IC +nan | **W4 anchor net -85.2 (IC -0.1511)**
- stability: unseen−seen -14.7 | Study B Δ +10.9 (actions 169) | inner-val net med -70.9 | pseudo-test same(-43.2)
- diagnostics: vol20 rank 0.809 | amp30 rank 0.826 | LU-entry 0.0000 | hold_min 175
- ladder (design §6): {'stage1': False, 'stage2': None, 'stage3': False} → stage 0
- **vs W4 anchor (intra1000, top-5 tail q=2%)**: net@43.5 -71.8 vs -85.2 | rank-IC -0.1088 vs -0.1511 | slip -112.1
- best_iter [600, 591, 591, 594] | feature gain top-15: w2_amp30 15.9%, w2_us_prevnight 7.8%, w2_ind_ret5_t1 5.1%, w2_rs_t1 4.8%, amp_tau 3.7%, ind_amt_share_z 3.2%, w2_fin_util_t1 2.8%, w2_over_t1 2.4%, w2_intra_t1 2.3%, w2_vol20_t1 2.3%, w2_ret20_t1 2.2%, ret_tau 2.2%, w2_gap_0915 1.8%, w2_ret60_t1 1.7%, vwap_dist 1.7%

**HD013 — test face, cost 43.5, selection theta**

| fold | days | rank_ic | ir | mi_lb | mi_null95 | ece | f | gross | net@43.5 | net@32.1 | net@23 | slip | minfee | cn_sharpe | cn_maxdd% | randk_p50 | randk_p95 | randabst_p95 | roll_p95 | 0050_24h | vol20_rk | unseen−seen | prec10 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 175 | -0.1 | -0.433 | 0.002 | 0.002 | 0.007 | 1.89 | -17 | -60.5 | -49.1 | -40 | -100.1 | -60.5 | -2.88 | -35.91 | -57 | -51.1 | -45.7 | -49 | -20.2 | 0.799 | -16.6 | 0.051 |
| 2 | 175 | -0.096 | -0.562 | 0.008 | 0.005 | 0.024 | 2.11 | -37.4 | -80.9 | -69.5 | -60.4 | -121.9 | -80.9 | -7.37 | -55.76 | -54.8 | -48.8 | -42.8 | -42.7 | 15.8 | 0.819 | -35.2 | 0.055 |
| 3 | 175 | -0.129 | -0.708 | 0.006 | 0.004 | 0.016 | 3.47 | -32.6 | -76.1 | -64.7 | -55.6 | -116 | -76.2 | -7.91 | -85.14 | -57.8 | -51 | -49.9 | -32.6 | 11.2 | 0.811 | 17.2 | 0.072 |
| 4 | 175 | -0.117 | -0.651 | 0.006 | 0.003 | 0.009 | 3.89 | -23.9 | -67.4 | -56 | -46.9 | -108.1 | -67.5 | -7.38 | -103.98 | -61.6 | -53.8 | -51.7 | -49.1 | 14.1 | 0.808 | -12.7 | 0.054 |

**HD013 — inner_val face, cost 43.5, selection theta**

| fold | days | rank_ic | ir | mi_lb | mi_null95 | ece | f | gross | net@43.5 | net@32.1 | net@23 | slip | minfee | cn_sharpe | cn_maxdd% | randk_p50 | randk_p95 | randabst_p95 | roll_p95 | 0050_24h | vol20_rk | unseen−seen | prec10 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 174 | -0.062 | -0.267 | 0.007 | 0.002 | 0 | 3.03 | -20.4 | -63.9 | -52.5 | -43.4 | -111.9 | -64 | -3.57 | -64.59 | -67.6 | -60 | -55.5 | -49.6 | 3.1 | 0.772 | -26.1 | 0.061 |
| 2 | 175 | -0.097 | -0.445 | 0.005 | 0.002 | 0 | 3.13 | -26.8 | -70.3 | -58.9 | -49.8 | -110.2 | -70.3 | -4.85 | -60.66 | -53.8 | -48.2 | -43.8 | -42.5 | -11.2 | 0.807 | -26.1 | 0.066 |
| 3 | 175 | -0.093 | -0.435 | 0.006 | 0.004 | 0 | 3.17 | -28 | -71.5 | -60.1 | -51 | -110.6 | -71.5 | -6.43 | -70.67 | -55.8 | -50.5 | -48.1 | -51.5 | 6.4 | 0.791 | -14.8 | 0.057 |
| 4 | 175 | -0.121 | -0.69 | 0.006 | 0.003 | 0 | 3.31 | -42.2 | -85.7 | -74.3 | -65.2 | -124.2 | -85.7 | -10.19 | -98.01 | -59.5 | -53.9 | -48.4 | -29.2 | 6.7 | 0.82 | 23.6 | 0.057 |

### reliability (TEST, pooled over folds; p̂ = isotonic(score) fitted on inner-val)

| bin | n | p_hat | realised |
|---|---|---|---|
| 0 | 25739 | 0.067 | 0.066 |
| 1 | 100183 | 0.153 | 0.147 |
| 2 | 38836 | 0.233 | 0.222 |
| 3 | 2907 | 0.327 | 0.289 |
| 4 | 162 | 0.444 | 0.469 |
| 5 | 55 | 0.526 | 0.491 |
| 6 | 288 | 0.627 | 0.545 |
| 9 | 2 | 1 | 0.5 |

### pseudo-test 2025-01-02..2026-08-06 (read once)

- net@43.5 -43.2 | gross +0.3 | slip -88.6 | rank-IC -0.0762 | f 1.91 | random-k p50 -57.0 p95 -51.8 | same-f p95 -40.5 | cn Sharpe -2.40 | vol20 rank 0.815 | 0050 24h +20.5 | years −−

### per-seed TEST net@main

| seed | net@43.5 |
|---|---|
| 0 | -71.8 |
| 1 | -67.6 |
| 2 | -78.6 |

(40546s)