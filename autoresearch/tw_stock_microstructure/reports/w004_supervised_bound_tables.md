# W004 supervised upper-bound tables (auto-generated 2026-09-17 06:32)

## intra — intra_1000 (buy vwap_c03, sell vwap_c10; k=10; cost 43.5 bps; inner-val, 4 folds)

**Verdict: GateFail (econ ≤ 零參數規則)**

- pool gross mean (DEV, ok cells): -20.7 bps/day; rows 304,020; positive rate 0.0220; features (23): amp30, vol20_t1, fin_util_t1, dt_share_t1, rs_c01, rs_t1, has_fut, gap_0915, ret60_t1, short_ratio_t1, sbl_ratio_t1, ret20_t1, gain0930, hi20_prox_t1, hsB_0930, ret5_t1, cumv_c02_ratio, v_c01_ratio, liq20_rank, locked_up_t1, rev_yoy, over_t1, dfin5_t1
- main net folds [-124.7 -101.5  -81.6  -80.9] med -91.5 Q1 -101.5 | random-k p50 [-76.4 -57.7 -57.5 -61.8] med -59.8 | random-k p95 [-69.3 -51.6 -51.5 -56.7] | junk p95 net [-65.4 -52.4 -52.9 -58.1] | roll p95 [-69.5 -60.1 -62.6 -64.9] | 0050 gross [-0.8  0.3  3.8 -2.9]
- precision@10 main [0.068 0.079 0.073 0.093] med 0.076 | junk p95 [0.029 0.029 0.030 0.029] med 0.029 | base 0.0223 | lift 3.41× | label_shuffle med 0.021 | positive_control med 0.268 | fixed_tree med 0.077 / net -82.7 | label_q5 prec 0.081 / net -83.4
- gate: (1) precision PASS; (2) econ vs zero-param FAIL; (3) net>0 no
- per-year main net (bps/day): 2021:-123.7 2022:-98.7 2023:-80.7 2024:-40.8 | %days>0 0.27 | mean vol20 rank of picks 0.863
- feature gain: amp30 23.2%, rs_t1 10.9%, gain0930 7.5%, cumv_c02_ratio 6.5%, ret20_t1 5.9%, ret60_t1 4.6%, dfin5_t1 3.6%, gap_0915 3.2%, fin_util_t1 3.0%, rs_c01 2.9%

### cost ladder / k shape (main arm, per fold)

| fold | gross | net@43.5 | net@32.1 | net@23 | net_slip@43.5 | net_slip@32.1 | net_slip@23 | net_k5 | net_k20 | ci_lo | ci_hi | pct_days_pos | best_iter |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | -81.174 | -124.674 | -113.274 | -104.174 | -179.242 | -167.842 | -158.742 | -133.445 | -114.933 | -145.706 | -104.695 | 0.276 | 114 |
| 2 | -57.971 | -101.471 | -90.071 | -80.971 | -148.536 | -137.136 | -128.036 | -109.812 | -87.706 | -116.395 | -86.402 | 0.234 | 37 |
| 3 | -38.097 | -81.597 | -70.197 | -61.097 | -123.615 | -112.215 | -103.115 | -90.172 | -78.434 | -94.206 | -63.299 | 0.303 | 35 |
| 4 | -37.448 | -80.948 | -69.548 | -60.448 | -125.912 | -114.512 | -105.412 | -77.025 | -78.195 | -98.618 | -61.667 | 0.28 | 59 |

## over — over (buy vwap_c10, sell vwap_c01(t+1); k=10; cost 58.5 bps; inner-val, 4 folds)

**Verdict: 過門檻 (net > 0；仍為 exploratory)**

- pool gross mean (DEV, ok cells): +30.6 bps/day; rows 300,154; positive rate 0.0219; features (28): amp30, fin_util_t1, dt_share_t1, vol20_t1, rs_t1, rs_c01, has_fut, ret60_t1, short_ratio_t1, sbl_ratio_t1, over_t1, p1300_vs_hi, rev_yoy, ret20_t1, gap_0915, hi20_prox_t1, gain0930, ind_ret5_t1, hsB_1300, ret5_t1, hsB_0930, liq20_rank, S_1300, pos_c01, dfin5_t1, locked_up_t1, ret_0915_1000, gain1300
- main net folds [ 31.3 -14.8   3.3   9.4] med +6.3 Q1 +3.3 | random-k p50 [-16.9 -44.8 -28.7 -28.4] med -28.6 | random-k p95 [-11.1 -40.0 -24.4 -23.6] | junk p95 net [-11.4 -40.1 -26.2 -22.9] | roll p95 [ -5.0 -27.1 -13.7 -12.0] | 0050 gross [ 4.6 -9.0  4.0  7.6]
- precision@10 main [0.099 0.093 0.082 0.093] med 0.093 | junk p95 [0.028 0.029 0.027 0.029] med 0.028 | base 0.0223 | lift 4.17× | label_shuffle med 0.032 | positive_control med 0.277 | fixed_tree med 0.091 / net +8.4 | label_q5 prec 0.094 / net +9.0
- gate: (1) precision PASS; (2) econ vs zero-param PASS; (3) net>0 yes
- per-year main net (bps/day): 2021:+30.1 2022:-13.6 2023:+13.8 2024:-20.8 | %days>0 0.54 | mean vol20 rank of picks 0.832
- feature gain: gain1300 17.6%, vol20_t1 11.0%, amp30 8.7%, rs_t1 6.0%, ret5_t1 4.6%, ret60_t1 4.1%, dt_share_t1 3.8%, ret20_t1 3.7%, p1300_vs_hi 3.0%, dfin5_t1 3.0%

### cost ladder / k shape (main arm, per fold)

| fold | gross | net@58.5 | net@47.1 | net@38 | net_slip@58.5 | net_slip@47.1 | net_slip@38 | net_k5 | net_k20 | ci_lo | ci_hi | pct_days_pos | best_iter |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 89.817 | 31.317 | 42.717 | 51.817 | -34.826 | -23.426 | -14.326 | 41.646 | 21.315 | 5.98 | 50.966 | 0.598 | 119 |
| 2 | 43.675 | -14.825 | -3.425 | 5.675 | -70.643 | -59.243 | -50.143 | -8.163 | -19.383 | -28.981 | -0.52 | 0.491 | 77 |
| 3 | 61.829 | 3.329 | 14.729 | 23.829 | -46.753 | -35.353 | -26.253 | 5.624 | -1.314 | -10.969 | 15.136 | 0.503 | 62 |
| 4 | 67.862 | 9.362 | 20.762 | 29.862 | -45.845 | -34.445 | -25.345 | 12.118 | 4.533 | -6.85 | 24.755 | 0.554 | 63 |
