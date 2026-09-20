# P4 audits on the HD012 action subset — leg intraday_0930 (auto-generated 2026-09-20 05:04)

> TEST face, reported seed 1, theta abstention (K_max 5); 2048 actions over 4 folds.

## 1. Min-fee line vs lot size (design §2.3: per-side fee = max(notional × 0.1425 % × discount, 20 TWD); 43.5 tier ⇒ discount 1.00 ⇒ floor binds below notional 14,035 TWD)

| lots | notional_med_TWD | net_minfee_med | net_minfee_folds | share_actions_at_floor |
|---|---|---|---|---|
| 1 | 110912 | -64.6 | [-73.1, -36.7, -56.2, -81.2] | 0.006 |
| 3 | 332737 | -64.6 | [-73.1, -36.7, -56.1, -81.2] | 0 |
| 10 | 1109123 | -64.6 | [-73.1, -36.7, -56.1, -81.2] | 0 |

- reference: net@43.5 (no floor) med -64.6; 1-lot min-fee line in the TSV = -64.6

## 2. Buyability (entry VWAP vwap_c03 vs limit-up; pool already excludes entry VWAP ≥ LU − 0.5 tick)

- pool cells removed by the buyability filter: 2,244 of 420,079 (0.53%)

| fold | actions | dist_ticks_p10 | dist_ticks_med | share_within_1tick | share_within_1pct | net_near_LU(<=1%) | net_far |
|---|---|---|---|---|---|---|---|
| 1 | 716 | 17.5 | 34.8 | 0 | 0.001 | 50.3 | -70 |
| 2 | 122 | 13.2 | 36.2 | 0 | 0 |  | -38.3 |
| 3 | 387 | 12 | 28.6 | 0 | 0.013 | -5.9 | -58.1 |
| 4 | 823 | 10.9 | 28.8 | 0.001 | 0.023 | 17 | -83.6 |

- LU-entry share on the action subset: 0.0000 (should be 0)

## 3. Entry / exit window rs (bps; the slippage model = half the window range): pool level (DEV) vs the action subset

| window | p10 | p50 | mean | p90 |
|---|---|---|---|---|
| rs_c03 (entry) pool | 12.2 | 27.1 | 33.6 | 61.4 |
| rs_c10 (exit) pool | 8.5 | 17.3 | 20.7 | 35.7 |
| slip = 0.5(rs_e + rs_x) pool | 11.9 | 23.2 | 27.2 | 46.6 |
| rs_c03 (entry) actions | 26.9 | 49.6 | 58.4 | 102 |
| rs_c10 (exit) actions | 11.2 | 25.9 | 29.6 | 52.2 |
| slip actions | 24.2 | 39.3 | 44 | 70.3 |
| overnight slip (rs_c10 + rs_c01(t+1))/2 pool, same days | 13.8 | 26.6 | 31.2 | 53.8 |

- pool mean gross R on DEV -20.7 bps; action-subset slip line in the TSV = -107.7 (net@43.5 -64.6)

(35s)