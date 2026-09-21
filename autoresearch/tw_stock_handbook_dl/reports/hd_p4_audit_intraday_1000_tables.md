# P4 audits on the HD013 action subset — leg intraday_1000 (auto-generated 2026-09-20 16:47)

> TEST face, reported seed 0, theta abstention (K_max 5); 1988 actions over 4 folds.

## 1. Min-fee line vs lot size (design §2.3: per-side fee = max(notional × 0.1425 % × discount, 20 TWD); 43.5 tier ⇒ discount 1.00 ⇒ floor binds below notional 14,035 TWD)

| lots | notional_med_TWD | net_minfee_med | net_minfee_folds | share_actions_at_floor |
|---|---|---|---|---|
| 1 | 95129 | -71.9 | [-60.5, -80.9, -76.2, -67.5] | 0.005 |
| 3 | 285387 | -71.8 | [-60.5, -80.9, -76.1, -67.4] | 0 |
| 10 | 951290 | -71.8 | [-60.5, -80.9, -76.1, -67.4] | 0 |

- reference: net@43.5 (no floor) med -71.8; 1-lot min-fee line in the TSV = -71.9

## 2. Buyability (entry VWAP vwap_c04 vs limit-up; pool already excludes entry VWAP ≥ LU − 0.5 tick)

- pool cells removed by the buyability filter: 3,369 of 420,079 (0.80%)

| fold | actions | dist_ticks_p10 | dist_ticks_med | share_within_1tick | share_within_1pct | net_near_LU(<=1%) | net_far |
|---|---|---|---|---|---|---|---|
| 1 | 331 | 18.2 | 38.4 | 0 | 0.006 | -14.7 | -52.1 |
| 2 | 369 | 10.9 | 28.9 | 0.005 | 0.022 | -43 | -75.4 |
| 3 | 607 | 11.2 | 29.9 | 0 | 0.015 | -9 | -72.5 |
| 4 | 681 | 14 | 33.5 | 0 | 0.013 | -36.5 | -77.2 |

- LU-entry share on the action subset: 0.0000 (should be 0)

## 3. Entry / exit window rs (bps; the slippage model = half the window range): pool level (DEV) vs the action subset

| window | p10 | p50 | mean | p90 |
|---|---|---|---|---|
| rs_c04 (entry) pool | 10 | 22.5 | 27.9 | 51.1 |
| rs_c10 (exit) pool | 8.6 | 17.3 | 20.8 | 35.8 |
| slip = 0.5(rs_e + rs_x) pool | 10.6 | 20.9 | 24.3 | 41.5 |
| rs_c04 (entry) actions | 22.6 | 42.3 | 49.8 | 86.1 |
| rs_c10 (exit) actions | 12.3 | 25.4 | 29.7 | 51.9 |
| slip actions | 21.4 | 35.4 | 39.7 | 64.2 |
| overnight slip (rs_c10 + rs_c01(t+1))/2 pool, same days | 13.8 | 26.6 | 31.2 | 53.7 |

- pool mean gross R on DEV -16.5 bps; action-subset slip line in the TSV = -112.1 (net@43.5 -71.8)

(49s)