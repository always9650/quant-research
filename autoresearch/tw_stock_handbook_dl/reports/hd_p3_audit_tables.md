# P3 audits on the HD002 action subset (auto-generated 2026-09-19 09:00)

> TEST face, reported seed 2, theta abstention (K_max 10); 4400 actions over 4 folds.

## 1. Min-fee line vs lot size (design §2.3: per-side fee = max(notional × 0.1425 % × discount, 20 TWD); 38.0 tier ⇒ discount 0.28 ⇒ floor binds below notional 50,000 TWD)

| lots | notional_med_TWD | net_minfee_med | net_minfee_folds | share_actions_at_floor |
|---|---|---|---|---|
| 1 | 82359 | 26.8 | [22.9, 40.3, 20.9, 30.7] | 0.297 |
| 3 | 247078 | 28.5 | [24.8, 41.7, 22.6, 32.3] | 0.015 |
| 10 | 823595 | 28.5 | [24.8, 41.7, 22.7, 32.3] | 0 |

- reference: net@38 (no floor) med +28.5; 1-lot min-fee line in the TSV = +26.8

## 2. Buyability (entry VWAP vs limit-up; pool already excludes entry VWAP ≥ LU − 0.5 tick)

- pool cells removed by the buyability filter: 1,064 of 413,302 (0.26%)

| fold | actions | dist_ticks_p10 | dist_ticks_med | share_within_1tick | share_within_1pct | share_p1300_within_1pct | net_near_LU(<=1%) | net_far |
|---|---|---|---|---|---|---|---|---|
| 1 | 328 | 23.2 | 51.4 | 0.003 | 0.015 | 0.003 | -57.6 | 40.1 |
| 2 | 847 | 13.4 | 36.5 | 0.002 | 0.009 | 0.008 | 145.9 | 50 |
| 3 | 1497 | 16.7 | 41.1 | 0.001 | 0.011 | 0.008 | 99.3 | 24.1 |
| 4 | 1728 | 16.1 | 44 | 0.003 | 0.014 | 0.011 | 67.9 | 32.2 |

- LU-entry share on the action subset: 0.0000 (should be 0)

(48s)