# gbdt_tte_reg gate report (c=10bps filter, aligned h == W)

## G0 oracle kill switch (rt_net, aligned pairings)

| W | arm | rt_net med | net med | mean_hold | n_rt med |
|---|---|---|---|---|---|
| 30 | FIXED | -8.49 | -29907 | 30.0 | 3616 |
| 30 | MARG_dual | -9.12 | -66692 | 14.4 | 7080 |
| 30 | MARG_single | -8.16 | -38922 | 24.0 | 4388 |
| 30 | ORACLE_dual | +7.65 | +56795 | 13.3 | 7583 |
| 30 | ORACLE_single | -2.11 | -11189 | 20.4 | 5108 |
| 60 | FIXED | -8.39 | -15829 | 60.0 | 1885 |
| 60 | MARG_dual | -9.08 | -35795 | 27.6 | 4006 |
| 60 | MARG_single | -8.52 | -20962 | 45.5 | 2472 |
| 60 | ORACLE_dual | +17.89 | +76967 | 24.5 | 4480 |
| 60 | ORACLE_single | +3.81 | +10648 | 39.8 | 2814 |

- W30 dual: PASS
- W60 dual: PASS
- W30 single: fail
- W60 single: PASS

**G0: PASS**

## co-sourcing baseline (zero-fit, median across folds)

| W | label | pop | corr |r_W| | corr r_W | corr RV | pair | cover | med tau_tr |
|---|---|---|---|---|---|---|---|---|
| 30 | tau_plus | raw | -0.0149 | +0.7122 | -0.0014 | -0.5052 | +1.0000 | +15.0000 |
| 30 | tau_plus | filt | -0.0011 | +0.7406 | +0.0014 | -0.5566 | +0.6929 | +15.0000 |
| 30 | tau_minus | raw | -0.0175 | -0.7080 | -0.0367 | -0.5052 | +1.0000 | +14.0000 |
| 30 | tau_minus | filt | -0.0312 | -0.7365 | -0.0325 | -0.5566 | +0.6929 | +13.5000 |
| 30 | tau_u | raw | +0.4776 | -0.0046 | -0.0382 | +0.2173 | +1.0000 | +21.5000 |
| 30 | tau_u | filt | +0.2964 | -0.0023 | -0.1275 | +0.2701 | +0.6929 | +24.0000 |
| 30 | tau_diff | raw | — | +0.7962 | — | — | — | — |
| 60 | tau_plus | raw | -0.0109 | +0.7021 | -0.0118 | -0.4800 | +1.0000 | +28.5000 |
| 60 | tau_plus | filt | -0.0073 | +0.7274 | -0.0075 | -0.5131 | +0.7683 | +28.5000 |
| 60 | tau_minus | raw | -0.0238 | -0.6982 | -0.0389 | -0.4800 | +1.0000 | +26.5000 |
| 60 | tau_minus | filt | -0.0259 | -0.7243 | -0.0365 | -0.5131 | +0.7683 | +26.0000 |
| 60 | tau_u | raw | +0.4607 | +0.0021 | -0.0438 | +0.2417 | +1.0000 | +41.0000 |
| 60 | tau_u | filt | +0.3488 | +0.0052 | -0.0871 | +0.2802 | +0.7683 | +45.5000 |
| 60 | tau_diff | raw | — | +0.7909 | — | — | — | — |

## GT1/GT2/GT-D per (pv, W, label, loss)

| pv | W | label | loss | ic med (p95) | GT1 | strat med (p95) | strat_abs med (p95) | GT2 | span med | GT-D | posctrl ic/span |
|---|---|---|---|---|---|---|---|---|---|---|---|
| v3 | 30 | tau_plus | sq | +0.15059 (0.02992) | PASS | +0.06287 (0.02509) | +0.16265 (0.04126) | PASS | 0.182 | fail | 0.72/0.79 |
| v3 | 30 | tau_plus | abs | +0.14858 (0.02821) | PASS | +0.06075 (0.02348) | +0.16314 (0.02855) | PASS | 0.343 | fail | — |
| v3 | 30 | tau_minus | sq | +0.15591 (0.03493) | PASS | +0.04695 (0.01641) | +0.16803 (0.04118) | PASS | 0.180 | fail | — |
| v3 | 30 | tau_minus | abs | +0.15264 (0.04989) | PASS | +0.04839 (0.02774) | +0.16803 (0.05709) | PASS | 0.337 | fail | — |
| v3 | 30 | tau_u | sq | +0.12454 (0.04267) | PASS | +0.16482 (0.05529) | +0.16667 (0.05513) | PASS | 0.155 | fail | — |
| v3 | 30 | tau_u | abs | +0.12224 (0.04331) | PASS | +0.16542 (0.06084) | +0.16824 (0.05585) | PASS | 0.202 | fail | — |
| v3 | 60 | tau_plus | sq | +0.15152 (0.03551) | PASS | +0.08292 (0.02829) | +0.17280 (0.03869) | PASS | 0.188 | fail | 0.72/0.77 |
| v3 | 60 | tau_plus | abs | +0.15120 (0.02990) | PASS | +0.07873 (0.02243) | +0.17501 (0.03978) | PASS | 0.345 | fail | 0.72/0.90 |
| v3 | 60 | tau_minus | sq | +0.14865 (0.04197) | PASS | +0.07061 (0.02789) | +0.15837 (0.04491) | PASS | 0.184 | fail | — |
| v3 | 60 | tau_minus | abs | +0.14808 (0.04381) | PASS | +0.06981 (0.03160) | +0.16360 (0.04450) | PASS | 0.334 | fail | — |
| v3 | 60 | tau_u | sq | +0.09468 (0.03154) | PASS | +0.13633 (0.04178) | +0.13377 (0.03519) | PASS | 0.148 | fail | — |
| v3 | 60 | tau_u | abs | +0.09393 (0.03081) | PASS | +0.13149 (0.04237) | +0.12783 (0.03488) | PASS | 0.203 | fail | — |
| v5 | 60 | tau_plus | sq | +0.13479 (0.02368) | PASS | +0.06887 (0.03100) | +0.16273 (0.02505) | PASS | 0.231 | fail | 0.72/0.77 |
| v5 | 60 | tau_plus | abs | +0.13316 (0.05014) | PASS | +0.06541 (0.02827) | +0.15954 (0.05956) | PASS | 0.414 | PASS | — |
| v5 | 60 | tau_minus | sq | +0.14793 (0.03693) | PASS | +0.06022 (0.02151) | +0.16161 (0.03735) | PASS | 0.221 | fail | — |
| v5 | 60 | tau_minus | abs | +0.14946 (0.03902) | PASS | +0.06005 (0.03589) | +0.17197 (0.04147) | PASS | 0.382 | fail | — |
| v5 | 60 | tau_u | sq | +0.08155 (0.02900) | PASS | +0.12667 (0.06114) | +0.12095 (0.06522) | PASS | 0.164 | fail | — |
| v5 | 60 | tau_u | abs | +0.08573 (0.03443) | PASS | +0.13082 (0.03820) | +0.12757 (0.04083) | PASS | 0.216 | fail | — |

**GT1 18/18; GT1&GT2 18/18; GT-D 1/18**

## GT3: TAU arms (v3, aligned h == W, rt_net)

| W | arm | rt_net med | finite | GT3 | (TAU-FIXED) rt Q1 | structural |
|---|---|---|---|---|---|---|
| 30 | TAU_dual_abs | -8.79 | True | fail | -0.41 | no |
| 30 | TAU_dual_sq | -9.00 | True | fail | -0.75 | no |
| 30 | TAU_single_abs | -8.43 | True | fail | -0.11 | no |
| 30 | TAU_single_sq | -8.62 | True | fail | -0.62 | no |
| 60 | TAU_dual_abs | -8.76 | True | fail | -1.48 | no |
| 60 | TAU_dual_sq | -9.12 | True | fail | -2.03 | no |
| 60 | TAU_single_abs | -9.65 | True | fail | -1.87 | no |
| 60 | TAU_single_sq | -9.15 | True | fail | -2.26 | no |

## verdict

**K2b** — dispersion opens somewhere but GT3 dead: mechanism re-attribution (dispersion was not the binding constraint; entry flow has no edge / cost structure — root cause A / execution domain). 10th economic death; axis stays closed.

(L-TT03 candidate: v5/W60/tau_plus — absolute loss opens GT-D where squared does not: label form does matter at the dispersion level.)
