# gbdt_tte gate report (anchor c=10bps, W=60 econ face)

## G0 oracle kill switch

| entry_h | arm | net med | rt_net med | mean_hold | n_rt med |
|---|---|---|---|---|---|
| 30 | FIXED | -29907 | -8.49 | 30.0 | 3616 |
| 30 | MARG | -36552 | -9.53 | 27.7 | 3882 |
| 30 | ORACLE | +83697 | +20.32 | 26.1 | 4070 |
| 60 | FIXED | -15829 | -8.39 | 60.0 | 1885 |
| 60 | MARG | -37258 | -9.36 | 27.7 | 3981 |
| 60 | ORACLE | +76967 | +17.89 | 24.5 | 4480 |

- h30: G0a PASS (ORACLE med +83697); G0b PASS (Q1 +110179)
- h60: G0a PASS (ORACLE med +76967); G0b PASS (Q1 +90232)

**G0: PASS**

## co-sourcing baseline (zero-fit, median across folds)

| W | channel | corr |r_W| | corr r_W | corr RV | corr +/- | censor | med tau_tr |
|---|---|---|---|---|---|---|---|
| 60 | tau_plus | -0.0109 | +0.7021 | -0.0118 | -0.4800 | 0.084 | 28 |
| 60 | tau_minus | -0.0238 | -0.6982 | -0.0389 | -0.4800 | 0.081 | 26 |
| 240 | tau_plus | -0.0448 | +0.6846 | -0.0102 | -0.4188 | 0.073 | 112 |
| 240 | tau_minus | -0.0211 | -0.6735 | -0.0248 | -0.4188 | 0.067 | 98 |

## GT1/GT2 per (pv, W, channel)
(GT2 strata = SIGNED r_W quintiles, design addendum A1; |r_W| variant descriptive)

| pv | W | ch | ic med | ic_null_p95 | GT1 | strat med | strat_null_p95 | GT2 | strat_abs med (p95) | mi med | mi_null_p95 | auc med |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| v3 | 60 | tau_plus | +0.13245 | 0.02203 | PASS | +0.07183 | 0.01978 | PASS | +0.12203 (0.02573) | +0.00647 | -0.00330 (neg band!) | 0.5506 |
| v3 | 60 | tau_minus | +0.13720 | 0.03806 | PASS | +0.07161 | 0.02576 | PASS | +0.11921 (0.04036) | +0.00591 | -0.00415 (neg band!) | 0.5502 |
| v3 | 240 | tau_plus | +0.09787 | 0.04607 | PASS | +0.06785 | 0.03531 | PASS | +0.10298 (0.04148) | -0.00434 | -0.00487 (neg band!) | 0.5406 |
| v3 | 240 | tau_minus | +0.09141 | 0.03469 | PASS | +0.06264 | 0.02617 | PASS | +0.08133 (0.03777) | -0.00338 | -0.00529 (neg band!) | 0.5397 |
| v5 | 60 | tau_plus | +0.12280 | 0.02786 | PASS | +0.06560 | 0.01856 | PASS | +0.11908 (0.03149) | +0.00004 | -0.00634 (neg band!) | 0.5495 |
| v5 | 60 | tau_minus | +0.13361 | 0.02748 | PASS | +0.06970 | 0.02263 | PASS | +0.11685 (0.02934) | +0.00381 | -0.00809 (neg band!) | 0.5500 |

**GT1 6/6; GT1&GT2 6/6**

## GT3: TAU arm economics (v3, W=60)

| entry_h | TAU net med | finite | GT3 | (TAU-FIXED) Q1 | structural |
|---|---|---|---|---|---|
| 30 | -30548 | True | fail | -680 | no |
| 60 | -33428 | True | fail | -21087 | no |

**Verdict: NoGo (GT1&GT2 6/6, GT3 fail)**
## kill pointer: K2 (statistics alive, economics dead — supervised-workflow-only conclusion, RL stays NoGo)
