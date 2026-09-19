# HD006 tables (auto-generated 2026-09-19 04:18)

## HD006 — overnight τ=13:00 repr=A+B model=tcn label=cls38 (79 A features + seq (48, 9); reported seed 2; seeds net@38 [25.9, 29.5, 28.1])

- TEST face net@38 folds [24.7, 44.8, 24.7, 31.5] med **+28.1** Q1 +24.7 | gross +66.1 | @58.5 +7.6 | @47.1 +19.0 | slip -22.8 | minfee +26.6 | top-10 (no abstention) +28.2
- rank-IC med +0.1361 Q1 +0.1331 (IR +0.661) | MI lb 0.0063 vs null95 0.0040 | prec@10 0.072 | AUC 0.696 | ECE 0.018
- abstention: θ [0.548, 0.435, 0.449, 0.437] | f 8.97/day | actions 5473 | win 0.553
- capital-neutral: ann +71.15% Sharpe +3.61 maxDD -4.81% | %days>0 0.62 | years +/++/++/+
- nulls: random-k p50 -8.1 p95 -3.0 | same-f abstain p95 -3.4 (Sharpe p95 -0.20) | roll p95 +16.1 | 0050 24h +12.7
- controls: junk (seq permuted within day) p95 IC +0.1332 net +30.1 | shuffle IC +0.0114 | poscontrol IC +0.863 | fixed-epoch net +21.6 | **A-layer (HD002) net +28.7 IC +0.1271** | W4 anchor net +30.2 (IC +0.1232)
- stability: unseen−seen +14.1 | Study B Δ -5.9 (actions 545) | inner-val net med +27.7 | pseudo-test same(+46.0)
- diagnostics: vol20 rank 0.842 | amp30 rank 0.832 | LU-entry 0.0000 | best_epoch per seed [[1, 1, 2, 3], [1, 1, 1, 2], [4, 2, 2, 2]] | fold seconds (seed 0) [170, 212, 265, 229]
- ladder (design §6): {'stage1': True, 'stage2': False, 'stage3': False} → stage 1
- **stage 2 vs HD002** (TEST medians; B wins iff rank-IC, IR, net@38 all higher and Q1 not lower): rank_ic +0.1361 vs +0.1271 | ir +0.66 vs +0.63 | net_med +28.12 vs +28.50 | net_q1 +24.75 vs +24.80 | cn_sharpe +3.61 vs +3.44 | top10_net +28.22 vs +nan | vol20_rank +0.84 vs +0.86 → **B does not win**
- contribution (inner-val rank-IC, seed 0, fold median; IC when zeroed): full +0.1557, drop_B +0.1523, drop_A +0.0529, zero_o +0.1548, zero_h +0.1562, zero_l +0.1548, zero_c +0.1554, zero_vwap +0.1545, zero_lv +0.1575, zero_nr +0.1557, zero_rs +0.1556, zero_empty +0.1564

**HD006 — test face, cost 38, selection theta**

| fold | days | rank_ic | ir | mi_lb | mi_null95 | ece | f | gross | net@58.5 | net@47.1 | net@38 | slip | minfee | cn_sharpe | cn_maxdd% | randk_p50 | randk_p95 | randabst_p95 | roll_p95 | 0050_24h | vol20_rk | unseen−seen | prec10 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 175 | 0.139 | 0.596 | 0.002 | 0.002 | 0.016 | 3.33 | 62.7 | 4.2 | 15.6 | 24.7 | -21.6 | 22 | 1.91 | -4.81 | -26.2 | -21 | -5.3 | 3.9 | -20.2 | 0.814 | 14.9 | 0.072 |
| 2 | 175 | 0.18 | 1.041 | 0.014 | 0.008 | 0.012 | 7.97 | 82.8 | 24.3 | 35.7 | 44.8 | -2.5 | 43.4 | 6.17 | -3.89 | -4.2 | 1 | 2 | 17 | 15.8 | 0.844 | 15.4 | 0.073 |
| 3 | 175 | 0.133 | 0.726 | 0.006 | 0.004 | 0.036 | 9.98 | 62.7 | 4.2 | 15.6 | 24.7 | -23.9 | 23.4 | 3.88 | -4.81 | -6.9 | -1.7 | -2.1 | 15.1 | 11.2 | 0.857 | 3.1 | 0.07 |
| 4 | 175 | 0.123 | 0.582 | 0.006 | 0.004 | 0.02 | 10 | 69.5 | 11 | 22.4 | 31.5 | -24.9 | 29.7 | 3.35 | -10.57 | -9.4 | -4.3 | -4.7 | 18.3 | 14.1 | 0.841 | 13.3 | 0.073 |

**HD006 — inner_val face, cost 38, selection theta**

| fold | days | rank_ic | ir | mi_lb | mi_null95 | ece | f | gross | net@58.5 | net@47.1 | net@38 | slip | minfee | cn_sharpe | cn_maxdd% | randk_p50 | randk_p95 | randabst_p95 | roll_p95 | 0050_24h | vol20_rk | unseen−seen | prec10 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 174 | 0.169 | 0.906 | 0.01 | 0.004 | 0 | 4.98 | 119.3 | 60.8 | 72.2 | 81.3 | 23.2 | 78.5 | 5.79 | -10.1 | 3.1 | 9.3 | 18.9 | 37.7 | 3.1 | 0.808 | 0.9 | 0.061 |
| 2 | 175 | 0.121 | 0.525 | 0.002 | 0.001 | 0 | 7.71 | 61 | 2.5 | 13.9 | 23 | -26.8 | 20.6 | 1.82 | -8.86 | -24 | -19.1 | -15.6 | -3.9 | -11.2 | 0.848 | 7.1 | 0.079 |
| 3 | 175 | 0.167 | 0.837 | 0.01 | 0.005 | 0 | 9.14 | 62.4 | 3.9 | 15.3 | 24.4 | -22.5 | 22.8 | 3.48 | -6.3 | -8.9 | -4.5 | -3.6 | 8.8 | 6.4 | 0.83 | 20.1 | 0.062 |
| 4 | 175 | 0.149 | 0.808 | 0.006 | 0.004 | 0 | 8.78 | 69 | 10.5 | 21.9 | 31 | -19 | 29.6 | 4.51 | -5.53 | -8.3 | -2.9 | -2.1 | 23.4 | 6.7 | 0.87 | -6.2 | 0.074 |

### contribution block (inner-val rank-IC per fold, seed 0)

| full | drop_B | drop_A | zero_o | zero_h | zero_l | zero_c | zero_vwap | zero_lv | zero_nr | zero_rs | zero_empty | fold |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.165 | 0.155 | 0.075 | 0.163 | 0.166 | 0.163 | 0.163 | 0.163 | 0.165 | 0.165 | 0.164 | 0.165 | 1 |
| 0.124 | 0.123 | 0.027 | 0.125 | 0.125 | 0.125 | 0.124 | 0.123 | 0.124 | 0.124 | 0.125 | 0.124 | 2 |
| 0.167 | 0.164 | 0.059 | 0.167 | 0.167 | 0.166 | 0.166 | 0.165 | 0.172 | 0.168 | 0.169 | 0.167 | 3 |
| 0.146 | 0.149 | 0.046 | 0.147 | 0.146 | 0.147 | 0.148 | 0.146 | 0.15 | 0.147 | 0.147 | 0.147 | 4 |

### early-stopping curves (inner-val weighted CE per epoch, seed 0)

| epoch-1 | fold 1 | fold 2 | fold 3 | fold 4 |
|---|---|---|---|---|
| 0 | 1.043 | 1.07 | 1.069 | 1.075 |
| 1 | 1.045 | 1.077 | 1.067 | 1.076 |
| 2 | 1.047 | 1.08 | 1.07 | 1.075 |
| 3 | 1.055 | 1.077 | 1.071 | 1.081 |
| 4 | 1.055 | 1.074 | 1.073 | 1.085 |
| 5 | 1.056 | 1.082 | 1.073 | 1.082 |
| 6 |  |  | 1.077 | 1.087 |
| 7 |  |  |  | 1.092 |

### reliability (TEST, pooled over folds; p̂ = isotonic(score) fitted on inner-val)

| bin | n | p_hat | realised |
|---|---|---|---|
| 0 | 8140 | 0.069 | 0.081 |
| 1 | 17083 | 0.156 | 0.167 |
| 2 | 29268 | 0.258 | 0.246 |
| 3 | 75298 | 0.363 | 0.346 |
| 4 | 33314 | 0.439 | 0.421 |
| 5 | 2345 | 0.518 | 0.457 |
| 6 | 879 | 0.658 | 0.564 |
| 7 | 132 | 0.743 | 0.538 |
| 8 | 173 | 0.848 | 0.503 |
| 9 | 192 | 0.963 | 0.714 |

### pseudo-test 2025-01-02..2026-08-06 (read once)

- net@38 +46.0 | gross +84.0 | slip -11.1 | rank-IC +0.0865 | f 4.95 | random-k p50 -0.1 p95 +4.2 | same-f p95 +14.1 | cn Sharpe +2.08 | vol20 rank 0.842 | 0050 24h +21.3 | years ++

### per-seed TEST net@main

| seed | net@38 | best_epoch |
|---|---|---|
| 0 | 25.9 | [1, 1, 2, 3] |
| 1 | 29.5 | [1, 1, 1, 2] |
| 2 | 28.1 | [4, 2, 2, 2] |

(1510s)