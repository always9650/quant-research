# HD008 tables (auto-generated 2026-09-19 05:14)

## HD008 — overnight τ=13:00 repr=A+B model=gru label=cls38 (79 A features + seq (48, 9); reported seed 1; seeds net@38 [25.5, 28.0, 32.5])

- TEST face net@38 folds [10.0, 40.2, 23.4, 32.5] med **+28.0** Q1 +23.4 | gross +66.0 | @58.5 +7.5 | @47.1 +18.9 | slip -24.2 | minfee +26.5 | top-10 (no abstention) +29.0
- rank-IC med +0.1299 Q1 +0.1260 (IR +0.654) | MI lb 0.0060 vs null95 0.0037 | prec@10 0.070 | AUC 0.681 | ECE 0.015
- abstention: θ [0.568, 0.458, 0.453, 0.417] | f 7.09/day | actions 4515 | win 0.545
- capital-neutral: ann +60.73% Sharpe +3.69 maxDD -4.27% | %days>0 0.60 | years +/++/++/+
- nulls: random-k p50 -8.3 p95 -3.3 | same-f abstain p95 +0.3 (Sharpe p95 -0.21) | roll p95 +19.9 | 0050 24h +12.7
- controls: junk (seq permuted within day) p95 IC +0.1333 net +28.4 | shuffle IC +0.0133 | poscontrol IC +0.869 | fixed-epoch net +25.9 | **A-layer (HD002) net +28.7 IC +0.1271** | W4 anchor net +30.2 (IC +0.1232)
- stability: unseen−seen +16.5 | Study B Δ +12.4 (actions 473) | inner-val net med +32.0 | pseudo-test same(+30.4)
- diagnostics: vol20 rank 0.834 | amp30 rank 0.826 | LU-entry 0.0000 | best_epoch per seed [[3, 1, 3, 3], [1, 2, 5, 4], [4, 2, 2, 3]] | fold seconds (seed 0) [65, 86, 86, 86]
- ladder (design §6): {'stage1': False, 'stage2': False, 'stage3': False} → stage 0
- **stage 2 vs HD002** (TEST medians; B wins iff rank-IC, IR, net@38 all higher and Q1 not lower): rank_ic +0.1299 vs +0.1271 | ir +0.65 vs +0.63 | net_med +27.96 vs +28.50 | net_q1 +23.44 vs +24.80 | cn_sharpe +3.69 vs +3.44 | top10_net +28.96 vs +nan | vol20_rank +0.83 vs +0.86 → **B does not win**
- contribution (inner-val rank-IC, seed 0, fold median; IC when zeroed): full +0.1581, drop_B +0.1538, drop_A +0.0331, zero_o +0.1574, zero_h +0.1571, zero_l +0.1571, zero_c +0.1581, zero_vwap +0.1570, zero_lv +0.1583, zero_nr +0.1579, zero_rs +0.1575, zero_empty +0.1581

**HD008 — test face, cost 38, selection theta**

| fold | days | rank_ic | ir | mi_lb | mi_null95 | ece | f | gross | net@58.5 | net@47.1 | net@38 | slip | minfee | cn_sharpe | cn_maxdd% | randk_p50 | randk_p95 | randabst_p95 | roll_p95 | 0050_24h | vol20_rk | unseen−seen | prec10 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 175 | 0.134 | 0.547 | 0.001 | 0.002 | 0.01 | 1.61 | 48 | -10.5 | 0.9 | 10 | -40.4 | 7.9 | 1.24 | -3.33 | -26.9 | -22 | 1.9 | 17.4 | -20.2 | 0.834 | 22.8 | 0.069 |
| 2 | 175 | 0.181 | 1.05 | 0.015 | 0.009 | 0.012 | 5.88 | 78.2 | 19.7 | 31.1 | 40.2 | -9.2 | 38.5 | 4.81 | -3.68 | -4.3 | 0.8 | 4 | 22.9 | 15.8 | 0.849 | 6.1 | 0.071 |
| 3 | 175 | 0.126 | 0.706 | 0.006 | 0.004 | 0.02 | 8.31 | 61.4 | 2.9 | 14.3 | 23.4 | -25.8 | 22.1 | 3.72 | -4.87 | -7.1 | -2.1 | -1.4 | 22.4 | 11.2 | 0.834 | 10.7 | 0.067 |
| 4 | 175 | 0.114 | 0.602 | 0.006 | 0.004 | 0.019 | 10 | 70.5 | 12 | 23.4 | 32.5 | -22.6 | 31 | 3.65 | -10.32 | -9.5 | -4.4 | -4.5 | 12.3 | 14.1 | 0.801 | 22.2 | 0.074 |

**HD008 — inner_val face, cost 38, selection theta**

| fold | days | rank_ic | ir | mi_lb | mi_null95 | ece | f | gross | net@58.5 | net@47.1 | net@38 | slip | minfee | cn_sharpe | cn_maxdd% | randk_p50 | randk_p95 | randabst_p95 | roll_p95 | 0050_24h | vol20_rk | unseen−seen | prec10 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 174 | 0.155 | 0.728 | 0.009 | 0.005 | 0 | 3.71 | 111.1 | 52.6 | 64 | 73.1 | 10.2 | 70.1 | 3.98 | -12.51 | 3.3 | 8.9 | 16 | 53.6 | 3.1 | 0.868 | -31.8 | 0.06 |
| 2 | 175 | 0.124 | 0.511 | 0.002 | 0.001 | 0 | 7 | 62.6 | 4.1 | 15.5 | 24.6 | -25.9 | 22 | 2.18 | -7.76 | -24.2 | -19.6 | -16.4 | -3.2 | -11.2 | 0.857 | -0.3 | 0.077 |
| 3 | 175 | 0.168 | 0.852 | 0.01 | 0.005 | 0 | 7.78 | 73.4 | 14.9 | 26.3 | 35.4 | -11.3 | 33.8 | 3.03 | -6.56 | -9.3 | -4.5 | -3.4 | 9.8 | 6.4 | 0.83 | 22.8 | 0.062 |
| 4 | 175 | 0.146 | 0.807 | 0.007 | 0.004 | 0 | 9.98 | 66.7 | 8.2 | 19.6 | 28.7 | -19.5 | 27.2 | 4.2 | -7.42 | -7.6 | -1.6 | -2.9 | 15.4 | 6.7 | 0.823 | 1.1 | 0.068 |

### contribution block (inner-val rank-IC per fold, seed 0)

| full | drop_B | drop_A | zero_o | zero_h | zero_l | zero_c | zero_vwap | zero_lv | zero_nr | zero_rs | zero_empty | fold |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.169 | 0.164 | 0.037 | 0.169 | 0.168 | 0.169 | 0.17 | 0.167 | 0.168 | 0.169 | 0.168 | 0.169 | 1 |
| 0.121 | 0.118 | -0.016 | 0.121 | 0.121 | 0.121 | 0.121 | 0.12 | 0.122 | 0.121 | 0.121 | 0.121 | 2 |
| 0.173 | 0.166 | 0.035 | 0.172 | 0.172 | 0.173 | 0.173 | 0.172 | 0.176 | 0.173 | 0.174 | 0.173 | 3 |
| 0.147 | 0.144 | 0.031 | 0.146 | 0.146 | 0.145 | 0.146 | 0.147 | 0.148 | 0.147 | 0.147 | 0.147 | 4 |

### early-stopping curves (inner-val weighted CE per epoch, seed 0)

| epoch-1 | fold 1 | fold 2 | fold 3 | fold 4 |
|---|---|---|---|---|
| 0 | 1.048 | 1.067 | 1.07 | 1.076 |
| 1 | 1.048 | 1.074 | 1.067 | 1.075 |
| 2 | 1.046 | 1.074 | 1.067 | 1.074 |
| 3 | 1.055 | 1.072 | 1.068 | 1.079 |
| 4 | 1.05 | 1.07 | 1.069 | 1.078 |
| 5 | 1.05 | 1.074 | 1.069 | 1.077 |
| 6 | 1.056 |  | 1.07 | 1.079 |
| 7 | 1.059 |  | 1.067 | 1.08 |

### reliability (TEST, pooled over folds; p̂ = isotonic(score) fitted on inner-val)

| bin | n | p_hat | realised |
|---|---|---|---|
| 0 | 8111 | 0.072 | 0.083 |
| 1 | 16648 | 0.161 | 0.164 |
| 2 | 30040 | 0.256 | 0.253 |
| 3 | 79468 | 0.356 | 0.349 |
| 4 | 29134 | 0.427 | 0.417 |
| 5 | 3117 | 0.545 | 0.511 |
| 6 | 233 | 0.648 | 0.442 |
| 7 | 42 | 0.762 | 0.524 |
| 8 | 24 | 0.825 | 0.667 |
| 9 | 7 | 0.923 | 0.714 |

### pseudo-test 2025-01-02..2026-08-06 (read once)

- net@38 +30.4 | gross +68.4 | slip -23.3 | rank-IC +0.0842 | f 8.88 | random-k p50 +0.1 p95 +4.8 | same-f p95 +4.2 | cn Sharpe +2.02 | vol20 rank 0.831 | 0050 24h +21.3 | years ++

### per-seed TEST net@main

| seed | net@38 | best_epoch |
|---|---|---|
| 0 | 25.5 | [3, 1, 3, 3] |
| 1 | 28 | [1, 2, 5, 4] |
| 2 | 32.5 | [4, 2, 2, 3] |

(736s)