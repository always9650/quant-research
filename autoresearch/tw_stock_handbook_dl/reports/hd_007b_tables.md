# HD007b tables (auto-generated 2026-09-19 06:44)

## HD007b — overnight τ=13:00 repr=A model=mlp label=cls38 (79 A features + seq (48, 9); reported seed 0; seeds net@38 [30.7, 28.0, 33.1])

- TEST face net@38 folds [92.5, 30.9, 30.4, 29.8] med **+30.7** Q1 +30.4 | gross +68.7 | @58.5 +10.2 | @47.1 +21.6 | slip -16.8 | minfee +29.1 | top-10 (no abstention) +28.0
- rank-IC med +0.1349 Q1 +0.1325 (IR +0.660) | MI lb 0.0056 vs null95 0.0043 | prec@10 0.070 | AUC 0.691 | ECE 0.017
- abstention: θ [0.546, 0.411, 0.437, 0.439] | f 8.37/day | actions 4822 | win 0.550
- capital-neutral: ann +65.25% Sharpe +3.78 maxDD -4.70% | %days>0 0.60 | years +/++/++/+
- nulls: random-k p50 -8.3 p95 -3.0 | same-f abstain p95 +0.1 (Sharpe p95 +0.09) | roll p95 +16.7 | 0050 24h +12.7
- controls: junk (seq permuted within day) p95 IC +nan net +nan | shuffle IC +0.0165 | poscontrol IC +0.874 | fixed-epoch net +27.2 | **A-layer (HD002) net +28.7 IC +0.1271** | W4 anchor net +30.2 (IC +0.1232)
- stability: unseen−seen +20.2 | Study B Δ +6.7 (actions 423) | inner-val net med +28.2 | pseudo-test same(+26.9)
- diagnostics: vol20 rank 0.841 | amp30 rank 0.835 | LU-entry 0.0000 | best_epoch per seed [[2, 1, 3, 3], [1, 2, 3, 4], [4, 2, 2, 2]] | fold seconds (seed 0) [8, 8, 9, 24]
- ladder (design §6): {'stage1': True, 'stage2': None, 'stage3': False} → stage 1
- **stage 2 vs HD002** (TEST medians; B wins iff rank-IC, IR, net@38 all higher and Q1 not lower): rank_ic +0.1349 vs +0.1271 | ir +0.66 vs +0.63 | net_med +30.69 vs +28.50 | net_q1 +30.43 vs +24.80 | cn_sharpe +3.78 vs +3.44 | top10_net +28.02 vs +nan | vol20_rank +0.84 vs +0.86 → **B wins**
- contribution (inner-val rank-IC, seed 0, fold median; IC when zeroed): full +0.1552, drop_B +0.1552, drop_A +nan, zero_o +0.1552, zero_h +0.1552, zero_l +0.1552, zero_c +0.1552, zero_vwap +0.1552, zero_lv +0.1552, zero_nr +0.1552, zero_rs +0.1552, zero_empty +0.1552

**HD007b — test face, cost 38, selection theta**

| fold | days | rank_ic | ir | mi_lb | mi_null95 | ece | f | gross | net@58.5 | net@47.1 | net@38 | slip | minfee | cn_sharpe | cn_maxdd% | randk_p50 | randk_p95 | randabst_p95 | roll_p95 | 0050_24h | vol20_rk | unseen−seen | prec10 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 175 | 0.137 | 0.568 | 0.001 | 0.001 | 0.014 | 0.98 | 130.5 | 72 | 83.4 | 92.5 | 37.8 | 89.9 | 2.31 | -2.8 | -26.3 | -22.1 | 25.1 | 24.2 | -20.2 | 0.844 | 46.5 | 0.074 |
| 2 | 175 | 0.177 | 0.986 | 0.013 | 0.009 | 0.019 | 8.37 | 68.9 | 10.4 | 21.8 | 30.9 | -13.2 | 29.3 | 4.35 | -3.87 | -4.2 | 0.8 | 1.8 | 14.3 | 15.8 | 0.839 | 11.1 | 0.061 |
| 3 | 175 | 0.133 | 0.726 | 0.006 | 0.004 | 0.027 | 8.38 | 68.4 | 9.9 | 21.3 | 30.4 | -20.5 | 28.9 | 4.26 | -5.53 | -6.9 | -2 | -1.5 | 16.7 | 11.2 | 0.855 | 0.3 | 0.074 |
| 4 | 175 | 0.121 | 0.594 | 0.005 | 0.004 | 0.016 | 9.83 | 67.8 | 9.3 | 20.7 | 29.8 | -23.5 | 28 | 3.3 | -10.05 | -9.6 | -3.9 | -3.7 | 16.8 | 14.1 | 0.835 | 29.2 | 0.067 |

**HD007b — inner_val face, cost 38, selection theta**

| fold | days | rank_ic | ir | mi_lb | mi_null95 | ece | f | gross | net@58.5 | net@47.1 | net@38 | slip | minfee | cn_sharpe | cn_maxdd% | randk_p50 | randk_p95 | randabst_p95 | roll_p95 | 0050_24h | vol20_rk | unseen−seen | prec10 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 174 | 0.163 | 0.8 | 0.009 | 0.005 | 0 | 3.16 | 112.9 | 54.4 | 65.8 | 74.9 | 14.7 | 71.2 | 4.01 | -10.9 | 3.2 | 9.7 | 14.3 | 38.8 | 3.1 | 0.85 | -14.4 | 0.073 |
| 2 | 175 | 0.117 | 0.477 | 0.002 | 0.001 | 0 | 9.16 | 47.4 | -11.1 | 0.3 | 9.4 | -38.3 | 6.8 | 1 | -9.91 | -24.6 | -20 | -19 | -3.7 | -11.2 | 0.871 | -8.8 | 0.07 |
| 3 | 175 | 0.168 | 0.806 | 0.009 | 0.006 | 0 | 7.17 | 59.6 | 1.1 | 12.5 | 21.6 | -23.8 | 20 | 2.98 | -6.95 | -9 | -4.5 | -1.9 | 13.2 | 6.4 | 0.837 | 28.1 | 0.06 |
| 4 | 175 | 0.148 | 0.8 | 0.006 | 0.004 | 0 | 7.62 | 72.7 | 14.2 | 25.6 | 34.7 | -15.9 | 33.3 | 5.14 | -5.19 | -8.4 | -2.9 | -2.1 | 21.4 | 6.7 | 0.863 | 8.6 | 0.077 |

### contribution block (inner-val rank-IC per fold, seed 0)

| full | drop_B | drop_A | zero_o | zero_h | zero_l | zero_c | zero_vwap | zero_lv | zero_nr | zero_rs | zero_empty | fold |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.163 | 0.163 |  | 0.163 | 0.163 | 0.163 | 0.163 | 0.163 | 0.163 | 0.163 | 0.163 | 0.163 | 1 |
| 0.117 | 0.117 |  | 0.117 | 0.117 | 0.117 | 0.117 | 0.117 | 0.117 | 0.117 | 0.117 | 0.117 | 2 |
| 0.168 | 0.168 |  | 0.168 | 0.168 | 0.168 | 0.168 | 0.168 | 0.168 | 0.168 | 0.168 | 0.168 | 3 |
| 0.148 | 0.148 |  | 0.148 | 0.148 | 0.148 | 0.148 | 0.148 | 0.148 | 0.148 | 0.148 | 0.148 | 4 |

### early-stopping curves (inner-val weighted CE per epoch, seed 0)

| epoch-1 | fold 1 | fold 2 | fold 3 | fold 4 |
|---|---|---|---|---|
| 0 | 1.049 | 1.067 | 1.07 | 1.075 |
| 1 | 1.048 | 1.075 | 1.068 | 1.074 |
| 2 | 1.049 | 1.076 | 1.067 | 1.073 |
| 3 | 1.057 | 1.07 | 1.068 | 1.078 |
| 4 | 1.051 | 1.07 | 1.069 | 1.077 |
| 5 | 1.05 | 1.076 | 1.069 | 1.077 |
| 6 | 1.06 |  | 1.071 | 1.079 |
| 7 |  |  | 1.068 | 1.079 |

### reliability (TEST, pooled over folds; p̂ = isotonic(score) fitted on inner-val)

| bin | n | p_hat | realised |
|---|---|---|---|
| 0 | 7943 | 0.069 | 0.087 |
| 1 | 20539 | 0.157 | 0.168 |
| 2 | 30852 | 0.253 | 0.255 |
| 3 | 77923 | 0.356 | 0.357 |
| 4 | 25709 | 0.434 | 0.421 |
| 5 | 3677 | 0.515 | 0.496 |
| 6 | 143 | 0.653 | 0.65 |
| 7 | 1 | 0.719 | 1 |
| 8 | 18 | 0.836 | 0.667 |
| 9 | 19 | 0.997 | 0.842 |

### pseudo-test 2025-01-02..2026-08-06 (read once)

- net@38 +26.9 | gross +64.9 | slip -27.5 | rank-IC +0.0834 | f 8.69 | random-k p50 +0.1 p95 +4.8 | same-f p95 +5.0 | cn Sharpe +1.97 | vol20 rank 0.799 | 0050 24h +21.3 | years ++

### per-seed TEST net@main

| seed | net@38 | best_epoch |
|---|---|---|
| 0 | 30.7 | [2, 1, 3, 3] |
| 1 | 28 | [1, 2, 3, 4] |
| 2 | 33.1 | [4, 2, 2, 2] |

(386s)