# HD007 tables (auto-generated 2026-09-19 05:02)

## HD007 — overnight τ=13:00 repr=A+B model=transformer label=cls38 (79 A features + seq (48, 9); reported seed 2; seeds net@38 [30.8, 29.9, 30.2])

- TEST face net@38 folds [20.5, 37.0, 29.8, 30.6] med **+30.2** Q1 +29.8 | gross +68.2 | @58.5 +9.7 | @47.1 +21.1 | slip -23.8 | minfee +28.7 | top-10 (no abstention) +30.5
- rank-IC med +0.1361 Q1 +0.1313 (IR +0.648) | MI lb 0.0062 vs null95 0.0044 | prec@10 0.071 | AUC 0.697 | ECE 0.022
- abstention: θ [0.532, 0.429, 0.472, 0.45] | f 6.79/day | actions 4341 | win 0.556
- capital-neutral: ann +60.16% Sharpe +3.67 maxDD -4.70% | %days>0 0.55 | years +/++/++/+
- nulls: random-k p50 -8.3 p95 -2.9 | same-f abstain p95 -1.1 (Sharpe p95 -0.07) | roll p95 +20.7 | 0050 24h +12.7
- controls: junk (seq permuted within day) p95 IC +0.1340 net +30.8 | shuffle IC +0.0126 | poscontrol IC +0.865 | fixed-epoch net +28.3 | **A-layer (HD002) net +28.7 IC +0.1271** | W4 anchor net +30.2 (IC +0.1232)
- stability: unseen−seen -1.1 | Study B Δ +30.0 (actions 319) | inner-val net med +36.6 | pseudo-test same(+27.7)
- diagnostics: vol20 rank 0.841 | amp30 rank 0.837 | LU-entry 0.0000 | best_epoch per seed [[1, 1, 2, 3], [1, 9, 3, 4], [2, 2, 2, 2]] | fold seconds (seed 0) [321, 409, 498, 458]
- ladder (design §6): {'stage1': True, 'stage2': True, 'stage3': False} → stage 2
- **stage 2 vs HD002** (TEST medians; B wins iff rank-IC, IR, net@38 all higher and Q1 not lower): rank_ic +0.1361 vs +0.1271 | ir +0.65 vs +0.63 | net_med +30.19 vs +28.50 | net_q1 +29.83 vs +24.80 | cn_sharpe +3.67 vs +3.44 | top10_net +30.48 vs +nan | vol20_rank +0.84 vs +0.86 → **B wins**
- contribution (inner-val rank-IC, seed 0, fold median; IC when zeroed): full +0.1511, drop_B +0.1487, drop_A +0.0909, zero_o +0.1507, zero_h +0.1508, zero_l +0.1516, zero_c +0.1526, zero_vwap +0.1510, zero_lv +0.1513, zero_nr +0.1509, zero_rs +0.1480, zero_empty +0.1511

**HD007 — test face, cost 38, selection theta**

| fold | days | rank_ic | ir | mi_lb | mi_null95 | ece | f | gross | net@58.5 | net@47.1 | net@38 | slip | minfee | cn_sharpe | cn_maxdd% | randk_p50 | randk_p95 | randabst_p95 | roll_p95 | 0050_24h | vol20_rk | unseen−seen | prec10 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 175 | 0.141 | 0.586 | 0.002 | 0.002 | 0.006 | 1.22 | 58.5 | 0 | 11.4 | 20.5 | -29.7 | 18.6 | 1.6 | -4.13 | -26.5 | -21.5 | -0.5 | 29.1 | -20.2 | 0.835 | 1.5 | 0.071 |
| 2 | 175 | 0.187 | 1.058 | 0.015 | 0.008 | 0.014 | 4.03 | 75 | 16.5 | 27.9 | 37 | -12.8 | 35.5 | 3.94 | -3.31 | -4.3 | 1.1 | 4.8 | 24.3 | 15.8 | 0.867 | -14 | 0.07 |
| 3 | 175 | 0.131 | 0.711 | 0.006 | 0.005 | 0.031 | 9.55 | 67.8 | 9.3 | 20.7 | 29.8 | -21.8 | 28.6 | 4.44 | -5.27 | -7.1 | -1.8 | -1.6 | 17.2 | 11.2 | 0.847 | -3.7 | 0.072 |
| 4 | 175 | 0.122 | 0.581 | 0.006 | 0.004 | 0.031 | 10 | 68.6 | 10.1 | 21.5 | 30.6 | -25.9 | 28.8 | 3.41 | -10.38 | -9.5 | -4.1 | -3 | 16.1 | 14.1 | 0.835 | 3.1 | 0.067 |

**HD007 — inner_val face, cost 38, selection theta**

| fold | days | rank_ic | ir | mi_lb | mi_null95 | ece | f | gross | net@58.5 | net@47.1 | net@38 | slip | minfee | cn_sharpe | cn_maxdd% | randk_p50 | randk_p95 | randabst_p95 | roll_p95 | 0050_24h | vol20_rk | unseen−seen | prec10 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 174 | 0.16 | 0.751 | 0.01 | 0.005 | 0 | 3.01 | 126.7 | 68.2 | 79.6 | 88.7 | 24.3 | 85.9 | 4.28 | -11.11 | 3.2 | 9.5 | 13.2 | 48.7 | 3.1 | 0.85 | -24.6 | 0.071 |
| 2 | 175 | 0.117 | 0.509 | 0.002 | 0.001 | 0 | 5.94 | 74.6 | 16.1 | 27.5 | 36.6 | -17.7 | 34.2 | 2.05 | -7.34 | -24.5 | -19.9 | -13.7 | -2.1 | -11.2 | 0.847 | -12.1 | 0.075 |
| 3 | 175 | 0.169 | 0.822 | 0.01 | 0.006 | 0 | 7.18 | 74.6 | 16.1 | 27.5 | 36.6 | -13.3 | 35 | 3.58 | -4.18 | -8.9 | -5.2 | -4.1 | 10.9 | 6.4 | 0.843 | 25.4 | 0.068 |
| 4 | 175 | 0.146 | 0.805 | 0.007 | 0.004 | 0 | 8.51 | 69.4 | 10.9 | 22.3 | 31.4 | -19.2 | 29.5 | 4.7 | -4.74 | -8.2 | -3.2 | -2.2 | 18.3 | 6.7 | 0.856 | -13.3 | 0.075 |

### contribution block (inner-val rank-IC per fold, seed 0)

| full | drop_B | drop_A | zero_o | zero_h | zero_l | zero_c | zero_vwap | zero_lv | zero_nr | zero_rs | zero_empty | fold |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.153 | 0.153 | 0.104 | 0.153 | 0.154 | 0.155 | 0.155 | 0.154 | 0.155 | 0.153 | 0.146 | 0.153 | 1 |
| 0.117 | 0.11 | 0.066 | 0.117 | 0.117 | 0.118 | 0.119 | 0.118 | 0.118 | 0.117 | 0.118 | 0.118 | 2 |
| 0.163 | 0.153 | 0.1 | 0.162 | 0.163 | 0.163 | 0.162 | 0.163 | 0.164 | 0.163 | 0.163 | 0.163 | 3 |
| 0.149 | 0.144 | 0.082 | 0.148 | 0.148 | 0.148 | 0.15 | 0.148 | 0.148 | 0.149 | 0.15 | 0.149 | 4 |

### early-stopping curves (inner-val weighted CE per epoch, seed 0)

| epoch-1 | fold 1 | fold 2 | fold 3 | fold 4 |
|---|---|---|---|---|
| 0 | 1.045 | 1.064 | 1.072 | 1.074 |
| 1 | 1.049 | 1.076 | 1.069 | 1.074 |
| 2 | 1.045 | 1.07 | 1.069 | 1.071 |
| 3 | 1.055 | 1.073 | 1.071 | 1.076 |
| 4 | 1.052 | 1.074 | 1.07 | 1.077 |
| 5 | 1.047 | 1.07 | 1.07 | 1.074 |
| 6 |  |  | 1.072 | 1.078 |
| 7 |  |  |  | 1.076 |

### reliability (TEST, pooled over folds; p̂ = isotonic(score) fitted on inner-val)

| bin | n | p_hat | realised |
|---|---|---|---|
| 0 | 7659 | 0.063 | 0.078 |
| 1 | 18470 | 0.158 | 0.166 |
| 2 | 27722 | 0.255 | 0.249 |
| 3 | 68251 | 0.353 | 0.339 |
| 4 | 41496 | 0.433 | 0.415 |
| 5 | 2529 | 0.541 | 0.492 |
| 6 | 524 | 0.65 | 0.634 |
| 7 | 23 | 0.725 | 0.522 |
| 8 | 22 | 0.828 | 0.682 |
| 9 | 128 | 0.996 | 0.734 |

### pseudo-test 2025-01-02..2026-08-06 (read once)

- net@38 +27.7 | gross +65.7 | slip -27.6 | rank-IC +0.0870 | f 9.25 | random-k p50 +0.1 p95 +4.8 | same-f p95 +4.8 | cn Sharpe +2.16 | vol20 rank 0.807 | 0050 24h +21.3 | years ++

### per-seed TEST net@main

| seed | net@38 | best_epoch |
|---|---|---|
| 0 | 30.8 | [1, 1, 2, 3] |
| 1 | 29.9 | [1, 9, 3, 4] |
| 2 | 30.2 | [2, 2, 2, 2] |

(2634s)