# HD000 tables (auto-generated 2026-09-18 07:22)

## 1. W4 reconciliation (inner-val, W4 pool, W4 stack / fit / top-10; ±1.0 bps on medians)

- over net@58.5: W004 report med +6.3 (folds [31.3, -14.8, 3.3, 9.4]) | W4 re-run med +6.3 | panel accounting med +6.3 | accounting identical True | PASS
- over net@47.1: W4 re-run med +17.7 | panel accounting med +17.7 | accounting identical True
- over net@38: W4 re-run med +26.8 | panel accounting med +26.8 | accounting identical True
- intra net@43.5: W004 report med -91.5 (folds [-124.7, -101.5, -81.6, -80.9]) | W4 re-run med -91.5 | panel accounting med -91.5 | accounting identical True | PASS
- intra net@32.1: W4 re-run med -80.1 | panel accounting med -80.1 | accounting identical True
- intra net@23: W4 re-run med -71.0 | panel accounting med -71.0 | accounting identical True

| leg | fold | w4@58.5 | panel@58.5 | w4@47.1 | panel@47.1 | w4@38 | panel@38 | w4@43.5 | panel@43.5 | w4@32.1 | panel@32.1 | w4@23 | panel@23 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| over | 1 | 31.32 | 31.32 | 42.72 | 42.72 | 51.82 | 51.82 |  |  |  |  |  |  |
| over | 2 | -14.82 | -14.82 | -3.42 | -3.42 | 5.68 | 5.68 |  |  |  |  |  |  |
| over | 3 | 3.33 | 3.33 | 14.73 | 14.73 | 23.83 | 23.83 |  |  |  |  |  |  |
| over | 4 | 9.36 | 9.36 | 20.76 | 20.76 | 29.86 | 29.86 |  |  |  |  |  |  |
| intra | 1 | -124.67 | -124.67 | -113.27 | -113.27 | -104.17 | -104.17 |
| intra | 2 | -101.47 | -101.47 | -90.07 | -90.07 | -80.97 | -80.97 |
| intra | 3 | -81.6 | -81.6 | -70.2 | -70.2 | -61.1 | -61.1 |
| intra | 4 | -80.95 | -80.95 | -69.55 | -69.55 | -60.45 | -60.45 |

**Reconciliation PASS** (over from run 1; intra from the corrected-LEG_MAP run)

## 2. W4 anchor as a unified-panel variant (campaign pool + buyability, TEST face, name hold-out)

### over — overnight (W2 28 features, tail q=2%, top-10; cost main 38)

- TEST face net@38 folds [8.6, 35.4, 30.0, 30.5] med +30.2 Q1 +30.0 | gross med +68.2 | slip -30.0 | minfee +28.0
- rank-IC med +0.1232 (IR +0.669) | MI lb 0.0045 vs null95 0.0030 | prec@10 0.087 | AUC 0.736 | ECE 0.021
- capital-neutral: ann +76.22% Sharpe +3.87 maxDD -8.80% | %days>0 0.60
- nulls: random-k p50 -8.0 p95 -2.6 | same-f abstain p95 -2.4 | roll p95 +12.3 | 0050 24h +12.7
- controls: junk p95 IC +0.0087 net -4.5 | shuffle IC -0.0161 | poscontrol IC +0.892 | fixed-epoch net +26.1
- stability: unseen−seen -7.5 | Study B Δ +2.1 | inner-val net med +28.8
- diagnostics: vol20 rank 0.851 | amp30 rank 0.830 | f 10.00/day | LU-entry 0.0000 | best_iter [80, 57, 87, 67]
- ladder (design §6): {'stage1': True, 'stage2': None, 'stage3': False} → stage 1
- feature gain top-8: gain1300 15.2%, amp30 12.5%, vol20_t1 12.1%, rs_t1 5.8%, ret5_t1 5.0%, ret20_t1 4.9%, dt_share_t1 3.7%, dfin5_t1 3.5%

**HD000-over — test face, cost 38, selection topk**

| fold | days | rank_ic | ir | mi_lb | mi_null95 | ece | f | gross | net@58.5 | net@47.1 | net@38 | slip | minfee | cn_sharpe | cn_maxdd% | randk_p50 | randk_p95 | randabst_p95 | roll_p95 | 0050_24h | vol20_rk | unseen−seen | prec10 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 175 | 0.12 | 0.597 | 0.005 | 0.002 | 0.046 | 10 | 46.6 | -11.9 | -0.5 | 8.6 | -47.1 | 5.2 | 1.08 | -10.77 | -27 | -20.9 | -21.3 | -2.9 | -20.2 | 0.836 | -12.9 | 0.088 |
| 2 | 175 | 0.166 | 0.986 | 0.007 | 0.004 | 0.018 | 10 | 73.4 | 14.9 | 26.3 | 35.4 | -17.1 | 33.3 | 5.03 | -5.15 | -4.4 | 0.9 | 0.2 | 13.2 | 15.8 | 0.851 | 12.8 | 0.085 |
| 3 | 175 | 0.127 | 0.74 | 0.004 | 0.003 | 0.017 | 10 | 68 | 9.5 | 20.9 | 30 | -27.1 | 27.6 | 4.58 | -6.84 | -6.5 | -1.2 | -1.3 | 11.4 | 11.2 | 0.861 | -13.6 | 0.099 |
| 4 | 175 | 0.106 | 0.531 | 0.004 | 0.003 | 0.025 | 10 | 68.5 | 10 | 21.4 | 30.5 | -32.9 | 28.4 | 3.16 | -12.19 | -9.5 | -4 | -3.5 | 14.2 | 14.1 | 0.851 | -2.1 | 0.086 |

**HD000-over — inner_val face, cost 38, selection topk**

| fold | days | rank_ic | ir | mi_lb | mi_null95 | ece | f | gross | net@58.5 | net@47.1 | net@38 | slip | minfee | cn_sharpe | cn_maxdd% | randk_p50 | randk_p95 | randabst_p95 | roll_p95 | 0050_24h | vol20_rk | unseen−seen | prec10 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 174 | 0.131 | 0.673 | 0.006 | 0.003 | 0 | 10 | 86 | 27.5 | 38.9 | 48 | -20.3 | 44.5 | 5.48 | -9.3 | 3.1 | 9.1 | 9.7 | 34.9 | 3.1 | 0.827 | -10.7 | 0.091 |
| 2 | 175 | 0.097 | 0.483 | 0.005 | 0.002 | 0 | 10 | 47 | -11.5 | -0.1 | 9 | -47.4 | 5.5 | 1.27 | -10.06 | -24 | -18.7 | -19.6 | -4.4 | -11.2 | 0.833 | -16.1 | 0.098 |
| 3 | 175 | 0.141 | 0.734 | 0.006 | 0.003 | 0 | 10 | 60.4 | 1.9 | 13.3 | 22.4 | -28 | 20.1 | 3.04 | -7.14 | -9.5 | -4.5 | -4.5 | 6.6 | 6.4 | 0.835 | 15.2 | 0.082 |
| 4 | 175 | 0.143 | 0.834 | 0.005 | 0.003 | 0 | 10 | 73.2 | 14.7 | 26.1 | 35.2 | -21.4 | 32.7 | 4.99 | -5.73 | -8.2 | -2.2 | -2.5 | 13.2 | 6.7 | 0.871 | -3.2 | 0.102 |

(2257s)

### intra — intraday_0930 (W2 23 features, tail q=2%, top-10; cost main 43.5)

- TEST face net@43.5 folds [-108.6, -82.5, -86.2, -94.5] med -90.3 Q1 -94.5 | gross med -46.8 | slip -143.1 | minfee -90.4
- rank-IC med -0.1515 (IR -0.746) | MI lb 0.0051 vs null95 0.0032 | prec@10 0.085 | AUC 0.747 | ECE 0.015
- capital-neutral: ann -227.68% Sharpe -7.84 maxDD -160.09% | %days>0 0.30
- nulls: random-k p50 -61.5 p95 -53.1 | same-f abstain p95 -54.3 | roll p95 -60.6 | 0050 24h +12.7
- controls: junk p95 IC +0.0082 net -55.4 | shuffle IC -0.0088 | poscontrol IC +0.865 | fixed-epoch net -86.2
- stability: unseen−seen +12.2 | Study B Δ +2.7 | inner-val net med -96.9
- diagnostics: vol20 rank 0.894 | amp30 rank 0.885 | f 5.00/day | LU-entry 0.0000 | best_iter [78, 72, 23, 79]
- ladder (design §6): {'stage1': False, 'stage2': None, 'stage3': False} → stage 0
- feature gain top-8: amp30 24.9%, rs_t1 11.0%, cumv_c02_ratio 9.0%, gain0930 6.3%, ret20_t1 5.3%, rs_c01 4.2%, ret60_t1 3.9%, dfin5_t1 3.9%

**HD000-intra — test face, cost 43.5, selection topk**

| fold | days | rank_ic | ir | mi_lb | mi_null95 | ece | f | gross | net@43.5 | net@32.1 | net@23 | slip | minfee | cn_sharpe | cn_maxdd% | randk_p50 | randk_p95 | randabst_p95 | roll_p95 | 0050_24h | vol20_rk | unseen−seen | prec10 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 175 | -0.158 | -0.675 | 0.005 | 0.002 | 0.013 | 5 | -65.1 | -108.6 | -97.2 | -88.1 | -160.1 | -108.7 | -9.22 | -190.18 | -60.7 | -51.9 | -53.8 | -63.3 | -20.2 | 0.897 | -8 | 0.083 |
| 2 | 175 | -0.144 | -0.746 | 0.005 | 0.003 | 0.015 | 5 | -39 | -82.5 | -71.1 | -62 | -130.9 | -82.6 | -8.4 | -149.54 | -54.4 | -47.4 | -46.4 | -50.6 | 15.8 | 0.892 | -2.8 | 0.078 |
| 3 | 175 | -0.145 | -0.747 | 0.006 | 0.004 | 0.016 | 5 | -42.7 | -86.2 | -74.8 | -65.7 | -137.4 | -86.3 | -7.11 | -152.28 | -62.3 | -54.3 | -54.8 | -57.8 | 11.2 | 0.901 | 27.1 | 0.094 |
| 4 | 175 | -0.173 | -0.926 | 0.004 | 0.003 | 0.019 | 5 | -51 | -94.5 | -83.1 | -74 | -148.9 | -94.5 | -7.29 | -167.9 | -69.3 | -61.3 | -61.9 | -64.4 | 14.1 | 0.865 | 36 | 0.088 |

**HD000-intra — inner_val face, cost 43.5, selection topk**

| fold | days | rank_ic | ir | mi_lb | mi_null95 | ece | f | gross | net@43.5 | net@32.1 | net@23 | slip | minfee | cn_sharpe | cn_maxdd% | randk_p50 | randk_p95 | randabst_p95 | roll_p95 | 0050_24h | vol20_rk | unseen−seen | prec10 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 174 | -0.175 | -0.717 | 0.005 | 0.003 | 0 | 5 | -85 | -128.5 | -117.1 | -108 | -188 | -128.6 | -8.92 | -223.22 | -76.6 | -66.3 | -66.6 | -82.7 | 3.1 | 0.882 | -34.1 | 0.074 |
| 2 | 175 | -0.166 | -0.76 | 0.005 | 0.002 | 0 | 5 | -61.6 | -105.1 | -93.7 | -84.6 | -155.2 | -105.2 | -9.94 | -182.91 | -56.7 | -49.2 | -48.4 | -58.8 | -11.2 | 0.889 | 9.5 | 0.079 |
| 3 | 175 | -0.148 | -0.684 | 0.005 | 0.002 | 0 | 5 | -45.1 | -88.6 | -77.2 | -68.1 | -135.1 | -88.7 | -8.32 | -153.25 | -57.2 | -50.2 | -50.4 | -60.3 | 6.4 | 0.893 | -20.1 | 0.079 |
| 4 | 175 | -0.133 | -0.705 | 0.006 | 0.004 | 0 | 5 | -24.4 | -67.9 | -56.5 | -47.4 | -117.2 | -67.9 | -5.77 | -118.26 | -61.3 | -53.1 | -54.3 | -52.1 | 6.7 | 0.877 | 37.6 | 0.104 |

(2199s)
