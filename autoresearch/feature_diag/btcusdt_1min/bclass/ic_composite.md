# B-class composite IC — push combined OHLCV signal > best single
> Config `btcusdt_1min` | processor `v2` | symbol `BTCUSDT`
> rows: train=1604529 valid=687599 test=1752300

## Horizon h=30

**Best single feature (Test):** `RSI_100` |IC|=0.0577

### Method 2 — ML combiners (Train-fit, Test-measure)

| model | n_feat | Train IC | Valid IC | Test IC | vs best single |
|---|---:|---:|---:|---:|---:|
| xgboost_full | 70 | +0.1545 | +0.0409 | +0.0376 | -0.0201 |
| xgboost_top5 | 5 | +0.0773 | +0.0301 | +0.0296 | -0.0281 |
| xgboost_top10 | 10 | +0.0879 | +0.0250 | +0.0215 | -0.0363 |
| xgboost_top15 | 15 | +0.1194 | +0.0390 | +0.0373 | -0.0204 |
| ridge_rank_full | 70 | +0.0936 | +0.0344 | +0.0306 | -0.0271 |

### Method 1 — hand-crafted composites (Test IC, top 12)

| composite | Test IC | vs best single |
|---|---:|---:|
| rsi100_plus_regimetrend100 | +0.0606 | +0.0028 |
| rsi_ensemble | +0.0601 | +0.0024 |
| blend_aligned_top5 | +0.0600 | +0.0022 |
| blend_aligned_top3 | +0.0597 | +0.0020 |
| blend_aligned_top8 | +0.0586 | +0.0008 |
| best[RSI_100]_tanh | +0.0577 | +0.0000 |
| best[RSI_100]_signed | +0.0577 | +0.0000 |
| best[RSI_100]_sqrt | +0.0577 | -0.0000 |
| blend_aligned_top12 | +0.0556 | -0.0021 |
| regime_trend_ensemble | +0.0538 | -0.0040 |
| blend_aligned_top20 | +0.0479 | -0.0098 |
| msreturn_ensemble | +0.0411 | -0.0166 |

### XGBoost feature importance (top 15, h=30)

| feature | importance |
|---|---:|
| Regime_Trend_20 | 0.0504 |
| Regime_Quadrant_20 | 0.0298 |
| Hurst_100 | 0.0247 |
| BB_Position_50 | 0.0245 |
| BB_Width_100 | 0.0219 |
| BB_Position_20 | 0.0215 |
| Skew_State_50 | 0.0207 |
| BB_Width_50 | 0.0203 |
| Kurt_State_20 | 0.0201 |
| Volatility_Ratio | 0.0198 |
| Return_20 | 0.0196 |
| Momentum_Bull_Regime | 0.0188 |
| RSI_20 | 0.0180 |
| RSI_100 | 0.0178 |
| BB_Width_20 | 0.0177 |

## Horizon h=60

**Best single feature (Test):** `RSI_100` |IC|=0.0558

### Method 2 — ML combiners (Train-fit, Test-measure)

| model | n_feat | Train IC | Valid IC | Test IC | vs best single |
|---|---:|---:|---:|---:|---:|
| xgboost_full | 70 | +0.1655 | +0.0347 | +0.0378 | -0.0181 |
| xgboost_top5 | 5 | +0.0925 | +0.0241 | +0.0327 | -0.0231 |
| xgboost_top10 | 10 | +0.1190 | +0.0323 | +0.0378 | -0.0180 |
| xgboost_top15 | 15 | +0.1262 | +0.0309 | +0.0391 | -0.0167 |
| ridge_rank_full | 70 | +0.1020 | +0.0356 | +0.0368 | -0.0191 |

### Method 1 — hand-crafted composites (Test IC, top 12)

| composite | Test IC | vs best single |
|---|---:|---:|
| rsi100_plus_regimetrend100 | +0.0599 | +0.0040 |
| blend_aligned_top3 | +0.0597 | +0.0038 |
| blend_aligned_top5 | +0.0581 | +0.0023 |
| rsi_ensemble | +0.0576 | +0.0018 |
| blend_aligned_top8 | +0.0560 | +0.0002 |
| best[RSI_100]_tanh | +0.0558 | +0.0000 |
| best[RSI_100]_signed | +0.0558 | +0.0000 |
| best[RSI_100]_sqrt | +0.0558 | -0.0000 |
| blend_aligned_top12 | +0.0525 | -0.0033 |
| regime_trend_ensemble | +0.0523 | -0.0035 |
| blend_aligned_top20 | +0.0447 | -0.0111 |
| msreturn_ensemble | +0.0376 | -0.0182 |

## Horizon h=240

**Best single feature (Test):** `RSI_100` |IC|=0.0384

### Method 2 — ML combiners (Train-fit, Test-measure)

| model | n_feat | Train IC | Valid IC | Test IC | vs best single |
|---|---:|---:|---:|---:|---:|
| xgboost_full | 70 | +0.1361 | +0.0358 | +0.0247 | -0.0137 |
| xgboost_top5 | 5 | +0.0541 | +0.0290 | +0.0312 | -0.0072 |
| xgboost_top10 | 10 | +0.0800 | +0.0303 | +0.0243 | -0.0141 |
| xgboost_top15 | 15 | +0.0948 | +0.0352 | +0.0223 | -0.0160 |
| ridge_rank_full | 70 | +0.0726 | +0.0274 | +0.0186 | -0.0198 |

### Method 1 — hand-crafted composites (Test IC, top 12)

| composite | Test IC | vs best single |
|---|---:|---:|
| best[RSI_100]_tanh | +0.0384 | +0.0000 |
| best[RSI_100]_signed | +0.0384 | +0.0000 |
| best[RSI_100]_sqrt | +0.0384 | -0.0000 |
| rsi100_plus_regimetrend100 | +0.0375 | -0.0009 |
| blend_aligned_top3 | +0.0357 | -0.0027 |
| rsi_ensemble | +0.0334 | -0.0050 |
| blend_aligned_top5 | +0.0332 | -0.0052 |
| blend_aligned_top8 | +0.0295 | -0.0089 |
| regime_trend_ensemble | +0.0276 | -0.0108 |
| blend_aligned_top12 | +0.0261 | -0.0123 |
| blend_aligned_top20 | +0.0237 | -0.0147 |
| msreturn_ensemble | +0.0184 | -0.0200 |

