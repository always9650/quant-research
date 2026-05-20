# Feature Diagnostics Report

_Generated at: 2026-05-20T08:55:04_

## IC Analysis
Symbol: **BTCUSDT**
Total features × horizons: 1110 rows

### Top 20 features by |Test IC| at horizon=30
| feature | Train IC | Valid IC | Test IC | flag |
|---|---:|---:|---:|---|
| RSI_100 | -0.0805 | -0.0381 | -0.0577 | strong_test |
| RSI_50 | -0.0800 | -0.0449 | -0.0513 | strong_test |
| Regime_Trend_100 | -0.0731 | -0.0362 | -0.0512 | strong_test |
| Regime_Quadrant_100 | 0.0582 | 0.0276 | 0.0456 | strong_test |
| Regime_Trend_50 | -0.0744 | -0.0467 | -0.0446 | strong_test |
| RSI_20 | -0.0741 | -0.0591 | -0.0431 | strong_test |
| Regime_Quadrant_50 | 0.0602 | 0.0354 | 0.0397 | strong_test |
| MS_Return_1440 | -0.0453 | -0.0295 | -0.0370 | strong_test |
| Regime_Trend_20 | -0.0688 | -0.0543 | -0.0363 | strong_test |
| MS_Return_240 | -0.0546 | -0.0269 | -0.0357 | strong_test |
| Regime_Quadrant_20 | 0.0560 | 0.0438 | 0.0315 | strong_test |
| BB_Position_100 | -0.0411 | -0.0419 | -0.0262 | strong_test |
| MS_Return_30 | -0.0385 | -0.0450 | -0.0258 | strong_test |
| Momentum_Bull_Regime | -0.0485 | -0.0264 | -0.0238 | strong_test |
| Momentum_x_Hurst | -0.0388 | -0.0486 | -0.0210 | strong_test |
| Momentum | -0.0407 | -0.0481 | -0.0210 | strong_test |
| MS_Return_5 | -0.0426 | -0.0458 | -0.0195 | ok |
| BB_Position_50 | -0.0345 | -0.0560 | -0.0182 | ok |
| Close_Position_vH100 | -0.0180 | -0.0329 | -0.0181 | ok |
| Low_Position_vH100 | -0.0142 | -0.0314 | -0.0178 | ok |

### Flag summary
| flag | count |
|---|---:|
| ok | 184 |
| no_power | 124 |
| strong_test | 55 |
| regime_flipped | 7 |

### Candidates to drop (no_power, n=35)
- `Autocorr_20_Stability`
- `Autocorr_State_100`
- `Autocorr_State_20`
- `Autocorr_State_50`
- `BB_Width_100`
- `BB_Width_20`
- `BB_Width_50`
- `Body`
- `Gap_Volatility`
- `HL_Gap`
- `HL_Gap_x_Hurst`
- `Hurst_100`
- `Kurt_State_100`
- `Kurt_State_20`
- `Kurt_State_50`
- `Lower_Shadow`
- `MA_Distance_100`
- `MA_Distance_20`
- `MA_Distance_50`
- `Momentum_Acceleration`
- `Momentum_Bear_Regime`
- `Regime_VolHigh_100`
- `Regime_VolHigh_20`
- `Regime_VolHigh_50`
- `Return_1`
- `Return_10`
- `Return_20`
- `Return_5`
- `Skew_State_100`
- `Skew_State_20`
- `Upper_Shadow`
- `Volatility_Ratio`
- `hour`
- `minute`
- `weekday`

### Candidates with regime-flipped IC (n=5)
- `Autocorr_State_50`
- `Kurt_State_100`
- `Lower_Shadow`
- `Momentum_Acceleration`
- `Upper_Shadow`

## Regime-Split IC
Symbol: **BTCUSDT**  Horizon: **30 bars**  Min bars per quadrant: **200**

### Bar counts per quadrant
| window | BearHigh | BearLow | BullHigh | BullLow |
|---|---|---|---|---|
| 20 | 272201 | 514815 | 268448 | 549065 |
| 50 | 271463 | 509582 | 266408 | 557076 |
| 100 | 268964 | 506846 | 266288 | 562431 |


### Feature stability across regimes (largest window)
- regime_unstable (sign flips across quadrants): **26** features
- no_power (|IC| < 0.005 in all quadrants): **3**

#### Unstable features (top 30)
- `Autocorr_State_20`: BullHigh=0.002, BullLow=0.007, BearHigh=-0.011, BearLow=-0.010
- `BB_Position_100`: BullHigh=-0.017, BullLow=0.006, BearHigh=-0.008, BearLow=0.004
- `BB_Width_100`: BullHigh=-0.012, BullLow=-0.048, BearHigh=0.014, BearLow=0.044
- `BB_Width_20`: BullHigh=-0.008, BullLow=-0.008, BearHigh=0.017, BearLow=0.011
- `BB_Width_50`: BullHigh=-0.006, BullLow=-0.027, BearHigh=0.011, BearLow=0.028
- `Close_Position_vH100`: BullHigh=-0.015, BullLow=0.013, BearHigh=-0.009, BearLow=0.009
- `Gap_Volatility`: BullHigh=0.017, BullLow=-0.011, BearHigh=-0.004, BearLow=-0.006
- `HL_Gap`: BullHigh=-0.010, BullLow=-0.001, BearHigh=0.014, BearLow=0.002
- `HL_Gap_x_Hurst`: BullHigh=-0.006, BullLow=-0.000, BearHigh=0.010, BearLow=-0.001
- `Hurst_100`: BullHigh=0.042, BullLow=0.029, BearHigh=-0.057, BearLow=-0.017
- `Kurt_State_20`: BullHigh=-0.005, BullLow=0.001, BearHigh=0.010, BearLow=-0.002
- `Kurt_State_50`: BullHigh=-0.010, BullLow=0.008, BearHigh=-0.005, BearLow=-0.004
- `Low_Position_100`: BullHigh=-0.007, BullLow=0.016, BearHigh=-0.007, BearLow=0.011
- `Low_Position_vH100`: BullHigh=-0.011, BullLow=0.016, BearHigh=-0.007, BearLow=0.012
- `Lower_Shadow`: BullHigh=-0.003, BullLow=-0.005, BearHigh=0.005, BearLow=-0.003
- `MA_Distance_100`: BullHigh=-0.025, BullLow=-0.014, BearHigh=0.024, BearLow=0.014
- `MA_Distance_20`: BullHigh=-0.007, BullLow=-0.007, BearHigh=0.009, BearLow=0.009
- `MA_Distance_50`: BullHigh=-0.013, BullLow=-0.008, BearHigh=0.014, BearLow=0.011
- `Momentum_Bull_Regime`: BullHigh=-0.048, BullLow=-0.023, BearHigh=0.015, BearLow=0.009
- `Open_Position_vH100`: BullHigh=-0.008, BullLow=0.018, BearHigh=-0.004, BearLow=0.013
- `Regime_VolHigh_20`: BullHigh=0.008, BullLow=-0.007, BearHigh=0.007, BearLow=0.003
- `Return_10`: BullHigh=-0.012, BullLow=-0.005, BearHigh=0.012, BearLow=0.004
- `Return_20`: BullHigh=-0.016, BullLow=-0.014, BearHigh=0.019, BearLow=0.011
- `Return_5`: BullHigh=-0.007, BullLow=-0.002, BearHigh=0.009, BearLow=0.003
- `Volatility_Ratio`: BullHigh=-0.004, BullLow=0.013, BearHigh=0.000, BearLow=-0.009
- `hour`: BullHigh=-0.003, BullLow=-0.011, BearHigh=0.008, BearLow=0.009

### Top 20 features by IC variability across quadrants
| feature | 20/BearHigh | 20/BearLow | 20/BullHigh | 20/BullLow | 50/BearHigh | 50/BearLow | 50/BullHigh | 50/BullLow | 100/BearHigh | 100/BearLow | 100/BullHigh | 100/BullLow |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| BB_Width_100 | 0.0328 | 0.0478 | -0.0351 | -0.0579 | 0.0311 | 0.0494 | -0.0334 | -0.0596 | 0.0137 | 0.0440 | -0.0122 | -0.0480 |
| Hurst_100 | -0.0254 | 0.0143 | 0.0015 | 0.0043 | -0.0615 | -0.0145 | 0.0408 | 0.0280 | -0.0567 | -0.0170 | 0.0415 | 0.0285 |
| BB_Width_50 | 0.0123 | 0.0386 | -0.0212 | -0.0409 | -0.0027 | 0.0282 | 0.0026 | -0.0336 | 0.0114 | 0.0279 | -0.0062 | -0.0272 |
| Momentum_Bear_Regime | -0.0097 | 0.0097 | 0.0243 | 0.0322 | -0.0300 | -0.0007 | 0.0007 | 0.0086 | -0.0430 | -0.0159 | -0.0013 | -0.0117 |
| BB_Position_20 | -0.0133 | 0.0185 | -0.0026 | 0.0147 | -0.0544 | -0.0113 | -0.0422 | -0.0095 | -0.0485 | -0.0246 | -0.0428 | -0.0184 |
| Momentum_Bull_Regime | 0.0183 | 0.0017 | -0.0228 | -0.0310 | 0.0076 | 0.0065 | -0.0284 | -0.0229 | 0.0154 | 0.0088 | -0.0483 | -0.0229 |
| BB_Position_50 | 0.0156 | 0.0162 | 0.0124 | 0.0204 | -0.0106 | 0.0127 | -0.0058 | 0.0173 | -0.0405 | -0.0125 | -0.0429 | -0.0103 |
| Close_Position_vH50 | 0.0276 | 0.0259 | 0.0127 | 0.0237 | -0.0034 | 0.0147 | -0.0065 | 0.0200 | -0.0264 | -0.0065 | -0.0354 | -0.0094 |
| Regime_Trend_20 | -0.0027 | 0.0012 | 0.0000 | -0.0066 | -0.0509 | -0.0257 | -0.0442 | -0.0243 | -0.0606 | -0.0387 | -0.0615 | -0.0365 |
| Momentum_x_Hurst | 0.0105 | 0.0126 | 0.0057 | 0.0147 | -0.0343 | -0.0013 | -0.0222 | 0.0060 | -0.0474 | -0.0190 | -0.0379 | -0.0135 |
| Momentum | 0.0114 | 0.0127 | 0.0033 | 0.0138 | -0.0322 | -0.0006 | -0.0266 | 0.0037 | -0.0465 | -0.0184 | -0.0441 | -0.0154 |
| Open_Position_vH50 | 0.0344 | 0.0228 | 0.0213 | 0.0231 | 0.0061 | 0.0176 | 0.0035 | 0.0248 | -0.0200 | -0.0020 | -0.0256 | -0.0020 |
| Low_Position_vH50 | 0.0303 | 0.0254 | 0.0187 | 0.0231 | -0.0000 | 0.0176 | -0.0003 | 0.0226 | -0.0238 | -0.0030 | -0.0290 | -0.0050 |
| Low_Position_50 | 0.0334 | 0.0274 | 0.0234 | 0.0247 | 0.0024 | 0.0201 | 0.0042 | 0.0234 | -0.0244 | -0.0012 | -0.0239 | -0.0048 |
| Close_Position_vH20 | -0.0000 | 0.0156 | 0.0015 | 0.0154 | -0.0423 | -0.0051 | -0.0310 | -0.0090 | -0.0385 | -0.0158 | -0.0337 | -0.0179 |
| Low_Position_20 | 0.0064 | 0.0192 | 0.0158 | 0.0191 | -0.0380 | 0.0008 | -0.0160 | -0.0020 | -0.0343 | -0.0102 | -0.0196 | -0.0103 |
| Return_20 | 0.0125 | 0.0282 | -0.0216 | -0.0289 | 0.0221 | 0.0169 | -0.0200 | -0.0213 | 0.0189 | 0.0108 | -0.0165 | -0.0141 |
| MA_Distance_50 | 0.0296 | 0.0145 | -0.0238 | -0.0121 | 0.0285 | 0.0146 | -0.0268 | -0.0114 | 0.0136 | 0.0105 | -0.0125 | -0.0075 |
| MA_Distance_20 | 0.0308 | 0.0085 | -0.0255 | -0.0081 | 0.0148 | 0.0071 | -0.0129 | -0.0051 | 0.0092 | 0.0086 | -0.0071 | -0.0067 |
| Regime_Trend_100 | -0.0447 | -0.0562 | -0.0413 | -0.0563 | -0.0252 | -0.0380 | -0.0260 | -0.0410 | 0.0000 | 0.0000 | 0.0000 | -0.0072 |


## Information Loss Analysis
Symbol: **BTCUSDT**  Processor: **v2**  Horizon: **30 bars**

Thresholds: clip_ratio > **5%** (tail loss); mi_loss > **30%** (over-normalized)

### Top 15 features by clip_ratio (tail info lost)
| feature | clip_ratio | mi_raw | mi_norm | mi_loss | flag |
|---|---:|---:|---:|---:|---|
| Momentum_Bear_Regime | 3.58% | 0.0004 | 0.0005 | -0.39 | ok |
| Gap_Volatility | 3.04% | 0.0010 | 0.0011 | -0.11 | ok |
| Hurst_100 | 2.25% | 0.0003 | 0.0003 | -0.18 | ok |
| MS_Return_1440 | 2.16% | 0.0014 | 0.0014 | -0.02 | ok |
| MS_Return_240 | 2.13% | 0.0011 | 0.0012 | -0.05 | ok |
| Return_10 | 2.11% | 0.0008 | 0.0008 | 0.07 | ok |
| Return_20 | 2.08% | 0.0009 | 0.0008 | 0.08 | ok |
| Skew_State_100 | 2.02% | 0.0002 | 0.0004 | -0.87 | ok |
| Return_5 | 2.01% | 0.0008 | 0.0008 | 0.06 | ok |
| Return_1 | 1.88% | 0.0006 | 0.0006 | 0.04 | ok |
| Kurt_State_100 | 1.85% | 0.0001 | 0.0003 | -1.43 | ok |
| Close_Position_vH100 | 1.80% | 0.0004 | 0.0005 | -0.14 | ok |
| Open_Position_vH100 | 1.78% | 0.0004 | 0.0005 | -0.20 | ok |
| Low_Position_vH100 | 1.77% | 0.0004 | 0.0005 | -0.19 | ok |
| Momentum_Bull_Regime | 1.74% | 0.0010 | 0.0014 | -0.34 | ok |

### Top 15 features by mi_loss (over-normalized)
| feature | clip_ratio | mi_raw | mi_norm | mi_loss | flag |
|---|---:|---:|---:|---:|---|
| Return_20 | 2.08% | 0.0009 | 0.0008 | 0.08 | ok |
| Return_10 | 2.11% | 0.0008 | 0.0008 | 0.07 | ok |
| Return_5 | 2.01% | 0.0008 | 0.0008 | 0.06 | ok |
| Return_1 | 1.88% | 0.0006 | 0.0006 | 0.04 | ok |
| Autocorr_State_50 | 0.07% | 0.0001 | 0.0001 | 0.03 | ok |
| Autocorr_20_Stability | 1.27% | 0.0001 | 0.0001 | 0.02 | ok |
| MS_Return_5 | 1.37% | 0.0008 | 0.0008 | 0.02 | ok |
| MS_Return_30 | 1.29% | 0.0010 | 0.0010 | 0.02 | ok |
| Low_Position_20 | 0.00% | 0.0002 | 0.0002 | 0.01 | ok |
| minute | 0.00% | 0.0002 | 0.0002 | 0.00 | ok |
| Open_Position_vH20 | 0.00% | 0.0002 | 0.0002 | -0.00 | ok |
| MS_Return_1440 | 2.16% | 0.0014 | 0.0014 | -0.02 | ok |
| MA_Distance_50 | 0.00% | 0.0002 | 0.0002 | -0.03 | ok |
| MS_Return_1 | 1.46% | 0.0006 | 0.0006 | -0.03 | ok |
| MS_Return_240 | 2.13% | 0.0011 | 0.0012 | -0.05 | ok |

### Flag summary
| flag | count |
|---|---:|
| ok | 74 |

