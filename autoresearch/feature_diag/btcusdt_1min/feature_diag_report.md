# Feature Diagnostics Report

_Generated at: 2026-07-15T16:59:56_

## IC Analysis
Symbol: **BTCUSDT**
Total features × horizons: 2085 rows

> p-values use an overlapping-sample correction (`n_eff = n / horizon`, Fisher z-transform); `q` is the Benjamini-Hochberg FDR-adjusted value across every (feature × horizon × split) cell in this run. `strong_test` requires |Test IC| ≥ 0.02 **and** q_test < 0.05.

### Top 20 features by |Test IC| at horizon=30
| feature | Train IC | Valid IC | Test IC | q (Test FDR) | flag |
|---|---:|---:|---:|---:|---|
| RSI_100 | -0.0806 | -0.0380 | -0.0574 | 0 | strong_test |
| RSI_50 | -0.0799 | -0.0447 | -0.0512 | 0 | strong_test |
| Regime_Trend_100 | -0.0731 | -0.0361 | -0.0510 | 0 | strong_test |
| Regime_Trend_50 | -0.0743 | -0.0465 | -0.0445 | 0 | strong_test |
| RSI_20 | -0.0740 | -0.0589 | -0.0430 | 0 | strong_test |
| ATRNormReturn_1440 | -0.0452 | -0.0302 | -0.0379 | 0 | strong_test |
| MS_Return_1440 | -0.0453 | -0.0296 | -0.0370 | 0 | strong_test |
| MS_BodyRatio_1440 | -0.0456 | -0.0313 | -0.0369 | 0 | strong_test |
| Regime_Trend_20 | -0.0688 | -0.0542 | -0.0361 | 0 | strong_test |
| MS_Return_240 | -0.0545 | -0.0269 | -0.0356 | 0 | strong_test |
| MS_BodyRatio_240 | -0.0546 | -0.0310 | -0.0349 | 0 | strong_test |
| ATRNormReturn_240 | -0.0543 | -0.0288 | -0.0342 | 1.15e-15 | strong_test |
| Regime_Quad_100_BullLow | -0.0595 | -0.0260 | -0.0330 | 7.9e-15 | strong_test |
| Regime_Quad_100_BearLow | 0.0399 | 0.0135 | 0.0308 | 4.72e-13 | strong_test |
| Regime_Quad_100_BearHigh | 0.0482 | 0.0314 | 0.0294 | 6.07e-12 | strong_test |
| Regime_Quad_50_BullLow | -0.0563 | -0.0359 | -0.0273 | 1.9e-10 | strong_test |
| MS_BodyRatio_30 | -0.0476 | -0.0464 | -0.0270 | 2.96e-10 | strong_test |
| Regime_Quad_50_BearHigh | 0.0513 | 0.0373 | 0.0270 | 2.98e-10 | strong_test |
| Regime_Quad_100_BullHigh | -0.0219 | -0.0150 | -0.0262 | 1.1e-09 | strong_test |
| BB_Position_100 | -0.0411 | -0.0419 | -0.0261 | 1.13e-09 | strong_test |

### Flag summary
| flag | count |
|---|---:|
| ok | 387 |
| no_power | 203 |
| strong_test | 97 |
| regime_flipped | 8 |

### Flag for ablation (no_power — low *marginal* IC, n=71)
_Low marginal IC ≠ useless. These may still have conditional / interaction value (e.g. gating features). Confirm via ablation before removing — do not auto-drop._
- `BB_Width_100`
- `BB_Width_20`
- `BB_Width_50`
- `Band_Power_Ratio_256`
- `Body`
- `Gap_Volatility`
- `HL_Gap`
- `HL_Gap_x_Hurst`
- `Kurt_HLC3_State_100`
- `Kurt_HLC3_State_20`
- `Kurt_HLC3_State_50`
- `Kurt_State_100`
- `Kurt_State_20`
- `Kurt_State_50`
- `Lower_Shadow`
- `MA_Distance_100`
- `MA_Distance_20`
- `MA_Distance_50`
- `MS_Range_1`
- `MS_Range_1440`
- `MS_Range_240`
- `MS_Range_30`
- `MS_Range_5`
- `MTF_BB_Width_50_12h`
- `MTF_MS_Range_240_12h`
- `MTF_Open_Position_vH100_1D`
- `MTF_Regime_VolHigh_20_1D`
- `MTF_Skew_HLC3_State_100_6h`
- `MTF_Skew_State_20_1D`
- `Momentum_Acceleration`
- `Momentum_Bear_Regime`
- `Regime_VolHigh_100`
- `Regime_VolHigh_20`
- `Regime_VolHigh_50`
- `Resid_butter_Abs`
- `Resid_butter_Std_240`
- `Resid_butter_Std_30`
- `Resid_ema60_Abs`
- `Resid_ema60_Std_240`
- `Resid_ema60_Std_30`
- `Resid_hp_Abs`
- `Resid_hp_Std_240`
- `Resid_hp_Std_30`
- `Resid_kalman_Abs`
- `Resid_kalman_Std_240`
- `Resid_kalman_Std_30`
- `Resid_supersmoother_Abs`
- `Resid_supersmoother_Std_240`
- `Resid_supersmoother_Std_30`
- `Skew_HLC3_State_100`
- `Skew_HLC3_State_20`
- `Skew_HLC3_State_50`
- `Skew_State_100`
- `Skew_State_20`
- `Trailing_RV_240`
- `Trailing_RV_30`
- `Upper_Shadow`
- `Volatility_Ratio`
- `Wavelet_AppSlope`
- `Wavelet_D1_Energy`
- `Wavelet_D2_Energy`
- `Wavelet_D3_Energy`
- `Wavelet_D4`
- `Wavelet_D4_Energy`
- `WickAsym`
- `WickAsym_100`
- `WickAsym_20`
- `WickAsym_50`
- `hour`
- `minute`
- `weekday`

### Candidates with regime-flipped IC (n=6)
- `Kurt_State_100`
- `Lower_Shadow`
- `MTF_Skew_HLC3_State_100_6h`
- `Momentum_Acceleration`
- `Upper_Shadow`
- `WickAsym`

## Regime-Split IC
Symbol: **BTCUSDT**  Horizon: **30 bars**  Min bars per quadrant: **200**

### Bar counts per quadrant
| window | BearHigh | BearLow | BullHigh | BullLow |
|---|---|---|---|---|
| 20 | 271824 | 514558 | 267940 | 548867 |
| 50 | 271018 | 509394 | 265936 | 556841 |
| 100 | 268530 | 506680 | 265762 | 562217 |


### Feature stability across regimes (largest window)
- regime_unstable (sign flips across quadrants): **42** features
- no_power (|IC| < 0.005 in all quadrants): **3**

#### Unstable features (top 30)
- `BB_Position_100`: BullHigh=-0.017, BullLow=0.006, BearHigh=-0.008, BearLow=0.004
- `BB_Width_100`: BullHigh=-0.012, BullLow=-0.048, BearHigh=0.013, BearLow=0.044
- `BB_Width_20`: BullHigh=-0.008, BullLow=-0.008, BearHigh=0.016, BearLow=0.011
- `BB_Width_50`: BullHigh=-0.006, BullLow=-0.027, BearHigh=0.011, BearLow=0.028
- `Close_Position_vH100`: BullHigh=-0.015, BullLow=0.013, BearHigh=-0.009, BearLow=0.009
- `Gap_Volatility`: BullHigh=0.018, BullLow=-0.010, BearHigh=-0.003, BearLow=-0.005
- `HL_Gap`: BullHigh=-0.010, BullLow=-0.001, BearHigh=0.014, BearLow=0.002
- `HL_Gap_x_Hurst`: BullHigh=-0.006, BullLow=-0.000, BearHigh=0.010, BearLow=-0.001
- `Kurt_State_50`: BullHigh=-0.009, BullLow=0.008, BearHigh=-0.005, BearLow=-0.004
- `Low_Position_100`: BullHigh=-0.007, BullLow=0.016, BearHigh=-0.007, BearLow=0.011
- `Low_Position_vH100`: BullHigh=-0.011, BullLow=0.016, BearHigh=-0.007, BearLow=0.012
- `Lower_Shadow`: BullHigh=-0.003, BullLow=-0.005, BearHigh=0.006, BearLow=-0.003
- `MA_Distance_100`: BullHigh=-0.025, BullLow=-0.014, BearHigh=0.024, BearLow=0.015
- `MA_Distance_20`: BullHigh=-0.007, BullLow=-0.007, BearHigh=0.009, BearLow=0.009
- `MA_Distance_50`: BullHigh=-0.013, BullLow=-0.008, BearHigh=0.014, BearLow=0.011
- `MS_Range_1440`: BullHigh=0.015, BullLow=-0.011, BearHigh=0.019, BearLow=0.018
- `MS_Range_240`: BullHigh=0.011, BullLow=-0.006, BearHigh=0.013, BearLow=0.019
- `MTF_MS_Range_240_12h`: BullHigh=0.010, BullLow=-0.008, BearHigh=0.041, BearLow=0.029
- `MTF_Open_Position_vH100_1D`: BullHigh=-0.002, BullLow=0.019, BearHigh=-0.023, BearLow=-0.011
- `MTF_Regime_VolHigh_20_1D`: BullHigh=0.010, BullLow=-0.019, BearHigh=0.033, BearLow=0.008
- `MTF_Skew_State_20_1D`: BullHigh=-0.006, BullLow=0.005, BearHigh=0.002, BearLow=0.005
- `Momentum_Bull_Regime`: BullHigh=-0.048, BullLow=-0.023, BearHigh=0.015, BearLow=0.009
- `Open_Position_vH100`: BullHigh=-0.007, BullLow=0.019, BearHigh=-0.004, BearLow=0.013
- `Regime_VolHigh_20`: BullHigh=0.008, BullLow=-0.006, BearHigh=0.008, BearLow=0.003
- `Resid_butter_Abs`: BullHigh=-0.014, BullLow=-0.010, BearHigh=0.013, BearLow=0.008
- `Resid_butter_Std_240`: BullHigh=0.017, BullLow=0.010, BearHigh=-0.010, BearLow=0.005
- `Resid_butter_Std_30`: BullHigh=0.032, BullLow=0.022, BearHigh=-0.020, BearLow=-0.021
- `Resid_ema60_Abs`: BullHigh=-0.058, BullLow=-0.047, BearHigh=0.050, BearLow=0.043
- `Resid_ema60_Std_240`: BullHigh=-0.004, BullLow=-0.003, BearHigh=-0.015, BearLow=0.017
- `Resid_ema60_Std_30`: BullHigh=0.029, BullLow=0.023, BearHigh=-0.022, BearLow=-0.021

### Top 20 features by IC variability across quadrants
| feature | 20/BearHigh | 20/BearLow | 20/BullHigh | 20/BullLow | 50/BearHigh | 50/BearLow | 50/BullHigh | 50/BullLow | 100/BearHigh | 100/BearLow | 100/BullHigh | 100/BullLow |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| BB_Width_100 | 0.0327 | 0.0478 | -0.0353 | -0.0579 | 0.0311 | 0.0493 | -0.0333 | -0.0598 | 0.0134 | 0.0442 | -0.0123 | -0.0481 |
| Resid_ema60_Abs | 0.0314 | 0.0450 | -0.0427 | -0.0562 | 0.0434 | 0.0435 | -0.0439 | -0.0549 | 0.0503 | 0.0425 | -0.0584 | -0.0473 |
| Resid_kalman_Abs | 0.0395 | 0.0386 | -0.0463 | -0.0413 | 0.0391 | 0.0226 | -0.0391 | -0.0274 | 0.0277 | 0.0214 | -0.0310 | -0.0233 |
| BB_Width_50 | 0.0119 | 0.0389 | -0.0216 | -0.0409 | -0.0031 | 0.0282 | 0.0027 | -0.0337 | 0.0110 | 0.0279 | -0.0063 | -0.0270 |
| Momentum_Bear_Regime | -0.0096 | 0.0097 | 0.0241 | 0.0322 | -0.0300 | -0.0008 | 0.0005 | 0.0085 | -0.0430 | -0.0160 | -0.0012 | -0.0118 |
| BB_Position_20 | -0.0132 | 0.0183 | -0.0026 | 0.0146 | -0.0544 | -0.0115 | -0.0423 | -0.0094 | -0.0486 | -0.0248 | -0.0429 | -0.0184 |
| Resid_butter_Std_30 | -0.0313 | -0.0052 | 0.0214 | 0.0145 | -0.0326 | -0.0215 | 0.0344 | 0.0227 | -0.0195 | -0.0215 | 0.0323 | 0.0221 |
| Momentum_Bull_Regime | 0.0181 | 0.0016 | -0.0229 | -0.0310 | 0.0076 | 0.0064 | -0.0285 | -0.0229 | 0.0153 | 0.0088 | -0.0484 | -0.0228 |
| Ehlers_Roofing | 0.0306 | 0.0297 | 0.0187 | 0.0297 | -0.0243 | 0.0067 | -0.0162 | 0.0099 | -0.0356 | -0.0106 | -0.0295 | -0.0066 |
| BB_Position_50 | 0.0153 | 0.0161 | 0.0117 | 0.0205 | -0.0108 | 0.0125 | -0.0062 | 0.0174 | -0.0406 | -0.0126 | -0.0436 | -0.0101 |
| Regime_Quad_100_BearLow | -0.0131 | 0.0343 | 0.0099 | 0.0494 | -0.0139 | 0.0212 | 0.0017 | 0.0362 | -0.0032 | -0.0098 | 0.0000 | 0.0000 |
| Close_Position_vH50 | 0.0274 | 0.0258 | 0.0120 | 0.0239 | -0.0035 | 0.0145 | -0.0066 | 0.0200 | -0.0268 | -0.0064 | -0.0357 | -0.0094 |
| Momentum_x_Hurst | 0.0104 | 0.0126 | 0.0055 | 0.0147 | -0.0343 | -0.0014 | -0.0223 | 0.0060 | -0.0477 | -0.0190 | -0.0382 | -0.0134 |
| Resid_butter_Abs | 0.0271 | 0.0249 | -0.0350 | -0.0264 | 0.0215 | 0.0089 | -0.0244 | -0.0123 | 0.0127 | 0.0081 | -0.0144 | -0.0105 |
| Resid_kalman_Std_30 | -0.0315 | -0.0043 | 0.0201 | 0.0138 | -0.0298 | -0.0180 | 0.0293 | 0.0203 | -0.0195 | -0.0203 | 0.0303 | 0.0225 |
| Regime_Trend_20 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | -0.0509 | -0.0258 | -0.0443 | -0.0242 | -0.0607 | -0.0387 | -0.0615 | -0.0364 |
| Resid_ema60_Std_30 | -0.0320 | -0.0007 | 0.0185 | 0.0090 | -0.0290 | -0.0147 | 0.0265 | 0.0163 | -0.0222 | -0.0206 | 0.0293 | 0.0226 |
| Return_10 | 0.0025 | 0.0095 | -0.0027 | 0.0105 | -0.0355 | -0.0028 | -0.0295 | 0.0019 | -0.0502 | -0.0211 | -0.0464 | -0.0168 |
| Momentum | 0.0112 | 0.0127 | 0.0030 | 0.0139 | -0.0323 | -0.0007 | -0.0268 | 0.0038 | -0.0466 | -0.0184 | -0.0443 | -0.0153 |
| Regime_Quad_50_BearLow | -0.0225 | 0.0270 | 0.0172 | 0.0380 | -0.0013 | -0.0072 | 0.0000 | 0.0019 | 0.0018 | 0.0165 | 0.0194 | 0.0276 |


## Information Loss Analysis
Symbol: **BTCUSDT**  Processor: **v5**  Horizon: **30 bars**

Thresholds: clip_ratio > **5%** (tail loss); mi_loss > **30%** (over-normalized)

### Top 15 features by clip_ratio (tail info lost)
| feature | clip_ratio | mi_raw | mi_norm | mi_loss | flag |
|---|---:|---:|---:|---:|---|
| MS_Range_240 | 7.51% | 0.0016 | 0.0019 | -0.15 | clip_loss |
| Resid_ema60_Std_240 | 6.25% | 0.0009 | 0.0009 | -0.03 | clip_loss |
| Resid_kalman_Std_240 | 5.56% | 0.0013 | 0.0013 | -0.02 | clip_loss |
| Resid_butter_Std_240 | 5.37% | 0.0014 | 0.0014 | -0.01 | clip_loss |
| Wavelet_D4_Energy | 5.08% | 0.0004 | 0.0004 | -0.07 | clip_loss |
| MS_Range_1440 | 4.95% | 0.0030 | 0.0035 | -0.14 | ok |
| Resid_supersmoother_Std_240 | 4.69% | 0.0015 | 0.0016 | -0.05 | ok |
| Resid_hp_Std_240 | 4.67% | 0.0015 | 0.0015 | -0.02 | ok |
| Trailing_RV_240 | 4.46% | 0.0016 | 0.0017 | -0.07 | ok |
| Wavelet_D3_Energy | 4.38% | 0.0005 | 0.0005 | -0.14 | ok |
| Momentum_Bear_Regime | 3.58% | 0.0004 | 0.0005 | -0.39 | ok |
| Wavelet_D2_Energy | 3.48% | 0.0009 | 0.0010 | -0.07 | ok |
| Gap_Volatility | 3.04% | 0.0010 | 0.0011 | -0.10 | ok |
| Wavelet_D1_Energy | 2.93% | 0.0016 | 0.0016 | 0.00 | ok |
| Resid_ema60_Std_30 | 2.60% | 0.0008 | 0.0007 | 0.06 | ok |

### Top 15 features by mi_loss (over-normalized)
| feature | clip_ratio | mi_raw | mi_norm | mi_loss | flag |
|---|---:|---:|---:|---:|---|
| Resid_butter_Abs | 2.16% | 0.0009 | 0.0008 | 0.08 | ok |
| Resid_ema60_Std_30 | 2.60% | 0.0008 | 0.0007 | 0.06 | ok |
| Resid_hp_Abs | 1.86% | 0.0007 | 0.0007 | 0.06 | ok |
| Resid_supersmoother_Abs | 2.03% | 0.0008 | 0.0008 | 0.05 | ok |
| Resid_ema60_Abs | 2.30% | 0.0011 | 0.0010 | 0.05 | ok |
| Resid_kalman_Abs | 2.19% | 0.0009 | 0.0009 | 0.05 | ok |
| Resid_butter_Std_30 | 2.30% | 0.0009 | 0.0008 | 0.05 | ok |
| Resid_kalman_Std_30 | 2.35% | 0.0009 | 0.0009 | 0.05 | ok |
| Return_20 | 1.30% | 0.0009 | 0.0009 | 0.03 | ok |
| Resid_hp_Std_30 | 2.33% | 0.0010 | 0.0009 | 0.03 | ok |
| Return_5 | 1.37% | 0.0008 | 0.0008 | 0.02 | ok |
| MS_Return_5 | 1.37% | 0.0008 | 0.0008 | 0.02 | ok |
| MS_Return_30 | 1.29% | 0.0010 | 0.0010 | 0.02 | ok |
| Resid_supersmoother_Std_30 | 2.28% | 0.0010 | 0.0010 | 0.01 | ok |
| Low_Position_20 | 0.00% | 0.0002 | 0.0002 | 0.01 | ok |

### Flag summary
| flag | count |
|---|---:|
| ok | 134 |
| clip_loss | 5 |

