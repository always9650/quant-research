# Per-Column Filter Effect — walk-forward OOS (K-fold, mean across folds)
_source: prefilter_walkforward_percol.tsv; proc_version(s): ['v2']_

For each feature column: oracle-MI and |forward-IC| with no filter (`none`) vs with each causal filter. Δ = filter − none. Positive Δ = the filter raised that column's signal.

## 1min
baseline `none`: max-MI column = **Regime_Quadrant_20** (0.0152); max-|IC| column = **RSI_100** (0.0634); 72 feature columns.

### Filter-level summary (cols with Δ MI>+0.002 / <−0.002; mean Δ)
| filter | n_cols | MI↑ | MI↓ | mean ΔMI | max ΔMI | IC↑ | mean ΔIC |
|---|--:|--:|--:|--:|--:|--:|--:|
| wavelet_1mo | 72 | 38 | 8 | +0.0038 | +0.0179 | 9 | -0.0090 |
| wavelet_1w | 72 | 32 | 8 | +0.0031 | +0.0184 | 8 | -0.0097 |
| wavelet_3d | 72 | 33 | 6 | +0.0028 | +0.0162 | 9 | -0.0094 |
| wavelet_1d | 72 | 30 | 9 | +0.0018 | +0.0141 | 8 | -0.0100 |
| wavelet_8h | 72 | 26 | 10 | +0.0013 | +0.0139 | 7 | -0.0099 |
| supersmoother_1mo | 72 | 15 | 10 | +0.0007 | +0.0142 | 18 | -0.0048 |
| kama_1mo | 72 | 15 | 8 | +0.0005 | +0.0123 | 14 | +0.0004 |
| wavelet_2h | 72 | 18 | 12 | +0.0004 | +0.0127 | 7 | -0.0090 |
| kama_8h | 72 | 14 | 11 | +0.0004 | +0.0091 | 14 | +0.0005 |
| ema_8h | 72 | 14 | 8 | +0.0002 | +0.0107 | 14 | +0.0004 |
| kalman_8h | 72 | 14 | 8 | +0.0002 | +0.0107 | 14 | +0.0003 |
| kama_1d | 72 | 10 | 11 | +0.0002 | +0.0126 | 14 | +0.0003 |

### Largest per-column MI gains (any filter)
| feature | filter | MI none | MI filt | Δ |
|---|---|--:|--:|--:|
| RSI_20 | wavelet_1w | 0.0022 | 0.0206 | +0.0184 |
| RSI_20 | wavelet_1mo | 0.0022 | 0.0201 | +0.0179 |
| BB_Width_20 | wavelet_1mo | 0.0047 | 0.0217 | +0.0170 |
| RSI_50 | wavelet_3d | 0.0042 | 0.0204 | +0.0162 |
| RSI_50 | wavelet_1mo | 0.0042 | 0.0202 | +0.0160 |
| RSI_100 | wavelet_3d | 0.0052 | 0.0210 | +0.0158 |
| RSI_50 | wavelet_1w | 0.0042 | 0.0200 | +0.0158 |
| RSI_100 | wavelet_1mo | 0.0052 | 0.0206 | +0.0155 |

### Largest per-column MI losses (any filter)
| feature | filter | MI none | MI filt | Δ |
|---|---|--:|--:|--:|
| Regime_Quadrant_20 | hp_1mo | 0.0152 | 0.0008 | -0.0143 |
| Regime_Quadrant_50 | wavelet_1w | 0.0149 | 0.0006 | -0.0143 |
| Regime_Quadrant_20 | hp_1w | 0.0152 | 0.0010 | -0.0141 |
| Regime_Quadrant_20 | supersmoother_1mo | 0.0152 | 0.0011 | -0.0141 |
| Regime_Quadrant_20 | wavelet_1d | 0.0152 | 0.0011 | -0.0140 |
| Regime_Quadrant_20 | median_1w | 0.0152 | 0.0015 | -0.0137 |
| Regime_Quadrant_50 | wavelet_1d | 0.0149 | 0.0013 | -0.0136 |
| Regime_Quadrant_20 | wavelet_1w | 0.0152 | 0.0018 | -0.0134 |

**Net over all 4752 (filter×column) pairs**: mean ΔMI = -0.0000; 775 improved / 792 degraded / 3185 unchanged. No-filter max-MI column (Regime_Quadrant_20, 0.0152) is beaten by BB_Width_20 under wavelet_1mo (0.0217).

## 15min
baseline `none`: max-MI column = **Kurt_State_20** (0.0162); max-|IC| column = **BB_Position_50** (0.0518); 72 feature columns.

### Filter-level summary (cols with Δ MI>+0.002 / <−0.002; mean Δ)
| filter | n_cols | MI↑ | MI↓ | mean ΔMI | max ΔMI | IC↑ | mean ΔIC |
|---|--:|--:|--:|--:|--:|--:|--:|
| wavelet_1mo | 72 | 26 | 12 | +0.0016 | +0.0129 | 23 | +0.0004 |
| hp_1mo | 72 | 16 | 19 | -0.0001 | +0.0058 | 29 | +0.0044 |
| wavelet_1w | 72 | 18 | 15 | -0.0001 | +0.0059 | 19 | -0.0009 |
| wavelet_3d | 72 | 14 | 22 | -0.0004 | +0.0084 | 21 | +0.0006 |
| zlema_2h | 72 | 2 | 11 | -0.0004 | +0.0027 | 7 | +0.0002 |
| kama_1mo | 72 | 9 | 20 | -0.0004 | +0.0078 | 26 | +0.0005 |
| kama_2h | 72 | 4 | 17 | -0.0005 | +0.0036 | 17 | +0.0022 |
| kalman_1mo | 72 | 9 | 18 | -0.0005 | +0.0066 | 29 | +0.0033 |
| supersmoother_2h | 72 | 3 | 13 | -0.0005 | +0.0034 | 6 | -0.0003 |
| butter_2h | 72 | 5 | 17 | -0.0005 | +0.0043 | 7 | -0.0002 |
| kama_8h | 72 | 4 | 14 | -0.0005 | +0.0030 | 25 | +0.0037 |
| ema_2h | 72 | 6 | 17 | -0.0006 | +0.0037 | 12 | +0.0017 |

### Largest per-column MI gains (any filter)
| feature | filter | MI none | MI filt | Δ |
|---|---|--:|--:|--:|
| Return_1 | wavelet_1mo | 0.0041 | 0.0170 | +0.0129 |
| RSI_100 | wavelet_1mo | 0.0054 | 0.0169 | +0.0115 |
| Return_20 | wavelet_1mo | 0.0010 | 0.0111 | +0.0101 |
| RSI_50 | wavelet_1mo | 0.0039 | 0.0139 | +0.0100 |
| MS_Return_30 | wavelet_1mo | 0.0037 | 0.0125 | +0.0088 |
| Close_Position_vH20 | sma_1mo | 0.0035 | 0.0120 | +0.0085 |
| Close_Position_vH20 | wavelet_3d | 0.0035 | 0.0119 | +0.0084 |
| Return_5 | wavelet_1mo | 0.0034 | 0.0116 | +0.0081 |

### Largest per-column MI losses (any filter)
| feature | filter | MI none | MI filt | Δ |
|---|---|--:|--:|--:|
| Kurt_State_20 | zlema_1w | 0.0162 | 0.0053 | -0.0109 |
| Regime_Quadrant_20 | wavelet_1w | 0.0135 | 0.0027 | -0.0108 |
| Kurt_State_20 | butter_8h | 0.0162 | 0.0060 | -0.0102 |
| Regime_Quadrant_20 | median_1mo | 0.0135 | 0.0037 | -0.0097 |
| Kurt_State_20 | supersmoother_1d | 0.0162 | 0.0065 | -0.0097 |
| Regime_Quadrant_20 | wavelet_3d | 0.0135 | 0.0038 | -0.0097 |
| Kurt_State_20 | butter_1d | 0.0162 | 0.0067 | -0.0095 |
| Regime_Quadrant_20 | wavelet_8h | 0.0135 | 0.0041 | -0.0094 |

**Net over all 4752 (filter×column) pairs**: mean ΔMI = -0.0008; 424 improved / 1328 degraded / 3000 unchanged. No-filter max-MI column (Kurt_State_20, 0.0162) is beaten by Return_1 under wavelet_1mo (0.0170).

## 1h
baseline `none`: max-MI column = **Skew_State_20** (0.0099); max-|IC| column = **Regime_VolHigh_20** (0.0601); 72 feature columns.

### Filter-level summary (cols with Δ MI>+0.002 / <−0.002; mean Δ)
| filter | n_cols | MI↑ | MI↓ | mean ΔMI | max ΔMI | IC↑ | mean ΔIC |
|---|--:|--:|--:|--:|--:|--:|--:|
| wavelet_1mo | 72 | 12 | 12 | +0.0001 | +0.0104 | 46 | +0.0108 |
| ema_1mo | 72 | 12 | 12 | +0.0000 | +0.0060 | 40 | +0.0084 |
| kalman_1mo | 72 | 12 | 11 | +0.0000 | +0.0053 | 40 | +0.0085 |
| hp_1mo | 72 | 14 | 13 | -0.0000 | +0.0061 | 37 | +0.0076 |
| hp_3d | 72 | 12 | 11 | -0.0001 | +0.0049 | 36 | +0.0057 |
| wavelet_3d | 72 | 10 | 15 | -0.0002 | +0.0060 | 46 | +0.0106 |
| kama_8h | 72 | 9 | 12 | -0.0002 | +0.0067 | 24 | +0.0026 |
| kama_1w | 72 | 8 | 15 | -0.0002 | +0.0061 | 36 | +0.0061 |
| zlema_1d | 72 | 8 | 11 | -0.0003 | +0.0054 | 15 | +0.0004 |
| zlema_8h | 72 | 9 | 12 | -0.0003 | +0.0051 | 3 | -0.0001 |
| kama_3d | 72 | 12 | 13 | -0.0003 | +0.0061 | 40 | +0.0078 |
| sma_3d | 72 | 5 | 14 | -0.0003 | +0.0037 | 34 | +0.0042 |

### Largest per-column MI gains (any filter)
| feature | filter | MI none | MI filt | Δ |
|---|---|--:|--:|--:|
| RSI_100 | wavelet_1mo | 0.0027 | 0.0132 | +0.0104 |
| Return_1 | wavelet_1mo | 0.0029 | 0.0102 | +0.0073 |
| BB_Width_20 | sma_8h | 0.0026 | 0.0097 | +0.0071 |
| Return_5 | kama_8h | 0.0020 | 0.0087 | +0.0067 |
| Momentum_Acceleration | kama_1w | 0.0014 | 0.0075 | +0.0061 |
| Momentum_Acceleration | kama_3d | 0.0014 | 0.0075 | +0.0061 |
| BB_Position_20 | hp_1mo | 0.0015 | 0.0075 | +0.0061 |
| MS_Return_30 | zlema_1w | 0.0003 | 0.0063 | +0.0060 |

### Largest per-column MI losses (any filter)
| feature | filter | MI none | MI filt | Δ |
|---|---|--:|--:|--:|
| Close_Position_vH50 | wavelet_8h | 0.0087 | 0.0001 | -0.0085 |
| Close_Position_vH50 | wavelet_1d | 0.0087 | 0.0005 | -0.0082 |
| Close_Position_vH50 | supersmoother_1d | 0.0087 | 0.0006 | -0.0081 |
| Close_Position_vH50 | butter_1d | 0.0087 | 0.0008 | -0.0079 |
| Close_Position_vH50 | supersmoother_1w | 0.0087 | 0.0010 | -0.0077 |
| RSI_Momentum_20 | sma_8h | 0.0076 | 0.0000 | -0.0076 |
| Close_Position_vH50 | fft_1w | 0.0087 | 0.0012 | -0.0075 |
| Close_Position_vH50 | zlema_1w | 0.0087 | 0.0013 | -0.0074 |

**Net over all 3960 (filter×column) pairs**: mean ΔMI = -0.0005; 417 improved / 827 degraded / 2716 unchanged. No-filter max-MI column (Skew_State_20, 0.0099) is beaten by Skew_State_20 under hp_3d (0.0136).

## 6h
baseline `none`: max-MI column = **OC_Gap_x_Hurst** (0.0217); max-|IC| column = **Hurst_100** (0.1084); 72 feature columns.

### Filter-level summary (cols with Δ MI>+0.002 / <−0.002; mean Δ)
| filter | n_cols | MI↑ | MI↓ | mean ΔMI | max ΔMI | IC↑ | mean ΔIC |
|---|--:|--:|--:|--:|--:|--:|--:|
| zlema_3d | 72 | 18 | 23 | -0.0005 | +0.0076 | 17 | +0.0028 |
| supersmoother_1d | 72 | 17 | 21 | -0.0006 | +0.0103 | 13 | +0.0011 |
| ema_1d | 72 | 19 | 20 | -0.0007 | +0.0101 | 18 | +0.0019 |
| kalman_1d | 72 | 19 | 20 | -0.0007 | +0.0101 | 18 | +0.0019 |
| kama_3d | 72 | 15 | 17 | -0.0008 | +0.0094 | 36 | +0.0076 |
| sma_1d | 72 | 18 | 22 | -0.0008 | +0.0105 | 22 | +0.0040 |
| median_3d | 72 | 17 | 26 | -0.0009 | +0.0101 | 26 | +0.0037 |
| median_1d | 72 | 12 | 21 | -0.0009 | +0.0160 | 14 | +0.0013 |
| kama_1d | 72 | 20 | 22 | -0.0009 | +0.0128 | 28 | +0.0048 |
| butter_1w | 72 | 16 | 25 | -0.0009 | +0.0149 | 29 | +0.0058 |
| ema_1mo | 72 | 19 | 24 | -0.0009 | +0.0105 | 41 | +0.0124 |
| kalman_1mo | 72 | 19 | 26 | -0.0009 | +0.0105 | 42 | +0.0127 |

### Largest per-column MI gains (any filter)
| feature | filter | MI none | MI filt | Δ |
|---|---|--:|--:|--:|
| BB_Position_50 | median_1d | 0.0060 | 0.0220 | +0.0160 |
| MS_Return_240 | zlema_1mo | 0.0025 | 0.0179 | +0.0154 |
| Momentum_x_Hurst | butter_1w | 0.0034 | 0.0183 | +0.0149 |
| Momentum | butter_1w | 0.0022 | 0.0170 | +0.0148 |
| MA_Distance_100 | median_1mo | 0.0057 | 0.0203 | +0.0146 |
| Low_Position_20 | zlema_1w | 0.0036 | 0.0173 | +0.0137 |
| Low_Position_100 | kama_1d | 0.0046 | 0.0174 | +0.0128 |
| Skew_State_20 | supersmoother_1w | 0.0026 | 0.0152 | +0.0126 |

### Largest per-column MI losses (any filter)
| feature | filter | MI none | MI filt | Δ |
|---|---|--:|--:|--:|
| OC_Gap_x_Hurst | ema_3d | 0.0217 | 0.0000 | -0.0217 |
| OC_Gap_x_Hurst | kalman_3d | 0.0217 | 0.0000 | -0.0217 |
| OC_Gap_x_Hurst | fft_1w | 0.0217 | 0.0004 | -0.0213 |
| OC_Gap_x_Hurst | median_1mo | 0.0217 | 0.0009 | -0.0209 |
| OC_Gap | ema_3d | 0.0207 | 0.0000 | -0.0207 |
| OC_Gap | kalman_3d | 0.0207 | 0.0000 | -0.0207 |
| OC_Gap_x_Hurst | hp_3d | 0.0217 | 0.0013 | -0.0205 |
| OC_Gap | kama_1d | 0.0207 | 0.0005 | -0.0202 |

**Net over all 3168 (filter×column) pairs**: mean ΔMI = -0.0012; 679 improved / 1081 degraded / 1408 unchanged. No-filter max-MI column (OC_Gap_x_Hurst, 0.0217) is beaten by BB_Position_50 under median_1d (0.0220).

## 1D
baseline `none`: max-MI column = **Autocorr_State_20** (0.0235); max-|IC| column = **Autocorr_State_20** (0.2305); 72 feature columns.

### Filter-level summary (cols with Δ MI>+0.002 / <−0.002; mean Δ)
| filter | n_cols | MI↑ | MI↓ | mean ΔMI | max ΔMI | IC↑ | mean ΔIC |
|---|--:|--:|--:|--:|--:|--:|--:|
| kama_3d | 72 | 31 | 13 | +0.0012 | +0.0177 | 30 | +0.0102 |
| fft_3d | 72 | 22 | 21 | +0.0005 | +0.0223 | 38 | +0.0078 |
| hp_1mo | 72 | 25 | 25 | +0.0004 | +0.0239 | 40 | +0.0261 |
| hp_3d | 72 | 21 | 25 | +0.0003 | +0.0237 | 27 | +0.0078 |
| sma_3d | 72 | 23 | 26 | +0.0000 | +0.0267 | 23 | +0.0078 |
| zlema_3d | 72 | 0 | 0 | +0.0000 | +0.0000 | 0 | +0.0000 |
| sma_1w | 72 | 27 | 21 | -0.0000 | +0.0136 | 28 | +0.0115 |
| sma_1mo | 72 | 24 | 25 | -0.0000 | +0.0190 | 37 | +0.0229 |
| median_1mo | 72 | 23 | 19 | -0.0000 | +0.0159 | 34 | +0.0124 |
| fft_1mo | 72 | 24 | 20 | -0.0001 | +0.0196 | 40 | +0.0288 |
| zlema_1mo | 72 | 22 | 22 | -0.0001 | +0.0183 | 32 | +0.0107 |
| ema_1w | 72 | 17 | 25 | -0.0002 | +0.0216 | 32 | +0.0112 |

### Largest per-column MI gains (any filter)
| feature | filter | MI none | MI filt | Δ |
|---|---|--:|--:|--:|
| Return_10 | fft_1w | 0.0001 | 0.0286 | +0.0285 |
| MA_Distance_50 | sma_3d | 0.0000 | 0.0267 | +0.0267 |
| Volatility_Ratio | hp_1mo | 0.0079 | 0.0318 | +0.0239 |
| Return_1 | hp_3d | 0.0109 | 0.0346 | +0.0237 |
| Return_20 | fft_3d | 0.0014 | 0.0237 | +0.0223 |
| Return_10 | ema_3d | 0.0001 | 0.0221 | +0.0220 |
| Return_10 | kalman_3d | 0.0001 | 0.0221 | +0.0220 |
| Hurst_100 | ema_1w | 0.0000 | 0.0216 | +0.0216 |

### Largest per-column MI losses (any filter)
| feature | filter | MI none | MI filt | Δ |
|---|---|--:|--:|--:|
| Autocorr_State_20 | wavelet_1w | 0.0235 | 0.0040 | -0.0195 |
| Autocorr_State_20 | sma_3d | 0.0235 | 0.0042 | -0.0193 |
| Autocorr_State_20 | sma_1w | 0.0235 | 0.0042 | -0.0193 |
| Autocorr_State_20 | sma_1mo | 0.0235 | 0.0042 | -0.0193 |
| Autocorr_State_20 | ema_3d | 0.0235 | 0.0042 | -0.0193 |
| Autocorr_State_20 | ema_1w | 0.0235 | 0.0042 | -0.0193 |
| Autocorr_State_20 | ema_1mo | 0.0235 | 0.0042 | -0.0193 |
| Autocorr_State_20 | zlema_1w | 0.0235 | 0.0042 | -0.0193 |

**Net over all 2376 (filter×column) pairs**: mean ΔMI = -0.0005; 658 improved / 775 degraded / 943 unchanged. No-filter max-MI column (Autocorr_State_20, 0.0235) is beaten by Return_1 under hp_3d (0.0346).
