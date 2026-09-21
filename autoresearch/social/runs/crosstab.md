| run_id | claims | predict | with_ret20 | dup_posts（已在更早批出現，交叉表不計） |
|---|---|---|---|---|
| b0000_sonnet_v3_kept | 75 | 51 | 60 | 0 |
| b0001_sonnet_v3_kept | 41 | 27 | 32 | 0 |
| b0003_sonnet_v3_kept | 67 | 38 | 54 | 0 |
| b0004_sonnet_v3_kept | 95 | 54 | 88 | 0 |
| b0005_sonnet_v3_kept | 27 | 16 | 25 | 0 |
| b0006_sonnet_v3_kept | 270 | 172 | 185 | 0 |
| b0007_sonnet_v3_kept | 25 | 14 | 22 | 2 |
| b0008_sonnet_v3_kept | 121 | 112 | 121 | 2 |
| b0009_sonnet_v3_kept | 41 | 20 | 26 | 0 |
| b0010_sonnet_v3_kept | 126 | 79 | 99 | 0 |
| b0011_sonnet_v3_kept | 56 | 41 | 56 | 0 |
| b0012_sonnet_v3_kept | 131 | 77 | 110 | 0 |
| b0013_sonnet_v3_kept | 112 | 40 | 85 | 0 |
| b0014_sonnet_v3_kept | 123 | 73 | 87 | 0 |
| b0015_sonnet_v3_kept | 34 | 22 | 31 | 0 |
| b0016_sonnet_v3_kept | 52 | 48 | 51 | 0 |
| b0017_sonnet_v3_kept | 95 | 64 | 66 | 0 |
| b0018_sonnet_v3_kept | 104 | 65 | 75 | 0 |
| b0019_sonnet_v3_kept | 55 | 34 | 30 | 0 |
| b0020_sonnet_v3_kept | 96 | 54 | 86 | 0 |
| b0021_sonnet_v3_kept | 74 | 55 | 17 | 0 |
| b0022_sonnet_v3_kept | 25 | 11 | 17 | 0 |
| b0023_sonnet_v3_kept | 108 | 66 | 96 | 0 |
| b0024_sonnet_v3_kept | 60 | 25 | 26 | 0 |
| b0025_sonnet_v3_kept | 63 | 28 | 62 | 0 |
| b0026_sonnet_v3_kept | 58 | 38 | 26 | 0 |
| b0027_sonnet_v3_kept | 55 | 45 | 24 | 0 |
| b0028_sonnet_v3_kept | 36 | 19 | 22 | 0 |
| b0029_sonnet_v3_kept | 83 | 62 | 72 | 0 |
| b0030_sonnet_v3_kept | 152 | 56 | 62 | 0 |
| b0031_sonnet_v3_kept | 81 | 49 | 57 | 0 |
| b0032_sonnet_v3_kept | 41 | 31 | 37 | 0 |
| b0033_sonnet_v3_kept | 26 | 14 | 18 | 0 |
| b0034_sonnet_v3_kept | 114 | 108 | 48 | 0 |
| b0035_sonnet_v3_kept | 50 | 23 | 39 | 0 |
| b0036_sonnet_v3_kept | 64 | 31 | 48 | 0 |
| b0037_sonnet_v3_kept | 47 | 37 | 41 | 0 |
| b0038_sonnet_v3_kept | 62 | 38 | 58 | 0 |
| b0039_sonnet_v3_kept | 159 | 116 | 123 | 0 |
| b0040_sonnet_v3_kept | 83 | 55 | 76 | 0 |
| b0041_sonnet_v3_kept | 107 | 60 | 94 | 0 |
| b0042_sonnet_v3_kept | 83 | 13 | 33 | 0 |
| b0043_sonnet_v3_kept | 71 | 30 | 28 | 0 |

**regime × direction**（n ≥ 20 才可讀，其餘僅供追蹤；events = distinct (symbol, 日期)，同一事件下的主張共用同一個 ret20，events 才是獨立樣本數）

| regime | direction | n | events | ret20 | hit |
|---|---|---|---|---|---|
| up_hivol | long | 384 | 150 | 0.054 | 0.65 |
| up_hivol | short | 144 | 71 | 0.035 | 0.27 |
| down_lovol | long | 130 | 55 | -0.036 | 0.38 |
| up_lovol | long | 128 | 61 | 0.014 | 0.70 |
| down_hivol | long | 127 | 71 | 0.064 | 0.75 |
| down_hivol | short | 122 | 52 | 0.051 | 0.21 |
| down_lovol | short | 112 | 42 | -0.012 | 0.45 |
| up_lovol | short | 68 | 33 | 0.035 | 0.21 |

**basis × regime × direction**（n ≥ 20 才可讀，其餘僅供追蹤；events = distinct (symbol, 日期)，同一事件下的主張共用同一個 ret20，events 才是獨立樣本數）

| basis | regime | direction | n | events | ret20 | hit |
|---|---|---|---|---|---|---|
| None | up_hivol | long | 114 | 50 | 0.051 | 0.78 |
| other | up_hivol | long | 108 | 54 | 0.041 | 0.59 |
| technical | up_hivol | long | 62 | 42 | 0.060 | 0.65 |
| technical | down_hivol | short | 58 | 29 | 0.089 | 0.10 |
| technical | up_hivol | short | 51 | 28 | 0.022 | 0.27 |
| fundamental | up_hivol | long | 50 | 38 | 0.046 | 0.52 |
| other | up_lovol | long | 49 | 25 | 0.015 | 0.86 |
| technical | down_lovol | short | 46 | 24 | -0.019 | 0.48 |
| technical | down_hivol | long | 43 | 25 | 0.080 | 0.77 |
| chips | up_hivol | long | 39 | 26 | 0.093 | 0.62 |
| technical | down_lovol | long | 38 | 24 | -0.025 | 0.39 |
| technical | up_lovol | long | 36 | 24 | -0.031 | 0.53 |
| fundamental | down_hivol | long | 31 | 28 | 0.052 | 0.77 |
| technical | up_lovol | short | 30 | 12 | 0.016 | 0.13 |
| fundamental | up_lovol | long | 28 | 21 | 0.033 | 0.57 |
| fundamental | down_lovol | long | 28 | 19 | -0.072 | 0.25 |
| None | up_hivol | short | 28 | 18 | 0.068 | 0.21 |
| chips | up_hivol | short | 22 | 15 | 0.011 | 0.32 |
| fundamental | up_hivol | short | 21 | 15 | 0.031 | 0.38 |
| other | down_hivol | long | 20 | 19 | 0.073 | 0.85 |
| other | up_hivol | short | 19 ⚠ | 15 | 0.039 | 0.21 |
| other | down_lovol | long | 19 ⚠ | 14 | -0.005 | 0.53 |
| None | down_lovol | short | 19 ⚠ | 6 | 0.012 | 0.47 |
| other | down_hivol | short | 18 ⚠ | 12 | -0.105 | 0.39 |
| fundamental | down_hivol | short | 17 ⚠ | 11 | 0.045 | 0.47 |
| None | down_lovol | long | 17 ⚠ | 10 | -0.045 | 0.24 |
| event | down_lovol | long | 16 ⚠ | 13 | 0.010 | 0.63 |
| other | up_lovol | short | 16 ⚠ | 12 | 0.013 | 0.19 |
| event | down_lovol | short | 15 ⚠ | 10 | -0.015 | 0.40 |
| event | down_hivol | short | 15 ⚠ | 13 | 0.061 | 0.27 |
| event | down_hivol | long | 13 ⚠ | 13 | 0.062 | 0.62 |
| chips | down_lovol | short | 12 ⚠ | 9 | 0.019 | 0.33 |
| None | down_hivol | long | 12 ⚠ | 6 | 0.012 | 0.58 |
| event | up_hivol | long | 11 ⚠ | 10 | 0.084 | 0.73 |
| other | down_lovol | short | 11 ⚠ | 11 | -0.048 | 0.55 |
| chips | down_lovol | long | 10 ⚠ | 10 | -0.080 | 0.40 |
| None | up_lovol | short | 8 ⚠ | 2 | 0.128 | 0.38 |
| fundamental | down_lovol | short | 8 ⚠ | 6 | -0.031 | 0.38 |
| None | down_hivol | short | 8 ⚠ | 5 | 0.068 | 0.13 |
| chips | down_hivol | long | 8 ⚠ | 7 | 0.090 | 0.75 |
| fundamental | up_lovol | short | 7 ⚠ | 6 | 0.053 | 0.29 |
| None | up_lovol | long | 6 ⚠ | 4 | 0.076 | 0.67 |
| chips | down_hivol | short | 6 ⚠ | 6 | 0.131 | 0.00 |
| event | up_lovol | long | 5 ⚠ | 4 | 0.175 | 1.00 |
| event | up_lovol | short | 5 ⚠ | 5 | 0.061 | 0.20 |
| event | up_hivol | short | 3 ⚠ | 3 | 0.112 | 0.00 |
| chips | up_lovol | long | 3 ⚠ | 3 | -0.013 | 0.67 |
| news | down_lovol | long | 2 ⚠ | 2 | -0.117 | 0.00 |
| chips | up_lovol | short | 2 ⚠ | 2 | -0.009 | 0.50 |
| news | up_lovol | long | 1 ⚠ | 1 | 0.033 | 1.00 |
| news | down_lovol | short | 1 ⚠ | 1 | 0.086 | 0.00 |

**basis × symbol × regime × direction**（n ≥ 20 才可讀，其餘僅供追蹤；events = distinct (symbol, 日期)，同一事件下的主張共用同一個 ret20，events 才是獨立樣本數）

| basis | symbol | regime | direction | n | events | ret20 | hit |
|---|---|---|---|---|---|---|---|
| technical | TAIEX | down_hivol | short | 34 | 14 | 0.084 | 0.00 |
| None | TAIEX | up_hivol | long | 32 | 12 | 0.052 | 0.84 |
| other | 0050 | up_hivol | long | 31 | 10 | -0.006 | 0.45 |
| technical | TAIEX | up_hivol | short | 24 | 12 | 0.050 | 0.08 |
| None | 0050 | up_hivol | long | 24 | 8 | 0.001 | 0.63 |
| technical | TAIEX | up_lovol | short | 24 | 6 | 0.041 | 0.00 |
| technical | TAIEX | down_lovol | short | 20 | 8 | -0.027 | 0.45 |
| other | 00631L | up_hivol | long | 18 ⚠ | 7 | 0.059 | 0.72 |
| None | 2330 | up_hivol | long | 18 ⚠ | 6 | 0.050 | 1.00 |
| other | 2330 | up_lovol | long | 17 ⚠ | 3 | 0.022 | 1.00 |
| None | TAIEX | down_lovol | short | 16 ⚠ | 3 | 0.033 | 0.38 |
| technical | TAIEX | up_hivol | long | 15 ⚠ | 10 | 0.083 | 0.93 |
| None | TAIEX | up_hivol | short | 13 ⚠ | 7 | 0.082 | 0.08 |
| None | 00631L | up_hivol | long | 13 ⚠ | 7 | 0.028 | 0.69 |
| other | TAIEX | up_hivol | long | 11 ⚠ | 8 | 0.084 | 0.91 |
| chips | TAIEX | up_hivol | short | 10 ⚠ | 5 | 0.041 | 0.10 |
| chips | TAIEX | up_hivol | long | 10 ⚠ | 4 | 0.103 | 1.00 |
| technical | 2330 | down_hivol | long | 10 ⚠ | 2 | 0.050 | 0.80 |
| technical | TAIEX | down_lovol | long | 9 ⚠ | 3 | -0.053 | 0.33 |
| technical | 2330 | down_lovol | long | 9 ⚠ | 6 | -0.001 | 0.44 |
| None | 2330 | down_lovol | long | 8 ⚠ | 2 | -0.096 | 0.00 |
| event | TAIEX | down_lovol | long | 8 ⚠ | 5 | 0.000 | 0.75 |
| event | TAIEX | down_hivol | short | 8 ⚠ | 6 | 0.117 | 0.00 |
| technical | TAIEX | up_lovol | long | 8 ⚠ | 3 | 0.042 | 1.00 |
| other | 0056 | up_hivol | long | 7 ⚠ | 2 | 0.164 | 0.86 |
| other | 2330 | up_hivol | long | 7 ⚠ | 3 | 0.054 | 0.57 |
| technical | 2609 | up_hivol | short | 7 ⚠ | 1 | -0.132 | 1.00 |
| other | 0050 | up_lovol | long | 7 ⚠ | 4 | 0.030 | 0.86 |
| fundamental | 2330 | up_hivol | long | 7 ⚠ | 6 | 0.035 | 0.71 |
| None | TAIEX | down_hivol | short | 7 ⚠ | 4 | 0.088 | 0.00 |
| other | TAIEX | up_lovol | long | 7 ⚠ | 4 | 0.046 | 1.00 |
| technical | TAIEX | down_hivol | long | 7 ⚠ | 5 | 0.094 | 1.00 |
| fundamental | 2330 | down_lovol | long | 7 ⚠ | 4 | -0.038 | 0.29 |
| event | 2330 | down_lovol | short | 6 ⚠ | 4 | -0.013 | 0.50 |
| None | 00685L | up_hivol | long | 6 ⚠ | 1 | 0.104 | 1.00 |
| technical | 00631L | up_hivol | long | 6 ⚠ | 4 | 0.126 | 0.83 |
| event | TAIEX | down_lovol | short | 6 ⚠ | 4 | -0.002 | 0.17 |
| technical | 2330 | down_hivol | short | 6 ⚠ | 3 | 0.078 | 0.00 |
| None | TAIEX | down_hivol | long | 6 ⚠ | 3 | 0.076 | 1.00 |
| technical | 2330 | down_lovol | short | 6 ⚠ | 4 | 0.008 | 0.33 |
| other | TAIEX | down_hivol | short | 6 ⚠ | 6 | 0.054 | 0.17 |
| chips | TAIEX | down_lovol | short | 5 ⚠ | 3 | 0.051 | 0.20 |
| technical | 2027 | up_hivol | long | 5 ⚠ | 2 | -0.017 | 0.00 |
| technical | 0052 | up_hivol | long | 5 ⚠ | 3 | 0.104 | 1.00 |
| other | 3293 | up_hivol | long | 5 ⚠ | 1 | 0.039 | 1.00 |
| technical | 2330 | up_hivol | long | 5 ⚠ | 5 | 0.077 | 0.80 |
| chips | TAIEX | down_hivol | short | 5 ⚠ | 5 | 0.075 | 0.00 |
| None | 2344 | up_lovol | short | 5 ⚠ | 1 | 0.215 | 0.00 |
| other | 2308 | up_hivol | long | 5 ⚠ | 2 | -0.009 | 0.20 |
| technical | 4763 | down_lovol | long | 4 ⚠ | 2 | -0.116 | 0.00 |
| other | 0050 | down_hivol | long | 4 ⚠ | 4 | 0.070 | 1.00 |
| fundamental | TAIEX | up_hivol | long | 4 ⚠ | 4 | 0.024 | 0.75 |
| fundamental | 2481 | up_lovol | long | 4 ⚠ | 1 | -0.017 | 0.00 |
| fundamental | 2330 | up_lovol | long | 4 ⚠ | 2 | 0.036 | 1.00 |
| fundamental | 2330 | down_hivol | long | 4 ⚠ | 4 | 0.065 | 0.75 |
| fundamental | 2308 | up_hivol | short | 4 ⚠ | 1 | -0.063 | 1.00 |
| fundamental | 2308 | up_hivol | long | 4 ⚠ | 1 | -0.063 | 0.00 |
| fundamental | 1301 | down_hivol | long | 4 ⚠ | 1 | 0.102 | 1.00 |
| None | TAIEX | down_lovol | long | 4 ⚠ | 4 | -0.024 | 0.50 |
| None | 2330 | down_hivol | long | 4 ⚠ | 1 | -0.089 | 0.00 |
| None | 0052 | up_hivol | long | 4 ⚠ | 3 | 0.083 | 1.00 |
| chips | 2881 | up_hivol | long | 4 ⚠ | 2 | -0.011 | 0.25 |
| technical | 8358 | down_lovol | short | 4 ⚠ | 1 | 0.086 | 0.00 |
| technical | 6449 | up_lovol | long | 4 ⚠ | 1 | -0.154 | 0.00 |
| technical | 5871 | up_hivol | long | 4 ⚠ | 1 | -0.007 | 0.00 |
| technical | 2317 | down_hivol | short | 4 ⚠ | 1 | 0.298 | 0.00 |
| technical | 2317 | down_hivol | long | 4 ⚠ | 1 | 0.298 | 1.00 |
| technical | 2316 | down_lovol | short | 4 ⚠ | 2 | 0.054 | 0.75 |
| other | TAIEX | up_hivol | short | 4 ⚠ | 3 | 0.054 | 0.00 |
| other | 00631L | down_hivol | long | 4 ⚠ | 3 | 0.192 | 1.00 |
| event | TAIEX | up_hivol | long | 4 ⚠ | 4 | -0.053 | 0.75 |
| other | 0050 | up_lovol | short | 4 ⚠ | 3 | 0.022 | 0.00 |
| technical | 2303 | down_hivol | long | 3 ⚠ | 2 | -0.018 | 0.33 |
| chips | TAIEX | down_lovol | long | 3 ⚠ | 3 | 0.005 | 0.67 |
| technical | 2542 | down_hivol | long | 3 ⚠ | 1 | 0.049 | 1.00 |
| technical | 2609 | down_lovol | long | 3 ⚠ | 1 | -0.029 | 0.00 |
| other | 0050 | up_hivol | short | 3 ⚠ | 3 | 0.032 | 0.33 |
| technical | 2615 | down_hivol | short | 3 ⚠ | 2 | 0.031 | 0.33 |
| other | TAIEX | down_lovol | short | 3 ⚠ | 3 | 0.001 | 0.33 |
| technical | 3293 | up_hivol | short | 3 ⚠ | 1 | 0.039 | 0.00 |
| other | 9908 | up_lovol | long | 3 ⚠ | 2 | 0.003 | 0.33 |
| other | 6919 | up_lovol | long | 3 ⚠ | 1 | -0.227 | 0.00 |
| other | 6208 | down_lovol | long | 3 ⚠ | 1 | -0.054 | 0.00 |
| other | 4763 | down_lovol | long | 3 ⚠ | 1 | -0.109 | 0.00 |
| other | 4763 | down_hivol | short | 3 ⚠ | 1 | -0.907 | 1.00 |
| None | 2481 | up_lovol | short | 3 ⚠ | 1 | -0.017 | 1.00 |
| other | 3293 | up_hivol | short | 3 ⚠ | 1 | 0.039 | 0.00 |
| technical | 3293 | up_lovol | long | 3 ⚠ | 1 | -0.103 | 0.00 |
| technical | 3481 | down_lovol | long | 3 ⚠ | 2 | 0.080 | 1.00 |
| None | 00631L | up_hivol | short | 3 ⚠ | 1 | 0.158 | 0.00 |
| other | 2330 | down_hivol | short | 3 ⚠ | 1 | 0.085 | 0.00 |
| None | 2027 | up_hivol | long | 3 ⚠ | 2 | 0.018 | 0.67 |
| other | 1301 | down_hivol | short | 3 ⚠ | 1 | 0.102 | 0.00 |
| other | 00687B | up_lovol | short | 3 ⚠ | 1 | 0.035 | 0.00 |
| other | 00679B | up_lovol | short | 3 ⚠ | 2 | 0.024 | 0.00 |
| None | 2303 | up_hivol | long | 3 ⚠ | 1 | 0.611 | 1.00 |
| fundamental | 4763 | down_lovol | long | 3 ⚠ | 1 | -0.109 | 0.00 |
| chips | 2330 | up_hivol | long | 3 ⚠ | 2 | 0.029 | 0.67 |
| fundamental | 2330 | up_lovol | short | 3 ⚠ | 2 | 0.029 | 0.33 |
| fundamental | 2408 | down_hivol | short | 3 ⚠ | 1 | -0.016 | 1.00 |
| fundamental | 2408 | up_hivol | long | 3 ⚠ | 1 | 0.424 | 1.00 |
| fundamental | 6139 | down_lovol | long | 3 ⚠ | 1 | -0.179 | 0.00 |
| chips | 2330 | down_hivol | long | 3 ⚠ | 2 | 0.094 | 1.00 |
| fundamental | 4532 | down_lovol | short | 3 ⚠ | 1 | 0.015 | 0.00 |
| chips | 2303 | up_hivol | long | 3 ⚠ | 1 | 0.611 | 1.00 |
| chips | 2308 | up_hivol | long | 3 ⚠ | 2 | -0.032 | 0.33 |
| None | 6664 | up_hivol | short | 3 ⚠ | 2 | 0.013 | 0.33 |
| technical | 00631L | up_hivol | short | 3 ⚠ | 1 | 0.100 | 0.00 |
| None | TAIEX | up_lovol | long | 2 ⚠ | 1 | 0.139 | 1.00 |
| chips | 00919 | up_hivol | long | 2 ⚠ | 1 | -0.008 | 0.00 |
| chips | 2308 | up_hivol | short | 2 ⚠ | 1 | -0.063 | 1.00 |
| chips | 2316 | down_hivol | long | 2 ⚠ | 2 | 0.216 | 1.00 |
| chips | 2330 | down_lovol | short | 2 ⚠ | 1 | 0.115 | 0.00 |
| chips | 2330 | up_hivol | short | 2 ⚠ | 1 | 0.071 | 0.00 |
| chips | 4763 | down_lovol | long | 2 ⚠ | 2 | -0.123 | 0.00 |
| event | 0050 | up_lovol | short | 2 ⚠ | 2 | -0.006 | 0.50 |
| event | 2317 | down_lovol | short | 2 ⚠ | 1 | -0.071 | 1.00 |
| event | 2330 | down_hivol | short | 2 ⚠ | 2 | 0.127 | 0.00 |
| event | 2330 | down_lovol | long | 2 ⚠ | 2 | -0.004 | 0.50 |
| event | 2330 | up_hivol | long | 2 ⚠ | 2 | 0.008 | 0.50 |
| event | 2408 | up_hivol | long | 2 ⚠ | 1 | 0.424 | 1.00 |
| event | 2645 | up_lovol | long | 2 ⚠ | 1 | 0.006 | 1.00 |
| event | TAIEX | down_hivol | long | 2 ⚠ | 2 | 0.093 | 1.00 |
| event | TAIEX | up_hivol | short | 2 ⚠ | 2 | 0.118 | 0.00 |
| fundamental | 0050 | up_lovol | long | 2 ⚠ | 1 | 0.018 | 1.00 |
| fundamental | 00685L | down_lovol | long | 2 ⚠ | 1 | 0.108 | 1.00 |
| fundamental | 1301 | down_hivol | short | 2 ⚠ | 1 | 0.102 | 0.00 |
| fundamental | 1786 | up_hivol | long | 2 ⚠ | 1 | -0.125 | 0.00 |
| fundamental | 2027 | up_hivol | long | 2 ⚠ | 2 | 0.006 | 0.50 |
| fundamental | 2317 | down_hivol | short | 2 ⚠ | 1 | 0.298 | 0.00 |
| fundamental | 2317 | down_lovol | long | 2 ⚠ | 2 | 0.046 | 0.50 |
| fundamental | 2412 | up_hivol | long | 2 ⚠ | 1 | 0.019 | 1.00 |
| fundamental | 2412 | up_lovol | long | 2 ⚠ | 1 | 0.008 | 1.00 |
| fundamental | 2609 | up_hivol | long | 2 ⚠ | 1 | -0.132 | 0.00 |
| fundamental | 2618 | down_hivol | short | 2 ⚠ | 1 | -0.070 | 1.00 |
| fundamental | 2881 | up_hivol | long | 2 ⚠ | 1 | -0.030 | 0.00 |
| fundamental | 2892 | down_hivol | short | 2 ⚠ | 1 | 0.041 | 0.00 |
| fundamental | 3037 | up_hivol | short | 2 ⚠ | 1 | 0.166 | 0.00 |
| fundamental | 3293 | up_hivol | short | 2 ⚠ | 1 | 0.039 | 0.00 |
| fundamental | 3481 | up_hivol | short | 2 ⚠ | 1 | -0.293 | 1.00 |
| fundamental | 5871 | up_hivol | long | 2 ⚠ | 1 | -0.007 | 0.00 |
| fundamental | 8028 | up_hivol | long | 2 ⚠ | 1 | 0.299 | 1.00 |
| fundamental | TAIEX | down_hivol | long | 2 ⚠ | 2 | 0.119 | 1.00 |
| fundamental | TAIEX | down_lovol | long | 2 ⚠ | 1 | -0.070 | 0.00 |
| news | TAIEX | down_lovol | long | 2 ⚠ | 2 | -0.117 | 0.00 |
| other | 0050 | down_lovol | long | 2 ⚠ | 1 | 0.062 | 1.00 |
| other | 0052 | up_hivol | long | 2 ⚠ | 2 | -0.020 | 0.50 |
| other | 006208 | up_lovol | long | 2 ⚠ | 2 | 0.017 | 1.00 |
| other | 00631L | down_lovol | short | 2 ⚠ | 2 | -0.086 | 0.50 |
| other | 00679B | up_hivol | long | 2 ⚠ | 2 | -0.002 | 0.50 |
| other | 00679B | up_lovol | long | 2 ⚠ | 2 | 0.019 | 1.00 |
| other | 00685L | up_hivol | long | 2 ⚠ | 1 | 0.104 | 1.00 |
| other | 00940 | up_hivol | long | 2 ⚠ | 2 | 0.033 | 0.50 |
| other | 2330 | down_lovol | long | 2 ⚠ | 2 | -0.002 | 0.50 |
| other | 2345 | up_lovol | long | 2 ⚠ | 1 | 0.029 | 1.00 |
| other | 2408 | up_hivol | long | 2 ⚠ | 1 | 0.424 | 1.00 |
| other | 2412 | up_hivol | short | 2 ⚠ | 1 | 0.019 | 0.00 |
| other | 2603 | up_hivol | long | 2 ⚠ | 1 | -0.017 | 0.00 |
| other | TAIEX | down_hivol | long | 2 ⚠ | 2 | 0.079 | 1.00 |
| technical | 0050 | down_hivol | long | 2 ⚠ | 2 | 0.143 | 1.00 |
| technical | 1301 | down_hivol | short | 2 ⚠ | 1 | 0.102 | 0.00 |
| technical | 1303 | down_hivol | long | 2 ⚠ | 1 | 0.124 | 1.00 |
| technical | 1786 | up_hivol | long | 2 ⚠ | 1 | 0.042 | 1.00 |
| technical | 2317 | up_hivol | long | 2 ⚠ | 2 | -0.062 | 0.00 |
| technical | 2330 | up_lovol | long | 2 ⚠ | 2 | 0.037 | 1.00 |
| technical | 2344 | up_hivol | long | 2 ⚠ | 1 | 0.288 | 1.00 |
| technical | 2344 | up_hivol | short | 2 ⚠ | 2 | 0.000 | 0.00 |
| technical | 2354 | up_lovol | long | 2 ⚠ | 1 | -0.044 | 0.00 |
| technical | 2427 | up_hivol | short | 2 ⚠ | 1 | 0.033 | 0.00 |
| technical | 2474 | down_hivol | long | 2 ⚠ | 1 | -0.016 | 0.00 |
| technical | 2881 | up_hivol | long | 2 ⚠ | 1 | -0.022 | 0.00 |
| technical | 3032 | up_hivol | long | 2 ⚠ | 1 | -0.022 | 0.00 |
| technical | 3037 | up_hivol | long | 2 ⚠ | 1 | 0.166 | 1.00 |
| technical | 3189 | down_lovol | short | 2 ⚠ | 1 | -0.199 | 1.00 |
| technical | 3293 | down_lovol | short | 2 ⚠ | 1 | 0.000 | 0.00 |
| technical | 4763 | down_lovol | short | 2 ⚠ | 1 | -0.138 | 1.00 |
| technical | 6757 | down_hivol | short | 2 ⚠ | 1 | -0.036 | 1.00 |
| technical | 6919 | up_lovol | long | 2 ⚠ | 1 | -0.227 | 0.00 |
| None | 2308 | up_hivol | long | 2 ⚠ | 1 | -0.063 | 0.00 |
| None | 2308 | up_hivol | short | 2 ⚠ | 1 | -0.063 | 1.00 |
| None | 2330 | up_lovol | long | 2 ⚠ | 1 | 0.120 | 1.00 |
| None | 2471 | down_lovol | long | 2 ⚠ | 1 | -0.055 | 0.00 |
| None | 3360 | up_hivol | long | 2 ⚠ | 2 | -0.065 | 0.00 |
| fundamental | 2888 | down_hivol | short | 1 ⚠ | 1 | -0.144 | 1.00 |
| fundamental | 2888 | up_hivol | long | 1 ⚠ | 1 | -0.054 | 0.00 |
| fundamental | 2891 | up_hivol | short | 1 ⚠ | 1 | -0.009 | 1.00 |
| chips | 2505 | up_lovol | long | 1 ⚠ | 1 | -0.099 | 0.00 |
| fundamental | 2905 | up_hivol | long | 1 ⚠ | 1 | 0.101 | 1.00 |
| fundamental | 3006 | up_lovol | long | 1 ⚠ | 1 | 0.544 | 1.00 |
| fundamental | 3014 | up_lovol | long | 1 ⚠ | 1 | -0.039 | 0.00 |
| None | 0052 | up_hivol | short | 1 ⚠ | 1 | 0.095 | 0.00 |
| fundamental | 3189 | down_lovol | long | 1 ⚠ | 1 | -0.199 | 0.00 |
| fundamental | 3293 | up_hivol | long | 1 ⚠ | 1 | 0.039 | 1.00 |
| chips | 2481 | up_lovol | long | 1 ⚠ | 1 | 0.025 | 1.00 |
| fundamental | 3312 | down_lovol | long | 1 ⚠ | 1 | -0.367 | 0.00 |
| fundamental | 3479 | up_hivol | long | 1 ⚠ | 1 | 0.082 | 1.00 |
| chips | 2474 | down_hivol | long | 1 ⚠ | 1 | -0.016 | 0.00 |
| fundamental | 3617 | up_lovol | long | 1 ⚠ | 1 | 0.115 | 1.00 |
| fundamental | 3628 | up_lovol | long | 1 ⚠ | 1 | 0.806 | 1.00 |
| fundamental | 3709 | down_hivol | long | 1 ⚠ | 1 | 0.060 | 1.00 |
| fundamental | 3715 | down_hivol | long | 1 ⚠ | 1 | 0.451 | 1.00 |
| fundamental | 4532 | down_lovol | long | 1 ⚠ | 1 | 0.015 | 1.00 |
| fundamental | 00670L | down_lovol | short | 1 ⚠ | 1 | -0.137 | 1.00 |
| fundamental | 00631L | down_hivol | long | 1 ⚠ | 1 | 0.127 | 1.00 |
| fundamental | 4977 | up_hivol | long | 1 ⚠ | 1 | -0.203 | 0.00 |
| fundamental | 5225 | up_hivol | long | 1 ⚠ | 1 | -0.159 | 0.00 |
| fundamental | 5347 | down_hivol | long | 1 ⚠ | 1 | 0.062 | 1.00 |
| fundamental | 5425 | up_lovol | long | 1 ⚠ | 1 | -0.175 | 0.00 |
| None | 00632R | up_hivol | short | 1 ⚠ | 1 | -0.086 | 1.00 |
| fundamental | 6104 | up_lovol | short | 1 ⚠ | 1 | 0.073 | 0.00 |
| fundamental | 0056 | up_hivol | short | 1 ⚠ | 1 | 0.193 | 0.00 |
| fundamental | 6139 | down_lovol | short | 1 ⚠ | 1 | -0.179 | 1.00 |
| fundamental | 6190 | down_lovol | long | 1 ⚠ | 1 | -0.172 | 0.00 |
| fundamental | 6405 | down_hivol | short | 1 ⚠ | 1 | -0.099 | 1.00 |
| fundamental | 6449 | up_lovol | long | 1 ⚠ | 1 | -0.154 | 0.00 |
| fundamental | 6525 | up_lovol | long | 1 ⚠ | 1 | 0.033 | 1.00 |
| fundamental | 6664 | up_hivol | long | 1 ⚠ | 1 | -0.043 | 0.00 |
| fundamental | 6664 | up_hivol | short | 1 ⚠ | 1 | -0.043 | 1.00 |
| fundamental | 6757 | down_hivol | long | 1 ⚠ | 1 | 0.003 | 1.00 |
| fundamental | 6770 | up_hivol | long | 1 ⚠ | 1 | 0.456 | 1.00 |
| None | 00663L | up_hivol | long | 1 ⚠ | 1 | 0.103 | 1.00 |
| fundamental | 8422 | up_lovol | long | 1 ⚠ | 1 | -0.212 | 0.00 |
| fundamental | 9945 | up_lovol | long | 1 ⚠ | 1 | -0.023 | 0.00 |
| fundamental | 9945 | up_lovol | short | 1 ⚠ | 1 | -0.023 | 1.00 |
| chips | 2451 | up_hivol | long | 1 ⚠ | 1 | 0.228 | 1.00 |
| None | 00940 | up_lovol | long | 1 ⚠ | 1 | -0.015 | 0.00 |
| fundamental | 0053 | up_hivol | short | 1 ⚠ | 1 | 0.004 | 0.00 |
| fundamental | TAIEX | up_hivol | short | 1 ⚠ | 1 | 0.039 | 0.00 |
| fundamental | TAIEX | up_lovol | long | 1 ⚠ | 1 | 0.139 | 1.00 |
| news | 2543 | up_lovol | long | 1 ⚠ | 1 | 0.033 | 1.00 |
| news | 8358 | down_lovol | short | 1 ⚠ | 1 | 0.086 | 0.00 |
| None | 1434 | up_hivol | short | 1 ⚠ | 1 | -0.095 | 1.00 |
| fundamental | 0052 | up_hivol | short | 1 ⚠ | 1 | 0.198 | 0.00 |
| chips | 2427 | up_hivol | long | 1 ⚠ | 1 | 0.033 | 1.00 |
| fundamental | 0052 | up_hivol | long | 1 ⚠ | 1 | 0.198 | 1.00 |
| fundamental | 0050 | up_lovol | short | 1 ⚠ | 1 | 0.018 | 0.00 |
| fundamental | 0050 | up_hivol | long | 1 ⚠ | 1 | 0.107 | 1.00 |
| fundamental | 0050 | down_hivol | short | 1 ⚠ | 1 | 0.086 | 0.00 |
| other | 0052 | down_lovol | long | 1 ⚠ | 1 | 0.072 | 1.00 |
| chips | 2408 | up_hivol | long | 1 ⚠ | 1 | 0.424 | 1.00 |
| other | 0055 | up_hivol | long | 1 ⚠ | 1 | 0.140 | 1.00 |
| event | TAIEX | up_lovol | short | 1 ⚠ | 1 | 0.018 | 0.00 |
| other | 006208 | down_hivol | long | 1 ⚠ | 1 | 0.042 | 1.00 |
| other | 006208 | up_hivol | long | 1 ⚠ | 1 | -0.156 | 0.00 |
| chips | 00929 | up_hivol | short | 1 ⚠ | 1 | 0.016 | 0.00 |
| event | 9933 | down_hivol | long | 1 ⚠ | 1 | -0.064 | 0.00 |
| chips | 00919 | up_hivol | short | 1 ⚠ | 1 | -0.008 | 1.00 |
| event | 6757 | down_hivol | long | 1 ⚠ | 1 | 0.003 | 1.00 |
| other | 00631L | up_hivol | short | 1 ⚠ | 1 | 0.158 | 0.00 |
| other | 00632R | down_hivol | long | 1 ⚠ | 1 | -0.098 | 0.00 |
| other | 00632R | up_lovol | short | 1 ⚠ | 1 | -0.021 | 1.00 |
| other | 00675L | down_lovol | long | 1 ⚠ | 1 | 0.108 | 1.00 |
| None | 2316 | down_lovol | long | 1 ⚠ | 1 | 0.536 | 1.00 |
| None | 2317 | down_lovol | short | 1 ⚠ | 1 | -0.211 | 1.00 |
| event | 6462 | down_lovol | long | 1 ⚠ | 1 | -0.040 | 0.00 |
| other | 00680L | up_hivol | long | 1 ⚠ | 1 | 0.007 | 1.00 |
| other | 00685L | down_lovol | long | 1 ⚠ | 1 | 0.108 | 1.00 |
| chips | 2344 | up_hivol | long | 1 ⚠ | 1 | 0.636 | 1.00 |
| other | 00687B | up_lovol | long | 1 ⚠ | 1 | 0.035 | 1.00 |
| event | 6187 | down_hivol | long | 1 ⚠ | 1 | -0.127 | 0.00 |
| other | 00692 | down_hivol | long | 1 ⚠ | 1 | 0.090 | 1.00 |
| other | 00692 | up_lovol | long | 1 ⚠ | 1 | 0.126 | 1.00 |
| other | 00713 | up_hivol | long | 1 ⚠ | 1 | -0.044 | 0.00 |
| other | 00713 | up_lovol | long | 1 ⚠ | 1 | 0.016 | 1.00 |
| other | 00878 | down_lovol | short | 1 ⚠ | 1 | -0.017 | 1.00 |
| other | 00904 | down_lovol | long | 1 ⚠ | 1 | 0.082 | 1.00 |
| other | 00918 | down_hivol | long | 1 ⚠ | 1 | 0.000 | 1.00 |
| other | 00918 | up_hivol | long | 1 ⚠ | 1 | -0.058 | 0.00 |
| other | 00919 | down_hivol | long | 1 ⚠ | 1 | -0.010 | 0.00 |
| other | 00919 | down_hivol | short | 1 ⚠ | 1 | -0.008 | 1.00 |
| other | 00919 | up_hivol | short | 1 ⚠ | 1 | -0.008 | 1.00 |
| other | 00940 | down_lovol | long | 1 ⚠ | 1 | 0.015 | 1.00 |
| chips | 2327 | up_hivol | long | 1 ⚠ | 1 | -0.351 | 0.00 |
| other | 1301 | down_hivol | long | 1 ⚠ | 1 | 0.102 | 1.00 |
| event | 4532 | down_lovol | short | 1 ⚠ | 1 | 0.015 | 0.00 |
| other | 1802 | up_lovol | short | 1 ⚠ | 1 | 0.112 | 0.00 |
| other | 2027 | up_hivol | long | 1 ⚠ | 1 | -0.017 | 0.00 |
| other | 2303 | down_hivol | long | 1 ⚠ | 1 | -0.065 | 0.00 |
| event | 4532 | down_lovol | long | 1 ⚠ | 1 | 0.015 | 1.00 |
| other | 2316 | down_lovol | long | 1 ⚠ | 1 | -0.106 | 0.00 |
| other | 2316 | down_lovol | short | 1 ⚠ | 1 | -0.106 | 1.00 |
| other | 2317 | up_hivol | long | 1 ⚠ | 1 | -0.016 | 0.00 |
| other | 2330 | down_hivol | long | 1 ⚠ | 1 | 0.120 | 1.00 |
| event | 3709 | down_hivol | long | 1 ⚠ | 1 | 0.060 | 1.00 |
| None | 2330 | down_lovol | short | 1 ⚠ | 1 | -0.052 | 1.00 |
| other | 2330 | down_lovol | short | 1 ⚠ | 1 | -0.152 | 1.00 |
| event | 3628 | up_lovol | long | 1 ⚠ | 1 | 0.806 | 1.00 |
| event | 2888 | down_hivol | short | 1 ⚠ | 1 | -0.144 | 1.00 |
| other | 2330 | up_lovol | short | 1 ⚠ | 1 | 0.021 | 0.00 |
| other | 2344 | up_hivol | short | 1 ⚠ | 1 | 0.019 | 0.00 |
| other | 2344 | up_lovol | long | 1 ⚠ | 1 | -0.060 | 0.00 |
| other | 2344 | up_lovol | short | 1 ⚠ | 1 | 0.215 | 0.00 |
| chips | 2317 | down_lovol | long | 1 ⚠ | 1 | 0.164 | 1.00 |
| other | 2408 | down_hivol | short | 1 ⚠ | 1 | -0.016 | 1.00 |
| None | 2330 | up_hivol | short | 1 ⚠ | 1 | 0.079 | 0.00 |
| other | 2412 | down_hivol | long | 1 ⚠ | 1 | 0.028 | 1.00 |
| other | 2412 | up_hivol | long | 1 ⚠ | 1 | 0.019 | 1.00 |
| chips | 00713 | up_hivol | short | 1 ⚠ | 1 | 0.003 | 0.00 |
| other | 2412 | up_lovol | long | 1 ⚠ | 1 | 0.008 | 1.00 |
| other | 2542 | down_hivol | long | 1 ⚠ | 1 | 0.049 | 1.00 |
| other | 2603 | down_hivol | short | 1 ⚠ | 1 | -0.039 | 1.00 |
| None | 2344 | up_hivol | long | 1 ⚠ | 1 | 0.019 | 1.00 |
| other | 2609 | up_hivol | long | 1 ⚠ | 1 | 0.000 | 0.00 |
| other | 2609 | up_hivol | short | 1 ⚠ | 1 | -0.132 | 1.00 |
| other | 2881 | down_lovol | long | 1 ⚠ | 1 | 0.043 | 1.00 |
| other | 2881 | up_hivol | long | 1 ⚠ | 1 | -0.022 | 0.00 |
| other | 2891 | down_lovol | long | 1 ⚠ | 1 | 0.055 | 1.00 |
| other | 2891 | up_hivol | long | 1 ⚠ | 1 | -0.009 | 0.00 |
| other | 3037 | down_lovol | short | 1 ⚠ | 1 | -0.169 | 1.00 |
| other | 3264 | up_hivol | short | 1 ⚠ | 1 | 0.106 | 0.00 |
| other | 3265 | up_hivol | short | 1 ⚠ | 1 | 0.197 | 0.00 |
| other | 3293 | down_lovol | short | 1 ⚠ | 1 | 0.000 | 0.00 |
| event | 2888 | down_hivol | long | 1 ⚠ | 1 | -0.060 | 0.00 |
| event | 2646 | down_hivol | long | 1 ⚠ | 1 | 0.012 | 1.00 |
| event | 2618 | down_hivol | short | 1 ⚠ | 1 | -0.070 | 1.00 |
| event | 2618 | down_hivol | long | 1 ⚠ | 1 | -0.030 | 0.00 |
| other | 5530 | up_hivol | long | 1 ⚠ | 1 | 0.064 | 1.00 |
| event | 2615 | down_hivol | long | 1 ⚠ | 1 | 0.431 | 1.00 |
| event | 2610 | down_hivol | long | 1 ⚠ | 1 | -0.041 | 0.00 |
| other | 6919 | up_lovol | short | 1 ⚠ | 1 | -0.227 | 1.00 |
| other | 8150 | up_lovol | long | 1 ⚠ | 1 | 0.239 | 1.00 |
| other | 8358 | down_lovol | short | 1 ⚠ | 1 | 0.086 | 0.00 |
| other | 8422 | up_hivol | short | 1 ⚠ | 1 | -0.062 | 1.00 |
| other | 8422 | up_lovol | short | 1 ⚠ | 1 | -0.156 | 1.00 |
| event | 2609 | down_lovol | long | 1 ⚠ | 1 | -0.029 | 0.00 |
| chips | 2316 | up_hivol | long | 1 ⚠ | 1 | 0.373 | 1.00 |
| event | 2609 | down_hivol | short | 1 ⚠ | 1 | -0.125 | 1.00 |
| other | TAIEX | down_lovol | long | 1 ⚠ | 1 | -0.096 | 0.00 |
| event | 2543 | up_lovol | long | 1 ⚠ | 1 | 0.033 | 1.00 |
| event | 2471 | down_lovol | long | 1 ⚠ | 1 | -0.055 | 0.00 |
| event | 2451 | up_hivol | long | 1 ⚠ | 1 | 0.228 | 1.00 |
| event | 2376 | up_hivol | long | 1 ⚠ | 1 | 0.326 | 1.00 |
| None | 2353 | up_lovol | long | 1 ⚠ | 1 | -0.049 | 0.00 |
| technical | 0050 | down_lovol | long | 1 ⚠ | 1 | 0.062 | 1.00 |
| technical | 0050 | up_hivol | long | 1 ⚠ | 1 | 0.040 | 1.00 |
| event | 2330 | up_lovol | short | 1 ⚠ | 1 | 0.231 | 0.00 |
| technical | 0056 | up_hivol | short | 1 ⚠ | 1 | 0.193 | 0.00 |
| technical | 006208 | up_lovol | long | 1 ⚠ | 1 | 0.001 | 1.00 |
| technical | 00631L | down_hivol | long | 1 ⚠ | 1 | 0.171 | 1.00 |
| technical | 00631L | down_hivol | short | 1 ⚠ | 1 | 0.171 | 0.00 |
| event | 2330 | up_lovol | long | 1 ⚠ | 1 | 0.023 | 1.00 |
| event | 2317 | down_lovol | long | 1 ⚠ | 1 | 0.164 | 1.00 |
| technical | 00632R | up_lovol | short | 1 ⚠ | 1 | -0.039 | 1.00 |
| technical | 00675L | down_lovol | long | 1 ⚠ | 1 | 0.108 | 1.00 |
| technical | 00680L | up_lovol | long | 1 ⚠ | 1 | 0.054 | 1.00 |
| technical | 00687B | up_lovol | long | 1 ⚠ | 1 | 0.035 | 1.00 |
| technical | 00713 | down_hivol | long | 1 ⚠ | 1 | 0.004 | 1.00 |
| technical | 1301 | down_hivol | long | 1 ⚠ | 1 | 0.102 | 1.00 |
| chips | 00631L | down_hivol | short | 1 ⚠ | 1 | 0.410 | 0.00 |
| technical | 1301 | down_lovol | long | 1 ⚠ | 1 | 0.009 | 1.00 |
| chips | 2316 | down_lovol | short | 1 ⚠ | 1 | -0.106 | 1.00 |
| None | 2495 | up_hivol | short | 1 ⚠ | 1 | 0.345 | 0.00 |
| technical | 1786 | up_hivol | short | 1 ⚠ | 1 | -0.018 | 1.00 |
| technical | 1786 | up_lovol | long | 1 ⚠ | 1 | 0.058 | 1.00 |
| event | 2303 | down_hivol | short | 1 ⚠ | 1 | -0.065 | 1.00 |
| technical | 2027 | up_hivol | short | 1 ⚠ | 1 | -0.017 | 1.00 |
| event | 2204 | up_lovol | short | 1 ⚠ | 1 | 0.070 | 0.00 |
| technical | 2303 | up_lovol | long | 1 ⚠ | 1 | -0.031 | 0.00 |
| technical | 2308 | up_hivol | short | 1 ⚠ | 1 | -0.063 | 1.00 |
| technical | 2313 | down_hivol | long | 1 ⚠ | 1 | -0.094 | 0.00 |
| technical | 2316 | down_hivol | long | 1 ⚠ | 1 | 0.093 | 1.00 |
| event | 2027 | down_hivol | long | 1 ⚠ | 1 | 0.285 | 1.00 |
| event | 1303 | down_hivol | short | 1 ⚠ | 1 | 0.124 | 0.00 |
| event | 00675L | down_lovol | long | 1 ⚠ | 1 | 0.108 | 1.00 |
| technical | 2317 | down_lovol | long | 1 ⚠ | 1 | 0.164 | 1.00 |
| technical | 2317 | down_lovol | short | 1 ⚠ | 1 | -0.071 | 1.00 |
| None | 2615 | down_lovol | short | 1 ⚠ | 1 | -0.040 | 1.00 |
| technical | 2317 | up_hivol | short | 1 ⚠ | 1 | -0.016 | 1.00 |
| event | 00631L | up_hivol | short | 1 ⚠ | 1 | 0.100 | 0.00 |
| event | 00631L | up_hivol | long | 1 ⚠ | 1 | -0.277 | 0.00 |
| event | 00631L | down_hivol | long | 1 ⚠ | 1 | 0.156 | 1.00 |
| chips | TAIEX | up_lovol | short | 1 ⚠ | 1 | 0.029 | 0.00 |
| chips | 9938 | up_hivol | short | 1 ⚠ | 1 | -0.010 | 1.00 |
| None | 2618 | down_hivol | short | 1 ⚠ | 1 | -0.070 | 1.00 |
| technical | 2330 | up_lovol | short | 1 ⚠ | 1 | 0.057 | 0.00 |
| None | 2646 | up_hivol | long | 1 ⚠ | 1 | 0.015 | 1.00 |
| None | 2646 | up_hivol | short | 1 ⚠ | 1 | 0.015 | 0.00 |
| technical | 2345 | up_lovol | long | 1 ⚠ | 1 | 0.029 | 1.00 |
| None | 3312 | down_lovol | long | 1 ⚠ | 1 | -0.367 | 0.00 |
| technical | 2363 | down_lovol | long | 1 ⚠ | 1 | -0.243 | 0.00 |
| technical | 2363 | down_lovol | short | 1 ⚠ | 1 | -0.243 | 1.00 |
| technical | 2367 | down_lovol | long | 1 ⚠ | 1 | -0.082 | 0.00 |
| technical | 2369 | down_lovol | long | 1 ⚠ | 1 | -0.134 | 0.00 |
| technical | 2383 | down_hivol | short | 1 ⚠ | 1 | 0.269 | 0.00 |
| technical | 2402 | down_hivol | short | 1 ⚠ | 1 | 0.111 | 0.00 |
| technical | 2408 | down_hivol | long | 1 ⚠ | 1 | -0.016 | 0.00 |
| technical | 2408 | up_hivol | long | 1 ⚠ | 1 | 0.424 | 1.00 |
| technical | 2412 | up_hivol | long | 1 ⚠ | 1 | 0.019 | 1.00 |
| chips | 0055 | up_hivol | short | 1 ⚠ | 1 | 0.075 | 0.00 |
| technical | 2449 | down_lovol | long | 1 ⚠ | 1 | 0.169 | 1.00 |
| technical | 2449 | down_lovol | short | 1 ⚠ | 1 | 0.169 | 0.00 |
| technical | 2449 | up_hivol | short | 1 ⚠ | 1 | 0.114 | 0.00 |
| None | 6442 | down_lovol | long | 1 ⚠ | 1 | 0.041 | 1.00 |
| technical | 2481 | up_lovol | long | 1 ⚠ | 1 | -0.017 | 0.00 |
| chips | 9933 | up_lovol | long | 1 ⚠ | 1 | 0.036 | 1.00 |
| technical | 2603 | down_hivol | short | 1 ⚠ | 1 | -0.017 | 1.00 |
| technical | 2609 | down_hivol | short | 1 ⚠ | 1 | -0.140 | 1.00 |
| chips | 8358 | down_lovol | short | 1 ⚠ | 1 | 0.086 | 0.00 |
| technical | 2609 | down_lovol | short | 1 ⚠ | 1 | -0.027 | 1.00 |
| technical | 2609 | up_hivol | long | 1 ⚠ | 1 | -0.132 | 0.00 |
| chips | 8046 | down_lovol | long | 1 ⚠ | 1 | -0.234 | 0.00 |
| chips | 6770 | up_hivol | long | 1 ⚠ | 1 | 0.456 | 1.00 |
| technical | 2745 | down_hivol | long | 1 ⚠ | 1 | -0.157 | 0.00 |
| None | 6664 | up_hivol | long | 1 ⚠ | 1 | 0.041 | 1.00 |
| technical | 2891 | up_hivol | long | 1 ⚠ | 1 | 0.063 | 1.00 |
| technical | 3014 | up_lovol | long | 1 ⚠ | 1 | -0.039 | 0.00 |
| chips | 2027 | up_hivol | short | 1 ⚠ | 1 | -0.017 | 1.00 |
| None | 6789 | up_hivol | long | 1 ⚠ | 1 | -0.188 | 0.00 |
| technical | 3055 | down_hivol | short | 1 ⚠ | 1 | -0.021 | 1.00 |
| technical | 3189 | down_lovol | long | 1 ⚠ | 1 | -0.199 | 0.00 |
| None | 8028 | up_hivol | long | 1 ⚠ | 1 | 0.299 | 1.00 |
| technical | 3264 | up_hivol | short | 1 ⚠ | 1 | 0.106 | 0.00 |
| technical | 3293 | down_lovol | long | 1 ⚠ | 1 | 0.000 | 0.00 |
| None | 9904 | up_hivol | long | 1 ⚠ | 1 | -0.011 | 0.00 |
| chips | 6757 | down_hivol | long | 1 ⚠ | 1 | -0.036 | 0.00 |
| chips | 6139 | down_lovol | long | 1 ⚠ | 1 | -0.179 | 0.00 |
| technical | 3293 | up_lovol | short | 1 ⚠ | 1 | -0.103 | 1.00 |
| technical | 3479 | up_hivol | short | 1 ⚠ | 1 | 0.082 | 0.00 |
| chips | 5386 | up_hivol | long | 1 ⚠ | 1 | -0.301 | 0.00 |
| technical | 3481 | down_lovol | short | 1 ⚠ | 1 | 0.046 | 0.00 |
| technical | 3481 | up_hivol | long | 1 ⚠ | 1 | -0.293 | 0.00 |
| technical | 3481 | up_hivol | short | 1 ⚠ | 1 | -0.293 | 1.00 |
| technical | 3706 | up_lovol | long | 1 ⚠ | 1 | 0.069 | 1.00 |
| technical | 3709 | down_hivol | long | 1 ⚠ | 1 | 0.060 | 1.00 |
| technical | 3715 | down_hivol | long | 1 ⚠ | 1 | 0.451 | 1.00 |
| chips | 3481 | up_hivol | short | 1 ⚠ | 1 | -0.293 | 1.00 |
| None | 9933 | down_hivol | long | 1 ⚠ | 1 | -0.064 | 0.00 |
| technical | 5269 | up_hivol | long | 1 ⚠ | 1 | 0.023 | 1.00 |
| technical | 5274 | up_lovol | long | 1 ⚠ | 1 | 0.121 | 1.00 |
| technical | 5347 | down_hivol | short | 1 ⚠ | 1 | 0.062 | 0.00 |
| technical | 5490 | up_lovol | long | 1 ⚠ | 1 | -0.105 | 0.00 |
| chips | 3481 | up_hivol | long | 1 ⚠ | 1 | -0.293 | 0.00 |
| technical | 6187 | down_hivol | long | 1 ⚠ | 1 | -0.127 | 0.00 |
| technical | 6282 | up_lovol | long | 1 ⚠ | 1 | -0.080 | 0.00 |
| chips | 3481 | down_lovol | long | 1 ⚠ | 1 | 0.046 | 1.00 |
| technical | 6525 | up_lovol | long | 1 ⚠ | 1 | 0.033 | 1.00 |
| technical | 6525 | up_lovol | short | 1 ⚠ | 1 | 0.033 | 0.00 |
| technical | 6664 | up_hivol | long | 1 ⚠ | 1 | -0.043 | 0.00 |
| chips | 1326 | up_lovol | short | 1 ⚠ | 1 | -0.047 | 1.00 |
| chips | 1301 | up_hivol | long | 1 ⚠ | 1 | -0.123 | 0.00 |
| technical | 6919 | up_lovol | short | 1 ⚠ | 1 | -0.227 | 1.00 |
| technical | 8028 | up_hivol | short | 1 ⚠ | 1 | 0.299 | 0.00 |
| technical | 8104 | down_lovol | short | 1 ⚠ | 1 | -0.140 | 1.00 |
| chips | 3312 | down_lovol | long | 1 ⚠ | 1 | -0.367 | 0.00 |
| technical | 8422 | up_lovol | long | 1 ⚠ | 1 | -0.212 | 0.00 |
| technical | 8422 | up_lovol | short | 1 ⚠ | 1 | -0.212 | 1.00 |
| technical | 8942 | up_hivol | long | 1 ⚠ | 1 | 0.068 | 1.00 |
| technical | 9904 | up_hivol | long | 1 ⚠ | 1 | -0.011 | 0.00 |
| technical | 9908 | up_lovol | long | 1 ⚠ | 1 | 0.013 | 1.00 |
| chips | 3293 | up_hivol | short | 1 ⚠ | 1 | 0.039 | 0.00 |
| fundamental | 1229 | down_hivol | long | 1 ⚠ | 1 | 0.015 | 1.00 |
| chips | 3293 | up_hivol | long | 1 ⚠ | 1 | 0.039 | 1.00 |
| fundamental | 1301 | down_lovol | long | 1 ⚠ | 1 | 0.009 | 1.00 |
| fundamental | 1301 | down_lovol | short | 1 ⚠ | 1 | 0.009 | 0.00 |
| fundamental | 1303 | down_hivol | long | 1 ⚠ | 1 | 0.124 | 1.00 |
| fundamental | 1342 | up_lovol | long | 1 ⚠ | 1 | -0.074 | 0.00 |
| fundamental | 1434 | up_hivol | long | 1 ⚠ | 1 | -0.095 | 0.00 |
| fundamental | 1702 | down_hivol | long | 1 ⚠ | 1 | 0.072 | 1.00 |
| chips | 3189 | down_lovol | short | 1 ⚠ | 1 | -0.199 | 1.00 |
| fundamental | 1786 | up_lovol | long | 1 ⚠ | 1 | -0.135 | 0.00 |
| fundamental | 2002 | up_lovol | long | 1 ⚠ | 1 | 0.010 | 1.00 |
| chips | 3002 | down_lovol | short | 1 ⚠ | 1 | -0.051 | 1.00 |
| fundamental | 2303 | down_hivol | long | 1 ⚠ | 1 | 0.077 | 1.00 |
| fundamental | 1227 | down_hivol | long | 1 ⚠ | 1 | -0.023 | 0.00 |
| fundamental | 1225 | down_hivol | long | 1 ⚠ | 1 | -0.456 | 0.00 |
| fundamental | 2317 | down_hivol | long | 1 ⚠ | 1 | 0.054 | 1.00 |
| chips | 2891 | up_hivol | long | 1 ⚠ | 1 | -0.009 | 0.00 |
| chips | 2888 | up_hivol | long | 1 ⚠ | 1 | -0.054 | 0.00 |
| fundamental | 2317 | up_hivol | long | 1 ⚠ | 1 | -0.124 | 0.00 |
| fundamental | 1218 | down_hivol | long | 1 ⚠ | 1 | 0.000 | 0.00 |
| fundamental | 2330 | down_hivol | short | 1 ⚠ | 1 | 0.085 | 0.00 |
| fundamental | 1216 | down_hivol | long | 1 ⚠ | 1 | 0.009 | 1.00 |
| fundamental | 2330 | down_lovol | short | 1 ⚠ | 1 | 0.044 | 0.00 |
| fundamental | 1215 | down_hivol | long | 1 ⚠ | 1 | 0.038 | 1.00 |
| fundamental | 2330 | up_hivol | short | 1 ⚠ | 1 | 0.027 | 0.00 |
| fundamental | 1210 | down_hivol | long | 1 ⚠ | 1 | -0.010 | 0.00 |
| fundamental | 00919 | up_hivol | long | 1 ⚠ | 1 | -0.008 | 0.00 |
| fundamental | 2344 | up_hivol | long | 1 ⚠ | 1 | 0.288 | 1.00 |
| fundamental | 2344 | up_hivol | short | 1 ⚠ | 1 | 0.288 | 0.00 |
| fundamental | 2344 | up_lovol | short | 1 ⚠ | 1 | 0.215 | 0.00 |
| fundamental | 2345 | up_lovol | long | 1 ⚠ | 1 | 0.029 | 1.00 |
| fundamental | 2357 | down_hivol | long | 1 ⚠ | 1 | 0.061 | 1.00 |
| fundamental | 2363 | down_lovol | long | 1 ⚠ | 1 | -0.243 | 0.00 |
| fundamental | 2395 | up_hivol | long | 1 ⚠ | 1 | 0.253 | 1.00 |
| fundamental | 00919 | down_hivol | long | 1 ⚠ | 1 | -0.008 | 0.00 |
| fundamental | 00713 | down_hivol | long | 1 ⚠ | 1 | 0.005 | 1.00 |
| chips | 2615 | down_hivol | long | 1 ⚠ | 1 | 0.056 | 1.00 |
| chips | 2603 | down_lovol | short | 1 ⚠ | 1 | 0.013 | 0.00 |
| fundamental | 2439 | up_hivol | long | 1 ⚠ | 1 | 0.031 | 1.00 |
| fundamental | 2451 | up_hivol | long | 1 ⚠ | 1 | 0.228 | 1.00 |
| fundamental | 2454 | down_hivol | short | 1 ⚠ | 1 | 0.195 | 0.00 |
| fundamental | 2471 | down_lovol | long | 1 ⚠ | 1 | -0.055 | 0.00 |
| fundamental | 2474 | down_hivol | long | 1 ⚠ | 1 | -0.016 | 0.00 |
| fundamental | 00679B | up_lovol | long | 1 ⚠ | 1 | 0.020 | 1.00 |
| fundamental | 2495 | up_hivol | short | 1 ⚠ | 1 | 0.248 | 0.00 |
| fundamental | 2505 | up_lovol | long | 1 ⚠ | 1 | -0.099 | 0.00 |
| fundamental | 2542 | down_hivol | long | 1 ⚠ | 1 | 0.049 | 1.00 |
| fundamental | 2543 | up_hivol | long | 1 ⚠ | 1 | -0.194 | 0.00 |
| fundamental | 2597 | up_hivol | short | 1 ⚠ | 1 | 0.132 | 0.00 |
| fundamental | 2603 | down_lovol | long | 1 ⚠ | 1 | -0.055 | 0.00 |
| fundamental | 2609 | down_lovol | short | 1 ⚠ | 1 | -0.027 | 1.00 |
| None | 0050 | down_hivol | long | 1 ⚠ | 1 | 0.106 | 1.00 |
| chips | 2543 | up_hivol | long | 1 ⚠ | 1 | -0.215 | 0.00 |
| fundamental | 2646 | up_hivol | short | 1 ⚠ | 1 | 0.015 | 0.00 |
| fundamental | 2834 | down_lovol | long | 1 ⚠ | 1 | -0.006 | 0.00 |
| None | 0050 | up_hivol | short | 1 ⚠ | 1 | 0.085 | 0.00 |
| fundamental | 2887 | down_hivol | short | 1 ⚠ | 1 | -0.052 | 1.00 |

**同期基準（所有 4 碼個股 × 日，做多 20 日）**

| regime | n | ret20 | pct_up |
|---|---|---|---|
| down_hivol | 69661 | 0.0353 | 0.59 |
| down_lovol | 50650 | -0.0307 | 0.37 |
| up_hivol | 185924 | 0.0113 | 0.45 |
| up_lovol | 96624 | 0.0062 | 0.43 |