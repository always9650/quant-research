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

**regime × direction**（n ≥ 20 才可讀，其餘僅供追蹤；events = distinct (symbol, 日期)，同一事件下的主張共用同一個 ret20，events 才是獨立樣本數）

| regime | direction | n | events | ret20 | hit |
|---|---|---|---|---|---|
| up_hivol | long | 189 | 74 | 0.094 | 0.71 |
| down_lovol | long | 94 | 37 | -0.016 | 0.39 |
| down_lovol | short | 86 | 27 | -0.001 | 0.44 |
| up_hivol | short | 78 | 33 | 0.044 | 0.19 |
| up_lovol | long | 60 | 22 | 0.017 | 0.87 |
| down_hivol | long | 54 | 26 | 0.088 | 0.81 |
| up_lovol | short | 35 | 17 | 0.018 | 0.17 |
| down_hivol | short | 32 | 9 | 0.129 | 0.00 |

**basis × regime × direction**（n ≥ 20 才可讀，其餘僅供追蹤；events = distinct (symbol, 日期)，同一事件下的主張共用同一個 ret20，events 才是獨立樣本數）

| basis | regime | direction | n | events | ret20 | hit |
|---|---|---|---|---|---|---|
| other | up_hivol | long | 86 | 40 | 0.040 | 0.59 |
| technical | up_hivol | short | 37 | 15 | 0.030 | 0.24 |
| other | up_lovol | long | 36 | 14 | 0.010 | 0.89 |
| technical | up_hivol | long | 34 | 22 | 0.097 | 0.76 |
| technical | down_lovol | short | 33 | 16 | -0.005 | 0.48 |
| technical | down_lovol | long | 31 | 19 | -0.015 | 0.39 |
| None | up_hivol | long | 29 | 8 | 0.132 | 0.97 |
| technical | down_hivol | long | 28 | 14 | 0.106 | 0.86 |
| technical | down_hivol | short | 22 | 7 | 0.128 | 0.00 |
| fundamental | up_hivol | long | 21 | 15 | 0.129 | 0.76 |
| fundamental | down_lovol | long | 19 ⚠ | 12 | -0.030 | 0.37 |
| technical | up_lovol | short | 19 ⚠ | 6 | 0.019 | 0.11 |
| other | down_lovol | long | 18 ⚠ | 13 | -0.001 | 0.56 |
| None | down_lovol | short | 18 ⚠ | 5 | 0.009 | 0.50 |
| other | up_hivol | short | 17 ⚠ | 13 | 0.046 | 0.18 |
| chips | up_hivol | long | 13 ⚠ | 10 | 0.233 | 0.62 |
| chips | up_hivol | short | 13 ⚠ | 8 | 0.027 | 0.15 |
| technical | up_lovol | long | 12 ⚠ | 7 | -0.013 | 0.75 |
| event | down_lovol | short | 11 ⚠ | 7 | -0.010 | 0.36 |
| fundamental | up_lovol | long | 11 ⚠ | 7 | 0.071 | 1.00 |
| chips | down_lovol | short | 11 ⚠ | 8 | 0.017 | 0.36 |
| None | down_lovol | long | 11 ⚠ | 5 | -0.036 | 0.09 |
| fundamental | up_hivol | short | 10 ⚠ | 8 | 0.112 | 0.10 |
| fundamental | down_hivol | long | 10 ⚠ | 10 | 0.093 | 0.90 |
| event | down_lovol | long | 8 ⚠ | 8 | 0.019 | 0.50 |
| event | down_hivol | long | 7 ⚠ | 7 | 0.023 | 0.57 |
| other | up_lovol | short | 7 ⚠ | 6 | -0.020 | 0.29 |
| event | up_hivol | long | 6 ⚠ | 5 | 0.242 | 0.83 |
| chips | down_lovol | long | 6 ⚠ | 6 | -0.023 | 0.50 |
| other | down_lovol | short | 6 ⚠ | 6 | -0.046 | 0.67 |
| fundamental | down_lovol | short | 6 ⚠ | 4 | 0.012 | 0.17 |
| event | up_lovol | short | 5 ⚠ | 5 | 0.061 | 0.20 |
| chips | down_hivol | long | 5 ⚠ | 5 | 0.111 | 0.80 |
| fundamental | down_hivol | short | 4 ⚠ | 3 | 0.192 | 0.00 |
| other | down_hivol | long | 4 ⚠ | 4 | 0.038 | 0.75 |
| fundamental | up_lovol | short | 4 ⚠ | 3 | 0.026 | 0.25 |
| other | down_hivol | short | 3 ⚠ | 1 | 0.085 | 0.00 |
| event | down_hivol | short | 3 ⚠ | 2 | 0.102 | 0.00 |
| None | up_lovol | long | 1 ⚠ | 1 | -0.015 | 0.00 |
| event | up_hivol | short | 1 ⚠ | 1 | 0.100 | 0.00 |
| news | down_lovol | short | 1 ⚠ | 1 | 0.086 | 0.00 |
| news | down_lovol | long | 1 ⚠ | 1 | -0.056 | 0.00 |

**basis × symbol × regime × direction**（n ≥ 20 才可讀，其餘僅供追蹤；events = distinct (symbol, 日期)，同一事件下的主張共用同一個 ret20，events 才是獨立樣本數）

| basis | symbol | regime | direction | n | events | ret20 | hit |
|---|---|---|---|---|---|---|---|
| other | 0050 | up_hivol | long | 29 | 9 | -0.003 | 0.48 |
| technical | TAIEX | up_hivol | short | 18 ⚠ | 6 | 0.051 | 0.00 |
| other | 2330 | up_lovol | long | 16 ⚠ | 2 | 0.022 | 1.00 |
| None | TAIEX | down_lovol | short | 15 ⚠ | 2 | 0.031 | 0.40 |
| technical | TAIEX | up_lovol | short | 15 ⚠ | 2 | 0.036 | 0.00 |
| other | 00631L | up_hivol | long | 14 ⚠ | 4 | 0.065 | 0.71 |
| technical | TAIEX | down_lovol | short | 13 ⚠ | 5 | -0.050 | 0.69 |
| technical | TAIEX | up_hivol | long | 10 ⚠ | 5 | 0.090 | 1.00 |
| technical | TAIEX | down_hivol | short | 10 ⚠ | 2 | 0.089 | 0.00 |
| None | 0050 | up_hivol | long | 9 ⚠ | 1 | 0.076 | 1.00 |
| technical | 2330 | down_lovol | long | 8 ⚠ | 5 | 0.007 | 0.50 |
| None | 2330 | down_lovol | long | 8 ⚠ | 2 | -0.096 | 0.00 |
| technical | 2330 | down_hivol | long | 8 ⚠ | 1 | 0.085 | 1.00 |
| other | 0056 | up_hivol | long | 7 ⚠ | 2 | 0.164 | 0.86 |
| None | TAIEX | up_hivol | long | 7 ⚠ | 2 | 0.102 | 1.00 |
| technical | 2609 | up_hivol | short | 7 ⚠ | 1 | -0.132 | 1.00 |
| chips | TAIEX | up_hivol | short | 7 ⚠ | 2 | 0.035 | 0.00 |
| other | 2330 | up_hivol | long | 7 ⚠ | 3 | 0.054 | 0.57 |
| fundamental | 2330 | down_lovol | long | 7 ⚠ | 4 | -0.038 | 0.29 |
| event | 2330 | down_lovol | short | 6 ⚠ | 4 | -0.013 | 0.50 |
| technical | TAIEX | down_lovol | long | 6 ⚠ | 2 | -0.089 | 0.00 |
| other | 0050 | up_lovol | long | 6 ⚠ | 3 | 0.037 | 1.00 |
| technical | TAIEX | up_lovol | long | 6 ⚠ | 2 | 0.046 | 1.00 |
| technical | 00631L | up_hivol | long | 6 ⚠ | 4 | 0.126 | 0.83 |
| other | TAIEX | up_lovol | long | 6 ⚠ | 3 | 0.042 | 1.00 |
| technical | 2027 | up_hivol | long | 5 ⚠ | 2 | -0.017 | 0.00 |
| technical | 2330 | down_lovol | short | 5 ⚠ | 3 | 0.024 | 0.20 |
| None | 2330 | up_hivol | long | 5 ⚠ | 1 | 0.002 | 1.00 |
| other | TAIEX | up_hivol | long | 5 ⚠ | 4 | 0.022 | 0.80 |
| other | 3293 | up_hivol | long | 5 ⚠ | 1 | 0.039 | 1.00 |
| event | TAIEX | down_lovol | short | 4 ⚠ | 2 | -0.010 | 0.25 |
| technical | 2317 | down_hivol | short | 4 ⚠ | 1 | 0.298 | 0.00 |
| technical | 2317 | down_hivol | long | 4 ⚠ | 1 | 0.298 | 1.00 |
| technical | 2316 | down_lovol | short | 4 ⚠ | 2 | 0.054 | 0.75 |
| other | 0050 | up_lovol | short | 4 ⚠ | 3 | 0.022 | 0.00 |
| technical | 8358 | down_lovol | short | 4 ⚠ | 1 | 0.086 | 0.00 |
| other | TAIEX | up_hivol | short | 4 ⚠ | 3 | 0.054 | 0.00 |
| fundamental | 2330 | up_lovol | long | 4 ⚠ | 2 | 0.036 | 1.00 |
| None | 00631L | up_hivol | long | 4 ⚠ | 2 | 0.070 | 0.75 |
| technical | 2330 | down_hivol | short | 4 ⚠ | 1 | 0.085 | 0.00 |
| chips | TAIEX | down_lovol | short | 4 ⚠ | 2 | 0.053 | 0.25 |
| fundamental | 4532 | down_lovol | short | 3 ⚠ | 1 | 0.015 | 0.00 |
| fundamental | 2330 | up_hivol | long | 3 ⚠ | 2 | 0.083 | 1.00 |
| None | 2303 | up_hivol | long | 3 ⚠ | 1 | 0.611 | 1.00 |
| fundamental | 4763 | down_lovol | long | 3 ⚠ | 1 | -0.109 | 0.00 |
| technical | 2542 | down_hivol | long | 3 ⚠ | 1 | 0.049 | 1.00 |
| other | 6919 | up_lovol | long | 3 ⚠ | 1 | -0.227 | 0.00 |
| other | 6208 | down_lovol | long | 3 ⚠ | 1 | -0.054 | 0.00 |
| other | 4763 | down_lovol | long | 3 ⚠ | 1 | -0.109 | 0.00 |
| other | 3293 | up_hivol | short | 3 ⚠ | 1 | 0.039 | 0.00 |
| technical | 2609 | down_lovol | long | 3 ⚠ | 1 | -0.029 | 0.00 |
| technical | 3293 | up_hivol | short | 3 ⚠ | 1 | 0.039 | 0.00 |
| technical | 3481 | down_lovol | long | 3 ⚠ | 2 | 0.080 | 1.00 |
| other | 0050 | up_hivol | short | 3 ⚠ | 3 | 0.032 | 0.33 |
| fundamental | 2330 | up_lovol | short | 3 ⚠ | 2 | 0.029 | 0.33 |
| fundamental | 2408 | up_hivol | long | 3 ⚠ | 1 | 0.424 | 1.00 |
| other | 2330 | down_hivol | short | 3 ⚠ | 1 | 0.085 | 0.00 |
| technical | 00631L | up_hivol | short | 3 ⚠ | 1 | 0.100 | 0.00 |
| technical | 4763 | down_lovol | long | 3 ⚠ | 1 | -0.109 | 0.00 |
| chips | 2303 | up_hivol | long | 3 ⚠ | 1 | 0.611 | 1.00 |
| fundamental | 3293 | up_hivol | short | 2 ⚠ | 1 | 0.039 | 0.00 |
| chips | 00919 | up_hivol | long | 2 ⚠ | 1 | -0.008 | 0.00 |
| chips | 2316 | down_hivol | long | 2 ⚠ | 2 | 0.216 | 1.00 |
| chips | 2330 | down_lovol | short | 2 ⚠ | 1 | 0.115 | 0.00 |
| chips | TAIEX | down_lovol | long | 2 ⚠ | 2 | -0.003 | 0.50 |
| event | 0050 | up_lovol | short | 2 ⚠ | 2 | -0.006 | 0.50 |
| event | 2330 | down_lovol | long | 2 ⚠ | 2 | -0.004 | 0.50 |
| event | 2408 | up_hivol | long | 2 ⚠ | 1 | 0.424 | 1.00 |
| event | TAIEX | down_hivol | short | 2 ⚠ | 1 | 0.091 | 0.00 |
| event | TAIEX | down_lovol | long | 2 ⚠ | 2 | -0.049 | 0.00 |
| event | TAIEX | up_hivol | long | 2 ⚠ | 2 | 0.165 | 1.00 |
| fundamental | 0050 | up_lovol | long | 2 ⚠ | 1 | 0.018 | 1.00 |
| fundamental | 00685L | down_lovol | long | 2 ⚠ | 1 | 0.108 | 1.00 |
| fundamental | 2317 | down_hivol | short | 2 ⚠ | 1 | 0.298 | 0.00 |
| fundamental | 2330 | down_hivol | long | 2 ⚠ | 2 | 0.090 | 1.00 |
| fundamental | 2412 | up_hivol | long | 2 ⚠ | 1 | 0.019 | 1.00 |
| fundamental | 2412 | up_lovol | long | 2 ⚠ | 1 | 0.008 | 1.00 |
| fundamental | 2609 | up_hivol | long | 2 ⚠ | 1 | -0.132 | 0.00 |
| fundamental | 3037 | up_hivol | short | 2 ⚠ | 1 | 0.166 | 0.00 |
| fundamental | 8028 | up_hivol | long | 2 ⚠ | 1 | 0.299 | 1.00 |
| fundamental | TAIEX | down_lovol | long | 2 ⚠ | 1 | -0.070 | 0.00 |
| other | 0050 | down_lovol | long | 2 ⚠ | 1 | 0.062 | 1.00 |
| other | 00940 | up_hivol | long | 2 ⚠ | 2 | 0.033 | 0.50 |
| other | 2408 | up_hivol | long | 2 ⚠ | 1 | 0.424 | 1.00 |
| other | 2412 | up_hivol | short | 2 ⚠ | 1 | 0.019 | 0.00 |
| other | 2603 | up_hivol | long | 2 ⚠ | 1 | -0.017 | 0.00 |
| technical | 1303 | down_hivol | long | 2 ⚠ | 1 | 0.124 | 1.00 |
| technical | 2330 | up_hivol | long | 2 ⚠ | 2 | 0.130 | 1.00 |
| technical | 2344 | up_hivol | long | 2 ⚠ | 1 | 0.288 | 1.00 |
| technical | 2474 | down_hivol | long | 2 ⚠ | 1 | -0.016 | 0.00 |
| technical | 2615 | down_hivol | short | 2 ⚠ | 1 | 0.056 | 0.00 |
| technical | 3037 | up_hivol | long | 2 ⚠ | 1 | 0.166 | 1.00 |
| technical | 3189 | down_lovol | short | 2 ⚠ | 1 | -0.199 | 1.00 |
| technical | 3293 | down_lovol | short | 2 ⚠ | 1 | 0.000 | 0.00 |
| technical | 6919 | up_lovol | long | 2 ⚠ | 1 | -0.227 | 0.00 |
| None | TAIEX | down_lovol | long | 2 ⚠ | 2 | -0.078 | 0.00 |
| fundamental | 2609 | down_lovol | short | 1 ⚠ | 1 | -0.027 | 1.00 |
| chips | 2474 | down_hivol | long | 1 ⚠ | 1 | -0.016 | 0.00 |
| fundamental | 2891 | up_hivol | short | 1 ⚠ | 1 | -0.009 | 1.00 |
| fundamental | 3006 | up_lovol | long | 1 ⚠ | 1 | 0.544 | 1.00 |
| chips | 2408 | up_hivol | long | 1 ⚠ | 1 | 0.424 | 1.00 |
| fundamental | 3189 | down_lovol | long | 1 ⚠ | 1 | -0.199 | 0.00 |
| fundamental | 3293 | up_hivol | long | 1 ⚠ | 1 | 0.039 | 1.00 |
| chips | 0055 | up_hivol | short | 1 ⚠ | 1 | 0.075 | 0.00 |
| fundamental | 3709 | down_hivol | long | 1 ⚠ | 1 | 0.060 | 1.00 |
| fundamental | 3715 | down_hivol | long | 1 ⚠ | 1 | 0.451 | 1.00 |
| fundamental | 4532 | down_lovol | long | 1 ⚠ | 1 | 0.015 | 1.00 |
| fundamental | 0053 | up_hivol | short | 1 ⚠ | 1 | 0.004 | 0.00 |
| fundamental | 0052 | up_hivol | short | 1 ⚠ | 1 | 0.198 | 0.00 |
| fundamental | 6525 | up_lovol | long | 1 ⚠ | 1 | 0.033 | 1.00 |
| fundamental | 6757 | down_hivol | long | 1 ⚠ | 1 | 0.003 | 1.00 |
| chips | 2344 | up_hivol | long | 1 ⚠ | 1 | 0.636 | 1.00 |
| chips | 2330 | up_hivol | long | 1 ⚠ | 1 | -0.071 | 0.00 |
| fundamental | TAIEX | up_hivol | long | 1 ⚠ | 1 | 0.141 | 1.00 |
| fundamental | TAIEX | up_hivol | short | 1 ⚠ | 1 | 0.039 | 0.00 |
| news | 8358 | down_lovol | short | 1 ⚠ | 1 | 0.086 | 0.00 |
| news | TAIEX | down_lovol | long | 1 ⚠ | 1 | -0.056 | 0.00 |
| other | 0050 | down_hivol | long | 1 ⚠ | 1 | 0.086 | 1.00 |
| chips | 2330 | down_hivol | long | 1 ⚠ | 1 | 0.085 | 1.00 |
| fundamental | 0052 | up_hivol | long | 1 ⚠ | 1 | 0.198 | 1.00 |
| fundamental | 0050 | up_lovol | short | 1 ⚠ | 1 | 0.018 | 0.00 |
| fundamental | 0050 | up_hivol | long | 1 ⚠ | 1 | 0.107 | 1.00 |
| fundamental | 0050 | down_hivol | short | 1 ⚠ | 1 | 0.086 | 0.00 |
| other | 0052 | down_lovol | long | 1 ⚠ | 1 | 0.072 | 1.00 |
| other | 0052 | up_hivol | long | 1 ⚠ | 1 | -0.106 | 0.00 |
| event | TAIEX | up_lovol | short | 1 ⚠ | 1 | 0.018 | 0.00 |
| other | 006208 | up_hivol | long | 1 ⚠ | 1 | -0.156 | 0.00 |
| other | 006208 | up_lovol | long | 1 ⚠ | 1 | 0.034 | 1.00 |
| event | 6757 | down_hivol | long | 1 ⚠ | 1 | 0.003 | 1.00 |
| other | 00631L | up_hivol | short | 1 ⚠ | 1 | 0.158 | 0.00 |
| other | 00632R | up_lovol | short | 1 ⚠ | 1 | -0.021 | 1.00 |
| other | 00675L | down_lovol | long | 1 ⚠ | 1 | 0.108 | 1.00 |
| other | 00679B | up_hivol | long | 1 ⚠ | 1 | 0.015 | 1.00 |
| other | 00680L | up_hivol | long | 1 ⚠ | 1 | 0.007 | 1.00 |
| other | 00685L | down_lovol | long | 1 ⚠ | 1 | 0.108 | 1.00 |
| other | 00713 | up_hivol | long | 1 ⚠ | 1 | -0.044 | 0.00 |
| other | 00713 | up_lovol | long | 1 ⚠ | 1 | 0.016 | 1.00 |
| other | 00878 | down_lovol | short | 1 ⚠ | 1 | -0.017 | 1.00 |
| other | 00904 | down_lovol | long | 1 ⚠ | 1 | 0.082 | 1.00 |
| other | 00918 | up_hivol | long | 1 ⚠ | 1 | -0.058 | 0.00 |
| other | 00919 | down_hivol | long | 1 ⚠ | 1 | -0.010 | 0.00 |
| other | 00919 | up_hivol | short | 1 ⚠ | 1 | -0.008 | 1.00 |
| other | 00940 | down_lovol | long | 1 ⚠ | 1 | 0.015 | 1.00 |
| chips | 2317 | down_lovol | long | 1 ⚠ | 1 | 0.164 | 1.00 |
| other | 2027 | up_hivol | long | 1 ⚠ | 1 | -0.017 | 0.00 |
| other | 2308 | up_hivol | long | 1 ⚠ | 1 | 0.207 | 1.00 |
| other | 2316 | down_lovol | long | 1 ⚠ | 1 | -0.106 | 0.00 |
| other | 2316 | down_lovol | short | 1 ⚠ | 1 | -0.106 | 1.00 |
| other | 2317 | up_hivol | long | 1 ⚠ | 1 | -0.016 | 0.00 |
| event | 6187 | down_hivol | long | 1 ⚠ | 1 | -0.127 | 0.00 |
| other | 2330 | down_lovol | long | 1 ⚠ | 1 | 0.068 | 1.00 |
| event | 4532 | down_lovol | short | 1 ⚠ | 1 | 0.015 | 0.00 |
| event | 4532 | down_lovol | long | 1 ⚠ | 1 | 0.015 | 1.00 |
| other | 2330 | up_lovol | short | 1 ⚠ | 1 | 0.021 | 0.00 |
| other | 2344 | up_lovol | long | 1 ⚠ | 1 | -0.060 | 0.00 |
| chips | 2316 | up_hivol | long | 1 ⚠ | 1 | 0.373 | 1.00 |
| other | 2412 | down_hivol | long | 1 ⚠ | 1 | 0.028 | 1.00 |
| other | 2412 | up_hivol | long | 1 ⚠ | 1 | 0.019 | 1.00 |
| None | 00940 | up_lovol | long | 1 ⚠ | 1 | -0.015 | 0.00 |
| other | 2412 | up_lovol | long | 1 ⚠ | 1 | 0.008 | 1.00 |
| other | 2542 | down_hivol | long | 1 ⚠ | 1 | 0.049 | 1.00 |
| chips | 2316 | down_lovol | short | 1 ⚠ | 1 | -0.106 | 1.00 |
| other | 2609 | up_hivol | long | 1 ⚠ | 1 | 0.000 | 0.00 |
| other | 2609 | up_hivol | short | 1 ⚠ | 1 | -0.132 | 1.00 |
| other | 2881 | down_lovol | long | 1 ⚠ | 1 | 0.043 | 1.00 |
| other | 2891 | down_lovol | long | 1 ⚠ | 1 | 0.055 | 1.00 |
| other | 2891 | up_hivol | long | 1 ⚠ | 1 | -0.009 | 0.00 |
| other | 3037 | down_lovol | short | 1 ⚠ | 1 | -0.169 | 1.00 |
| other | 3264 | up_hivol | short | 1 ⚠ | 1 | 0.106 | 0.00 |
| other | 3265 | up_hivol | short | 1 ⚠ | 1 | 0.197 | 0.00 |
| other | 3293 | down_lovol | short | 1 ⚠ | 1 | 0.000 | 0.00 |
| event | 3709 | down_hivol | long | 1 ⚠ | 1 | 0.060 | 1.00 |
| event | 2646 | down_hivol | long | 1 ⚠ | 1 | 0.012 | 1.00 |
| event | 2618 | down_hivol | long | 1 ⚠ | 1 | -0.030 | 0.00 |
| other | 5530 | up_hivol | long | 1 ⚠ | 1 | 0.064 | 1.00 |
| event | 2610 | down_hivol | long | 1 ⚠ | 1 | -0.041 | 0.00 |
| event | 2609 | down_lovol | long | 1 ⚠ | 1 | -0.029 | 0.00 |
| other | 6919 | up_lovol | short | 1 ⚠ | 1 | -0.227 | 1.00 |
| other | 8150 | up_lovol | long | 1 ⚠ | 1 | 0.239 | 1.00 |
| other | 8358 | down_lovol | short | 1 ⚠ | 1 | 0.086 | 0.00 |
| other | TAIEX | down_lovol | long | 1 ⚠ | 1 | -0.096 | 0.00 |
| other | TAIEX | down_lovol | short | 1 ⚠ | 1 | -0.070 | 1.00 |
| event | 2376 | up_hivol | long | 1 ⚠ | 1 | 0.326 | 1.00 |
| event | 2330 | up_lovol | short | 1 ⚠ | 1 | 0.231 | 0.00 |
| event | 2330 | up_hivol | long | 1 ⚠ | 1 | -0.050 | 0.00 |
| technical | 0050 | down_lovol | long | 1 ⚠ | 1 | 0.062 | 1.00 |
| technical | 0050 | up_hivol | long | 1 ⚠ | 1 | 0.040 | 1.00 |
| technical | 0052 | up_hivol | long | 1 ⚠ | 1 | 0.198 | 1.00 |
| technical | 0056 | up_hivol | short | 1 ⚠ | 1 | 0.193 | 0.00 |
| technical | 006208 | up_lovol | long | 1 ⚠ | 1 | 0.001 | 1.00 |
| technical | 00631L | down_hivol | long | 1 ⚠ | 1 | 0.171 | 1.00 |
| technical | 00631L | down_hivol | short | 1 ⚠ | 1 | 0.171 | 0.00 |
| event | 2317 | down_lovol | long | 1 ⚠ | 1 | 0.164 | 1.00 |
| event | 2204 | up_lovol | short | 1 ⚠ | 1 | 0.070 | 0.00 |
| technical | 00632R | up_lovol | short | 1 ⚠ | 1 | -0.039 | 1.00 |
| technical | 00675L | down_lovol | long | 1 ⚠ | 1 | 0.108 | 1.00 |
| technical | 00713 | down_hivol | long | 1 ⚠ | 1 | 0.004 | 1.00 |
| technical | 1301 | down_lovol | long | 1 ⚠ | 1 | 0.009 | 1.00 |
| None | 2316 | down_lovol | long | 1 ⚠ | 1 | 0.536 | 1.00 |
| event | 2027 | down_hivol | long | 1 ⚠ | 1 | 0.285 | 1.00 |
| technical | 2027 | up_hivol | short | 1 ⚠ | 1 | -0.017 | 1.00 |
| technical | 2303 | down_hivol | long | 1 ⚠ | 1 | 0.077 | 1.00 |
| technical | 2303 | up_lovol | long | 1 ⚠ | 1 | -0.031 | 0.00 |
| technical | 2313 | down_hivol | long | 1 ⚠ | 1 | -0.094 | 0.00 |
| technical | 2316 | down_hivol | long | 1 ⚠ | 1 | 0.093 | 1.00 |
| event | 1303 | down_hivol | short | 1 ⚠ | 1 | 0.124 | 0.00 |
| event | 00675L | down_lovol | long | 1 ⚠ | 1 | 0.108 | 1.00 |
| event | 00631L | up_hivol | short | 1 ⚠ | 1 | 0.100 | 0.00 |
| technical | 2317 | down_lovol | long | 1 ⚠ | 1 | 0.164 | 1.00 |
| technical | 2317 | up_hivol | long | 1 ⚠ | 1 | -0.016 | 0.00 |
| technical | 2317 | up_hivol | short | 1 ⚠ | 1 | -0.016 | 1.00 |
| chips | TAIEX | up_hivol | long | 1 ⚠ | 1 | 0.039 | 1.00 |
| chips | 8358 | down_lovol | short | 1 ⚠ | 1 | 0.086 | 0.00 |
| chips | 8046 | down_lovol | long | 1 ⚠ | 1 | -0.234 | 0.00 |
| chips | 4763 | down_lovol | long | 1 ⚠ | 1 | -0.109 | 0.00 |
| None | 2317 | down_lovol | short | 1 ⚠ | 1 | -0.211 | 1.00 |
| technical | 2330 | up_lovol | long | 1 ⚠ | 1 | 0.021 | 1.00 |
| technical | 2330 | up_lovol | short | 1 ⚠ | 1 | 0.057 | 0.00 |
| chips | 2027 | up_hivol | short | 1 ⚠ | 1 | -0.017 | 1.00 |
| technical | 2369 | down_lovol | long | 1 ⚠ | 1 | -0.134 | 0.00 |
| technical | 2402 | down_hivol | short | 1 ⚠ | 1 | 0.111 | 0.00 |
| technical | 2408 | up_hivol | long | 1 ⚠ | 1 | 0.424 | 1.00 |
| technical | 2412 | up_hivol | long | 1 ⚠ | 1 | 0.019 | 1.00 |
| technical | 2449 | down_lovol | long | 1 ⚠ | 1 | 0.169 | 1.00 |
| technical | 2449 | down_lovol | short | 1 ⚠ | 1 | 0.169 | 0.00 |
| technical | 2449 | up_hivol | short | 1 ⚠ | 1 | 0.114 | 0.00 |
| None | 2330 | down_lovol | short | 1 ⚠ | 1 | -0.052 | 1.00 |
| chips | 3481 | down_lovol | long | 1 ⚠ | 1 | 0.046 | 1.00 |
| chips | 3293 | up_hivol | short | 1 ⚠ | 1 | 0.039 | 0.00 |
| technical | 2609 | down_lovol | short | 1 ⚠ | 1 | -0.027 | 1.00 |
| technical | 2609 | up_hivol | long | 1 ⚠ | 1 | -0.132 | 0.00 |
| chips | 3293 | up_hivol | long | 1 ⚠ | 1 | 0.039 | 1.00 |
| chips | 00929 | up_hivol | short | 1 ⚠ | 1 | 0.016 | 0.00 |
| None | 2615 | down_lovol | short | 1 ⚠ | 1 | -0.040 | 1.00 |
| technical | 3189 | down_lovol | long | 1 ⚠ | 1 | -0.199 | 0.00 |
| None | 8028 | up_hivol | long | 1 ⚠ | 1 | 0.299 | 1.00 |
| technical | 3264 | up_hivol | short | 1 ⚠ | 1 | 0.106 | 0.00 |
| technical | 3293 | down_lovol | long | 1 ⚠ | 1 | 0.000 | 0.00 |
| chips | 00713 | up_hivol | short | 1 ⚠ | 1 | 0.003 | 0.00 |
| chips | 3189 | down_lovol | short | 1 ⚠ | 1 | -0.199 | 1.00 |
| chips | 3002 | down_lovol | short | 1 ⚠ | 1 | -0.051 | 1.00 |
| technical | 3481 | down_lovol | short | 1 ⚠ | 1 | 0.046 | 0.00 |
| technical | 3709 | down_hivol | long | 1 ⚠ | 1 | 0.060 | 1.00 |
| technical | 3715 | down_hivol | long | 1 ⚠ | 1 | 0.451 | 1.00 |
| chips | 2891 | up_hivol | long | 1 ⚠ | 1 | -0.009 | 0.00 |
| technical | 5269 | up_hivol | long | 1 ⚠ | 1 | 0.023 | 1.00 |
| technical | 6187 | down_hivol | long | 1 ⚠ | 1 | -0.127 | 0.00 |
| technical | 6525 | up_lovol | long | 1 ⚠ | 1 | 0.033 | 1.00 |
| technical | 6525 | up_lovol | short | 1 ⚠ | 1 | 0.033 | 0.00 |
| chips | 00919 | up_hivol | short | 1 ⚠ | 1 | -0.008 | 1.00 |
| technical | 6919 | up_lovol | short | 1 ⚠ | 1 | -0.227 | 1.00 |
| technical | 8028 | up_hivol | short | 1 ⚠ | 1 | 0.299 | 0.00 |
| fundamental | 1303 | down_hivol | long | 1 ⚠ | 1 | 0.124 | 1.00 |
| fundamental | 2002 | up_lovol | long | 1 ⚠ | 1 | 0.010 | 1.00 |
| fundamental | 2027 | up_hivol | long | 1 ⚠ | 1 | -0.017 | 0.00 |
| fundamental | 2303 | down_hivol | long | 1 ⚠ | 1 | 0.077 | 1.00 |
| chips | 2615 | down_hivol | long | 1 ⚠ | 1 | 0.056 | 1.00 |
| fundamental | 2317 | down_lovol | long | 1 ⚠ | 1 | 0.164 | 1.00 |
| technical | TAIEX | down_hivol | long | 1 ⚠ | 1 | 0.091 | 1.00 |
| fundamental | 2330 | down_hivol | short | 1 ⚠ | 1 | 0.085 | 0.00 |
| fundamental | 1301 | down_lovol | short | 1 ⚠ | 1 | 0.009 | 0.00 |
| fundamental | 2330 | down_lovol | short | 1 ⚠ | 1 | 0.044 | 0.00 |
| fundamental | 1301 | down_lovol | long | 1 ⚠ | 1 | 0.009 | 1.00 |
| fundamental | 00919 | up_hivol | long | 1 ⚠ | 1 | -0.008 | 0.00 |
| fundamental | 00713 | down_hivol | long | 1 ⚠ | 1 | 0.005 | 1.00 |
| fundamental | 2344 | up_hivol | long | 1 ⚠ | 1 | 0.288 | 1.00 |
| fundamental | 2344 | up_hivol | short | 1 ⚠ | 1 | 0.288 | 0.00 |
| fundamental | 2395 | up_hivol | long | 1 ⚠ | 1 | 0.253 | 1.00 |
| fundamental | 0056 | up_hivol | short | 1 ⚠ | 1 | 0.193 | 0.00 |
| chips | 2603 | down_lovol | short | 1 ⚠ | 1 | 0.013 | 0.00 |
| chips | 2543 | up_hivol | long | 1 ⚠ | 1 | -0.215 | 0.00 |
| fundamental | 2474 | down_hivol | long | 1 ⚠ | 1 | -0.016 | 0.00 |
| fundamental | 2542 | down_hivol | long | 1 ⚠ | 1 | 0.049 | 1.00 |
| fundamental | 2543 | up_hivol | long | 1 ⚠ | 1 | -0.194 | 0.00 |
| fundamental | 2603 | down_lovol | long | 1 ⚠ | 1 | -0.055 | 0.00 |

**同期基準（所有 4 碼個股 × 日，做多 20 日）**

| regime | n | ret20 | pct_up |
|---|---|---|---|
| down_hivol | 69661 | 0.0353 | 0.59 |
| down_lovol | 50650 | -0.0307 | 0.37 |
| up_hivol | 185924 | 0.0113 | 0.45 |
| up_lovol | 96624 | 0.0062 | 0.43 |