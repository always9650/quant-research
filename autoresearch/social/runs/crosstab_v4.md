| run_id | claims | predict | with_ret20 | dup_posts（已在更早批出現，交叉表不計） |
|---|---|---|---|---|
| b0003_sonnet_v4_kept | 40 | 4 | 30 | 0 |
| b0008_sonnet_v4_kept | 76 | 43 | 75 | 0 |
| b0010_sonnet_v4_kept | 25 | 3 | 17 | 0 |
| b0015_sonnet_v4_kept | 32 | 8 | 31 | 0 |
| b0039_sonnet_v4_kept | 47 | 22 | 46 | 0 |

**v4 欄位填寫（kept 後）**

| run_id | stance | predict_with_cond | predict_with_horizon | predict_TAIEX | 進格 predict（有條件、非 TAIEX、有 ret20） |
|---|---|---|---|---|---|
| b0003_sonnet_v4_kept | 7 | 4 | 3 | 1 | 3 |
| b0008_sonnet_v4_kept | 11 | 43 | 14 | 22 | 18 |
| b0010_sonnet_v4_kept | 9 | 3 | 2 | 1 | 2 |
| b0015_sonnet_v4_kept | 13 | 8 | 3 | 0 | 8 |
| b0039_sonnet_v4_kept | 7 | 22 | 8 | 1 | 19 |

**regime × direction**（n ≥ 20 才可讀，其餘僅供追蹤；events = distinct (symbol, 日期)，同一事件下的主張共用同一個 ret20，events 才是獨立樣本數）

| regime | direction | n | events | ret20 | hit |
|---|---|---|---|---|---|
| up_hivol | long | 16 ⚠ | 8 | 0.031 | 0.44 |
| down_lovol | long | 10 ⚠ | 5 | -0.088 | 0.10 |
| down_lovol | short | 8 ⚠ | 5 | 0.017 | 0.50 |
| down_hivol | long | 6 ⚠ | 4 | 0.218 | 0.83 |
| down_hivol | short | 5 ⚠ | 3 | 0.164 | 0.00 |
| up_hivol | short | 5 ⚠ | 3 | 0.015 | 0.60 |

**basis × regime × direction**（n ≥ 20 才可讀，其餘僅供追蹤；events = distinct (symbol, 日期)，同一事件下的主張共用同一個 ret20，events 才是獨立樣本數）

| basis | regime | direction | n | events | ret20 | hit |
|---|---|---|---|---|---|---|
| technical | up_hivol | long | 7 ⚠ | 5 | 0.087 | 0.71 |
| technical | down_lovol | long | 5 ⚠ | 4 | -0.100 | 0.00 |
| technical | down_hivol | long | 5 ⚠ | 4 | 0.202 | 0.80 |
| fundamental | up_hivol | long | 4 ⚠ | 3 | -0.045 | 0.00 |
| chips | up_hivol | long | 4 ⚠ | 4 | -0.008 | 0.25 |
| event | down_lovol | long | 3 ⚠ | 2 | -0.030 | 0.33 |
| fundamental | down_lovol | short | 3 ⚠ | 2 | -0.022 | 0.33 |
| technical | down_hivol | short | 3 ⚠ | 2 | 0.074 | 0.00 |
| fundamental | up_hivol | short | 2 ⚠ | 1 | -0.063 | 1.00 |
| event | down_lovol | short | 2 ⚠ | 2 | -0.019 | 0.50 |
| technical | down_lovol | short | 2 ⚠ | 2 | 0.169 | 0.50 |
| fundamental | down_lovol | long | 2 ⚠ | 2 | -0.148 | 0.00 |
| technical | up_hivol | short | 1 ⚠ | 1 | -0.063 | 1.00 |
| chips | up_hivol | short | 1 ⚠ | 1 | 0.248 | 0.00 |
| event | down_hivol | short | 1 ⚠ | 1 | 0.298 | 0.00 |
| event | up_hivol | long | 1 ⚠ | 1 | 0.101 | 1.00 |
| event | up_hivol | short | 1 ⚠ | 1 | 0.015 | 0.00 |
| fundamental | down_hivol | long | 1 ⚠ | 1 | 0.298 | 1.00 |
| other | down_lovol | short | 1 ⚠ | 1 | -0.096 | 1.00 |
| chips | down_hivol | short | 1 ⚠ | 1 | 0.298 | 0.00 |

**condition_fields × regime × direction**（n ≥ 20 才可讀，其餘僅供追蹤；events = distinct (symbol, 日期)，同一事件下的主張共用同一個 ret20，events 才是獨立樣本數）

| condition_fields | regime | direction | n | events | ret20 | hit |
|---|---|---|---|---|---|---|
| Close+價位 | down_hivol | long | 5 ⚠ | 4 | 0.202 | 0.80 |
| Close+價位 | up_hivol | long | 4 ⚠ | 3 | 0.013 | 0.75 |
| 事件 | down_lovol | short | 3 ⚠ | 2 | -0.007 | 0.33 |
| Close+價位 | down_hivol | short | 3 ⚠ | 2 | 0.074 | 0.00 |
| 事件 | down_lovol | long | 3 ⚠ | 2 | -0.030 | 0.33 |
| MA20 | up_hivol | long | 3 ⚠ | 2 | 0.185 | 0.67 |
| Close+價位 | down_lovol | short | 2 ⚠ | 2 | -0.148 | 1.00 |
| Close+價位 | down_lovol | long | 2 ⚠ | 2 | -0.148 | 0.00 |
| 營收年增 | up_hivol | long | 2 ⚠ | 1 | -0.063 | 0.00 |
| MA20 | up_hivol | short | 1 ⚠ | 1 | -0.063 | 1.00 |
| 事件 | up_hivol | long | 1 ⚠ | 1 | 0.101 | 1.00 |
| 事件 | up_hivol | short | 1 ⚠ | 1 | 0.015 | 0.00 |
| 分點+股價淨值比 | up_hivol | long | 1 ⚠ | 1 | -0.010 | 0.00 |
| 外資買賣超 | up_hivol | long | 1 ⚠ | 1 | -0.043 | 0.00 |
| 外資買賣超+股價淨值比 | up_hivol | long | 1 ⚠ | 1 | -0.011 | 0.00 |
| 外資買賣超+融資餘額 | up_hivol | short | 1 ⚠ | 1 | 0.248 | 0.00 |
| 成交量+漲跌幅 | down_lovol | short | 1 ⚠ | 1 | 0.536 | 0.00 |
| 本益比 | down_lovol | long | 1 ⚠ | 1 | -0.096 | 0.00 |
| 本益比 | up_hivol | long | 1 ⚠ | 1 | -0.043 | 0.00 |
| 殖利率 | up_hivol | long | 1 ⚠ | 1 | -0.010 | 0.00 |
| 營收年增/月增 | down_lovol | long | 1 ⚠ | 1 | -0.199 | 0.00 |
| 營收年增/月增 | down_lovol | short | 1 ⚠ | 1 | 0.015 | 0.00 |
| Close+EPS+事件+價位 | down_hivol | short | 1 ⚠ | 1 | 0.298 | 0.00 |
| 融券餘額 | up_hivol | long | 1 ⚠ | 1 | 0.033 | 1.00 |
| Close+MA240 | down_lovol | long | 1 ⚠ | 1 | -0.099 | 0.00 |
| Close+事件+價位 | down_lovol | long | 1 ⚠ | 1 | -0.052 | 0.00 |
| Close+外資買賣超 | down_hivol | short | 1 ⚠ | 1 | 0.298 | 0.00 |
| Close+成交量 | down_lovol | long | 1 ⚠ | 1 | -0.052 | 0.00 |
| Close+營收年增/月增 | down_lovol | short | 1 ⚠ | 1 | -0.096 | 1.00 |
| Close+股價淨值比 | down_hivol | long | 1 ⚠ | 1 | 0.298 | 1.00 |
| EPS+價位+本益比 | up_hivol | short | 1 ⚠ | 1 | -0.063 | 1.00 |
| EPS+本益比 | up_hivol | short | 1 ⚠ | 1 | -0.063 | 1.00 |

**basis × symbol × regime × direction**（n ≥ 20 才可讀，其餘僅供追蹤；events = distinct (symbol, 日期)，同一事件下的主張共用同一個 ret20，events 才是獨立樣本數）

| basis | symbol | regime | direction | n | events | ret20 | hit |
|---|---|---|---|---|---|---|---|
| technical | 2330 | down_lovol | long | 4 ⚠ | 3 | -0.075 | 0.00 |
| technical | 2615 | down_hivol | short | 2 ⚠ | 1 | 0.056 | 0.00 |
| technical | 2646 | up_hivol | long | 2 ⚠ | 1 | 0.015 | 1.00 |
| fundamental | 2308 | up_hivol | short | 2 ⚠ | 1 | -0.063 | 1.00 |
| technical | 2317 | down_hivol | long | 2 ⚠ | 1 | 0.298 | 1.00 |
| event | 2330 | down_lovol | long | 2 ⚠ | 1 | -0.052 | 0.00 |
| technical | 8028 | up_hivol | long | 2 ⚠ | 1 | 0.299 | 1.00 |
| fundamental | 2308 | up_hivol | long | 2 ⚠ | 1 | -0.063 | 0.00 |
| fundamental | 4532 | down_lovol | short | 2 ⚠ | 1 | 0.015 | 0.00 |
| event | 2905 | up_hivol | long | 1 ⚠ | 1 | 0.101 | 1.00 |
| event | 4532 | down_lovol | long | 1 ⚠ | 1 | 0.015 | 1.00 |
| event | 4532 | down_lovol | short | 1 ⚠ | 1 | 0.015 | 0.00 |
| fundamental | 2317 | down_hivol | long | 1 ⚠ | 1 | 0.298 | 1.00 |
| fundamental | 2330 | down_lovol | long | 1 ⚠ | 1 | -0.096 | 0.00 |
| fundamental | 2330 | down_lovol | short | 1 ⚠ | 1 | -0.096 | 1.00 |
| fundamental | 3189 | down_lovol | long | 1 ⚠ | 1 | -0.199 | 0.00 |
| fundamental | 6664 | up_hivol | long | 1 ⚠ | 1 | -0.043 | 0.00 |
| fundamental | 9938 | up_hivol | long | 1 ⚠ | 1 | -0.010 | 0.00 |
| other | 2330 | down_lovol | short | 1 ⚠ | 1 | -0.096 | 1.00 |
| technical | 2308 | up_hivol | short | 1 ⚠ | 1 | -0.063 | 1.00 |
| technical | 2313 | down_hivol | long | 1 ⚠ | 1 | -0.094 | 0.00 |
| technical | 2316 | down_lovol | short | 1 ⚠ | 1 | 0.536 | 0.00 |
| technical | 2402 | down_hivol | short | 1 ⚠ | 1 | 0.111 | 0.00 |
| technical | 2427 | up_hivol | long | 1 ⚠ | 1 | 0.033 | 1.00 |
| technical | 2615 | down_hivol | long | 1 ⚠ | 1 | 0.056 | 1.00 |
| technical | 3189 | down_lovol | long | 1 ⚠ | 1 | -0.199 | 0.00 |
| technical | 3189 | down_lovol | short | 1 ⚠ | 1 | -0.199 | 1.00 |
| technical | 3715 | down_hivol | long | 1 ⚠ | 1 | 0.451 | 1.00 |
| technical | 6664 | up_hivol | long | 1 ⚠ | 1 | -0.043 | 0.00 |
| chips | 2317 | down_hivol | short | 1 ⚠ | 1 | 0.298 | 0.00 |
| technical | 9904 | up_hivol | long | 1 ⚠ | 1 | -0.011 | 0.00 |
| chips | 2427 | up_hivol | long | 1 ⚠ | 1 | 0.033 | 1.00 |
| chips | 2495 | up_hivol | short | 1 ⚠ | 1 | 0.248 | 0.00 |
| chips | 6664 | up_hivol | long | 1 ⚠ | 1 | -0.043 | 0.00 |
| chips | 9904 | up_hivol | long | 1 ⚠ | 1 | -0.011 | 0.00 |
| chips | 9938 | up_hivol | long | 1 ⚠ | 1 | -0.010 | 0.00 |
| event | 2317 | down_hivol | short | 1 ⚠ | 1 | 0.298 | 0.00 |
| event | 2330 | down_lovol | short | 1 ⚠ | 1 | -0.052 | 1.00 |
| event | 2646 | up_hivol | short | 1 ⚠ | 1 | 0.015 | 0.00 |

**指數線（symbol=TAIEX 的 predict，不進上面的 regime 對照格；events = distinct 日期）**

| regime | direction | n | events | ret20(0050) | hit |
|---|---|---|---|---|---|
| down_lovol | short | 16 | 2 | -0.061 | 0.81 |
| down_lovol | long | 4 | 3 | -0.040 | 0.25 |
| up_hivol | long | 2 | 2 | 0.158 | 1.00 |
| down_hivol | short | 1 | 1 | 0.091 | 0.00 |

**同期基準（所有 4 碼個股 × 日，做多 20 日）**

| regime | n | ret20 | pct_up |
|---|---|---|---|
| down_hivol | 69661 | 0.0353 | 0.59 |
| down_lovol | 50650 | -0.0307 | 0.37 |
| up_hivol | 185924 | 0.0113 | 0.45 |
| up_lovol | 96624 | 0.0062 | 0.43 |