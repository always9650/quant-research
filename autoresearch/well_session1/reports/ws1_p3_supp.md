# ws1 P3 補充 — 極值時鐘的 DST 錨定檢定

> 與 P1 R5（簿深 profile）同一套檢定，讓兩個讀數可直接對比。

| target | clock | split | corr_lag0 | best_lag_h | corr_best | amp_dst | amp_std |
|---|---|---|---|---|---|---|---|
| mfe | utc | DST vs STD | 0.8303 | 0 | 0.8303 | 1.1927 | 1.5278 |
| mfe | utc | placebo_dst | 0.7660 | 0 | 0.7660 | nan | nan |
| mfe | utc | placebo_std | 0.7813 | 0 | 0.7813 | nan | nan |
| mfe | ny | DST vs STD | 0.5579 | 1 | 0.8303 | 1.1927 | 1.5278 |
| mfe | ny | placebo_dst | 0.7660 | 0 | 0.7660 | nan | nan |
| mfe | ny | placebo_std | 0.7813 | 0 | 0.7813 | nan | nan |
| mae | utc | DST vs STD | 0.7235 | 0 | 0.7235 | 1.1956 | 1.0767 |
| mae | utc | placebo_dst | 0.7560 | 0 | 0.7560 | nan | nan |
| mae | utc | placebo_std | 0.6710 | 2 | 0.6860 | nan | nan |
| mae | ny | DST vs STD | 0.6897 | 1 | 0.7235 | 1.1956 | 1.0767 |
| mae | ny | placebo_dst | 0.7560 | 0 | 0.7560 | nan | nan |
| mae | ny | placebo_std | 0.6710 | 2 | 0.6860 | nan | nan |

> UTC 端 lag 0 ⇒ 極值時鐘釘在 UTC；NY 端 lag 0 而 UTC 端 lag −1 ⇒ 跟著美國時鐘。`placebo_*` = 同一 DST 狀態內以 ISO 週奇偶對切（季節匹配對照），其 lag 應為 0。
