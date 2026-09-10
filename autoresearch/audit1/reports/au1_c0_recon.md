# au1 C0 — 三個時鐘宣稱的對帳 + 樣本量登記

> 用同一套 24-bin 環狀互相關檢定，從凍結輸入重算三份已發表的 DST 讀數。不覆蓋任何既有檔案。


**對帳判定：PASS（108/108 個欄位值相符，tol 1e-4）**


## 1. 樣本量登記（C1 功效曲線的輸入）

| claim | unit | N | N_per_bin | n_symbols | note | rows_matched |
|---|---|---|---|---|---|---|
| bookDepth | hourly panel rows | 151086 | 6295 | 9 | profile 先對 (sym x hour) 取中位再跨 sym 取中位 ⇒ 有效樣本遠小於列數 | 6/6 |
| extremum | 24h windows | 64040 | 2668 | 1 | 每個窗貢獻 1 個計數到 1 個 bin ⇒ 二項噪音 sqrt(N/24) | 12/12 |
| labels | teaching segments | 10257 | 427 | 1 | per-arm segment counts {'demo_he_n3_c40': 10257, 'demo_he_n8_c40': 4276, 'demo_he_n8_B0.521': 4276}; profile = per-bin good rate (a RATIO readout) | 18/18 |



## 2. 逐值對帳

| source | key | field | frozen | recomputed | delta | ok |
|---|---|---|---|---|---|---|
| ws1_p1_dst.tsv | utc | corr_lag0 | 0.8840 | 0.8840 | 0.0000 | True |
| ws1_p1_dst.tsv | utc | best_lag_h | -1.0000 | -1.0000 | 0.0000 | True |
| ws1_p1_dst.tsv | utc | corr_best | 0.9435 | 0.9435 | 0.0000 | True |
| ws1_p1_dst.tsv | ny | corr_lag0 | 0.9435 | 0.9435 | 0.0000 | True |
| ws1_p1_dst.tsv | ny | best_lag_h | 0.0000 | 0.0000 | 0.0000 | True |
| ws1_p1_dst.tsv | ny | corr_best | 0.9435 | 0.9435 | 0.0000 | True |
| ws1_p1_dst.tsv | utc_placebo_dst | corr_lag0 | 0.9672 | 0.9672 | 0.0000 | True |
| ws1_p1_dst.tsv | utc_placebo_dst | best_lag_h | 0.0000 | 0.0000 | 0.0000 | True |
| ws1_p1_dst.tsv | utc_placebo_dst | corr_best | 0.9672 | 0.9672 | 0.0000 | True |
| ws1_p1_dst.tsv | utc_placebo_std | corr_lag0 | 0.9739 | 0.9739 | 0.0000 | True |
| ws1_p1_dst.tsv | utc_placebo_std | best_lag_h | 0.0000 | 0.0000 | 0.0000 | True |
| ws1_p1_dst.tsv | utc_placebo_std | corr_best | 0.9739 | 0.9739 | 0.0000 | True |
| ws1_p1_dst.tsv | ny_placebo_dst | corr_lag0 | 0.9672 | 0.9672 | 0.0000 | True |
| ws1_p1_dst.tsv | ny_placebo_dst | best_lag_h | 0.0000 | 0.0000 | 0.0000 | True |
| ws1_p1_dst.tsv | ny_placebo_dst | corr_best | 0.9672 | 0.9672 | 0.0000 | True |
| ws1_p1_dst.tsv | ny_placebo_std | corr_lag0 | 0.9739 | 0.9739 | 0.0000 | True |
| ws1_p1_dst.tsv | ny_placebo_std | best_lag_h | 0.0000 | 0.0000 | 0.0000 | True |
| ws1_p1_dst.tsv | ny_placebo_std | corr_best | 0.9739 | 0.9739 | 0.0000 | True |
| ws1_p3_supp.tsv | mfe / utc / DST vs STD | corr_lag0 | 0.8303 | 0.8303 | 0.0000 | True |
| ws1_p3_supp.tsv | mfe / utc / DST vs STD | best_lag_h | 0.0000 | 0.0000 | 0.0000 | True |
| ws1_p3_supp.tsv | mfe / utc / DST vs STD | corr_best | 0.8303 | 0.8303 | 0.0000 | True |
| ws1_p3_supp.tsv | mfe / utc / placebo_dst | corr_lag0 | 0.7660 | 0.7660 | 0.0000 | True |
| ws1_p3_supp.tsv | mfe / utc / placebo_dst | best_lag_h | 0.0000 | 0.0000 | 0.0000 | True |
| ws1_p3_supp.tsv | mfe / utc / placebo_dst | corr_best | 0.7660 | 0.7660 | 0.0000 | True |
| ws1_p3_supp.tsv | mfe / utc / placebo_std | corr_lag0 | 0.7813 | 0.7813 | 0.0000 | True |
| ws1_p3_supp.tsv | mfe / utc / placebo_std | best_lag_h | 0.0000 | 0.0000 | 0.0000 | True |
| ws1_p3_supp.tsv | mfe / utc / placebo_std | corr_best | 0.7813 | 0.7813 | 0.0000 | True |
| ws1_p3_supp.tsv | mfe / ny / DST vs STD | corr_lag0 | 0.5579 | 0.5579 | 0.0000 | True |
| ws1_p3_supp.tsv | mfe / ny / DST vs STD | best_lag_h | 1.0000 | 1.0000 | 0.0000 | True |
| ws1_p3_supp.tsv | mfe / ny / DST vs STD | corr_best | 0.8303 | 0.8303 | 0.0000 | True |
| ws1_p3_supp.tsv | mfe / ny / placebo_dst | corr_lag0 | 0.7660 | 0.7660 | 0.0000 | True |
| ws1_p3_supp.tsv | mfe / ny / placebo_dst | best_lag_h | 0.0000 | 0.0000 | 0.0000 | True |
| ws1_p3_supp.tsv | mfe / ny / placebo_dst | corr_best | 0.7660 | 0.7660 | 0.0000 | True |
| ws1_p3_supp.tsv | mfe / ny / placebo_std | corr_lag0 | 0.7813 | 0.7813 | 0.0000 | True |
| ws1_p3_supp.tsv | mfe / ny / placebo_std | best_lag_h | 0.0000 | 0.0000 | 0.0000 | True |
| ws1_p3_supp.tsv | mfe / ny / placebo_std | corr_best | 0.7813 | 0.7813 | 0.0000 | True |
| ws1_p3_supp.tsv | mae / utc / DST vs STD | corr_lag0 | 0.7235 | 0.7235 | 0.0000 | True |
| ws1_p3_supp.tsv | mae / utc / DST vs STD | best_lag_h | 0.0000 | 0.0000 | 0.0000 | True |
| ws1_p3_supp.tsv | mae / utc / DST vs STD | corr_best | 0.7235 | 0.7235 | 0.0000 | True |
| ws1_p3_supp.tsv | mae / utc / placebo_dst | corr_lag0 | 0.7560 | 0.7560 | 0.0000 | True |
| ws1_p3_supp.tsv | mae / utc / placebo_dst | best_lag_h | 0.0000 | 0.0000 | 0.0000 | True |
| ws1_p3_supp.tsv | mae / utc / placebo_dst | corr_best | 0.7560 | 0.7560 | 0.0000 | True |
| ws1_p3_supp.tsv | mae / utc / placebo_std | corr_lag0 | 0.6710 | 0.6710 | 0.0000 | True |
| ws1_p3_supp.tsv | mae / utc / placebo_std | best_lag_h | 2.0000 | 2.0000 | 0.0000 | True |
| ws1_p3_supp.tsv | mae / utc / placebo_std | corr_best | 0.6860 | 0.6860 | 0.0000 | True |
| ws1_p3_supp.tsv | mae / ny / DST vs STD | corr_lag0 | 0.6897 | 0.6897 | 0.0000 | True |
| ws1_p3_supp.tsv | mae / ny / DST vs STD | best_lag_h | 1.0000 | 1.0000 | 0.0000 | True |
| ws1_p3_supp.tsv | mae / ny / DST vs STD | corr_best | 0.7235 | 0.7235 | 0.0000 | True |
| ws1_p3_supp.tsv | mae / ny / placebo_dst | corr_lag0 | 0.7560 | 0.7560 | 0.0000 | True |
| ws1_p3_supp.tsv | mae / ny / placebo_dst | best_lag_h | 0.0000 | 0.0000 | 0.0000 | True |
| ws1_p3_supp.tsv | mae / ny / placebo_dst | corr_best | 0.7560 | 0.7560 | 0.0000 | True |
| ws1_p3_supp.tsv | mae / ny / placebo_std | corr_lag0 | 0.6710 | 0.6710 | 0.0000 | True |
| ws1_p3_supp.tsv | mae / ny / placebo_std | best_lag_h | 2.0000 | 2.0000 | 0.0000 | True |
| ws1_p3_supp.tsv | mae / ny / placebo_std | corr_best | 0.6860 | 0.6860 | 0.0000 | True |
| lh1_p3_dst.tsv | demo_he_n3_c40 / utc / DST vs STD | corr_lag0 | 0.4197 | 0.4197 | 0.0000 | True |
| lh1_p3_dst.tsv | demo_he_n3_c40 / utc / DST vs STD | best_lag_h | 0.0000 | 0.0000 | 0.0000 | True |
| lh1_p3_dst.tsv | demo_he_n3_c40 / utc / DST vs STD | corr_best | 0.4197 | 0.4197 | 0.0000 | True |
| lh1_p3_dst.tsv | demo_he_n3_c40 / utc / placebo_dst | corr_lag0 | 0.2805 | 0.2805 | 0.0000 | True |
| lh1_p3_dst.tsv | demo_he_n3_c40 / utc / placebo_dst | best_lag_h | 12.0000 | 12.0000 | 0.0000 | True |
| lh1_p3_dst.tsv | demo_he_n3_c40 / utc / placebo_dst | corr_best | 0.3718 | 0.3718 | 0.0000 | True |
| lh1_p3_dst.tsv | demo_he_n3_c40 / utc / placebo_std | corr_lag0 | 0.0409 | 0.0409 | 0.0000 | True |
| lh1_p3_dst.tsv | demo_he_n3_c40 / utc / placebo_std | best_lag_h | -4.0000 | -4.0000 | 0.0000 | True |
| lh1_p3_dst.tsv | demo_he_n3_c40 / utc / placebo_std | corr_best | 0.5116 | 0.5116 | 0.0000 | True |
| lh1_p3_dst.tsv | demo_he_n3_c40 / ny / DST vs STD | corr_lag0 | -0.1724 | -0.1724 | 0.0000 | True |
| lh1_p3_dst.tsv | demo_he_n3_c40 / ny / DST vs STD | best_lag_h | 1.0000 | 1.0000 | 0.0000 | True |
| lh1_p3_dst.tsv | demo_he_n3_c40 / ny / DST vs STD | corr_best | 0.4197 | 0.4197 | 0.0000 | True |
| lh1_p3_dst.tsv | demo_he_n3_c40 / ny / placebo_dst | corr_lag0 | 0.2805 | 0.2805 | 0.0000 | True |
| lh1_p3_dst.tsv | demo_he_n3_c40 / ny / placebo_dst | best_lag_h | 12.0000 | 12.0000 | 0.0000 | True |
| lh1_p3_dst.tsv | demo_he_n3_c40 / ny / placebo_dst | corr_best | 0.3718 | 0.3718 | 0.0000 | True |
| lh1_p3_dst.tsv | demo_he_n3_c40 / ny / placebo_std | corr_lag0 | 0.0409 | 0.0409 | 0.0000 | True |
| lh1_p3_dst.tsv | demo_he_n3_c40 / ny / placebo_std | best_lag_h | -4.0000 | -4.0000 | 0.0000 | True |
| lh1_p3_dst.tsv | demo_he_n3_c40 / ny / placebo_std | corr_best | 0.5116 | 0.5116 | 0.0000 | True |
| lh1_p3_dst.tsv | demo_he_n8_c40 / utc / DST vs STD | corr_lag0 | 0.2271 | 0.2271 | 0.0000 | True |
| lh1_p3_dst.tsv | demo_he_n8_c40 / utc / DST vs STD | best_lag_h | -1.0000 | -1.0000 | 0.0000 | True |
| lh1_p3_dst.tsv | demo_he_n8_c40 / utc / DST vs STD | corr_best | 0.4265 | 0.4265 | 0.0000 | True |
| lh1_p3_dst.tsv | demo_he_n8_c40 / utc / placebo_dst | corr_lag0 | 0.0135 | 0.0135 | 0.0000 | True |
| lh1_p3_dst.tsv | demo_he_n8_c40 / utc / placebo_dst | best_lag_h | 4.0000 | 4.0000 | 0.0000 | True |
| lh1_p3_dst.tsv | demo_he_n8_c40 / utc / placebo_dst | corr_best | 0.3300 | 0.3300 | 0.0000 | True |
| lh1_p3_dst.tsv | demo_he_n8_c40 / utc / placebo_std | corr_lag0 | 0.0410 | 0.0410 | 0.0000 | True |
| lh1_p3_dst.tsv | demo_he_n8_c40 / utc / placebo_std | best_lag_h | -1.0000 | -1.0000 | 0.0000 | True |
| lh1_p3_dst.tsv | demo_he_n8_c40 / utc / placebo_std | corr_best | 0.5610 | 0.5610 | 0.0000 | True |
| lh1_p3_dst.tsv | demo_he_n8_c40 / ny / DST vs STD | corr_lag0 | 0.4265 | 0.4265 | 0.0000 | True |
| lh1_p3_dst.tsv | demo_he_n8_c40 / ny / DST vs STD | best_lag_h | 0.0000 | 0.0000 | 0.0000 | True |
| lh1_p3_dst.tsv | demo_he_n8_c40 / ny / DST vs STD | corr_best | 0.4265 | 0.4265 | 0.0000 | True |
| lh1_p3_dst.tsv | demo_he_n8_c40 / ny / placebo_dst | corr_lag0 | 0.0135 | 0.0135 | 0.0000 | True |
| lh1_p3_dst.tsv | demo_he_n8_c40 / ny / placebo_dst | best_lag_h | 4.0000 | 4.0000 | 0.0000 | True |
| lh1_p3_dst.tsv | demo_he_n8_c40 / ny / placebo_dst | corr_best | 0.3300 | 0.3300 | 0.0000 | True |
| lh1_p3_dst.tsv | demo_he_n8_c40 / ny / placebo_std | corr_lag0 | 0.0410 | 0.0410 | 0.0000 | True |
| lh1_p3_dst.tsv | demo_he_n8_c40 / ny / placebo_std | best_lag_h | -1.0000 | -1.0000 | 0.0000 | True |
| lh1_p3_dst.tsv | demo_he_n8_c40 / ny / placebo_std | corr_best | 0.5610 | 0.5610 | 0.0000 | True |
| lh1_p3_dst.tsv | demo_he_n8_B0.521 / utc / DST vs STD | corr_lag0 | 0.4067 | 0.4067 | 0.0000 | True |
| lh1_p3_dst.tsv | demo_he_n8_B0.521 / utc / DST vs STD | best_lag_h | 0.0000 | 0.0000 | 0.0000 | True |
| lh1_p3_dst.tsv | demo_he_n8_B0.521 / utc / DST vs STD | corr_best | 0.4067 | 0.4067 | 0.0000 | True |
| lh1_p3_dst.tsv | demo_he_n8_B0.521 / utc / placebo_dst | corr_lag0 | -0.2340 | -0.2340 | 0.0000 | True |
| lh1_p3_dst.tsv | demo_he_n8_B0.521 / utc / placebo_dst | best_lag_h | 1.0000 | 1.0000 | 0.0000 | True |
| lh1_p3_dst.tsv | demo_he_n8_B0.521 / utc / placebo_dst | corr_best | 0.3878 | 0.3878 | 0.0000 | True |
| lh1_p3_dst.tsv | demo_he_n8_B0.521 / utc / placebo_std | corr_lag0 | 0.0382 | 0.0382 | 0.0000 | True |
| lh1_p3_dst.tsv | demo_he_n8_B0.521 / utc / placebo_std | best_lag_h | -1.0000 | -1.0000 | 0.0000 | True |
| lh1_p3_dst.tsv | demo_he_n8_B0.521 / utc / placebo_std | corr_best | 0.3010 | 0.3010 | 0.0000 | True |
| lh1_p3_dst.tsv | demo_he_n8_B0.521 / ny / DST vs STD | corr_lag0 | 0.1951 | 0.1951 | 0.0000 | True |
| lh1_p3_dst.tsv | demo_he_n8_B0.521 / ny / DST vs STD | best_lag_h | 1.0000 | 1.0000 | 0.0000 | True |
| lh1_p3_dst.tsv | demo_he_n8_B0.521 / ny / DST vs STD | corr_best | 0.4067 | 0.4067 | 0.0000 | True |
| lh1_p3_dst.tsv | demo_he_n8_B0.521 / ny / placebo_dst | corr_lag0 | -0.2340 | -0.2340 | 0.0000 | True |
| lh1_p3_dst.tsv | demo_he_n8_B0.521 / ny / placebo_dst | best_lag_h | 1.0000 | 1.0000 | 0.0000 | True |
| lh1_p3_dst.tsv | demo_he_n8_B0.521 / ny / placebo_dst | corr_best | 0.3878 | 0.3878 | 0.0000 | True |
| lh1_p3_dst.tsv | demo_he_n8_B0.521 / ny / placebo_std | corr_lag0 | 0.0382 | 0.0382 | 0.0000 | True |
| lh1_p3_dst.tsv | demo_he_n8_B0.521 / ny / placebo_std | best_lag_h | -1.0000 | -1.0000 | 0.0000 | True |
| lh1_p3_dst.tsv | demo_he_n8_B0.521 / ny / placebo_std | corr_best | 0.3010 | 0.3010 | 0.0000 | True |


