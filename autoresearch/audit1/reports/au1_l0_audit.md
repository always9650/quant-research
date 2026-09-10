# au1 L0 — 資產盤點 + 三道 gate

> 零訓練 / 零 inference / 零 frozen 新讀取。經濟讀數全部來自凍結的三份 G3 results TSV，標籤層座標由 lh1 P0 逐 bit 對帳過的 cache 重算。


**總判定：G-HOMO PASS · G-RECON PASS（41/41） · G-LABEL PASS（25/25） · G-UNIQ FAIL（1 組全程重複） → **PASS**，L1 擬合池 **21** 臂


> ⚠ **G-UNIQ FAIL（不停工，剔除出池）**：下列臂對 18 顆 ckpt 的 `policy.pth` 權重逐 bit 相同 ⇒ 是同一個實驗，不可當兩個獨立點放進同一條迴歸。L1 擬合池剔除 **S5 mfe_d1W300_n2**（保留較早跑的那一臂）。


## 0. 三個必須先講的事實


**(1) 17 個 S5 臂裡有一對是同一個實驗。** `mfe_d1W300_n2` 與 `mfe_d1W300_n3` 的 18 顆 ckpt `policy.pth` CRC 全部相同，74 列梯逐值相同（連 `n_trades` 都一樣），因此 `stage5_g3.md` 續跑佇列表裡那兩列一模一樣的 `−11.2 / −268.6` **不是排版錯誤，是真的同一組數字**。兩者的 demo 並不同：in-window 1,766,280 bar 中有 29,158 （1.65%）不同，其中 13,054 個是多空直接對調。整個 `mfe_d1W300` 家族（n2/n3/n5）在前 8 顆 ckpt（≤1,310,720 步）權重全同，n5 於 1,474,560（＝BC 退火段邊界）才分岔，n2/n3 則**從頭到尾沒有分岔過**。⇒ **L1 擬合池剔除較晚跑的 `mfe_d1W300_n2`，S5 有效樣本 16、總池 21。**


**(2) Track I（n=8）臂的檢查點已不存在。** `saved_models/s6b_g3b_demohen8c40_F3_s42` 整個目錄不在磁碟上（其餘 21 臂各 18 顆 ckpt 俱全，約 48 GB）。⇒ 任何「載入模型於固定窗重放」的提案（L1b）對這個臂**必須先重訓**，成本估計見 L4。


**(3) 流通中的選模口徑有四種不是三種。** `stage6b_g3b.md` 自己寫的 「best(argmax) −231.16／全 executor best −130.01」就是兩種：前者只掃 argmax executor 的 20 列（本輪記為 `ck_argmax`），後者掃全部 74 列（本輪記為 `ladder_argmax`）。lh1 P4 把前者稱作 ladder-argmax。而 `stage5_g3.md` 的 max/median 是 74 列口徑。**PROMPT 的 P-AU1-2 也踩到同一顆地雷**（−313.9/−316.1 是 20 列 median、−410.3 是 74 列 median）。本輪五種口徑全部並報。


## 1. 22 臂資產盤點

| arm | family | W | n | rows_valid | rows_train | n_ckpt | ck_grid_n | executors | early_stop_true | early_stop_false | cover_min | cover_med | cover_max | al_bps_full | steps_rolled_full | ckpt_on_disk |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| S5 ft_d1W60_n3 | S5 | 60 | 3 | 74 | 1 | 20 | 18 | argmax/hyst0.5/hyst0.6/hyst0.7 | 74 | 0 | 10.40 | 14.10 | 28.20 |  |  | 18 |
| S5 ft_d1W60_n5 | S5 | 60 | 5 | 74 | 1 | 20 | 18 | argmax/hyst0.5/hyst0.6/hyst0.7 | 74 | 0 | 18.10 | 32.85 | 62.50 |  |  | 18 |
| S5 ft_d1W300_n2 | S5 | 300 | 2 | 74 | 1 | 20 | 18 | argmax/hyst0.5/hyst0.6/hyst0.7 | 74 | 0 | 8.30 | 9.60 | 21.80 |  |  | 18 |
| S5 ft_d1W300_n3 | S5 | 300 | 3 | 74 | 1 | 20 | 18 | argmax/hyst0.5/hyst0.6/hyst0.7 | 74 | 0 | 10.00 | 14.80 | 26.50 |  |  | 18 |
| S5 ft_d1W300_n5 | S5 | 300 | 5 | 74 | 1 | 20 | 18 | argmax/hyst0.5/hyst0.6/hyst0.7 | 74 | 0 | 10.10 | 12.85 | 48.10 |  |  | 18 |
| S5 mfe_d1W60_n2 | S5 | 60 | 2 | 74 | 1 | 20 | 18 | argmax/hyst0.5/hyst0.6/hyst0.7 | 74 | 0 | 20.40 | 48.50 | 92.10 |  |  | 18 |
| S5 mfe_d1W60_n3 | S5 | 60 | 3 | 74 | 1 | 20 | 18 | argmax/hyst0.5/hyst0.6/hyst0.7 | 74 | 0 | 23.50 | 60.50 | 129.20 |  |  | 18 |
| S5 mfe_d1W60_n5 | S5 | 60 | 5 | 74 | 1 | 20 | 18 | argmax/hyst0.5/hyst0.6/hyst0.7 | 74 | 0 | 24.70 | 36.60 | 72.10 |  |  | 18 |
| S5 mfe_d1W300_n2 | S5 | 300 | 2 | 74 | 1 | 20 | 18 | argmax/hyst0.5/hyst0.6/hyst0.7 | 60 | 14 | 28.40 | 55.00 | 180.40 | 27.89 | 259845.00 | 18 |
| S5 mfe_d1W300_n3 | S5 | 300 | 3 | 74 | 1 | 20 | 18 | argmax/hyst0.5/hyst0.6/hyst0.7 | 60 | 14 | 28.40 | 55.00 | 180.40 | 27.89 | 259845.00 | 18 |
| S5 mfe_d1W300_n5 | S5 | 300 | 5 | 74 | 1 | 20 | 18 | argmax/hyst0.5/hyst0.6/hyst0.7 | 65 | 9 | 31.90 | 70.35 | 180.40 | 27.89 | 259845.00 | 18 |
| S5 he_d1W60_n2 | S5 | 60 | 2 | 74 | 1 | 20 | 18 | argmax/hyst0.5/hyst0.6/hyst0.7 | 74 | 0 | 20.60 | 52.40 | 123.70 |  |  | 18 |
| S5 he_d1W60_n3 | S5 | 60 | 3 | 74 | 1 | 20 | 18 | argmax/hyst0.5/hyst0.6/hyst0.7 | 74 | 0 | 23.60 | 37.15 | 82.60 |  |  | 18 |
| S5 he_d1W60_n5 | S5 | 60 | 5 | 74 | 1 | 20 | 18 | argmax/hyst0.5/hyst0.6/hyst0.7 | 74 | 0 | 24.20 | 49.95 | 96.80 |  |  | 18 |
| S5 he_d1W300_n2 | S5 | 300 | 2 | 74 | 1 | 20 | 18 | argmax/hyst0.5/hyst0.6/hyst0.7 | 48 | 26 | 41.90 | 131.80 | 180.40 | 27.89 | 259845.00 | 18 |
| S5 he_d1W300_n3 | S5 | 300 | 3 | 74 | 1 | 20 | 18 | argmax/hyst0.5/hyst0.6/hyst0.7 | 58 | 16 | 34.50 | 91.50 | 180.40 | 27.89 | 259845.00 | 18 |
| S5 he_d1W300_n5 | S5 | 300 | 5 | 74 | 1 | 20 | 18 | argmax/hyst0.5/hyst0.6/hyst0.7 | 69 | 5 | 39.40 | 80.95 | 180.40 | 27.89 | 259845.00 | 18 |
| 6b donch_he_n3_c40 | 6b | 60 | 3 | 74 | 1 | 20 | 18 | argmax/hyst0.5/hyst0.6/hyst0.7 | 8 | 66 | 69.60 | 180.40 | 180.40 | 27.89 | 259845.00 | 18 |
| 6b zz_he_n3_c40 | 6b | 60 | 3 | 74 | 1 | 20 | 18 | argmax/hyst0.5/hyst0.6/hyst0.7 | 44 | 30 | 54.70 | 163.25 | 180.40 | 27.89 | 259845.00 | 18 |
| 6b engulf_he_n3_c40 | 6b | 60 | 3 | 74 | 1 | 20 | 18 | argmax/hyst0.5/hyst0.6/hyst0.7 | 8 | 66 | 70.40 | 180.40 | 180.40 | 27.89 | 259845.00 | 18 |
| 6b demo_he_n3_c40 | 6b | 60 | 3 | 74 | 1 | 20 | 18 | argmax/hyst0.5/hyst0.6/hyst0.7 | 71 | 3 | 25.80 | 51.05 | 180.40 | 27.89 | 259845.00 | 18 |
| 6b demo_he_n8_c40 | 6b | 60 | 8 | 74 | 1 | 20 | 18 | argmax/hyst0.5/hyst0.6/hyst0.7 | 74 | 0 | 20.50 | 60.90 | 126.80 |  |  | 0 |



## 2. 配方同質性 gate

| check | value | ok |
|---|---|---|
| ckpt step grid identical across 22 arms | 1 distinct grid(s), size 18 | True |
| executor set identical | argmax|hyst0.5|hyst0.6|hyst0.7 | True |
| valid ladder rows identical (74) | [np.int64(74)] | True |
| always_long_bps_day on full-cover rows identical (same window) | [27.8887] | True |
| steps_rolled on full-cover rows identical | [259845.0] | True |
| all arms F3 x s42 | ['3_s42_'] | True |
| runner token present in all 3 runners: configs/btcusdt_1min_s5.yaml | {'s5_run_g3.sh': 1, 's6b_run_g3.sh': 1, 's6b_run_g3b.sh': 1} | True |
| runner token present in all 3 runners: --network.dqfd_bc_use_weights true | {'s5_run_g3.sh': 1, 's6b_run_g3.sh': 1, 's6b_run_g3b.sh': 1} | True |
| runner token present in all 3 runners: --network.dqfd_demo_path | {'s5_run_g3.sh': 1, 's6b_run_g3.sh': 1, 's6b_run_g3b.sh': 1} | True |
| runner token present in all 3 runners: s4_arm_replay.py | {'s5_run_g3.sh': 4, 's6b_run_g3.sh': 4, 's6b_run_g3b.sh': 4} | True |
| the ONLY recipe difference is the demo parquet path | {'s5_run_g3.sh': ['demo="Datas/s5_demo_${FOLD}_${ARM_FILE}.parquet"'], 's6b_run_g3.sh': ['demo="Datas/s6b_demo_${FOLD}_${ARM}_d${DELTA}.parquet"'], 's6b_run_g3b.sh': ['demo="Datas/s6b_demo_${FOLD}_${ARM}_d${DELTA}.parquet"']} | True |
| S5 run order (append order in the frozen TSV) | he_d1W300_n3 > he_d1W60_n3 > mfe_d1W300_n3 > he_d1W300_n2 > he_d1W300_n5 > he_d1W60_n2 > he_d1W60_n5 > mfe_d1W300_n5 > mfe_d1W300_n2 > ft_d1W300_n5 > ft_d1W60_n5 > mfe_d1W60_n5 > mfe_d1W60_n3 > mfe_d1W60_n2 > ft_d1W300_n3 > ft_d1W60_n3 > ft_d1W300_n2 | True |



## 3. 經濟讀數對帳（±0.05 bps/day）

| source | key | published | recomputed | delta | ok |
|---|---|---|---|---|---|
| stage5_g3.md 續跑佇列 | he_d1W300_n3.max | 6.4000 | 6.4284 | 0.0284 | True |
| stage5_g3.md 續跑佇列 | he_d1W300_n3.median | -164.5000 | -164.4725 | 0.0275 | True |
| stage5_g3.md 續跑佇列 | he_d1W60_n3.max | -189.5000 | -189.4570 | 0.0430 | True |
| stage5_g3.md 續跑佇列 | he_d1W60_n3.median | -410.3000 | -410.3260 | -0.0260 | True |
| stage5_g3.md 續跑佇列 | he_d1W300_n2.max | 2.8000 | 2.7928 | -0.0072 | True |
| stage5_g3.md 續跑佇列 | he_d1W300_n2.median | -113.1000 | -113.0680 | 0.0320 | True |
| stage5_g3.md 續跑佇列 | mfe_d1W60_n5.max | -215.9000 | -215.8790 | 0.0210 | True |
| stage5_g3.md 續跑佇列 | mfe_d1W60_n5.median | -420.5000 | -420.5360 | -0.0360 | True |
| stage5_g3.md 續跑佇列 | mfe_d1W300_n5.max | -0.9000 | -0.9390 | -0.0390 | True |
| stage5_g3.md 續跑佇列 | mfe_d1W300_n5.median | -216.5000 | -216.5145 | -0.0145 | True |
| stage5_g3.md 續跑佇列 | ft_d1W60_n5.max | -259.5000 | -259.5420 | -0.0420 | True |
| stage5_g3.md 續跑佇列 | ft_d1W60_n5.median | -476.9000 | -476.8940 | 0.0060 | True |
| stage5_g3.md 續跑佇列 | mfe_d1W300_n2.max | -11.2000 | -11.2401 | -0.0401 | True |
| stage5_g3.md 續跑佇列 | mfe_d1W300_n2.median | -268.6000 | -268.6245 | -0.0245 | True |
| stage5_g3.md 續跑佇列 | ft_d1W300_n5.max | -318.3000 | -318.3430 | -0.0430 | True |
| stage5_g3.md 續跑佇列 | ft_d1W300_n5.median | -1208.7000 | -1208.7050 | -0.0050 | True |
| stage5_g3.md 續跑佇列 | mfe_d1W300_n3.max | -11.2000 | -11.2401 | -0.0401 | True |
| stage5_g3.md 續跑佇列 | mfe_d1W300_n3.median | -268.6000 | -268.6245 | -0.0245 | True |
| stage5_g3.md 續跑佇列 | ft_d1W300_n3.max | -606.3000 | -606.2720 | 0.0280 | True |
| stage5_g3.md 續跑佇列 | ft_d1W300_n3.median | -1110.8000 | -1110.8150 | -0.0150 | True |
| stage5_g3.md 續跑佇列 | he_d1W300_n5.max | -16.4000 | -16.4180 | -0.0180 | True |
| stage5_g3.md 續跑佇列 | he_d1W300_n5.median | -178.7000 | -178.7215 | -0.0215 | True |
| stage5_g3.md 續跑佇列 | ft_d1W300_n2.max | -627.6000 | -627.5870 | 0.0130 | True |
| stage5_g3.md 續跑佇列 | ft_d1W300_n2.median | -1753.8000 | -1753.8350 | -0.0350 | True |
| stage5_g3.md 續跑佇列 | he_d1W60_n2.max | -108.6000 | -108.5760 | 0.0240 | True |
| stage5_g3.md 續跑佇列 | he_d1W60_n2.median | -284.2000 | -284.1750 | 0.0250 | True |
| stage5_g3.md 續跑佇列 | ft_d1W60_n3.max | -632.7000 | -632.6560 | 0.0440 | True |
| stage5_g3.md 續跑佇列 | ft_d1W60_n3.median | -1113.4000 | -1113.4250 | -0.0250 | True |
| stage5_g3.md 續跑佇列 | mfe_d1W60_n3.max | -109.2000 | -109.1760 | 0.0240 | True |
| stage5_g3.md 續跑佇列 | mfe_d1W60_n3.median | -267.0000 | -266.9520 | 0.0480 | True |
| stage5_g3.md 續跑佇列 | he_d1W60_n5.max | -138.2000 | -138.2170 | -0.0170 | True |
| stage5_g3.md 續跑佇列 | he_d1W60_n5.median | -304.5000 | -304.5225 | -0.0225 | True |
| stage5_g3.md 續跑佇列 | mfe_d1W60_n2.max | -177.0000 | -176.9860 | 0.0140 | True |
| stage5_g3.md 續跑佇列 | mfe_d1W60_n2.median | -300.8000 | -300.8280 | -0.0280 | True |
| stage6b_g3.md §1 best valid net | donch_he_n3_c40.best_artifact | -9.0000 | -9.0295 | -0.0295 | True |
| stage6b_g3.md §1 best valid net | zz_he_n3_c40.best_artifact | -61.3000 | -61.3318 | -0.0318 | True |
| stage6b_g3.md §1 best valid net | engulf_he_n3_c40.best_artifact | -5.2000 | -5.1693 | 0.0307 | True |
| stage6b_g3.md §1 best valid net | demo_he_n3_c40.best_artifact | -406.0000 | -405.9800 | 0.0200 | True |
| stage6b_g3b.md | demo_he_n8_c40.ck_argmax_net | -231.1600 | -231.1610 | -0.0010 | True |
| stage6b_g3b.md | demo_he_n8_c40.ladder_argmax_net | -130.0100 | -130.0080 | 0.0020 | True |
| stage6b_g3b.md | demo_he_n8_c40.best_artifact_net | -388.6300 | -388.6270 | 0.0030 | True |



## 4. 標籤層座標對帳（vs lh1 P4，5 臂）

| arm | key | published | recomputed | delta | ok |
|---|---|---|---|---|---|
| S5 he_d1W300_n3 | density_runs | 569.250000 | 569.250000 | 0.000000 | True |
| S5 he_d1W300_n3 | seg_len_mean | 442.687700 | 442.687700 | 0.000047 | True |
| S5 he_d1W300_n3 | span_teach | 0.959800 | 0.959800 | -0.000031 | True |
| S5 he_d1W300_n3 | span_act0 | 0.000000 | 0.000000 | 0.000000 | True |
| S5 he_d1W300_n3 | span_flat | 0.040200 | 0.040200 | 0.000031 | True |
| S5 mfe_d1W300_n3 | density_runs | 1135.250000 | 1135.250000 | 0.000000 | True |
| S5 mfe_d1W300_n3 | seg_len_mean | 230.116500 | 230.116500 | -0.000006 | True |
| S5 mfe_d1W300_n3 | span_teach | 0.995000 | 0.995000 | -0.000041 | True |
| S5 mfe_d1W300_n3 | span_act0 | 0.000000 | 0.000000 | 0.000000 | True |
| S5 mfe_d1W300_n3 | span_flat | 0.005000 | 0.005000 | 0.000041 | True |
| S5 he_d1W60_n3 | density_runs | 2564.250000 | 2564.250000 | 0.000000 | True |
| S5 he_d1W60_n3 | seg_len_mean | 76.864600 | 76.864600 | -0.000020 | True |
| S5 he_d1W60_n3 | span_teach | 0.750700 | 0.750700 | -0.000024 | True |
| S5 he_d1W60_n3 | span_act0 | 0.000000 | 0.000000 | 0.000000 | True |
| S5 he_d1W60_n3 | span_flat | 0.249300 | 0.249300 | 0.000024 | True |
| 6b demo_he_n3_c40 | density_runs | 1897.500000 | 1897.500000 | 0.000000 | True |
| 6b demo_he_n3_c40 | seg_len_mean | 81.170000 | 81.170000 | -0.000040 | True |
| 6b demo_he_n3_c40 | span_teach | 0.586600 | 0.586600 | 0.000002 | True |
| 6b demo_he_n3_c40 | span_act0 | 0.164100 | 0.164100 | -0.000025 | True |
| 6b demo_he_n3_c40 | span_flat | 0.249300 | 0.249300 | 0.000024 | True |
| 6b demo_he_n8_c40 | density_runs | 940.000000 | 940.000000 | 0.000000 | True |
| 6b demo_he_n8_c40 | seg_len_mean | 68.888300 | 68.888300 | -0.000002 | True |
| 6b demo_he_n8_c40 | span_teach | 0.246600 | 0.246600 | 0.000026 | True |
| 6b demo_he_n8_c40 | span_act0 | 0.030300 | 0.030300 | -0.000022 | True |
| 6b demo_he_n8_c40 | span_flat | 0.723100 | 0.723100 | -0.000005 | True |



## 5. 政策同一性掃描（zip 中央目錄 CRC；不解壓、不載入模型）

| arm_a | arm_b | ckpts | identical | kind |
|---|---|---|---|---|
| S5 mfe_d1W300_n2 | S5 mfe_d1W300_n3 | 18 | 18 | FULL DUPLICATE |
| S5 mfe_d1W300_n2 | S5 mfe_d1W300_n5 | 18 | 8 | identical for first 8 ckpts |
| S5 mfe_d1W300_n3 | S5 mfe_d1W300_n5 | 18 | 8 | identical for first 8 ckpts |




| arm | project | n_ckpt_readable | crc_first | crc_anneal_end | crc_last |
|---|---|---|---|---|---|
| S5 ft_d1W60_n3 | s5_g3_ftd1W60n3_F3_s42 | 18 | 80ddefb4 | b3be53b7 | 60fdf919 |
| S5 ft_d1W60_n5 | s5_g3_ftd1W60n5_F3_s42 | 18 | 628426e2 | 770ed9cb | 5243e6cc |
| S5 ft_d1W300_n2 | s5_g3_ftd1W300n2_F3_s42 | 18 | be3b4872 | cfad3983 | 3bdcab45 |
| S5 ft_d1W300_n3 | s5_g3_ftd1W300n3_F3_s42 | 18 | 35685392 | 7d64e75a | fefe04ca |
| S5 ft_d1W300_n5 | s5_g3_ftd1W300n5_F3_s42 | 18 | 53947734 | db9607f7 | ac290a56 |
| S5 mfe_d1W60_n2 | s5_g3_mfed1W60n2_F3_s42 | 18 | ecfd5aef | e662fe90 | ce39ff5f |
| S5 mfe_d1W60_n3 | s5_g3_mfed1W60n3_F3_s42 | 18 | 37c34e87 | efa8eca8 | e14e5515 |
| S5 mfe_d1W60_n5 | s5_g3_mfed1W60n5_F3_s42 | 18 | 6fb3da02 | 0ce3ccf5 | 801fb92b |
| S5 mfe_d1W300_n2 | s5_g3_mfed1W300n2_F3_s42 | 18 | 9338238c | d5a5281c | 564d383f |
| S5 mfe_d1W300_n3 | s5_g3_mfed1W300n3_F3_s42 | 18 | 9338238c | d5a5281c | 564d383f |
| S5 mfe_d1W300_n5 | s5_g3_mfed1W300n5_F3_s42 | 18 | 9338238c | fae99616 | 5771232f |
| S5 he_d1W60_n2 | s5_g3_hed1W60n2_F3_s42 | 18 | b8e7a3bb | 1f17150e | 34d3b951 |
| S5 he_d1W60_n3 | s5_g3_hed1W60n3_F3_s42 | 18 | c2c4a8c9 | 042ae4bd | 8661217e |
| S5 he_d1W60_n5 | s5_g3_hed1W60n5_F3_s42 | 18 | 270bd592 | 1b0387fc | 19919d8b |
| S5 he_d1W300_n2 | s5_g3_hed1W300n2_F3_s42 | 18 | 091e7d5c | 5be2bc67 | 97339ff9 |
| S5 he_d1W300_n3 | s5_g3_hed1W300n3_F3_s42 | 18 | 415252e3 | 9c36c6f9 | bbac78f7 |
| S5 he_d1W300_n5 | s5_g3_hed1W300n5_F3_s42 | 18 | 230167c3 | b642d83a | ef466a29 |
| 6b donch_he_n3_c40 | s6b_g3_donchhen3c40_F3_s42 | 18 | acd3bb10 | 09da112c | 4b171672 |
| 6b zz_he_n3_c40 | s6b_g3_zzhen3c40_F3_s42 | 18 | 60c00e27 | 0253fa88 | 14e8f274 |
| 6b engulf_he_n3_c40 | s6b_g3_engulfhen3c40_F3_s42 | 18 | edf797cf | a8933603 | 378bf82c |
| 6b demo_he_n3_c40 | s6b_g3_demohen3c40_F3_s42 | 18 | 934718fd | e2bfe121 | bba57ced |
| 6b demo_he_n8_c40 | s6b_g3b_demohen8c40_F3_s42 | 0 |  |  |  |



## 6. 22 臂標籤層座標

| arm | family | W | n | exit | bars | span_teach | span_act0 | span_flat | density_runs | seg_len_mean | seg_len_med | density_x_seglen |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| S5 ft_d1W60_n3 | S5 | 60 | 3 | ft | 1050253 | 0.8352 | 0.0000 | 0.1648 | 7184.0000 | 30.5244 | 23.0000 | 219287.0000 |
| S5 ft_d1W60_n5 | S5 | 60 | 5 | ft | 1050253 | 0.5885 | 0.0000 | 0.4115 | 3854.7500 | 40.0857 | 38.0000 | 154520.5000 |
| S5 ft_d1W300_n2 | S5 | 300 | 2 | ft | 1050253 | 0.9983 | 0.0000 | 0.0017 | 10149.0000 | 25.8270 | 12.0000 | 262118.2500 |
| S5 ft_d1W300_n3 | S5 | 300 | 3 | ft | 1050253 | 0.9920 | 0.0000 | 0.0080 | 5549.0000 | 46.9399 | 21.0000 | 260469.5000 |
| S5 ft_d1W300_n5 | S5 | 300 | 5 | ft | 1050253 | 0.9452 | 0.0000 | 0.0548 | 2614.7500 | 94.9134 | 50.0000 | 248174.7500 |
| S5 mfe_d1W60_n2 | S5 | 60 | 2 | mfe | 1050253 | 0.9553 | 0.0000 | 0.0447 | 5281.2500 | 47.4934 | 44.0000 | 250824.7500 |
| S5 mfe_d1W60_n3 | S5 | 60 | 3 | mfe | 1050253 | 0.8579 | 0.0000 | 0.1421 | 4622.5000 | 48.7308 | 46.0000 | 225258.2500 |
| S5 mfe_d1W60_n5 | S5 | 60 | 5 | mfe | 1050253 | 0.6107 | 0.0000 | 0.3893 | 3133.7500 | 51.1703 | 52.0000 | 160355.0000 |
| S5 mfe_d1W300_n2 | S5 | 300 | 2 | mfe | 1050253 | 0.9992 | 0.0000 | 0.0008 | 1142.5000 | 229.6396 | 210.0000 | 262363.2500 |
| S5 mfe_d1W300_n3 | S5 | 300 | 3 | mfe | 1050253 | 0.9950 | 0.0000 | 0.0050 | 1135.2500 | 230.1165 | 211.0000 | 261239.7500 |
| S5 mfe_d1W300_n5 | S5 | 300 | 5 | mfe | 1050253 | 0.9543 | 0.0000 | 0.0457 | 1071.0000 | 233.9577 | 218.0000 | 250568.7500 |
| S5 he_d1W60_n2 | S5 | 60 | 2 | he | 1050253 | 0.8749 | 0.0000 | 0.1251 | 2791.0000 | 82.3092 | 60.0000 | 229725.0000 |
| S5 he_d1W60_n3 | S5 | 60 | 3 | he | 1050253 | 0.7507 | 0.0000 | 0.2493 | 2564.2500 | 76.8646 | 60.0000 | 197100.0000 |
| S5 he_d1W60_n5 | S5 | 60 | 5 | he | 1050253 | 0.5099 | 0.0000 | 0.4901 | 1860.2500 | 71.9661 | 60.0000 | 133875.0000 |
| S5 he_d1W300_n2 | S5 | 300 | 2 | he | 1050253 | 0.9852 | 0.0000 | 0.0148 | 547.2500 | 472.6816 | 300.0000 | 258675.0000 |
| S5 he_d1W300_n3 | S5 | 300 | 3 | he | 1050253 | 0.9598 | 0.0000 | 0.0402 | 569.2500 | 442.6877 | 300.0000 | 252000.0000 |
| S5 he_d1W300_n5 | S5 | 300 | 5 | he | 1050253 | 0.8772 | 0.0000 | 0.1228 | 573.5000 | 401.6129 | 300.0000 | 230325.0000 |
| 6b donch_he_n3_c40 | 6b | 60 | 3 | he | 1050253 | 0.0165 | 0.0972 | 0.8863 | 72.2500 | 60.0000 | 60.0000 | 4335.0000 |
| 6b zz_he_n3_c40 | 6b | 60 | 3 | he | 1050253 | 0.0154 | 0.0827 | 0.9019 | 67.5000 | 60.0000 | 60.0000 | 4050.0000 |
| 6b engulf_he_n3_c40 | 6b | 60 | 3 | he | 1050253 | 0.0093 | 0.0530 | 0.9377 | 40.5000 | 60.0000 | 60.0000 | 2430.0000 |
| 6b demo_he_n3_c40 | 6b | 60 | 3 | he | 1050253 | 0.5866 | 0.1641 | 0.2493 | 1897.5000 | 81.1700 | 60.0000 | 154020.0000 |
| 6b demo_he_n8_c40 | 6b | 60 | 8 | he | 1050253 | 0.2466 | 0.0303 | 0.7231 | 940.0000 | 68.8883 | 60.0000 | 64755.0000 |


