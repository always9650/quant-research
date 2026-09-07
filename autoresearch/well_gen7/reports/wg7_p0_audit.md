# P0 — 資料與排程旗標 PIT 審計（well_gen7）

日線 panel `panel_7d_s1`：days=2551（2019-09-10 → 2026-09-03），dev rows（≤ 2024-12-10）= 1919；post-dev rows 不讀。
W1 段表：`wf1_run.build_segments_full` 截 ts + 24h ≤ 2024-12-11（σ* 只用 dev 中位）。

## 1. 排程旗標 PIT 審計（全部為事前公佈日曆）

| 旗標 | 來源 | 原始 n | dev 內 n | 首 / 末 | 週末數 | > dev 剔除 | 事前可知性 |
|---|---|---|---|---|---|---|---|
| fomc | Datas/FOMC_events.csv（scheduled） | 65 | 62 | 2017-02-01 / 2024-11-07 | 0 | 3 | 會期於前一年公佈 |
| cpi | BLS archive 檔名 dates_cpi_bls.txt | 72 | 71 | 2019-01-11 / 2024-11-13 | 0 | 1 | BLS 年度發布日程前一年公佈 |
| nfp | BLS archive dates_nfp_bls.txt | 72 | 72 | 2019-01-04 / 2024-12-06 | 0 | 0 | 同 BLS |
| speech | Fed Board 演講存檔 dates_fed_board_speeches.txt | 311 | 311 | 2019-09-04 / 2024-12-03 | 12 | 0 | Fed 官網通常提前數日公告（弱 PIT，作對照） |
| powell | 同上（Powell 子集） | 41 | 41 | 2019-10-04 / 2024-11-14 | 1 | 0 | 同上 |
| expiry | 每月最後週五（確定性） | 96 | 95 | 2017-01-27 / 2024-11-29 | 0 | 1 | 日曆確定性 |

判讀：FOMC / CPI / NFP / expiry 週末數 0 通過；Fed 演講 12 日落週末（週六研討會，存檔屬實、非解析錯誤）——演講旗標本就是弱 PIT 對照臂，保留並記錄。FOMC 2024-12-18 起與 2025 會期剔除（> dev），unscheduled 會議 2 場不列。
CPI surprise（actual − consensus）：本環境無 PIT consensus 存檔（ForexFactory 歷史 JSON / Trading Economics 需付費 key），**不使用**，A+ 只含日曆旗標——依預登記記錄。

## 2. 旗標特徵矩陣（dev 列）

| feature | mean | n_rows>0 |
|---|---|---|
| fomc_rel-2 | 0.021 | 41 |
| fomc_rel-1 | 0.021 | 41 |
| fomc_rel+0 | 0.021 | 41 |
| fomc_rel+1 | 0.021 | 41 |
| fomc_rel+2 | 0.021 | 41 |
| cpi_rel-1 | 0.033 | 63 |
| cpi_rel+0 | 0.033 | 63 |
| cpi_rel+1 | 0.033 | 63 |
| nfp_rel-1 | 0.033 | 63 |
| nfp_rel+0 | 0.033 | 63 |
| nfp_rel+1 | 0.033 | 63 |
| speech_d0 | 0.161 | 309 |
| speech_d1 | 0.161 | 309 |
| powell_d0 | 0.021 | 41 |
| expiry_d0 | 0.033 | 63 |
| expiry_d1 | 0.033 | 63 |
| days_to_fomc | 0.518 | 1878 |
| days_since_fomc | 0.511 | 1878 |
| days_to_cpi | 0.431 | 1856 |
| days_to_nfp | 0.427 | 1856 |

fomc_window（D−E ∈ {−1, 0}）dev 日數 = 82（0.043 of days）→ 分層 in 的資產列 ≈ 738。

## 3. WF 折界（同 xasset / ssl，K=3 expanding，purge 5）與各折 fomc_window 列數

| fold | train | valid | cut（決策點）| 快取 encoder | valid fomc_in days |
|---|---|---|---|---|---|
| 0 | 2019-09-10→2020-12-26 | 2021-01-01→2022-04-25 | 2020-12-27 00:00:00+00:00 | ✓ enc_S1_main_T60_cut1609027200.pt | 20 |
| 1 | 2019-09-10→2022-04-20 | 2022-04-26→2023-08-18 | 2022-04-21 00:00:00+00:00 | ✓ enc_S1_main_T60_cut1650499200.pt | 22 |
| 2 | 2019-09-10→2023-08-13 | 2023-08-19→2024-12-10 | 2023-08-14 00:00:00+00:00 | ✓ enc_S1_main_T60_cut1691971200.pt | 20 |

## 4. Label 統計（dev）

- vs5 = log(RV_fwd5/RV_60)：有效比例 0.799，mean -0.361，sd 0.622，p10/p50/p90 -1.14/-0.35/+0.39（負偏 = 5 日 RV 對 60 日 RV 的 Jensen 效應，三分位在 fold-train 內定）
- rev24：有效 0.954，P(flip)=0.182
- rev72：有效 0.954，P(flip)=0.412
- vs5 5 日自相關（跨資產均值）= +0.295（非重疊）

無前視 sanity：corr(vs5[D], |ret1[D+k]|) 應在 k=1..5 為正、k=0/6 近 0 或弱正（vol 聚集）

| sym | k=0 | k=1 | k=5 | k=6 |
|---|---|---|---|---|
| BTCUSDT | +0.078 | +0.396 | +0.387 | +0.081 |
| ETHUSDT | +0.093 | +0.385 | +0.385 | +0.122 |

## 5. W1 段表（dev）
- 段數 19978，2017-09-16 → 2024-12-09，symbols 9，funding 覆蓋 0.780
- W1 sign-only maker 日 Sharpe（dev）= 0.979（記錄件 1.06 用 dev 截斷序列自 L168 起算的段相位；本井沿用 wf1_run 正典段表（自 L720 起、σ* dev 中位），相位不同致 0.98 vs 1.06，P2 一律以本段表為基準）
- 段相位（bar open 時）分佈：{0: 665, 4: 3780, 8: 479, 12: 771, 16: 4742, 20: 9541}；20:00 段（訊號於 00:00 收盤成立）sign(r168h, 4h) vs 日線 sign(r7)（row D）一致率 = 1.000（n=8780）
- P2 對映規則：段決策時刻 = ts + 4h；使用最後一個 D+1 00:00 ≤ 決策時刻 的日線列機率（最多 20h 陳舊，PIT 安全）

## 6. S 臂（ssl S1 凍結嵌入）語料覆蓋
- 語料 cut 2024-12-11 00:00；dev 日×資產有 60-bar 視窗的比例 = 0.898

## 7. 紀律
- 零 RL、零 frozen 讀取；label 視界（vs5=5 日、rev72=3 日）≤ purge 5；旗標全為日曆偏移量；surprise 未用（記錄）。
