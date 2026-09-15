# Design — w1_resid1（W1 段級 meta-label × 1-min 殘差特徵 gate；零訓練）

> **預登記凍結（2026-09-15；用戶裁決「其餘同意」，方案表第 7 項）**。零 RL、零訓練、零 frozen 讀取（W1 dev 段 ts + 24h ≤ 2024-12-11）。
> 問題：09-14 對話的「W1 當訊號、1 或 5 分鐘當殘差特徵」在**配置層**的最後一格——在 W1 段決策時刻加入 1-min 尺度的殘差觀測（微結構 / 短視窗 vol / 短視窗有號動量 / 量），對段級標籤的邊際資訊是否 > 0。well_sat1 已判段內時點軸死；本井只問決策時刻的觀測邊際。
> 骨架：**wg12 模態 gate 逐字沿用**（K1 基線 = wg2 五段特徵 + 14 日線 + vol_size；HGB + temperature；label-roll null 20 + 同構平移 null 20；噪音錨 N0；植入控制），本井新增模態 **C6 = 1-min 殘差**，其餘臂不重跑。
> 打破的共同假設：「W1 的觀測只到 4h」→ 決策時刻讀 1-min。

## C6 特徵（≤ 8，決策時刻 dec = ts + 4h，只用 dec 之前已收盤的 1-min bar；PIT）
| 特徵 | 定義 |
|---|---|
| rv_1h_24h | log(RV_1h / RV_24h)，RV = 1-min log 報酬平方和 |
| rv_30m_24h | log(RV_30m / RV_24h) |
| dr_1h | v · r_1h（W1 方向化的最近 1h log 報酬） |
| dr_4h | v · r_4h |
| range_24h | (H_24h − L_24h) / C ÷ √RV_24h（範圍 / vol） |
| ofi_1h | Σ_{1h} sign(C−O)·Vol ÷ Σ_{24h} Vol（有號量代理） |
| vol_burst_1h | log(Vol_1h / (Vol_24h/24)) |
| jumps_4h | 最近 4h 內 \|r_1min\| > 3·σ_1min(24h) 的 bar 數 |

需 Volume 者用 `Datas/{SYM}_1min_OHLCV.npy`；缺 Volume 的幣該欄 NaN（由 gate 的 finite 遮罩處理）。

## Gate（wg12 §凍結原文）
- 母體 W1 dev 段、折 = wg8 三折；讀出器 = wg8 HGB + temperature；label = **y_net**（主）、**cs24**（主）、vs5（報讀）。
- Δ = MI(K1+C6) − MI(K1r_x)；**報讀 ≥ +0.005 且 > label-roll null p95 於 ≥ 2 折；立案 ≥ +0.01 且 3/3 折**；同構平移 null 20 抽為廣播膨脹防線；噪音錨 N0；植入控制 P3。
- 任一主 label 過立案線 → 升 P2（W1v2_full 之上 sizing / 棄權，沿 wg12 P2）；否則關閉。

## 預測（凍結）
- **P-1** y_net：C6 Δ < +0.005 全折（1-min 殘差對 24h 段損益符號無資訊；L-AA01 / L-V5G01 同構）。
- **P-2** cs24：Δ < +0.005。
- **P-3** vs5：C6 Δ 可能 ≥ +0.01（1-min RV 是 vol 狀態的直接觀測），但依 wg7 先例經濟層不會變現。
- **P-4** 植入控制過（儀器有力）；N0 Δ ≈ 0。
- **P-5** 主 label 不立案 → 「W1 + 1-min 殘差」配置層關閉，方案表第 7 項收口。

## STOP
P0（C6 覆蓋 / PIT 審計）→ P1（C6 + N0 + 植入）→ report → STOP。工具 `tools/well_gen/w1r1_c6.py`（掛入 wg12 harness）。
