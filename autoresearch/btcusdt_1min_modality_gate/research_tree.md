# Research Tree — btcusdt_1min_modality_gate

> 新資料模態離線 oracle-MI gate 篩選(監督 saga 後首個新訊號 campaign)。
> 零 RL、零部署宣稱、HGB fits=0。判準與載體見 [design.md](./design.md)(FROZEN 2026-07-28)。

## 樹

```
根:mcts_oracle 根因 A(observation 缺訊號)→ Tier 1 = 新資料模態
├── 裁決點:gate 門檻三級凍結(報讀 0.05 / 立案 0.1 / 重建 0.3,套 ΔMI_excess)✅ design §0
├── S0 smoke 錨 ✅ ALL PASS(0.01351 / 0.05911 精確重現;KSG ratio 1.04;noise excess +0.0004)
├── M2 aggTrades 逐筆衍生 ✅ NoGo(excess +0.0049;單獨全 ≤0.0048 = L-MO19 推廣到逐筆面)
├── M1 OI 5min(OQ-26)✅ NoGo(excess +0.0045;positioning 全家族 funding 死法;12h/1D 撞地板)
├── M3 DXY 日線 ✅ NoGo(excess +0.0004 = 純噪音錨同值;單獨 0.029 = 廣播膨脹 artifact)
└── 判定樹 → ✅ L-MG01:觀測模態軸(免費域)關閉
```

## 狀態

| 節點 | 狀態 | 讀數 |
|---|---|---|
| design FROZEN | ✅ 2026-07-28 | — |
| S0 smoke | ✅ ALL PASS | RSI_100 0.01351 / 1D 0.05911 精確;noise excess +0.0004 |
| M2 | ✅ NoGo | ΔMI_excess +0.0049(n=195,780) |
| M1 | ✅ NoGo | ΔMI_excess +0.0045(n=654,025);OQ-26=否 |
| M3 | ✅ NoGo | ΔMI_excess +0.0004(n=687,639) |
| 判定 | ✅ **L-MG01** | 三模態全 < 報讀線 1/10;見 [closure.md](./closure.md) |

## 開檔核對記錄(design 前置)

- gate 門檻原文:mcts_oracle closure「過 ~0.1 才進 RL」+「重建門檻 0.3」;oracle_mi_tf.py Go≥0.05/borderline≥0.025;calib_tape「≥0.3」判定為引述時誤植重建門檻 → 三級制以 mcts_oracle 為準源。
- MI 估計器準源:`joint_v3_mtf_funding.py` 之 mutual_info_classif(D60 valid parquet,best_target_flat);baseline 0.0135 = RSI_100(n=687,639)。
- oracle parquet 已存(1MIN D30/60/120/240 × train/valid/test;4h/1D valid)→ 1MIN DP 重算 = 零。
- aggTrades 303 日檔在位(valid 段 142 日,l2_exec 事件日采樣,偏差記錄)。
- L-MO19 原文範圍(obs_edge closure + taker_flow_oracle_gate.py):spot klines 聚合 ti/rolling/netflow/vol_z ≤0.0025 NoGo;逐筆 size/intensity 維度不在否定範圍。
- M1 取得性:data.binance.vision DNS 污染(→0.0.0.0)為 obs_edge「沙箱封鎖」真因;`curl --resolve`+65.9.180.6 實測 200;歷史起始 2020-09-01。
- M3 取得性:macro/DXY_1h.parquet 起自 2024-01(730 天限制)與 DEV 零重疊;yfinance 日線 2017-08~2021-12 共 1114 bars 實測可得。
