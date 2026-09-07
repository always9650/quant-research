# Research Tree — well_gen7（vol 狀態 label 井；北極星 (a)，用戶裁決順序第一）

ROOT：label = 二階量（vs5 = log(RV_fwd5/RV_60) 三分位；rev24/rev72 = W1 訊號翻轉）而非報酬正負號；載體 = W1 於 USDT-M 永續，只作 sizing / 棄權；旗標 = PIT 排程日曆（分層 + 特徵）。零 RL、零 frozen 讀取（dev ≤ 2024-12-10）。spec 凍結 b261ee0。

├─✓ P0 | 資料與旗標 PIT 審計 | FOMC/CPI/NFP/expiry 全工作日且 ≤ dev（演講 12 日週六屬實）；折 cut 命中 S1 encoder 快取；vs5/rev 無前視 sanity 過；surprise 無 PIT 來源不用 | Keep → [report](reports/wg7_p0_audit.md)
├─✓ P1 | A / A+ / S × vs5 / rev24 / rev72 × fomc in/out（null 20） | vs5 A +0.015（2/3 折）、rev24 A +0.046（3/3）、rev72 A +0.079（3/3）→ 三 label Go(A)；A+ ≤ A（旗標稀釋 −0.005～−0.013）；S ≤ A；fomc 分層無差 | Go → [report](reports/wg7_p1_probe.md)
│  ├─✓ P1_flat | 三臂 3/3 | 讀出管線有效 |
│  ├─✓ P3 植入 vol regime | sc 0.6/1.6 弱過（fold0 +0.017）；sc 0.4/2.5 三折 +0.066/+0.217/+0.327 | CtrlPass（可學） |
│  └─✗ 旗標邊際 | A+ − A 全負；fomc_in vs5 MI ≈ 0 | P-1 後半不成立 |
└─✗ P2 | 經濟 gate（W1 12,793 段，mf 主讀數，shuffled-multiplier null 300） | sizing f(P_high) Δ −0.047 / −0.018 ≤ null；模型棄權 rev24 −0.149 / rev72 −0.027 ≤ null；**日曆棄權 fomc D−1..D0 Δ +0.431 > null p95 0.086、ex-2021 +0.191 > 0.113、3/4 年** = 記錄件同資料複現（升息循環掛鉤，零模型） | GateFail（label 路）→ [report](reports/wg7_p2_econ.md) · [closure](closure.md)
