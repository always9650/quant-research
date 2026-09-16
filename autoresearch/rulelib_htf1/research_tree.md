# Research Tree — rulelib_htf1（規則庫高 TF replay；零訓練）

ROOT：09-14 方案表第 3 項——把 S6 只在 15min 測過的 TA 規則拉到 4h / 1D / 1W × U9，加 W1 獨立性 gate 與家族層多重檢定，回答「趨勢 / 區間 / 突破」是不是 timeframe 問題。spec 凍結 44233e7。dev < 2024-12-11、統計窗 2020–24，零 frozen 讀取。

├─⚠ 儀器修正 | W1 日損益初版以決策日標記、規則損益以實現日標記 → 相關 0.05–0.18 全為 lag 假象（tsmom(40)@4h 對 W1 在 lag+1 為 0.70）→ 改以 ts+1 日對齊（`corr_w1`）並保留 lag0 讀數；1W 改用週一鍵對齊 → [p1](reports/rl1_p1_replay.md)
├─✓ P1 econ | 60 cells | **econ gate 21/60**：TREND（zz、tsmom、tsmom_long）於 4h / 1D 幾乎全過（maker Sharpe 0.9–2.2、p ≤ 0.005、年 4–5/5、幣 8–9/9）、BREAKOUT donch(20) 4h/1D 與 sr_breakout 1D 過；REVERSAL 0 過（sr_bounce 1D Sharpe 1.61 但 null p95 1.63 = 94% 多頭曝險的隨機對齊即有此 Sharpe；K 線四族 4h/1D 全負；rev1 每 bar 換手淨負；boll 全負）；1W 只有 tsmom(5)/(20) 過（p 0.002 vs α 0.004，邊界）
├─✗ P1 indep | 獨立性 | 4h / 1D 全部 econ 臂**與 W1 相關 0.29–0.76、最差 5% 日共現 3.5–11×** → 19 格冗餘（同一載體：多頭趨勢曝險）；1W tsmom(5)/(20) corr 0.31/0.18、最差 13 週零重疊（±1 週 1–2）形式上過 indep，但鄰參數 tsmom(10)（p 0.078）與鄰 TF 同臂皆未過 → **孤立峰不立案**；**立案 0/60**
├─✓ P2 MACD | 18 cells（09-16 補格；Binance Square 文章「crypto阿鬼」規則：zero / cross / 零軸分級 gated × 12/26/9、24/52/18 × 4h/1D/1W）| **econ 11/18、indep 1/18（1W gated 12/26/9 孤立峰）、立案 0/18**：零軸臂 4h corr 0.69 共現 10×；金叉臂標準參數 4h 換手 2.4×、Sharpe 0.57 不過，慢參數退化為一階動量全過 econ 但冗餘；文章的零軸分級 gated 是 18 格最高（4h 1.83 / 1D 1.62）但 = agree720 同構、corr 0.43–0.66 → [p2](reports/rl1_p2_macd.md)
├─✓ P3 sweep | 56 cells（09-16；lookback 小時 × Sharpe 甜蜜點，TSMOM H4/H24 × MACD zero/cross/gated，MACD 以 L*=argmax 一致率對映小時軸）| **甜蜜點 = 60–800h 高原**（<48h 反轉區、>1000h 衰減）；換算律 零軸 L*≈1.1×慢 span、金叉 L*≈訊號線 span（12/26/9@4h 的金叉 L*=40h 落反轉區故差）；W1 168h 在高原快側，同時鐘 336/720h 1.64/1.63 vs 1.19（dev 讀數、frozen 已消費、不改 L，慢載體掛 shadow）；全表 corr(W1) 0.3–0.7、共現 7–13× → 立案 0/56 → [p3](reports/rl1_p3_sweetspot.md)
└─○ 出水 | 無；規則庫淨產出 = W1 是趨勢族代表、日線反轉不成立 → [closure](closure.md)
