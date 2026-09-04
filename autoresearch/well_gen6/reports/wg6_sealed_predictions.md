# wg6 封存窗一次性讀取 — 讀前預測（凍結於執行前，2026-09-04）

用戶授權（2026-09-04）一次性讀取 2024-12-11 → 2026-06-11 的 PIT 池；規則與 universe 定義沿用 design.md，不改。讀後該窗對 PIT 池即消費。
已知錨：U9 現貨 OOS（uni_007）net@maker +12.6%/yr、Sharpe 0.219、breakeven 9.5 bps；W1v2 frozen fadj +0.351。

| 預測 | 內容 |
|---|---|
| P-S1 | U9（perp）Sharpe_maker 落 0.0–0.4，與 uni_007 同級（窗口內 W1 家族衰減已知） |
| P-S2 | PIT_top9 ≈ U9 ±0.2；倖存者成分在此窗**不會**再現（倖存者效應屬 2021 特徵） |
| P-S3 | PIT_top40 × overlay Sharpe_maker 0.2–0.6，**不超過 U9 + 0.3**；廣度在弱期不救 Sharpe |
| P-S4 | 4 折（18 個月切 4 段）net@maker 正 ≤ 2/4；null p95 仍 0.3–0.8（beta 帶） |
| P-S5 | 下市檔數 > dev（SETTLING 129 多在此窗），short 腿仍正 |
