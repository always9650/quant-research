# Research Tree — xasset_daily_attention

ROOT 假設：跨標的 attention（crypto 池 + macro 載體 + FRED conditioning token）在日線配置層可產生 HGB 串接（A+）拿不到的表徵增量，並轉成超越 equal-weight TSMOM 的淨 edge。
窗口：dev 2019-09-10 → 2024-12-10（1,919 日）；OOS_START 2024-12-11 凍結不讀。

├─✓ P0 | 資料落地 + PIT 審計 + 週末量化 | 9 幣 1d/funding、9 ETF、5 FRED 落地；close 同源 med=0、shift 對齊 1.000、target 無前視；週末佔 RV 12–19%（日數 28.6%）；BTC 週末→週一 SPY gap ρ=0.25、盤中 ρ≈0（開盤已定價） | Keep → [audit](reports/p0_pit_audit.md) / [weekend](reports/p0_weekend.md)
├─✗ P1 | 三臂同讀出器 MI-LB（A/A+/C，7d T20 K3，8 真標籤×2h） | 24 格點 median 全 ≤ null p95、folds_pass 0；A+ ≤ A（串接稀釋）；讀出器需 temperature 校準（未校準 fold0 −0.74 為 regime 翻轉校準稅）；P1 flat 三臂通過 +0.57~0.63；P2 跨資產×跨時間正控制 C 訓練於 P2/patience12 fold1 +0.375、fold2 +0.089（架構有力）；C 真標籤 val CE ≈ ln3 | GateFail → [report](reports/p1_three_arm.md)
├─✗ P1-grid | 週末三網格 5d / drop_wkd（A/A+） | 36 格點同判 NoGo；drop_wkd gS +0.80 為刪週末序列偽像 | GateFail → [report](reports/p1_three_arm.md)
└─✗ P2 | C 臂歸因：T∈{5,20,60}、去 macro+cond、打亂 token | 三軸零增量（MI 全 null 帶內、val CE ≈ ln3）→ 時間軸/總經/token 對應皆非訊號源 | GateFail → STOP，P3/P4 不進 → [report](reports/p2_ablation.md)
