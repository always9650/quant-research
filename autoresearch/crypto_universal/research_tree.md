# Research Tree — crypto_universal

Campaign：跨標的通用交易法則（頻率/成本 regime × breadth × zero-shot universality）。
全程離線 Phase A（無 RL）；gates G1(cost-regime)→G2(zero-shot)→G3(breadth)→Q4(特化)。
立項論證與紅線見 [design.md](design.md)；繼承 lessons：L-KEMB-01~03 / L-CA03 / FOMC 四檢查。

```
A0 root：資料就緒（universe9 OHLCV + 1H/4H/1D resample）
└─✓ T001 | universe9 資料已全落地（免下載）；27 caches，1H gap≤0.19% | 發現 pooled_multisymbol col5≠Volume 隱患 | Keep → [report](reports/uni_001_a0_data.md)

G1 root：cost-regime scan（TSMOM family pooled，maker2/taker7 decoupled）
└─✓ T002 | 1H/4H/1D 存在 net@maker>0 且 ≥3/4 folds | **G1 PASS 決定性**：60/66 過 gate、breakeven 中位 60-90bps（vs 1min ~2.5）、失敗全集中 L=24h；對抗驗證排除 beta 嫌疑（corr≈-0.2~+0.08，residual Sharpe 1.2-1.55，去牛市 0.79-1.29）| Keep → [report](reports/uni_002_g1_tsmom.md)

✅ 用戶判讀（2026-06-11）：Q1=4H主力 / Q2=WF+末18月OOS / Q3=私有雲增量 / Q4=TSMOM族+vol-scaled returns
└─✓ T003 | SQL 增量至 2026-06-11（+13.4mo，alts4 補 Volume）+ G1 延長重驗 | G1 維持 PASS（55/66）；衰減裁決：L=72h 快速家族 2025-26 失效、L≥168h 健在（2026 H1 +22~31%）；npy-first 封存陷阱記錄 | Keep → [report](reports/uni_003_data_refresh_g1ext.md)

→ 進行中：A2（G2 zero-shot LOSO，dev = 起點→2024-12-11；OOS 2024-12-11→2026-06-11 不動）→ A3(G3 breadth) → A4(Q4 特化)
```
