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

G2 root：zero-shot universality（LOSO，dev only）
└─✓ T004 | K−1 訓練可轉移第 K 標的 | 形式 PASS（8/9 net>0、ratio 1.59）；**深層發現：零參數規則 +44.5bps = 4× GBDT(+11.1，未脫 24-offset pooled null)** → 通用載體=規則，ML 無增量（composite ceiling 跨設定複現）| Keep → [report](reports/uni_004_g2_loso.md)

G3 root：breadth（B_eff，策略報酬相關）
└─✓ T005 | crypto 高相關恐假 breadth | **PASS**：ρ̄=0.321、B_eff=2.52>2；組合 Sharpe 0.94 vs median 0.66（1.42×）；TRX 三度墊底 | Keep → [report](reports/uni_005_g3_breadth.md)

A4（Q4 特化，無殺點）
└─✓ T006 | per-symbol calibration 有無增量 | 閾值=噪音（global τ*=0，sym_τ 3/9）；**vol-sizing +10.3pp median 8/9 穩健**（vol-managed momentum 文獻一致）→ 冠軍=rule+vol overlay | Keep → [report](reports/uni_006_a4_specialize.md)

最終 OOS（凍結一次性，2024-12-11→2026-06-11）
└─✓ T007 | 18mo OOS 不否證 | net@maker +12.6%/yr Sharpe 0.219（**saga 首次 OOS 淨正**，taker 亦正）；但 oos/dev ratio 0.18≪0.7、t≈0.27 不顯著；2025 −10.4% / 2026H1 +33.8% 符合衰減結構 | Keep → [report](reports/uni_007_final_oos.md)

⏹ Phase A 結案：G1/G2/G3 全 PASS + A4 定冠軍 + OOS 不否證但不加冕。
   建議：不投 Phase B RL；走 live 監測 / 擴 universe / 慢速第二載體（見 closure.md）
```

## 結案後補測（2026-09-03，mcts_oracle 後續輪 §B；spec `../btcusdt_1min_mcts_oracle/PROMPT_rule_exit_regime.md` 958fadc）

```
regime gate × 冠軍載體（dev < 2022-01-01 依紅線；2022-01-01～2024-12-10 未讀；OOS 未重讀；零訓練）
└─✗ T008 | vol 三分位 / trend×vol 四象限條件化 premium 是否超 block-shuffled regime null | ≥3/4 折超 null **0/7**（BullHigh 2/4、四折同號；Bear 象限 premium −0.6~−3.1）；vol regime 持出可測 AUC 0.71–0.80 | regime gate 軸對此載體關閉（dev<2022 窗）→ [report](reports/regime_tsmom_gate.md) · L-RX01
└─✗ T009 | addendum（09-04 裁決，spec §C.2 dea2c9a）：窗擴至自身 dev < 2024-12-11（OOS 仍不讀）複測 BullHigh 2/4 | 0/7 復現；BullHigh 3/4 正但 1/4 超 null（含 2022 熊市之折 −0.60）、Bear 象限 7/8 負；全窗 Sharpe@maker 1.201（=closure dev 1.20）| **regime gate 軸終局關閉**（dev 級證據）→ [report §7](reports/regime_tsmom_gate.md)
```
