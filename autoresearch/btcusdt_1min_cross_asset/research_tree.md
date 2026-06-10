# Research Tree — btcusdt_1min cross_asset

> 焦點 cross-asset campaign。承接 `btcusdt_1min_mcts_v5_bigwindow` gate 006b/c：
> cross-sectional 跨標的橫斷面 = 第一個真實新訊號（MI_LB WF 翻倍），augmented+信心門檻
> net −1.2（15% cov）距破成本牆一哩。目標：加深 CS 抬 gross → 穩健 net>0 → 投 RL。

```
root: [v5 closure — cross-asset 為前進軸; 起點校正: augmented+gate net −1.2 = 未過 gate
       (負/IQR跨0/sig_p0.25不顯著/最可能 market-beta), 非「一哩」]
  │   【順序重排 2026-06-09：先裁決 alpha vs beta，再考慮擴大 universe】
  ├─✓ null core5 raw + time-shuffle | MI_LB lift +0.021→−0.0085 歸零 | 真實時間相依非 DOF-artifact | Keep → [report](reports/cs_null.md)
  ├─✓ A2 core5 beta-adjusted 殘差 | lift 剔 beta 仍 +0.0208≈raw, IQR 2.22→1.63↓ | 真 idiosyncratic alpha 非 beta（refute beta 假設） | Keep → [report](reports/cs_002.md)
  ├─✗ A1 universe9+live-mask | MI lift 略降 +0.0192, gross lift +0.58<core5 | 擴大=加 beta 稀釋 alpha，非槓桿 | Noise → [report](reports/cs_001.md)
  ├─✗ A3 per-symbol lead-lag | MI lift +0.0222≈A2, gross lift +0.99<A2, τ0.7 net −0.87 | basket 已捕捉領先資訊, 拆 per-symbol 稀釋 gross; A3-null 過 | Saturate → [report](reports/cs_003.md)
  ├─⏸ A4 橫斷面 flow/vol proxy（飽和後低優先；預期校準向）
  ├─◐ cost 敏感度 | decoupled maker(2bps) augmented τ0.7 net +0.27 / τ0.6 +1.07（baseline 仍負）| **conditional GO**：alpha 在 maker≤3bps+理想成交下跨 0；caveat IQR 未證不跨 0 + maker 理想化 | Keep → [report](reports/cs_cost.md)
  │     （coupled 測試是陷阱：降 cost 改 dp 標籤 → cov 崩 0；--exec-cost 解耦才正確）
  └─⏸ B  RL（conditional gate）：BTC v5+CS obs / window60 / d128 / maker cost / bounded reward + abstention
```

## 狀態

- ✓ 裁決完成（null + A2）：cross-asset = **真 idiosyncratic alpha**（非巧合/非 beta/非 artifact）。
- ✗ 特徵工程軸飽和（A1/A2/A3）：MI lift ~+0.021、taker net 仍負。
- ◐ **cost 敏感度 = conditional GO**：augmented τ0.7 net cost 曲線 −1.39(7bps)→−0.51(4bps)→**+0.27(2bps)**，
  breakeven ~3bps；baseline 在 maker 仍負 → 翻正來自 cross-asset alpha。**saga 首次 augmented net>0**。
  但非乾淨過 gate（IQR 0.82≈3×median 很可能跨 0 + maker 成交理想化未折讓）。
- ⏸ **STOP**：等用戶定 — A.補 per-fold robustness + 成交折讓（建議）/ B.直接進 Phase B（maker+abstention）/ C.結案 conditional。
