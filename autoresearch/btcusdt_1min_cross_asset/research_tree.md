# Research Tree — btcusdt_1min cross_asset

> 承接 `mcts_v5_bigwindow` gate 006b/c：cross-sectional 橫斷面 = 第一個真實新訊號。
> 目標：證 cross-asset edge > 成本 → 投 RL。詳述見 reports/、終態見 closure.md。

```
root: [v5 closure — cross-asset 為前進軸；006c「距破牆一哩」已校正為「未過 gate」(net 負/IQR 跨0/sig 不顯著)]
  │   【reorder 06-09：先裁決 alpha vs beta，再擴 universe】
  ├─✓ null   time-shuffle | lift +0.021→−0.0085 歸零 | 真實時間相依非 DOF-artifact | Keep → [r](reports/cs_null.md)
  ├─✓ A2     beta-adjusted 殘差 | lift 剔 beta 仍 +0.0208≈raw, IQR↓ | 真 idiosyncratic alpha 非 beta | Keep → [r](reports/cs_002.md)
  ├─✗ A1     universe9+live-mask | lift 略降, gross lift<core5 | 擴大=加 beta 稀釋 alpha | Noise → [r](reports/cs_001.md)
  ├─✗ A3     per-symbol lead-lag | lift≈A2, gross lift<A2 | basket 已捕捉領先, 拆 per-symbol 稀釋; A3-null 過 | Saturate → [r](reports/cs_003.md)
  ├─◐ cost   decoupled maker(2bps) | τ0.7 net −1.39→−0.51→+0.27, breakeven~3bps; baseline 仍負 | conditional GO（caveat: IQR/maker 理想化）| Keep → [r](reports/cs_cost.md)
  ├─⏸ A4     橫斷面 flow/vol（飽和後低優先）
  └─⏸ B      RL（conditional gate 過才做）：v5+CS obs / window60 / d128 / maker cost / bounded + abstention
```

## 狀態

- 特徵工程軸飽和（A1/A2/A3 收斂 MI lift ~+0.021）；cross-asset = 真 alpha 但 taker sub-economic。
- cost decoupled = conditional GO；**gate-robustness（per-fold + exec 0.0002/0.0003）確證中** → 定 GO vs 結案。
