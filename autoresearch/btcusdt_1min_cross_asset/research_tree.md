# Research Tree — btcusdt_1min cross_asset

> 焦點 cross-asset campaign。承接 `btcusdt_1min_mcts_v5_bigwindow` gate 006b/c：
> cross-sectional 跨標的橫斷面 = 第一個真實新訊號（MI_LB WF 翻倍），augmented+信心門檻
> net −1.2（15% cov）距破成本牆一哩。目標：加深 CS 抬 gross → 穩健 net>0 → 投 RL。

```
root: [v5 closure — cross-asset 為前進軸; augmented+gate net −1.2 / 15% cov; gross 須抬升]
  │
  ├─⏸ A1 擴大 universe（core5 → 7-10 標的）
  ├─⏸ A2 beta-adjusted RelStr（純 alpha）
  ├─⏸ A3 per-symbol lead-lag（找領先 BTC 的標的）
  ├─⏸ A4 橫斷面 flow/vol proxy
  │     （A1-4 走序列聯合 gate，單變因，目標 augmented+gate τ=0.7 net>0）
  └─⏸ B  RL（gate 過才做）：BTC v5+CS obs / window60 / d128 / bounded reward + abstention
```

## 狀態

- ⏸ campaign 已建立（design.md），等開 `exp/btcusdt_1min-cross_asset` branch 啟動 Phase A。
