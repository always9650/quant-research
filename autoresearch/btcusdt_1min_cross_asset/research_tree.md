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
  ├─✗ cost   decoupled+per-fold | maker(2bps) τ0.6 net +1.07 **4/4 ROBUST**; 但 +1bp 逆選擇(3bps) 翻 2/4 −0.27 | breakeven~2.5bps 刀鋒、零逆選擇容忍 → effectively NoGo | GateFail → [r](reports/cs_cost.md)
  ├─⊘ A4     橫斷面 flow/vol（未跑；cost gate NoGo 後無意義）
  └─⊘ B      RL（不投：執行成本無法靠 RL 改善 + saga RL 皆 collapse）
```

## 狀態：CLOSED（2026-06-10）

- cross-asset = **真 idiosyncratic alpha**（null+beta-adj 確證）但**經濟 sub-economic**：taker net 深負；
  maker net>0 僅在 ≤2.5bps+零逆選擇刀鋒，+1bp 翻負 → 不投 Phase B。
- 前進方向：更強訊號源（外圈 order book L2 / on-chain）把 edge 抬離刀鋒；仍先過離線 gate。見 closure.md。
