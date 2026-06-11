# Research Tree — btcusdt_1min_kronos_embed

Campaign：Kronos **hidden-state-as-embedding（路徑 B）** vs 已結案的 forecast-as-feature（路徑 A）。
核心問題：embedding 是否帶有「純量 forecast 證明沒有」的增量非線性 MI，且增量於 v5+CS baseline？
停損點：Phase 2 增量 MI gate（不投 RL）。Baseline 凍結參考 git `ef0bf5e`。

Gate 判準（承接 L-KRONOS-09 / cross_sectional_probe）：
- 主信號 = **MI_LB 增量（Barber-Agakov 下界）** Δ(aug−base)，須 **明顯超 shuffle-null Δ**（噪音地板）。
- 次要 = balanced_acc Δ、per-anchor horizon-D net_edge（bps，扣 round-trip cost）。

```
T0a root：量化消毒（encode→decode 重建是否抹平 7bps 微結構）
└─ ✓ T0a | close 1-bar return recon corr=+0.973（n=300 window）；量化保留微結構，7bps 風險解除 | PASS

T1/2 root：BTC 單標的臂（null 對照）— v5+CS vs +Kronos embed(base d_model=832, PCA64), 7636 anchor, 4-fold WF
└─ ✗ T1 | ΔMI_LB D60=+0.0062 D240=+0.0033；絕對 MI_LB 兩臂皆負（bal_acc~0.36≈隨機）| 需 null 裁決
   ├─ ✗ T1-shufNull | 3-offset null：D60 {+0.0105,+0.0188,+0.0092} D240 {+0.0006,+0.0151,+0.0171}
   │        → 真實 Δ 落在 null 分布內；正 Δ 是 GBDT 自由度/正則化 artifact | **NoGo（單標的臂）**
   └─ ✓ T1-posCtrl | v5→+CS（已知真訊號）D60 Δ=+0.0131 vs null −0.0141（分離 0.027）
            → probe 在 n=7636 有偵測力，排除 underpowered 疑慮；NoGo 升級可信 | PASS

T3 root：cross-sectional 臂（賭注）— core5 per-symbol embedding 橫斷面（rel=BTC−alts mean + basket），6400 全齊 anchor
└─ ✗ T3 | real ΔMI_LB D60=+0.0058（null {−0.012~+0.008} 內）D240=−0.0096（為負）；
         bal_acc Δ 全負、net_edge 深負；無 posCtrl 式分離 | **NoGo（CS 臂）→ campaign 結案** → [closure](closure.md)
```

## 結論（單標的臂）

**單標的 NoGo（嚴格，shuffle-null 裁決）**：Kronos hidden embedding 在 BTC 單標的方向上零真實增量 MI。
三方一致：路徑 A 結案（純量 IC 強 MI 負）、DPI（單標的有界、天花板 ≪ 7bps cost）、專案既有單標的 cost wall。
→ 路徑 B 假設「embedding 救回 forecast 丟掉的非線性」在單標的上**證偽**。賭注全押 cross-sectional 臂。

## 方法學註記

- 噪音地板：此 probe 設定（7636 anchor / 4-fold / 169–233 feat / GBDT）的 shuffle-null ΔMI_LB ~0.01–0.025。
  → cross-sectional 臂的真實 Δ 必須**明顯超過其自身 shuffle-null**才算真訊號。
- 工具：`tools/kronos_embed/extract_kronos_embed.py`（decode_s1 hidden state, lookahead-safe, 無生成）、
  `tools/kronos_embed/kronos_embed_probe.py`（stride-safe MI_LB 增量 + shuffle-null）。
