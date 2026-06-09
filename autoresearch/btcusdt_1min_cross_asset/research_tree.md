# Research Tree — btcusdt_1min cross_asset

> 焦點 cross-asset campaign。承接 `btcusdt_1min_mcts_v5_bigwindow` gate 006b/c：
> cross-sectional 跨標的橫斷面 = 第一個真實新訊號（MI_LB WF 翻倍），augmented+信心門檻
> net −1.2（15% cov）距破成本牆一哩。目標：加深 CS 抬 gross → 穩健 net>0 → 投 RL。

```
root: [v5 closure — cross-asset 為前進軸; 起點校正: augmented+gate net −1.2 = 未過 gate
       (負/IQR跨0/sig_p0.25不顯著/最可能 market-beta), 非「一哩」]
  │   【順序重排 2026-06-09：先裁決 alpha vs beta，再考慮擴大 universe】
  ├─⌛ null core5 raw + time-shuffle → MI_LB lift 應歸零（real vs DOF-artifact）
  ├─⌛ A2 core5 + beta-adjusted 殘差（剔市場共因子）→ 純 alpha（decisive）
  ├─⌛ A1 universe core5→9 + live-mask（存檔；加更多相關幣=更多 beta，不主導裁決）
  ├─⏸ A3 per-symbol lead-lag（找領先 BTC 的標的）
  ├─⏸ A4 橫斷面 flow/vol proxy
  │     （走序列聯合 gate，單變因，目標 augmented+gate τ=0.7 穩健 net>0 / MI_LB≥~0.1）
  └─⏸ B  RL（gate 過才做）：BTC v5+CS obs / window60 / d128 / bounded reward + abstention
```

## 狀態

- ⌛ Phase A 啟動：依 P-METHO-02/03 重排，null + A2（裁決 alpha vs beta）+ A1（存檔）背景跑中。
- ⏸ 首個 trial 後強制 STOP 等確認（A2/null 結果出來後）。
