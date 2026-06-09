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
  ├─⏸ A3 per-symbol lead-lag（建議下一步：amplify 已確認 alpha，basket 平均掉領先資訊）
  ├─⏸ A4 橫斷面 flow/vol proxy
  │     （目標 augmented+gate τ=0.7 穩健 net>0 / MI_LB≥~0.1；現仍 net<0、MI 0.034<0.1、sig_p 不顯著）
  └─⏸ B  RL（gate 過才做）：BTC v5+CS obs / window60 / d128 / bounded reward + abstention
```

## 狀態

- ✓ 裁決完成（null + A2）：cross-asset = **真 idiosyncratic alpha**（非巧合/非 beta/非 artifact），
  但**經濟上 sub-gate**（MI 0.034<0.1、net 仍負、sig 不顯著）→ P-METHO-01 未過、禁進 Phase B。
- ⏸ **首個 trial 後強制 STOP（現在）**：等用戶確認下一步（建議 A3 per-symbol lead-lag 抬 gross）。
