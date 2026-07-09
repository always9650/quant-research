# btcusdt_1min_gbdt_wf — Research Tree

Root：檢驗「OHLCV 衍生方向 rank-IC ~0.06 飽和」負結論在 v3 特徵 + walk-forward +
成本感知標籤三修正下是否成立（Layer 1 離線 probe，無 RL）。
繼承：`bclass/ic_composite.md`（XGB composite < 單因子）、`mcts gate_002`（WF 修正固定切分悲觀）、
`stat_tests/feature_stability_report.md`（47 stable 核心集）。

```
├─✗ T001 | HGB WF 3臂×5h×3c×4折 + 兩階段分解 + 預登記三重 gate | 0/15 GO：h=1 組合破天花板(G1+G2)但 G3 全滅 net≈−9bps；stable-47 in-spec 勝全集第四複現 (L-GW01) | GateFail → [report](reports/gbdt_wf_001.md)
```

Campaign 已結案（單 trial 收斂）→ [closure.md](closure.md)

## Backlog（先驗已再降，不建議投入）

- **v3 核心家族長窗延伸**：RSI_256/512/1024、Regime_Trend_1024 從未掃過。
  `v4_window_sweep_ic.tsv` 只涵蓋 V4 新家族（ATRNormReturn/Wavelet/Ehlers/Spectral，
  最強 ATRNormReturn_1440 @h=60 Test IC 0.0385 < 0.0577 天花板），但核心家族 IC 隨窗長
  單調上升（RSI_20 → RSI_100：0.049 → 0.058）——長窗延伸是未證偽的格子。
  **T001 後註**：h=240 方向兩層全死 + h≥30 composite 輸單因子 → 長窗格子先驗進一步
  走低，除非新資料模態否則不投。
