# Research Tree — btcusdt_1hour macro_xasset

```
ROOT 假設：非同質 macro 資產（NQ/ES/GC/DXY/TNX）lead-lag 可抬 BTC 1h 方向 gross edge
（非又一個濾波器）。母體：cross_asset closure（同質籃子=濾波器，effectively NoGo, L-CA01~03）。
標籤/probe 沿 saga：dp_solver(0.0007/50/0.85) + GBDT + walk-forward K=3 + economic_ceiling。
窗口：2024-01-18 → 2025-05-02（yfinance 1h 實測硬上限 730d；非設計時的 2023-08），11,281 bars。
```

├─✗ T001 | A1 NQ/ES 股指族 lead-lag 抬 gross | aug<base（gross lift 0/3 與 1/3 fold 正；MI_LB lift 全負）；ES_Ret24→BTC fwd24 IC −0.12 僅 ~2σ 且 GBDT 不可用；baseline 自身 MI_LB<0（11K bars 小樣本過擬合） | GateFail → [report](reports/mx_001.md)
├─✗ T002 | A2 黃金 GC 避險輪動抬 gross | aug<base（0/3 與 1/3 fold 正；MI_LB lift 全負）；lead-lag max\|IC\| 僅 0.016≈噪音地板（弱股指一個量級）；避險輪動是低頻事件性、1h 連續特徵抓不到 | GateFail → [report](reports/mx_002.md)
└─✗ T003 | A3 DXY/EURUSD 流動性逆向抬 gross | aug<base（0/3 與 1/3；MI_LB 惡化最重 −0.014→−0.041）；DXY lead-lag IC −0.037（略強仍噪音）；流動性慢變數與 1h 取樣錯配 | **GateFail → §10 EARLY-ABORT**（3 連敗、3 獨立機制、根因結構性）→ [report](reports/mx_003.md)

══ CAMPAIGN CLOSED（effectively NoGo, 2026-06-11）══ 見 closure.md。A4(TNX/IXIC) 未跑（同質）；
未測：macro 過 v2 processor + IC top-k 深提取（mx_001b，open thread）。
