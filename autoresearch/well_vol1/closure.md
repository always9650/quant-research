# Closure — well_vol1（短視界 vol 前線井）

> **CLOSED — GateFail@P2（2026-09-16）**。零 RL、零 frozen（dev < 2024-12-11）。spec 3b67bf0。campaign #66。
> 問題：(Q-A) 未來 4h / 1h 的 vol 可預測性超過 HAR-RV 與 DVOL 隱含多少；(Q-B) 不帶方向觀點的**短 vol 反向 bracket**（OCO 雙向限價、TP 回 C、停損 2g、1-min 穿越成交）能否變現。答案：**(Q-A) 能——但增量全在 1-min 子小時 RV，HAR 三 lag 已吃掉金字塔；(Q-B) 否——第四次「vol 可預測、載體不可變現」，且低 vol 狀態本身是反選擇。**

## P4 裁決表
| P0 階梯 | P1 無條件 | P2 三 gate | P3 | 結論 |
|---|---|---|---|---|
| L2+1m > HAR-full > L0 > DVOL（4h）；L2 金字塔 ≈ HAR | 21/21 格 BTC/ETH 淨負 | 0/45；預測 ≈ N0 ≈ 隨機、**狀態 < 隨機** | 記錄件（corr ≈ 0、疊加 CI 含 0） | **L-WV1-01：短 vol 反向 bracket 載體收口；vol 前線於 4h / 1h 價格內觀測層剩餘 = 1-min RV 子小時結構（預測面）** |

## 終態
- **P0**：對齊 / 重建 1.0000、標籤 200/200、PIT 50/50。主臂 4h/t=4h：HAR-full 對 L0 ΔQLIKE +0.05～+0.19（六格）；L2 金字塔對 HAR 符號不一（Gate-P0(a) FAIL）；**L2+1m 六格全勝 HAR**（QLIKE +0.001～+0.038、AUC +0.015～+0.033 ≫ 錨 ≤0.003）；+ivrv ≤ 錨；L0–L2 全勝 DVOL（4h；DVOL AUC 0.57–0.59），24h DVOL AUC 0.62–0.65 ≈ HAR；slide_window：HAR(w) 隨 w 單調變差、w=20 最佳、HAR-full ≈ 最差單 w；1h 時鐘預測面不優於 4h（ΔAUC −0.004）。
- **P1**：三臂 21 格 s=2 BTC/ETH 全負（−3～−18 bps/筆）；gross ≈ 0、虧損 = 成本（到期 taker 腿 50–84%）；逆選擇 −1.4～+0.6 bps（限價遠離 touch）；單側 fade-trend 更差 −6.5；真實 1-min 於 t=4h 勝偏誤校正替身 = 短視界回歸結構存在但只讓虧損變小；4h 會計偏誤保守 +24～+31 / 樂觀 −36～−237 bps（同 bar TP 幻影）。
- **P2**：0/45。最佳變體三折全選 L2+1m。**狀態 gate（最低 trailing RV_168h）135 格折 78% 低於隨機中位、2% 超 p95**：低 vol → g 小 → 成交多、停損多 = vol 均值回升的反選擇；預測 gate ≈ N0 gate ≈ 隨機（30% / 35% 超 p95）；pred − state ΔSharpe CI 排除 0 於 24/45 = 預測器只把反選擇修回隨機；HAR gate 亦劣於隨機；q=0.9 五格正皆孤立峰（q 單調 ✗、年 2/4）；H1 net 1/9 高於 4h、Sharpe 8/9（腿數平滑）。
- **P3**：記錄件 corr(W1, ts+1) 0.00–0.03、疊加 −0.03～−0.33 CI 含 0。

## 預測對照
P-1：L2≈HAR ✓、**+1m ≤ 錨 ✗（反預測，六格全勝）**、+ivrv ≤ 錨 ✓；P-2 ✗（w=20 最佳、單調變差、HAR-full 非最佳）；P-3 前半 ✓、後半半 ✓（L2 24h 仍勝、HAR 不分）；P-4 gross 正半 ✓、net 負 ✓、k=1.5 <30% ✓、逆選擇 −3～−8 ✗（實 −1.4～+0.6）；P-5 GateFail ✓ 但機制反預測（狀態 gate < 隨機、預測 > 狀態）；P-6 前半 ✗ 後半半 ✓；P-7 不出水 ✓；P-8 ✓✓。

## 可帶走的事實
1. **4h 視界 vol 的可學增量在 1-min 子小時 RV**（rv_1h/24h、rv_30m/24h、跳躍數），不在 4h 金字塔；與 L-W1R1-01（24h 段級零邊際）互補：1-min 觀測只對 ≤4h 視界的 vol 有價值。
2. **HAR-RV 三 lag（t、24h、w=20 bars）是價格內 vol 預測的天花板骨幹**；slide_window 越長越差。
3. **DVOL 隱含在 4h 尺度輸給任何 trailing 量、在 24h 尺度的相對排序 ≈ HAR**：市場隱含沒有價格內資訊之外的東西（呼應 L-WG12-01）；30 日 VRP 使校準版（L3c，非預登記）更差。
4. **短 vol 反向 bracket 的虧損是成本幾何**：TP 只 11–35%、到期 taker 腿 50–84%；vol 預測改變不了「限價回歸 C 的機率」。
5. **低 trailing vol 是短 vol 載體的反選擇**（vol 均值回升），level-matched 對照第一次量到「狀態 gate 比隨機更差」；任何以 trailing vol 分位當 sizing / 棄權的規則要先過同數量隨機 null，不能假設 vol 聚集 = 可用。

## 儀器教訓
HGB 回歸對 iid 噪音錨近乎不敏感（錨 ≤ 0.002）→ ΔQLIKE 宣稱必配 BTC/ETH × 折符號一致性；4h H/L 會計對「回到 C」型限價 TP 是幻影（樂觀偏誤 −36～−237 bps），bracket 類載體的替身層須用保守會計 + 真實路徑偏誤校正；log(0) 平坦分鐘視窗須先轉 NaN（否則 nanstd → NaN、植入失效）。

## Open threads（不自動開）
- 1-min 子小時 RV 對 ≤4h vol 預測的增量（統計面真、經濟載體未定）：只在出現不靠「回到 C」的 vol 載體（選擇權，用戶已裁決範圍外）時重讀。
- 雙側同持（做市 / 庫存類）與 s=1 靈敏度皆負，不另開。
