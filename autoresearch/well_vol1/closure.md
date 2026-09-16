# Closure — well_vol1（短視界 vol 前線井）

> **CLOSED — GateFail@P2（2026-09-16）**。零 RL、零 frozen。spec 3b67bf0。campaign #66。
> (Q-A) 4h / 1h vol 可預測性超過 HAR / DVOL 多少 → 能，但增量全在 1-min 子小時 RV；(Q-B) 短 vol 反向 bracket 能否變現 → 否（第四次），且低 vol 狀態本身是反選擇。

## P4 裁決表
| P0 階梯 | P1 無條件 | P2 三 gate | P3 | 結論 |
|---|---|---|---|---|
| L2+1m > HAR > L0 > DVOL（4h）；L2 金字塔 ≈ HAR | 21/21 格 BTC/ETH 淨負 | 0/45；預測 ≈ N0 ≈ 隨機、**狀態 < 隨機** | 記錄件 corr ≈ 0、疊加 CI 含 0 | **L-WV1-01：短 vol 反向 bracket 載體收口** |

## 終態
- **P0**：對齊 / 重建 1.0000、標籤 200/200、PIT 50/50。L2+1m 六格全勝 HAR-full（ΔQLIKE +0.001～+0.038、ΔAUC +0.015～+0.033 ≫ 錨 ≤0.003）；+ivrv ≤ 錨；L0–L2 全勝 DVOL（4h）、24h DVOL AUC ≈ HAR；HAR(w) 隨 w 單調變差、w=20 最佳；1h 時鐘預測面不優。
- **P1**：21 格 s=2 BTC/ETH 全負（−3～−18 bps/筆）；gross ≈ 0、虧損 = 成本幾何（TP 11–35%、到期 taker 50–84%）；逆選擇 −1.4～+0.6；單側 fade-trend 更差 −6.5。
- **P2**：0/45。狀態 gate（最低 rv168）78% 低於隨機中位、2% 超 p95；預測 gate ≈ N0 ≈ 隨機；pred > state（CI 排除 0 於 24/45）只是把反選擇修回隨機；q=0.9 五格正皆孤立峰；H1 net 更差。

## 預測對照
P-1 半 ✓（**+1m 反預測**）；P-2 ✗；P-3 前半 ✓；P-4 net 負 ✓、逆選擇 ✗；P-5 GateFail ✓ 但機制反（狀態 < 隨機、預測 > 狀態）；P-6 前半 ✗；P-7 ✓；P-8 ✓。

## 可帶走的事實
1. 4h vol 的可學增量在 1-min 子小時 RV，不在 4h 金字塔；與 L-W1R1-01 互補（1-min 只對 ≤4h 視界有價值）。
2. HAR 三 lag（t / 24h / w=20）是價格內 vol 預測骨幹；slide_window 越長越差。
3. DVOL 在 4h 輸任何 trailing 量、24h ≈ HAR：市場隱含無價格內之外資訊；VRP 使校準版更差。
4. 反向 bracket 的虧損是成本幾何，vol 預測改不了「回到 C」的機率。
5. 低 trailing vol 是短 vol 載體的反選擇（vol 均值回升）；trailing-vol 分位規則必配同數量隨機 null。

## 儀器教訓
HGB 回歸對 iid 噪音錨近乎免疫（≤0.002）→ ΔQLIKE 配 BTC/ETH × 折符號一致；4h H/L 會計對「回到 C」TP 是幻影（樂觀偏誤 −36～−237 bps）→ 替身層保守會計 + 真實路徑偏誤校正；log(0) 平坦視窗先轉 NaN。

## Open threads（不自動開）
1-min 子小時 RV 的 vol 增量只在出現不靠「回到 C」的載體（選擇權，範圍外）時重讀；雙側同持 / s=1 皆負不開。
