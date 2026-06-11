# uni_002 — Phase A1（G1）：cost-regime scan，純規則 TSMOM family

> 日期：2026-06-11　|　decision：**Keep（G1 PASS，決定性）**　|　工具：`tools/universal_probe/tsmom_scan.py` + `g1_decompose.py`
> 完整 grid：[uni_002_g1_grid.tsv](uni_002_g1_grid.tsv)（66 combos × 全指標 + per-fold）

## 1. 假設與 Gate

design.md §2 G1：gross edge ~ σ·√D 隨 horizon 成長而 cost 固定 → 1H/4H/1D 應存在 (freq, lookback, hold) 使 **net@maker2 > 0 且 n_pos_folds ≥ 3/4**。失敗 = campaign NoGo（最便宜殺點）。

## 2. 方法（全離線、無擬合）

- Signal：每 H bars rebalance，`sig = sign(C_t − C_{t−L})`，持有 ±1 至下次 rebalance；訊號用 bar t 收盤、自 t+1 起賺報酬（無 look-ahead）。
- Pooled：universe9 等權平均 per-bar 策略報酬（標的依上市日動態進出池）。
- Cost decoupled（L-CA03）：gross 零成本計算；成本只經 turnover 收（per-side bps × |Δpos|，翻倉=2）。`breakeven_bps = 1e4·Σgross/Σturnover`；`net@c = breakeven − c`。
- Grid：freq {1H,4H,1D} × L {24,72,168,336,720,2160}h × H {4,24,72,168}h（有效 66 combos）。
- Robustness：4 等長時段 fold（~23 個月/fold）+ FOMC 四檢查（per-year / median per-symbol / %pos / 去 2020-21 牛市）。

## 3. 結果：G1 PASS——不是單格通過，是整個 family 通過

| freq | breakeven 中位數 | 最大 | combos net@maker>0 | gate 過（且 ≥3/4 folds） |
|---|---|---|---|---|
| 1H | **63.9 bps** | 384 | 22/24 | 22 |
| 4H | **59.7 bps** | 458 | 22/24 | 21 |
| 1D | **90.5 bps** | 433 | 17/18 | 17 |

- **60/66 過 gate；61/66 連 net@taker7 都 > 0**。對照 1min cross_asset 結案的 breakeven ~2.5bps（零逆選擇容忍）：**cost/edge regime 改善 25–180×**，design 的頻率/成本假設成立。
- 失敗的 6 個 combo **全部是 L=24h**（最短 lookback，短期反轉區）——失敗有結構（lookback 太短），非隨機散佈，反證其餘 ridge 非雜訊挑選。
- Sharpe@maker 頂部（皆 4/4 folds）：

| freq | L | H | net@maker bps | Sharpe@maker | turn/yr | %pos years | %pos sym | 去牛市 ann（Sharpe） |
|---|---|---|---|---|---|---|---|---|
| 1D | 720h | 168h | +424.4 | 1.31 | 20 | 88.9 | 100 | +50.7%（0.85） |
| 4H | 720h | 168h | +390.2 | 1.31 | 22 | 88.9 | 100 | +45.5%（0.75） |
| 4H | 72h | 4h | +19.8 | 1.29 | 474 | 88.9 | 100 | +80.5%（1.14） |
| 4H | 336h | 24h | +110.4 | 1.28 | 82 | — | — | — |
| 4H | 168h | 4h | +26.8 | 1.15 | 307 | 88.9 | 100 | +65.0%（0.94） |

- Per-year（代表 4H L=168 H=4）：9 年中 8 年正，唯一負年 = 2025 YTD（−6.6%，僅 4 個月）。

## 4. 對抗驗證（P-METHO-03：「TSMOM = 變相做多 beta」嫌疑）

`g1_decompose.py` 對 fast/mid/slow 三代表組合分解（net@maker）：

| combo | 持倉 long/short | 腿 PnL gross long/short | corr(strat, mkt) | beta-adj residual ann（Sharpe） | residual 去牛市 ann（Sharpe） |
|---|---|---|---|---|---|
| 4H L=72 H=4 | 50.7% / 49.1% | +5526% / +132% | **−0.20** | +110.8%（**1.55**） | +88.7%（1.29） |
| 4H L=168 H=4 | 51.0% / 49.0% | +5206% / −275% | −0.16 | +95.3%（1.35） | +71.4%（1.05） |
| 1D L=720 H=168 | 50.4% / 49.6% | +5385% / −255% | +0.08 | +80.0%（1.22） | +47.5%（0.79） |

判定：**嫌疑排除**。持倉時間五五開、與市場相關近零或為負、剔 beta 後殘差 alpha 反而更高、去牛市後殘差 Sharpe 仍 0.79–1.29。short 腿在長期上漲市場大致打平（虧損 ≪ long 腿獲利），符合 TSMOM 文獻形態而非 disguised B&H。Sharpe≈1.3 × √7.7y → t-stat ≈ 3.6。

## 5. 誠實 caveats（判讀時請一併考慮）

1. **Survivorship**：universe9 = 今日倖存的 major coins。TSMOM long/short + 50/50 持倉 + beta 剔除可大幅緩解但不能消除（倖存者的趨勢段更肥）。徹底解法 = point-in-time universe，成本高，G2 前不做。
2. **Maker 成交假設**：以 bar close 價 + maker 2bps 完美成交。1min 教訓是 +1bp 逆選擇即翻負；此處 4H/1D 慢組合 margin 為 數百 bps、快組合（H=4h）也有 13–27 bps net@taker——**逆選擇緩衝充足**，這正是 G1 想驗證的差異。
3. **2025 YTD 全面為負**（−7~−35%）：與文獻「2021 後 crypto momentum 衰減」憂慮一致，但僅 4 個月樣本且資料止於 2025-05；fold 4（≈2023-07→2025-05）在 top 組合仍正。**需資料增量補 2025-05→2026-06 再確認**。
4. **網格多重檢定**：66 combos 全報（無 cherry-pick），60 過 gate、失敗集中於結構性區（L=24h），family-wise 過關不是 selection artifact 的形態。
5. **G1 用全歷史**（未保留最終 OOS）：G1 無擬合參數，洩漏僅來自網格選擇；但 G2（GBDT）起必須鎖定 OOS——split 協定見 §6 Q2。

## 6. STOP — 交用戶判讀的決策點

G1 PASS（gate 條件大幅超過）。依 design.md §2 強制 STOP，待判讀後才進 A2（G2 zero-shot LOSO）。需用戶定奪：

- **Q1 主力 freq**：建議 **4H 為主、1D robustness、1H 退居 sensitivity**（4H 兼顧樣本量 129k 與 cost margin；1D 樣本最少但 breakeven 最肥）。
- **Q2 split 協定**（design §4 open question）：建議 rolling WF 鋪滿 dev（起點 → 2024-09），**最終 OOS = 2024-09 → 資料末端一次性**；若補下載增量資料則 OOS 自然延長至 2026-06。
- **Q3 資料增量**：是否補抓 2025-05 → 2026-06 的 1min（9 標的，Binance 公開 API）？直接強化 caveat 3 / 延長 OOS。建議補。
- **Q4 G2 範圍**：LOSO GBDT 特徵集建議 = 多尺度 TSMOM 訊號族 + vol-scaled returns（純 OHLC、跨標的可比、無 per-symbol scale），沿用 kronos_embed harness 的 multi-offset null + posCtrl。
