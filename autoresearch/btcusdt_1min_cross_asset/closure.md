# Closure — btcusdt_1min cross_asset

> **Status: WORK-IN-PROGRESS（開 campaign 2026-06-09）**。承接 `btcusdt_1min_mcts_v5_bigwindow`
> closure：單一標的 OHLCV 衍生方向 edge 結構性 NoGo，但 **cross-sectional 跨標的橫斷面 = 第一個
> 真實新訊號**（gate 006b MI_LB walk-forward 0.0136→0.035 翻倍；006c augmented+τ=0.7 net −1.2 /
> 15% cov）。本 campaign 聚焦把這道裂縫推過成本牆（net>0）。

## 硬 gate（P-METHO-01）— 未過禁止進 Phase B RL

augmented+gate τ≈0.7 的離線 edge 須：MI_LB ≥ ~0.1（`_common §3.1`）**或** augmented+gate τ≈0.7
穩健 net>0（coverage>10%、跨 fold IQR 不跨 0）。

## 起點（已驗證，勿重測）

- core5={BTC,ETH,BNB,XRP,ADA}；BTC v5 + 18 CS 特徵；walk-forward eval BTC valid。
- MI_LB 0.0136→0.035（翻倍）；net −88→−64；augmented+τ=0.7 net −1.2（15% cov）。
- 增益在 **FLAT 校準（何時別交易）非方向** → 破牆須抬 gross edge（信心門檻已榨乾校準）。
- net Sharpe **leverage-invariant** → 降 leverage 不解；唯 gross↑ 或 cost↓。

### ⚠️ 起點校正（2026-06-09 對抗驗證，P-METHO-03）

前 campaign 摘要稱 augmented+τ0.7 net −1.2「距破牆一哩」**過度樂觀**。回看 006b/006c 原始 per-fold
數據，「真實新訊號」應 qualify：

| 指標 (D=240, aug) | 實測 | 含意 |
|---|---|---|
| MI_LB lift | +0.021（0.0136→0.035），跨 D=60/240/4 folds 一致 | 確有微小真統計相依（非單 fold 巧合） |
| balanced_acc lift | **+0.003**（0.377→0.380） | 方向命中率幾乎不動（3-class random 0.333） |
| **sig_pvalue (aug)** | **0.25**（D=60: 0.19） | 重疊校正後**方向技能不顯著**（>0.05） |
| gross lift | +1.35 @D240 / **−0.01 @D60** | gross 增益**換 horizon 就消失**，不 robust |
| net_gated@τ0.7 | **−1.20，IQR 2.22**，cov 0.153 | median **負** 且 **IQR≈2×|median| → 跨 fold 跨 0** |

**校正後狀態 = 未過 gate（不是「一哩」）**：augmented τ0.7 同時違反 net>0 與 IQR 不跨 0 兩條件。
最可能機制 = **弱共因子（crypto market-beta）、regime-fragile**（dev 牛市為主；CS 特徵由相關 0.8-0.95
的主流幣算出，主成分是 beta）。**A2（beta-adjusted）+ time-shuffle null 為裁決此問題的決定性測試**
（排在 A1 之前）。詳見 reports/cs_002.md（A2）/ cs_null.md。

## Phase A 進度（離線 gate，單變因）

> **順序重排（2026-06-09，用戶定）**：依 P-METHO-02/03，先跑**裁決性**的 A2（beta-adjusted）+
> time-shuffle null 確認「006b 增益是 alpha 還是共因子 beta / 是否 artifact」，再決定是否值得 A1
> 擴大 universe（A1 加更多相關主流幣 = 更多 beta，MI_LB 上升**不能**當作真訊號證據）。

| trial | 變因 | MI_LB lift | net_gated@τ0.7 | cov | decision |
|---|---|---|---|---|---|
| null | core5 raw + time-shuffle（破壞對齊） | **−0.0085**（歸零） | — | — | **Keep**（真，非 artifact） |
| A2 | core5 + beta-adjusted 殘差（剔市場共因子） | **+0.0208**（≈raw） | −1.39（IQR 1.63↓） | 0.157 | **Keep**（真 alpha，非 beta） |
| A1 | universe core5→9 + live-mask（存檔） | +0.0192（略降） | −0.77（IQR 1.65） | 0.123 | Noise（稀釋 alpha） |
| A3 | per-symbol lead-lag（+A3-null 過） | +0.0222（≈A2） | −0.87（IQR 1.71） | 0.173 | **Saturate**（basket 已捕捉） |
| A4 | 橫斷面 flow/vol proxy | — | — | — | ⏸（飽和後低優先） |
| cost | cost 0.0007→0.0002 maker 敏感度 | — | — | — | ⏸（建議下一步） |

### 特徵工程軸飽和（A1/A2/A3 收斂，2026-06-10）

universe 大小（A1）/ beta-adjustment（A2）/ per-symbol lead-lag（A3）三種特徵工程**全部收斂到
MI_LB lift ~+0.021、gross lift ~+1、augmented τ0.7 net ~−1（仍負）**。cross-asset 方向 edge **真實
（null 過、beta-正交）但結構性封頂於成本牆之下**——特徵工程打不破。binding constraint = **cost**
（net 全程被 7bps/side 拖累；gross 已正但量級小）。下一步只剩：(a) cost 結構敏感度（maker 0.0002，
便宜+決定性）；(b) 外圈資料（order book L2 / on-chain，Tier 1）。

### 裁決結論（null + A2，2026-06-10）

**用戶問題「巧合 / 模型太強需更多資料干擾」已由兩個獨立測試裁決 → 都不是**：
1. **null（time-shuffle）通過**：CS 與標籤時間錯位後 MI_LB lift 歸零（+0.021→−0.0085）→ lift 是**真實
   時間相依**，非 GBDT 自由度 artifact（排除「模型太強造假」）。
2. **A2（beta-adjusted）refute 了 beta 假設**：剔除市場共因子後 lift 完整存活（+0.0208 ≈ raw +0.0213）
   且跨 fold IQR 縮小（2.22→1.63，更穩）→ 是**真 idiosyncratic cross-asset alpha**，非 market-beta、
   非 regime-fragile 巧合。**我先前（起點校正）的「最可能 market-beta」假設方向錯誤，由此實驗修正。**

> **再校正**：訊號**比想像中更實在**（真、beta-正交、更穩定）。**但經濟裁決仍不變**：MI 0.034 ≪ 0.1 gate、
> augmented τ0.7 net 仍負（−0.77~−1.39）、sig_p 0.42-0.47 不顯著 → **P-METHO-01 仍未過，禁止進 Phase B**。
> 「確認為真 ≠ 可交易」。A1 擴大 universe 證實**稀釋** alpha（加更多相關幣=加 beta）→ 非槓桿。
> **唯一出路 = amplify 已確認的 alpha（A3 per-symbol lead-lag）或降 cost。**

## 終態結論

_（campaign 結案時填寫；禁止另開 summary.md）_

## 新增 Lesson（baseline.md §C 候選）

_（待填）_

## 可重用資產

- `tools/mcts_oracle/{cross_sectional_probe,confidence_gate_xsec}.py`（+`--universe`/`--cs-live-mask`/`--out-dir` flags）。
- 序列聯合 gate 方法學（Barber–Agakov MI 下界 + 經濟天花板 + 信心門檻）。

相關：`../btcusdt_1min_mcts_v5_bigwindow/closure.md`（cross-asset 起點）。
