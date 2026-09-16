# well_swing1 結案後討論紀錄 — 短視界 vol 前線（2026-09-15 / 09-16）

> 純討論文件，非預註冊。記錄 well_swing1 結案後與用戶的三輪概念討論、用戶裁決、下一井（暫名 well_vol1）骨架與待裁決事項。任何執行前須另寫 design.md 凍結。

## 1. 用戶裁決（2026-09-15）
| # | 裁決 | 落點 |
|---|---|---|
| 1 | 同意合併 worktree/well-swing1 | merge 6834fb4 |
| 2 | 下一井加入 **slide_window 軸** [20, 60, 120, 180, 240]（4h bar 數） | 放在 vol 預測器觀測層 = HAR-RV 的 lag 集合 |
| 3 | **不開 u8 複驗井**；前進 = **短視界 vol 前線** | u8 t=4h AUC 0.73–0.79 為 well_swing1 唯一可學區域 |

## 2. 用戶提議與定位
用戶原提議：成本倍數 [3,5,8] × t [4,24,72,168,336] 15 組 × slide_window 5 檔；標籤為 [−1, 1] 連續值（t 內到達波峰 +1 / 波谷 −1）。
討論結論：
- 15 格 = well_swing1 臂 F；主軌 0/15 死因是**尺度**（c=14 bps ≪ 4h 中位 range BTC 158 / ETH 205 bps），3/5 倍成本（42/70 bps）於 4h 同樣退化；標籤幾何單位應用 bar range 倍數，成本只在經濟 gate 層代入。
- [−1,1] 連續標籤 = 符號 × 幅度混合物：符號於所有視界不可學、幅度只在 4h 可學，混合後失敗不可歸因；MSP 規範禁回歸差值當置信度；L-XT01 zigzag / 置中標籤洩漏；gbdt_extremum / label_redesign 已證極值標籤退化為方向操作點。**定位為輔助讀數**：(MFE − MAE)/(MFE + MAE) 對 S 做交叉表。
- well_swing1 是三層意義的 multi-horizon（標籤期限結構 / 25 頭共用特徵 / 臂 H 每 bar 選 t）；用戶設計是 15 個單視界實驗的集合。u8 上臂 H > 臂 F 3/3（反 P-3）支持跨視界聯合建模有東西，但未過疊加 gate。
- slide_window 的配對假設（P-5）於 u8 成立：短視界配對層足夠且略好，長視界拿掉短層反而變差 = 長視界能學的仍是短層 vol。

## 3. 前線定義
**未來 4h 的波動幅度可預測，方向與長視界皆否。** 但 vol 聚集是教科書事實，saga 至今（wg7 vs5、wsw1 4h）從未與 HAR-RV 比過；第一問題是「超過 HAR 與市場隱含（DVOL）多少」，第二問題是載體（vol 可預測已三次無法變現）。DVOL 每小時序列已在 `Datas/external/wg12/c1_dvol_1h.parquet`（30 日視界，√t 換算後當最嚴 benchmark）。

## 4. 載體盤點
| 載體 | 機制 | 證據 | 先驗 |
|---|---|---|---|
| 長 vol bracket | 雙向停損進場賺突破 | wsw1 t=4h 無條件 25/25 負、gated 於 BTC/ETH 仍負 | 死 |
| W1 vol sizing | 高 vol 預測縮倉 | wg7 日線 ≤ null；4h 版未測但段內調倉遇 wsat1 成本 | 低 |
| 方向 fade | 大 bar 後反向 | wsw1 P0 見 4h 負自相關，但方向載體 4h 全滅、rev1 換手燒光 | 死 |
| **短 vol 反向 bracket** | 雙向限價進場、回歸決策價止盈、穿越 2g 停損、t 到期 | **未測**；bracket 鏡像；maker 端，L-S6M-01 逆選擇 4–8 bps → 必用 `s6m_engine` 1-min 穿越判定 | 唯一空格 |
| 選擇權 VRP | 賣預測 < 隱含的 vol | Binance 永續範圍外 | DVOL 只作 benchmark，是否納入待裁決 |

## 5. 暫名 well_vol1 骨架（未凍結）
- **P0 預測器階梯**：目標 = 下 4h log RV 與 range ≥ u 機率（24h 副視界）；四級對照 = 上一 bar range / HAR-RV（lag = slide_window）/ HGB 金字塔（wsw1）/ DVOL 隱含 √t 換算；損失 QLIKE + AUC；gate：HGB 對 HAR 增量 > 噪音錨，且任一模型對 DVOL 的 QLIKE 差於 BTC/ETH 三折同號。子臂：1-min RV 當 HAR 輸入（L-W1R1-01 唯一可能翻案處）。
- **P1 無條件短 vol bracket**：4h 時鐘，決策價 ± g 掛限價（g = 4h 中位 range 倍數，非成本倍數），1-min 穿越成交 + 逆選擇實算；漂移與逆選擇對照。
- **P2 gated 版**：以預測低 vol 分位當開關；對照 = 只用 trailing RV 分位的 naive gate（量預測器超過 trailing 狀態的價值）。
- **P3 對 W1 獨立與疊加**：沿 wsw1 P3（ts+1 對齊、corr < 0.5、共現 < 2×、疊加 bootstrap CI）。
- **預測草案**：(1) HGB 對 HAR 增量落噪音錨內；(2) 4h 可贏 DVOL、24h 不行；(3) 無條件短 bracket 毛正淨負；(4) gated ≤ naive gate；(5) slide_window 只需 {20, 60, 240} 三檔。

## 6. 待用戶裁決（2026-09-16 起）
1. 短 vol 反向 bracket 當主載體（maker 端、可能「毛正淨負」）？
2. DVOL 隱含當一級對照（視界不匹配以 √t 換算並註記）？
3. 選擇權載體維持範圍外，或納入 Binance 選擇權？
4. 決策時鐘維持 4h（主 4h / 副 24h），或降到 1h？
