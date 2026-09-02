# tw_stock_xsec_daily — 設計（台股日頻橫斷面選股 × 隔夜持倉窗）

> 分支 `exp/tw-xsec-daily`（base = autoresearch）。全離線、無 RL、無 GPU。
> **預註冊文件**：G0 已執行（見 [g0_census](reports/g0_census.md)），G1 起的判準於本檔凍結後才執行。
> 用戶裁決日 2026-08-31（見 §2）。

## 1. 動機 — 這是哪一個新格子

saga 的 NoGo 幾乎全部共享同一隱藏假設：**單標的 × 報酬正負號 × 固定 horizon × 平均 IC**
（`_common.md` §★）。本 campaign 同時打破其中三項：

| 假設 | 本 campaign 的攻法 |
|---|---|
| 單標的 | **橫斷面**（每日 100 檔池內相對排序）→ 接上已出水的第一口井（cross_asset_alloc tilt Δ+0.129 OOS） |
| 固定 horizon = 日曆日 | **session 分解**：持倉窗 = 隔夜段，刻意排除日內段 |
| 平均 IC | **深尾**（top-1 / top-decile spread），經濟價值在右尾非均值 |

新市場：台股日頻（`tw_daily.bars` + `tw_min.klines`），Lesson 與 BTC **不互通**（`baseline.md` 明訂）。

### 已知的不利先驗（必須正面對決，不繞過）

| Lesson | 內容 | 本 campaign 的差異 |
|---|---|---|
| `L-CAA02` | Path A 硬選股 k=1「全押 regime-conditional 弱訊號→翻就崩」，sup‖RL × single/WF 2×2 全 NoGo | 那是 34 標的 × 20 日 rebalance 的美股+crypto 池；此處 100 標的 × 隔夜 × TW 條件池 |
| `L-CAA04` | selection valid IC 天花板 ~0.05，**model-and-paradigm agnostic** | 本 campaign 的 IC_need = 0.064（k=1、無折扣），**恰在此天花板之上** → campaign 核心風險 |
| `tw_dist_stable` | TW 日線 h=1 方向 MI_LB +0.0156 nats 統計 GO，但「來回成本 ~0.6% 幾乎必然吃光」 | 把可交易性 gate 前置為 G0，不留到最後 |
| `L-CAE02` | 日線股票慢速 TSMOM 成本不 binding（turnover 2.6/yr） | 本 campaign turnover 245/yr = **94×**，成本是唯一 binding constraint |
| `L-UNI-02`/`L-CAE03` | 零參數規則勝 ML（三度確證） | G1 必須先量規則基準線，ML 只有超過它才算數 |

## 2. 用戶凍結的裁決（2026-08-31）

| # | 裁決 |
|---|---|
| 1 | **主軸口徑 = V**：signal@close(t-1) → buy vwap(13:00–13:25, t) → sell vwap(09:01–09:15, t+1)。持倉窗 = 隔夜，**排除日內段** |
| 2 | **U 為對照臂**（buy vwap 09:01–09:30(t) → sell vwap 09:01–09:15(t+1)）；U−V 之差 = 日內段的實際代價（免費診斷） |
| 3 | **主榜 = 成交額榜（turnoverK）**；漲幅榜為對照臂 |
| 4 | **universe = 1min 覆蓋的 408 檔**（label 保真度優先，見 §4.3） |
| 5 | **榜重建自 `tw_daily.bars`**（2741 天），`rank.snapshots` 227 天降級為儀器驗證集 |
| 6 | **雙軌價格**：universe 建構用 raw 價（重現當時可見性）、label/報酬用還權息 adjusted |
| 7 | **成本三檔並報**：58.5（無折扣，**主判準**）/ 47.1（6折）/ 38.0（2.8折）bps 來回 |
| 8 | **量測用 top-decile spread**；**部署預設 k=1**（集中優於分散，見 §4.4），k∈{3,5} 並報為對照 |
| 9 | **第一版納入棄權層**；棄權定義 = **不換股（續抱）**，非空手 → 維持每日持倉且降 turnover |
| 10 | 動態 universe 需**額外 drift 診斷**（不假設自動免疫） |
| 12 | **兩階段研究設計**（2026-09-01）：**Study A** = 現有 408 檔，先執行；**Study B** = 補 +51 檔（board-slot 覆蓋 0.591→0.80）後以**同一套協定重跑**，比較 A/B 是否顯著不同 → 把 universe 偏誤從永久 caveat 變成**可測變數**（協定見 §10） |
| 11 | **G2.5 優先於 G2**（2026-09-01 追加）：oracle 上界 +58%/年 vs selector@IC0.064 僅打平；且 G2.5 對 G2 無依賴（gate 可在「等權買整個池」層級單獨量，selector 用榜首或隨機檔佔位） |

## 3. 樣本規格

**樣本單位** = 一個 `(symbol, date)` 對，入池條件全部於 **t-1 收盤**可觀測：

```
成交額榜(t-1 收盤) rank <= N=100
∩ 衛生 floor：Volume>0、Close>=5 元、20日中位成交額 >= 2e7
∩ t 日 13:00-13:25 與 t+1 日 09:01-09:15 皆有 1min 成交
```

實測規模：**1810 天 × ~99 檔 = 180,007 筆**（2019-01-29 ~ 2026-08-26）。

**結構優勢**：horizon = 一個隔夜、樣本間**不重疊** → `L-LR01` 的 triple-barrier
uniqueness / sample-weighting 問題**不存在**。purge >= max(特徵 rolling window)、embargo 1 天即足。

## 4. Label 規格（三層）

### 4.1 三層定義

| 層 | 定義 | 用途 |
|---|---|---|
| **raw** | `vwap(13:00-13:25, t) -> vwap(09:01-09:15, t+1)`，**gross 不含成本** | 評估、部署 P&L |
| **demeaned** | `raw − 當日池內平均` | 訓練 **selector** |
| **day-mean** | 當日池內平均本身 | 訓練 **abstention gate** |

> 成本**不進 label**，只在評估階段加（`L-CA02`：cost 敏感度必 decouple，coupled 是陷阱）。

**為何必須 demean**：共同因子佔 label 方差 **31.0%**（日均值 sd 112.1 vs 總 sd 201.5 bps）。
raw label 會讓模型把三成訊號預算花在預測大盤隔夜方向。此方差分解**直接導出雙模組架構**：
selector 學橫斷面、gate 學時序，兩者正交，不得混入同一模型。

### 4.2 編碼形式（厚尾強制）

raw skew 5.63 / kurt 598.5；demeaned skew 9.47 / **kurt 1167.0** → **禁用 MSE 回歸**。

| 形式 | 用途 |
|---|---|
| **橫斷面百分位 rank** | rank-IC 量測（對厚尾免疫） |
| **成本閾值三分類**（raw 上以 ±58.5 bps 切） | 把經濟門檻編進 label |

成本閾值切法（**在 raw label 上**，因成本是絕對量）：down 23.0% / flat 39.0% / up 38.0%，
H(y)=1.0730 nats（tertile 對照 1.0986）。不平衡溫和 → **禁 resampling**（`L-IMB01`）；
MI 一律 nat+bal 雙報配各自 null。

### 4.3 為何 universe 綁 1min（label 保真度）


日線 proxy `Close(t)->Open(t+1)` vs 1min 真實 label（同 180,007 筆）：

| 指標 | 值 |
|---|---|
| pearson（pooled） | 0.786 |
| **每日橫斷面 rank 相關 中位數** | **0.662**（p10 0.493） |
| mean 偏差 | +3.68 bps（幾乎無偏） |

均值無偏但**逐日排序僅 0.66 相關**，而我們要的正是排序 → proxy 訓練會使 IC_need 由
0.064 惡化至 ~0.097。故 label 必須用 1min，universe 隨之框在 408 檔。

### 4.4 部署形式：集中優於分散（k=1 預設）

IC_need 只排序期望；補上方差後結論不變且更強。隨機等權 k 檔組合的 sd 服從
1/k 規則（實測 k=1 195.0 / k=5 133.4 / k=100 112.1，解析值 201.4 / 134.8 / 113.3），
但**收斂到 σ_common=112.1 就停住 —— 共同因子分散不掉**。

期望淨 bps/day 與年化 Sharpe（@58.5 bps）在幾乎整個 IC 區間都是 k=1 最優，
僅 IC≥0.12 時 k=3 微幅勝出（+17.3/+1.83 vs +21.5/+1.67）。

機制：`base − cost = −24.29 bps` 是**不隨 k 變的固定負項**。分散稀釋 alpha
（E[z] 2.499→1.755，−30%）卻稀釋不了成本，而可降的方差被共同因子擋住（僅 −37%）。

> **通則**：固定成本大而 edge 薄時，集中優於分散。對抗固定成本的正確工具是
> **降低交易次數（棄權，§5 G2.5）**，不是分散。完整讀數見 [g0_census §6](reports/g0_census.md)。

## 5. Gate 階梯與預註冊 kill criteria

> **執行順序（2026-09-01 用戶裁決）**：G0 → G1 → **G2.5** → G2 → G3。
> G2.5 提前的理由見 §2 裁決 11；兩者為正交訊號源（時序共同因子 vs 橫斷面殘差），
> 不違反單變因原則。

| Gate | 內容 | 通過判準 | 未過 |
|---|---|---|---|
| **G0** 母體普查 | 榜重建、口徑分解、分布形狀、label 診斷 | 已完成（[g0_census](reports/g0_census.md)） | — |
| **G1** 基準線 | (a) 池內隨機選 k 隻 bootstrap 1000× (b) 0050 buy-and-hold 分 alpha/beta（`L-CAA08` 硬性） (c) 零參數規則載體（榜排名本身） | 後續 ML 必須**同時**贏三條線 | ML 無立項資格 |
| **G2** 橫斷面監督（**雙臂**） | **主臂 pointwise**：一筆樣本 = 一個 (symbol,date)，GBDT/HGB（**不先上 LSTM/Transformer**，`L-CAA09` 已三證序列表徵無增量）。**副臂 listwise softmax**：`loss = −Σ softmax(score/τ)·y`，直接最佳化組合期望報酬（= `cross_asset_alloc` B1 冠軍配方，τ=1.5 為起點）。兩臂同 label、同 fold、同 null。度量 rank-IC + 深尾會計（k=1 主、3/5 對照 + decile spread），成本三檔並報 | top-1 net > 0 且過 shift-null p95 於 **>=3/4 folds** | 記 Lesson，不投 G3 |
| **G2.5** 棄權層 | 獨立模型學 day-mean；棄權 = 續抱。量「條件期望 > 58.5 bps 的子集」是否存在。oracle 上界 **+58%/年 @f≈0.3–0.5**（[g0_census §7](reports/g0_census.md)） | 棄權後年化淨 > 不棄權，且 turnover 降 >=50% | 棄權軸關閉 |
| **G3** RL | 僅 sizing / 棄權，**不做選股**（`L-CAA02`：模型只在 sizing 軸加值） | 需 G2 或 G2.5 先過 | 不啟動 |

### 資料分級（2026-09-02 追加，逐字沿用 `gbdt_*` 系列）

```
DEV     1432 天 2019-01-29..2024-12-31   TRAIN 711 / PURGE 21 / TEST 175 / STRIDE 175, K=4
                                          inner: inner-train 515 / PURGE 21 / inner-val 175
FROZEN   379 天 2025-01-02..2026-08-27   零接觸，單次具名消費（L-FT01）
```

**選擇只在 inner-val 發生；一折的 test 面只花在一個預登記比較上。**
gate 形式 = `median(4 折) > null p95` **且** `per-fold Q1 > 0`，不用 pooled 單一數字。
工具 `tools/tw_xsec/folds.py`。誠實等級與稽核見
[data_grading_audit](reports/data_grading_audit.md)——本 frozen test 屬「檢疫區」
而非處女地（G0/G1/G2.5 第一版已以聚合形式看過）。

### 必配對照（每個 gate 皆適用）

- **shift-null / circular-roll null**，pooled >=20 offsets（`L-UNI-06`）
- **positive control**（合成 feature-derived label，證 probe 有 power；`L-KEMB-02`）
- **junk 對稱臂**（加特徵/調參宣稱的預設門檻；`L-HP02`/`L-TQ01`）
- **四檢查**：per-year / median-per-symbol / %pos / 去極端年
- **drift 三聯診斷**（`L-CAA06`）：domain-classifier AUC + PSI + per-feature IC train-vs-valid 變號

## 6. 預註冊預測（P-TWX，執行前凍結，事後逐條對照）

| ID | 預測 | 依據 |
|---|---|---|
| **P-TWX-1** | G1 的零參數規則載體（等權買整個池）在 58.5 bps 下**淨負**（−24.3 bps/day），在 38.0 bps 下接近打平（−3.8） | G0：base +34.21 vs cost 38.0-58.5 |
| **P-TWX-2** | G2 的實現 rank-IC 落在 **0.02-0.05**，**低於** IC_need 0.064 → top-1 淨負 | `L-CAA04` 天花板 ~0.05；TW h1 既有 IC 0.024-0.044 |
| **P-TWX-3** | oracle decile spread 521.9 bps 的實得捕獲率 < 5%（saga 一貫 oracle-實得落差 ~50×） | `L-XO01`/`L-AA01` |
| **P-TWX-4** | 棄權層（G2.5）的增量**大於** selector（G2）的增量 —— 31% 共同因子方差比橫斷面殘差更可預測 | 波動/市場狀態面訊號一貫厚於方向面（`R-DC01`/tail） |
| **P-TWX-5** | U 對照臂全面劣於 V，且 U−V 差距 ≈ 日內段 −25~−27 bps | G0 口徑分解 |
| **P-TWX-6** | 榜的新鮮度（13:00 即時 vs t-1 收盤）差異落在噪音內 | G0 實測 +30.64 vs +31.55 |
| **P-TWX-7** | G2 的 listwise softmax 副臂在 τ≈1.5 附近**不劣於** pointwise 主臂，且 τ→0（退化 argmax）崩潰 | `L-CAA02` 軟 tilt robust / 硬選股崩 |
| **P-TWX-8** | G2.5 實得的 gate 增量落在 oracle 上界 +58%/年 的 **2–20%** 區間（優於 saga 一貫的 ~2%，因 gate 資訊需求低於 selector） | `L-XO01`/`L-AA01` 落差 + gate/selector 資訊需求差異 |
| **P-TWX-9** | gate 用「前一晚美股 + 內部特徵」的實得增量落在 oracle 上界的 **10–25%**（單一美股特徵已達 ~11%） | §6.5 B 實測 |
| **P-TWX-10** | Study B（+51 檔、覆蓋 0.80）的 base 與 IC_need 相對 Study A 的變動**小於 noise floor**（即 universe 偏誤不 binding）；若變動顯著則 A 的全部結論須重讀 | 未知方向的偏誤，此為預註冊的雙向賭注 |

## 6.5 外部資料模態：時序約束與實測裁決（2026-09-01）

決策時點 = 台北 t 日 13:00。持倉窗 = t 日 13:25 → t+1 日 09:15。**美股 t 日盤
（美東 09:30–16:00 = 台北 21:30 → 次日 04:00）完整落在持倉窗內**：US[t] 是承擔的
風險（同期，不可交易），US[t−1] 才是決策時已知的合法特徵。

### 實測（Alpaca 日線 SPY/QQQ/SOXX/SMH/TSM，2018-12~，n=1811；`tools/tw_xsec/us_probe.py`）

**A 同期 vs 前一晚**（與池 day-mean 的相關）：

| label | SOXX 前一晚 US[t−1] | SOXX 同期 US[t] |
|---|---|---|
| V（隔夜） | −0.077 | **+0.639** |
| U（全日） | −0.138 | +0.603 |

→ **持倉期間 label 方差的六成由美股決定**。這是策略的風險本質，也是任何 gate 的
方差天花板：可預測的是「昨晚的殘餘」，不是「今晚的風險」。

**B gate 軸：前一晚美股有顯著負向（反轉）預測力**（Spearman IC）：

| label | SPY | QQQ | SOXX | SMH | TSM |
|---|---|---|---|---|---|
| V（隔夜） | −0.091 (t=−3.9) | −0.083 (−3.5) | −0.062 (−2.6) | −0.061 (−2.6) | −0.046 (−2.0) |
| **U（全日）** | **−0.140 (t=−6.0)** | −0.131 (−5.6) | −0.121 (−5.2) | −0.120 (−5.1) | −0.123 (−5.3) |

→ **U 口徑的效應比 V 大 50%**（日內段是均值回歸的，放大了前一晚的反轉）。
→ 粗估 gate 用它排序、只交易美股跌最多的 30% 日子：條件期望 +11.7 bps，
   對照 §7 oracle 提升 +103.6 bps = **捕獲率 ~11%**，落在 P-TWX-8 區間內。
→ **前一晚美股「已被台股開盤完全吸收」的假設被否證**（殘餘 t 至 −6.0）。

**C selector 軸：否證**。個股對 SOXX[t−1] 的 beta（182 檔、每檔 ≥250 日）
mean −0.035 / sd 0.042 / spread(p90−p10) 0.106 看似有異質性，但
**split-half persistence rho = +0.097（n=128，t≈1.1，不顯著）**
→ 離散度主要是**估計噪音或時變 beta**，兩者對 selector 用途皆不可用。
**「個股差異化吸收美股」的橫斷面臂前提不成立，不進 G2。**

| 序列 | 台北 13:00 有報價 | 裁決 |
|---|---|---|
| 美股日線收盤（Alpaca） | ✗ | **gate 特徵：採用**（B）；selector 臂：**否證**（C） |
| ES/NQ 期貨亞洲時段 | ✓ 流動性薄 | 待評估，需先驗訊噪比 |
| 日經/恆生/A50 期貨 | ✓ 同時段流動性佳 | 第二階段（免費歷史難取得） |

**紀律**：`P-METHO-03` 的「外部真實序列前置落地」已由 Alpaca 日線滿足；
亞洲期貨若要納入須先落地真實序列並過離線 MI gate（`L-MG01` 殷鑑）。

## 7. 紅線（沿用 saga，違反即報告作廢）

1. **排序訊號必須嚴格早於買入窗開啟** —— G0 期間曾犯此錯（用 close(t) 榜決定 09:01 買入，
   產生 +135 bps 假 edge，與日線 −3.3 矛盾）。同構於 `L-S3-01`。工具層以 assert 強制。
2. **與家族史矛盾的突正讀數，先過洩漏審計再開戰**（`L-S3-01`）。
3. **雙軌價格不可混用**：榜用 raw、報酬用 adjusted。混用會把除權息日誤判成跌幅榜。
4. **漲停處理用 1min 判定**，不用日線 `close==high` 一刀切 —— G0 實測 55.2% 的鎖死漲停
   是 09:30 之後才首次觸頂，前 30min 在漲停價成交的比例中位數為 **0**（過半買得到）。
5. **統計 GT 必附特徵歸因**，防 nowcast 洩漏（`L-XT01`）。
6. **oracle 類讀數必配 vol-matched null**（`L-XO01`）。

## 8. 已知的誠實邊界（寫在最前面，不留到結案）

- **倖存者偏誤未消除**：`tw_daily.bars` 1443 檔僅約 7 檔下市，重建歷史榜偏向倖存者。
  可用跌幅榜臂做敏感度（下市股在下市前多在跌幅榜）。
- **universe 由 券商 API 訂閱清單代為決定**（408 檔），非研究者設定的流動性門檻。
  絕對水準**不可外推全市場**（全市場 U 口徑 −1.05~−3.3 vs 408 池 +4.22）。
  **偏誤已量化（2026-09-01）**：2019+ 成交額榜 top-100 出現過 **1099 檔**，其中僅
  385 檔有 1min，**board-slot 覆蓋率 0.591**。缺的**不是雜魚而是榜上常客**——
  3443（86.1% 的日子在榜）、5269（72.0%）、8046（71.4%）、6488O、6415、3529O…
  多為高價 IC 設計股與上櫃股。**現有 G0 讀數是在「排除了最活躍一批標的」的池上取得的，
  偏誤方向未知。** 補足覆蓋率的邊際曲線：+51 檔→0.80、+124→0.90、+207→0.95、+401→0.99。
- **1min 資料格式在 ~2025 前後改變**：早期只存有成交的 bar，2025 後補齊到 270 根。
  **一切時窗過濾必須用 `ts::time`，禁用 row number。**
- **`tw_min.klines.ts` 是台北時間貼 UTC 標籤**（09:01-13:30）。**禁做時區轉換。**
- **back-adjust 為 OHLC-only 重建**（>10.5% 簡單報酬閾值），非真實股利資料。
- **儀器已校準（2026-09-01 追加）**：`rank.snapshots_twse` 補齊 265 天交易所實榜後，重建器的 overlap|coverage 為 0.991–1.000、rank_corr 0.979–1.000，裁決 5 確認成立；G0 §0 的「漲幅榜 0.498 待查」結案作廢（見 [board_recon](reports/board_recon.md)）。惟校準期僅 2024-07~2026-08，**2019–2024 的重建無實榜可校，屬外推**。
- **`tw_daily.bars` 自身亦有缺口**：7769（鴻勁）168/265 天在成交額榜 top-100 卻不在日線表；成交量系統性低於交易所公布值 ~1.8%。Study B 補資料須含日線，不只 `tw_min.klines`。
- **session 分解的執行代價（2026-09-01 追加，G2.5 §1）**：躲開日內段的價值只有 +24.91 bps/day，而執行它的來回成本是 58.5 bps → **旋轉這個動作本身平均值 −33.59 bps/day**。逐年皆然（日內段從未接近 −58.5）。這不否定 G0 的 session 分解讀數，但指出**在此成本下無法變現**，並使「最佳旋轉頻率趨近 0」成為 G2 立項前必須處理的前提（見 [g2_5_gate §10](reports/g2_5_gate.md)）。
- **市場衝擊未建模**：目前僅有窗內價格 sd 作滑價尺度（13:00-13:25 中位 16.6 bps）。
- **2026 僅 156 天**且讀數異常高（decile spread 853 / base 71.7），暫不視為趨勢。

## 9. 工具鏈

| 檔 | 職責 |
|---|---|
| `tools/tw_xsec/common.py` | 雙軌價格 panel、衛生 floor、榜建構、**前視 assert**、成本檔、`ic_needed` / `expected_top_k_z` |
| `tools/tw_xsec/build_exec.py` | 1min 執行窗價格聚合（w30 / w15 / wpc）+ 還權息 rescale + 窗內 sd 滑價尺度 |
| `tools/tw_xsec/g0_census.py` | 複現 G0 §3–§7（sections A–G：口徑比較 / 滑價 / 新鮮度 / 分布形狀 / label 診斷 / k 選擇 / 棄權上界） |

前視防護的機制：每個榜建構函式在回傳的 frame 上標記 `.attrs['known_at']`
（`close_t_minus_1` 或 `intraday_1300_t`），`top_n_members(..., buy_slot=)` 呼叫
`assert_no_lookahead()` 檢查該資訊集是否合法驅動該買入窗。G0 的 +135 bps 幻覺
即為此 assert 存在的理由。

## 10. 兩階段研究設計（Study A / Study B）

`board-slot` 覆蓋率僅 0.591 且缺的是榜上常客（§8），偏誤方向未知。與其永遠掛
caveat，**把它做成可測變數**：

| | Study A | Study B |
|---|---|---|
| universe | 現有 408 檔 | +51 檔 = 459 檔（覆蓋 0.591→0.80） |
| 起算日 | 2019-01（現有 1min 起點） | **同一起點**（新標的必須回補至 2018-12，見下） |
| 協定 | G1 → G2.5 → G2，本檔全部規格 | **逐字相同**，不得調整任何參數 |
| 時序 | **立即執行** | 資料補齊後執行 |
| 判準 | 自身 gate | **與 A 的差異**是否超過 noise floor（P-TWX-10） |

**紅線**：新補標的**必須回補到與現有資料相同的起點**。起點不齊會直接複現
`L-UG02`（per-symbol 相對時間折把「歷史長度」偽裝成「分佈穩定」，longhist 假槓桿），
使 A/B 差異無法歸因於 universe 本身。

**Study B 不是 Study A 的延伸而是重跑**：同一套預註冊協定、同一組預測、獨立的
results 列。A/B 差異本身是一個讀數（universe 偏誤的量級），無論正負都寫入 closure。
