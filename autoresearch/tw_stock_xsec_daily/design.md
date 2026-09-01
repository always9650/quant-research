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

## 6.5 外部資料模態的可用性約束（2026-09-01）

決策時點 = 台北 t 日 13:00。持倉窗 = t 日 13:25 → t+1 日 09:15。**美股 t 日盤
（美東 09:30–16:00 = 台北 21:30 → 次日 04:00）完全落在持倉窗內** → 美股當晚走勢
是承擔的風險，不是可用特徵。

| 序列 | 台北 13:00 有報價？ | 合法用途 |
|---|---|---|
| 美股個股/ETF 收盤（Alpaca） | ✗（前一晚已收） | **selector 橫斷面臂**：個股對前一晚美股/ADR/板塊的**差異化**反應（beta 異質性） |
| ES/NQ 期貨亞洲時段 | ✓（流動性薄） | gate 時序臂，需驗證訊噪比 |
| 日經/恆生/A50 期貨 | ✓（同時段、流動性佳） | gate 時序臂（先驗優於美股期貨） |
| 台指期日盤 | ✓ | gate，但屬台股自身非外部模態，資訊增量存疑 |

**紀律**：`P-METHO-03` 要求外部真實序列前置落地、禁 proxy 先跑；`L-MG01` 記錄
免費域觀測模態 oracle-MI gate 全 NoGo。故 **G2.5 第一版一律用內部特徵**
（市場狀態 / 波動 / breadth / 橫斷面離散度），外部模態列為第二階段且需先過離線 MI gate。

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
