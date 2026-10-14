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
| 13 | **續抱會計屬裁決 9 範圍**（2026-09-03）：被再次提名的名字不賣掉重買（§5.7.1），slot 曝險由隔夜變 24h 者以 24h 曝險匹配 benchmark（0050 24h、池 EW 24h）並報；§7 的 test 讀數為合法消費。裁決 1 的隔夜口徑仍是 label 與 full-rotation 對照的定義，未改 |
| 14 | **儀器缺陷後的重跑順序**（2026-09-04）：`norm_symbol` 的 .TW/.TWO 順序 bug（f33da26）使 universe 為 408 而非 580（上櫃股整批缺席）。裁決：(a) 現有讀數定名 **Study A(408)**，保留不改；(b) **Study A′** = 在修正 universe 上逐字重跑 G1 → G2.5 → G2 Phase 0/2，**併入池定義三條**（§5.8）；(c) Study A′ 與 test 面重新登記的討論，**一律等 Study B 第二批補檔完成之後**——資料有缺就跑，結果必不如預期；(d) Study B 重定義為 batch 1（+32 檔真缺，另 19 檔早已有資料）→ 覆蓋 0.852、batch 2（+581 檔全部成交額榜 top-100 常客）→ 1.000 |
| 15 | **曝險層納入 Study A′**（2026-09-04）：續抱會計上加 beta 對沖臂（§5.10.8 凍結版），與未對沖臂並報；τ 閾值執行器不再作為日內腿的修法（G2.5 hold 臂與 Phase 2-A 三臂已兩度否證） |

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

## 5.2 G2 第三臂：尾端隸屬 selector（2026-09-02 用戶裁決新增，跑前凍結）

> 原 pointwise / listwise 雙臂**保留不變**；本節為**新增的第三臂**。
> 觸發：G1 更正（曝險匹配後池的 gross 超額 +24.4 bps/day、四折 4/4）與
> G2.5 GateFail（價值在頻率不在選日）之後，selector 的問題被重新定位為
> 「**能否識別明天的右尾**」，而非「能否回歸 demeaned 報酬」。

### 5.2.1 為什麼這一臂與前兩臂不同

design §1 自陳的論點是「**深尾，經濟價值在右尾非均值**」，§4.2 又因 kurt 1167
禁用 MSE 回歸。**尾端隸屬的二元 label 直接瞄準右尾**，比 demeaned 報酬回歸更貼合
本 campaign 自己的論點。

實測支撐（DEV，N=100）——明天**真正的** top-k 漲幅股在我們窗口的報酬：

| k | mean | median | %>0 | **%>58.5bps** | p25 |
|---|---|---|---|---|---|
| 1 | +320.5 | +280.7 | 89.4% | **83.7%** | +129.5 |
| 5 | +236.4 | +193.0 | 85.5% | 76.4% | +67.3 |
| 10 | +185.0 | +148.5 | 82.7% | 70.6% | +38.7 |
| **池平均** | +30.0 | +22.7 | 59.4% | **36.9%** | −47.6 |

**36.9% → 83.7% 就是全部的獎品，且 100% 由排序能力決定。**

### 5.2.2 Y（label）

**一筆樣本 = 一個 (symbol, date)；pointwise 二元分類。**
`y = 1` 若該檔進入**明天**的 top-`K_label`。**禁用 one-hot / listwise argmax**
（= 已廢棄分支：一天一樣本、樣本數 100× 少、丟棄排序）。

2 × 2 消融，**全部在 inner-val 報告**：

| 軸 | 值 |
|---|---|
| label 定義 | `board`（明日漲幅榜 close→close，**raw 價**）/ `window`（明日 V 窗口，**adjusted 價**） |
| `K_label` | 5（正例率 5%）/ 10（正例率 10%，對齊 §8 top-decile） |

Oracle 差異已量：board-top-1 在我們窗口拿 +320.5 bps、window-top-1 拿 +573.7
（board 定義捕獲 56%，但可能更可學）。

**訓練 `K_label` 與部署 `k` 解耦**：部署 k ∈ {1,3,5}，靠預測機率排序。
這是「猜不中 top-1 也能賺」的機制本體——不需要命中第 1 名，只需要
P(進 top-`K_label`) 排得準。

### 5.2.3 X（特徵），分階段

**Phase 1（探針，約 25–35 欄）**——全部在 13:00(t) 前合法：

- **榜動態**（本 campaign 從未用過）：過去 20 日在成交額榜/漲幅榜的天數、排名軌跡
  （mean/min/slope over 5、20）、進出榜次數、排名 z-score
- **盤中形狀**（exec cache 既有欄位，未用過）：`nb30` 有量 bar 數、`v30`/`v_day` 早盤量佔比、
  `rs30`/`rspc` 窗內離散度、`hi`/`lo` 區間、`pmid` 相對 `vw15` 的 09:30–13:00 漂移
- **價量**：1/5/20 日 raw 報酬、距 20 日高點、20 日實現波動、成交額 z-score

**Phase 2（僅在 Phase 1 過關後）**：`processor_version=v5`，**必須日線重參數化**
（預設 `[1,5,30,240,1440]` 在日線上 = 5.7 年 > DEV 全長，整段會變 warmup），
且**必配 junk 對稱臂**（`L-HP02`/`L-TQ01`）。理由：橫斷面報酬日內高度相關，
**有效樣本數接近 1432 天而非 143k**，139 欄配 n≈1432 會找到大量噪音。

**美股入 X 的三條合法通道**（`P-METHO-03`）：

1. **產業對映**（類別型，非估計 beta）：半導體→SOXX/SMH、蘋概→AAPL/NDX
2. **交互項**：日層級美股狀態 × 個股特徵，由 HGB 學交互
3. **當 gate**：允許每日部位數浮動時，日層級特徵才有橫斷面意義

> **技術護欄**：**日層級 broadcast 特徵對「純日內排序」是零貢獻**（同一天對每檔同值，
> 排序時抵消）。單獨 broadcast 美股報酬不會有效，必須走上述三條之一。
> **已否證不再碰**：per-stock beta to US（§6.5 C，split-half rho +0.097 不顯著）。

### 5.2.4 池大小 N（參數化）

掃 `N ∈ {30, 40, 60, 80, 100}`。DEV 實測 IC_need（k=1）：

| N | 60 | 70 | 80 | 100 |
|---|---|---|---|---|
| base bps | +34.14 | +32.78 | +31.81 | +30.01 |
| **IC_need k=1** | **0.072** | 0.075 | 0.077 | **0.081** |

**池越小門檻越低**（前 60 名的隔夜溢價高於 61–100 名，蓋過極值加成的損失），
故向下延伸至 30/40。**以 DEV 的 0.081 為 N=100 正式門檻**——G0 的 0.064 含了現已封存的區間。

### 5.2.5 指標：Y1 可預測性 / Y2 可變現性（同一個模型，兩組指標）

**只有一個模型、訓練在 Y1；Y2 是會計不是 label。** 兩者分開量是因為它們會分岔，
而分岔在哪決定要修什麼（G1 §8 即為活例：預測完美但交易不到）。

| | 指標 |
|---|---|
| **Y1** | ROC-AUC；`hit@k = |pred top-k ∩ true top-k| / k`；`P(pred top-1 ∈ true top-k)`。**隨機基準 = k/N**（N=100：0.010/0.030/0.050/0.100；N=60：0.017/0.050/0.083/0.167） |
| **Y2** | 部署 k ∈{1,3,5} 的 net bps/day 與年化，**三檔成本並報**，**強制加掛 G1 §8 的 buyable filter** |

### 5.2.6 協定（不可協商）

DEV 四折（`folds.py`）；**模型 fit 在 inner-train、所有選擇在 inner-val、
test 面只花在單一 inner-val 勝出者身上**；FROZEN 封存不動。
2×2 label 消融與 N 掃描**全部在 inner-val 完成**。

### 5.2.7 Null 與對照

- circular-roll null ≥20 offsets（`L-UNI-06`）
- **junk 對稱臂**（同 pipeline、特徵換同維度雜訊）
- positive control（合成已知 IC 的分數）
- **同 k 隨機選股 null**（G2.5 §4.2 的教訓：不加這條會把「少交易/亂選也不差」誤讀成訊號）
- **曝險匹配 benchmark**：0050 只在同一隔夜窗持有（DEV +5.65 bps/day、SR 0.87）

### 5.2.8 Gate

全部成立才算過：

1. `median(4 折 test) > roll-null p95` 且 `> 0`
2. `per-fold Q1 > 0`（跨折一致）
3. Y2 在 58.5 bps 下 `net > 0`，且 **> 曝險匹配 benchmark**
4. 四折 `n_trades` 皆 ≥ 50（容量下限）

未過 → 第三臂關閉，記 Lesson，不進 G3。

### 5.2.9 Phase 0 探針的獨立 kill criteria

Phase 1 特徵、`K_label=10`、`label=board`、`N=100`，**只在 inner-val**：

- `AUC` 四折 median ≤ roll-null p95 → **G2 第三臂不立項**（連可預測性都沒有）
- `AUC` 過但 `hit@5` 四折 median < 2× 隨機（0.100）→ 立項但先驗降級

## 5.3 G2 第三臂 Phase 2-A：對帳 + meta-label 棄權層（2026-09-02，跑前凍結）

> Phase 0（[g2_arm3_phase0](reports/g2_arm3_phase0.md)）立項但 Y2 最佳 +9.3% < 曝險匹配
> benchmark +13.9%。§4 診斷指出瓶頸是「未濾掉昂貴的錯」（未命中 mean −58.8 bps），
> 不是特徵量。本節把 Phase 2 第一順位（meta-label / 棄權）與其前置對帳凍結為協定。
> **全部只在 inner-val；四個 TEST 面與 FROZEN 不動。**

### 5.3.1 前置對帳：hit@1 0.394 vs 0.251

Phase 0 §1 的 hit@1（window / K=10 / N=100）= 0.394（**未過** buyable filter、四折 median），
§4 的命中率 = 0.251（**過** filter、四折 pooled）。兩個因素必須拆開：

| 口徑 | 未過 filter | 過 filter |
|---|---|---|
| 四折 median | 0.394（已知） | ? |
| 四折 pooled | ? | 0.251（已知） |

並報：模型 top-1 落在 unbuyable 名字的比例 vs 池內 unbuyable 基率；
top-1 命中率 conditional on buyable / unbuyable；真 top-10 中 unbuyable 的佔比。

**預註冊裁決規則**：若 filter 因素解釋的差距 > 一半（即 `pooled 未過 − pooled 過` >
`|median 未過 − pooled 未過|`），則判定「**模型偏好買不到的名字**」（G1 §8 陷阱在模型層
重演），並：(a) 記為**棄權規則 #1**——決策時已鎖漲停的名字不得提名；(b) 把 label 端消融
「訓練樣本剔除 unbuyable 列」列為 5.3.2 的必配對照臂。

### 5.3.2 meta-label 棄權層

**架構**（`_common.md` §★ 活井「校準+棄權」的一般化；`L-CAA02`：模型只在 sizing 軸加值）：

| 層 | 內容 |
|---|---|
| **Stage 1（提名）** | Phase 0 的 arm-3 模型原樣：window label、`K_label=10`、27 欄、HGB 同超參數。`N ∈ {60, 100}` 並報（N 面太吵，不在此輪挑 N）。 |
| **Stage 2（該不該動手）** | 第二個 HGB，只在 Stage 1 每日 top-m（m=10）提名列上訓練。**label `y2 = 1{V > 0}`**——成本不進 label（紅線 4）；成本只在會計加。特徵 = 27 欄 + Stage 1 分數、分數之日內名次、與次名分數差、當日提名平均分數。Stage 2 可用日層級欄（決策是絕對的「動/不動」，不是日內相對排序，§5.2.3 護欄不適用）。 |
| **OOF 紀律** | Stage 2 的訓練用 Stage 1 在 inner-train 內的 **out-of-fold** 分數（3 個時間區塊、purge 21），避免 Stage 2 學到 Stage 1 的 in-sample 過度自信。inner-val 的 Stage 1 分數來自 fit 在全 inner-train 的模型。 |

**決策規則**（棄權 = 續抱，裁決 9）：k 個部位。每日以 Stage 1 分數排 buyable 提名，取 top-k；
第 j 個 slot 若 `p2 ≥ τ` 則旋轉（付 58.5 bps，賺 V），否則**續抱昨日該 slot 的名字**
（賺 `(1+W)(1+V)−1`，不付費）。續抱名字若當日無資料 → 強制旋轉。

三個棄權臂 + 一個對照臂，同 pipeline：

| 臂 | 棄權依據 |
|---|---|
| `s1-thresh` | 無第二模型：Stage 1 機率 `p1 < τ` 即棄權（零額外參數，R-CT01 精神） |
| `meta-slot` | Stage 2 `p2 < τ` 即該 slot 棄權 |
| `meta-day` | top-k 的 `mean(p2) < τ` 即當日全部 slot 棄權 |
| `no-abstain` | f=0，= Phase 0 的 Y2 |

`τ` 在 **inner-val** 校準以實現棄權比例 `f ∈ {0.2, 0.4, 0.6, 0.8}`。
選擇 = `argmax median(4 折 inner-val ann)` over `(臂, N, k∈{3,5}, f)`。

**必配對照**（缺一即讀數作廢）：

1. **同 f 隨機棄權 null**（200 draws，slot 級以機率 f 棄權）——**信用歸屬線**：G2.5 §4.2 已證
   「少旋轉」本身值錢，只有超過同 f 隨機的部分算 gate 的功。
2. circular-roll null ≥20 offsets（roll `p2` 序列）。
3. **junk 對稱臂**：Stage 2 特徵換同維度雜訊，**走完整同一套選擇協定**（`L-HP02`：量選擇端 curse）。
4. **positive control**：`p2` 換成 `1{V>0}` 加雜訊至 AUC≈0.65，證 pipeline 能把已知好的 meta 分數變成錢。
5. 曝險匹配 benchmark：0050 在**同一 inner-val 窗**的隔夜段。

**升格判準（決定要不要花 test 面，= 本輪任務 5）**：inner-val 最佳解須**同時**
`median > 0050 同窗` 且 `median > 同 f 隨機 null p95` 且 `per-fold Q1 > 0`。
未同時成立 → **不花 test 面**，記錄，續 Phase 2-B（產業對映美股）。

## 5.4 G2 第三臂 Phase 2-B：產業對映美股（類別型，2026-09-02 跑前凍結）

> §5.2.3 三條合法通道之一。**是對映，不是估計**：§6.5 C 已證 per-stock beta 是估計噪音。
> 工具 `tools/tw_xsec/tw_industry.py`（TWSE/TPEx 開放 API 產業別，快取 `Datas/tw_industry.pkl`）。

| 產業別 | 對映美股序列（US[t−1]） |
|---|---|
| 24 半導體 | SOXX |
| 25–31 電子六類 ∪ 蘋概（手工靜態名單 35 檔，池內命中 27） | AAPL |
| 17 金融保險 | SPY（快取無金融 ETF，以 SPY 代位） |
| 其他 / ETF / 未列（8 檔） | SPY |

**新增 X（Stage 1，5 欄）**：`us_map`（對映序列前一晚 log 報酬）、`us_map_rel`（= us_map − SPY）、
`us_map_5`（對映序列 5 個交易日累積）、`grp`（4 類，HGB categorical）、`apple`（0/1）。
交互由 HGB 自學，不手寫。

**三臂對稱**：`base`（Phase 0 的 27 欄）/ `+ind`（27+5）/ `junk-ind`（同 5 欄，但**產業對映在
symbol 間隨機置換**——保留每欄邊際分布，只破壞對映的意義）。

**判準（inner-val、四折、window K=10、N∈{60,100}）**：`+ind` 對 `base` 的 ΔAUC 與 Δhit@5
（**皆 buyable-filtered**，§5.3.1 規則）於 ≥3/4 折為正，**且**其 econ（hold-sim f=0，k=5）median
提升量 > `junk-ind` 的 |Δ|。未同時成立 → 通道 1 關閉，不進 Stage 2。

**蘋概名單的誠實註記**：名單以今日認知寫下，是對「集合」的輕微後見（不涉價格）；`junk-ind`
置換臂即為其對照。

## 5.5 G2 第三臂 Phase 2-C：v5 日線重參數化（2026-09-02 跑前凍結）

> §5.2.3 Phase 2 原第一順位，Phase 0 §4 診斷後改為最後。工具 `tools/tw_xsec/v5_daily.py`。

**重參數化**（1MIN 預設 [1,5,30,240,1440] 在日線 = 5.7 年 > DEV）：
`window_sizes [5,20,60]`、`multi_scale_return_periods [1,5,20,60]`、`signed_structure_periods [5,20,60]`、
`spectral_windows [64]`、`residual_windows [20,60]`、`ehlers_norm_window 60`、wavelet levels 3 /
energy 20 / norm 60、`momentum_regime_ma_window 120`、MTF 關（需 1MIN）、Volume 開
→ warmup 64、**143 欄**。**時序**：以 t−1 收盤前的 bar 計算、整列前移一日（`known_at=close_t_minus_1`）。

**三臂對稱**：`base`（27）/ `+v5`（27+143=170）/ `junk-v5`（27 + 143 欄同形狀 N(0,1)）；
另報 `v5-only`（143，不含 27）以判 v5 是否涵蓋榜動態與盤中形狀。

**判準**：同 §5.4（ΔAUC、Δhit@5 ≥3/4 折為正且 econ 提升 > junk 的 |Δ|）。
**有效樣本警示**：橫斷面報酬日內高度相關，n_eff ≈ 1432 天而非 143k 列；170 欄配 n≈1432 會找到
大量噪音——`junk-v5` 的 ΔAUC 就是這個 curse 的量尺，`+v5` 只有超過它才算。

## 5.6 花 test 面的統一條件（任務 5）

§5.3 / §5.4 / §5.5 全部在 inner-val 完成後，**只有**某一單一組態同時滿足
`median > 0050 同窗` 且 `median > 對應 null p95`（棄權臂 = 同 f 隨機；特徵臂 = junk 臂）且
`per-fold Q1 > 0`，才把**那一個**組態花在四個 TEST 面上（一次）。否則不花，FROZEN 不動。

## 5.7 test 面的單次具名消費：arm-3 nominator × 續抱會計（2026-09-02，跑前凍結）

> §5.3–5.5 在 inner-val 全部完成（[g2_arm3_phase2](reports/g2_arm3_phase2.md)）。棄權層三臂
> GateFail、產業對映 CLOSE、v5 CLOSE。**唯一**同時滿足 §5.6 三條件的組態如下，本節將它具名，
> 之後**一次**花在四個 TEST 面上。

### 5.7.1 被消費的組態（不再有任何自由度）

| 項 | 值 |
|---|---|
| 提名模型 | Phase 0 arm-3 原樣：window label、`K_label=10`、27 欄、HGB（depth 3 / 200 iters / lr 0.05 / leaf 100 / l2 1.0 / seed 0），**fit 在該折 inner-train**（= inner-val 驗證過的同一個模型，不重 fit） |
| 池 / 部位 | `N=60`、`k=5`，每日 top-5 buyable 提名（棄權規則 #1：鎖漲停者不提名） |
| **會計** | **續抱會計 f=0**：被再次提名的名字**不賣掉重買**（省來回成本、承擔日內腿 W）；未再提名者以新提名替換（付 58.5 bps）；續抱名字當日無資料則強制旋轉 |
| 成本 | 58.5 bps（主判準）；47.1 / 38.0 並報 |

**與原文的偏離，明文記錄**：§5.3.2 表中「`no-abstain` | f=0，= Phase 0 的 Y2」寫錯了——
Phase 0 的 Y2 每日賣掉再買回同一名字。續抱會計是裁決 9（棄權 = 續抱）在 f=0 的自然讀法
（「slot 持有 X、候選是 X → 無事可做」），實作於 `g2_meta.simulate()` 且在 §B 結果出現前已寫定
（tool docstring），但**不是 spec 的字面**。此偏離使 slot 曝險由隔夜變為 24h（約 47% 的 slot-day），
故 benchmark 一律換成 24h 曝險匹配版（§5.7.2）。

### 5.7.2 每個 TEST 面上並報的對照（皆在同一 175 天窗內重算）

`full-rotation`（Phase 0 會計）/ `never-rotate`（第一天提名後永不換）/
**`sticky-random` p95**（同 k、同持續率的隨機選股，100 draws；design §5.2.7 的「同 k 隨機選股 null」）/
**`roll null` p95**（提名分數依日 circular-roll，≥20 offsets）/ `0050 24h` / `0050 隔夜` / `池 EW 24h`（無成本上界）。

### 5.7.3 Gate（全部成立才 Record；任一不成立 → 記 Lesson，arm-3 test 面已花、此後任何調整皆 in-sample）

1. `median(4 折 test) > sticky-random p95 median` **且** `> roll-null p95 median`
2. `per-fold Q1 > 0`
3. `median > 0050 24h median`，且逐折勝 0050 24h ≥ 3/4
4. 四折 `n_rotations ≥ 50`

### 5.7.4 預註冊預測

| ID | 預測 | 依據 |
|---|---|---|
| **P-TWX-22** | test median 落在 **+10 ~ +30%**（inner-val +38.7 的 1/4–3/4）；過 null p95（sticky / roll 皆 ≤ −10%）；**但 Q1 ≤ 0**（test 折 1 = 2022 熊市窗，續抱的 24h 曝險在該窗必負）→ 判準 2 不成立，**不 Record**，記為「訊號真、曝險未管」 | §4 腿拆解：隔夜腿 +150% 毛是真，但續抱日內腿與 24h beta 在熊市窗無保護；折 2 inner-val −27.9 即為樣本 |
| **P-TWX-23** | test 上 `full-rotation` median 落在 −10 ~ +10%，續抱會計對它的增量 ≥ +20 pp 於 ≥3/4 折 | 增量的來源是機械的成本節省（旋轉率 ~0.5 × 143%），不依賴 regime |

### 5.7.5 消費後的紀律

四個 TEST 面自此對 **arm-3 的任何變體**（N、k、K_label、特徵、會計）皆為 in-sample。
後續若要再驗 arm-3，只剩 FROZEN（檢疫區，須另立具名消費條文）、2026-09-02 之後的前向資料、
以及 Study B 的 +51 檔。

## 5.8 Study A′ 的池定義（2026-09-04 用戶裁決，等 Study B batch 2 完成後執行）

1. **資料完備**：入池名字過去 20 個交易日每日皆須有 1min bar（現行只要求 t 與 t+1）。
2. **13:00 鎖漲停者不入池，X 與 label 兩邊同時剔除**：以 exec cache 新增的「13:00 前最後成交價」快照判定
   是否貼在漲停價（決策時點合法）。DEV 實測：開盤鎖只攔住買入窗鎖死的 53%，盤中均價鎖攔 78%，
   13:00 快照才是對的旗標。開盤鎖是其子集合。鎖跌停賣出端僅 0.03%，不處理。
3. **禁用日線規則剔除**（`close==high`、漲幅 ≥ 9.5%）——G0 §2 已證會誤殺過半買得到的名字。
4. exec cache 重建時一併加入 13:00 快照欄；universe 以修正後的 `norm_symbol` 對齊。
5. 全部只在 inner-val；四個 TEST 面是否對修正池重新登記，另案裁決（§5.7.5）。

## 5.9 明天的排行榜 vs 本 campaign 的 label（2026-09-04 釐清）

label 是「今天池內名字，明天在 V 窗口的報酬排前 10」，**不是**「明天上交易所漲幅榜」。DEV 實測
（全市場 1,443 檔重建之隔日漲幅榜，raw 收盤對收盤）：池內名字上交易所 top-10 的比例 0.8%（每日 0.5 檔）、
top-100 為 10.7%；我們窗口的 top-10 只有 34% 進得了交易所 top-100。以交易所榜為 label 會使正例率 < 1%
且量的是不可交易的收盤對收盤窗。此段為統計對照，非模型。

## 5.10 Study A′ 預註冊（2026-09-04 草稿凍結；**執行條件 = Study B batch 2 補齊 + exec cache 最終重建**）

### 5.10.1 資料與 universe
修正後 `norm_symbol`；exec cache 含 13:00 快照欄（`p1300 / hi1300 / lo1300`）。universe = tw_daily ∩ tw_min
（預期 ≈ 1,190 檔：612 + batch 2 的 581）。資料分級逐字沿用 §5「資料分級」（`folds.py`，DEV/FROZEN 邊界不變）。
池定義依 §5.8：成交額榜 top-N ∩ 衛生 floor ∩ 20 日 1min 完備 ∩ 非 13:00 貼漲停（X 與 label 兩邊剔除）。

### 5.10.2 逐字重跑的協定（全部 inner-val；test 面不在本節範圍）
1. **G1** 三條基準線（隨機選股 bootstrap / 0050 隔夜與 24h / 零參數規則載體）。
2. **G2.5** 在 `g2_5_folds.py` 協定下重跑（選擇只在 inner-val）。
3. **G2 arm-3 Phase 0**：2×2 label 消融 + N 掃描 {30,40,60,80,100}，hit@k **一律 buyable-filtered**。
4. **續抱會計 f=0** 的 §4/§4.1 全套：腿拆解、同持續率隨機選股 null、roll null、0050 24h、池 EW 24h。
棄權層（Phase 2-A）、產業對映（2-B）、v5（2-C）**不重跑**：三者的關閉理由（無 power / 等於 junk / 等於 junk）與 universe 無關。

### 5.10.3 新增消融（同樣只在 inner-val，各配 junk 或 null）
| 軸 | 值 | 對照 |
|---|---|---|
| label 定義 | `window`（現行）/ `board`（池內收盤對收盤）/ **`xboard100`**：明天在交易所（衛生名單內）漲幅榜 top-100 **且** 13:00 買得到 | 三者同 fold、同 null；AUC 不可跨 label 比較，比 hit@k 倍數與 econ |
| 交易口徱 | `V`（13:25→09:15，現行）/ **`U`**（09:01–09:30 買 → 隔日 09:01–09:15 賣；決策在 close(t-1)，X 去掉七個盤中欄；unbuyable 旗標改為 09:01–09:30 貼漲停） | 裁決 2 的對照臂，首次套在 selector 上 |
| 池定義 | 成交額 top-60（現行）/ 20 日波動 top-60 / 前一日漲幅榜 top-60 | 日線普查（§5.10.5）顯示三者「明日上榜」基率 24–28%，皆配同 k 隨機選股 null 與鎖漲停率並報 |

### 5.10.4 A(408) vs A′ 的比較判準
同一指標逐折並列（G1 三線、G2.5 median/Q1、Phase 0 AUC/hit@5/econ、續抱會計 median/Q1）。
「顯著不同」= |Δ median| 超過 A(408) 四折的 IQR。無論方向，差異本身寫入 closure（P-TWX-10 的精神）。

### 5.10.5 日線普查（2026-09-04，不需 1min，已做）
「明日上交易所漲幅榜 top-100（衛生名單約 590 檔內）」的基率，池定義於 t-1 收盤：

| 池（60 檔） | P(明日 top-100) | P(明日 top-30) | 明日 raw 報酬均值 | P(明日漲 ≥9.5%) |
|---|---|---|---|---|
| 成交額榜 | 24.2% | 8.4% | +9.7 bps | 2.43% |
| 前一日漲幅榜 | 24.1% | 10.2% | +4.2 | 3.95% |
| 20 日波動 | 27.9% | 13.4% | +14.6 | 5.84% |
| 5 日報酬 | 26.3% | 11.5% | +10.8 | 4.57% |
| 前一日跌幅榜 | 22.7% | 7.8% | +12.7 | 2.58% |
| 隨機 60 | 18.2% | 5.4% | +7.2 | 1.54% |

**任何 t-1 可知的池定義都只能把基率從 18% 抬到 28%**——「明天誰上榜」本來就是要預測的東西，池只能粗篩。
基率較高的池（波動、漲幅）同時帶更高的鎖漲停率（4–6% vs 2.4%），也就是更多買不到的正例。

### 5.10.6 預註冊預測
| ID | 預測 | 依據 |
|---|---|---|
| **P-TWX-24** | A′ 的 G1 池隔夜段 gross（bps/day）與 A(408) 之差 **在四折 IQR 內**；上櫃股加入不改變「gross 大勝、net 輸」的結構 | 上櫃股流動性較低，成本結構相同 |
| **P-TWX-25** | `xboard100` label 的 hit@k 倍數與 econ **皆低於** `window`，差距超出 junk 帶寬 | §5.9 重疊低、窗口不對 |
| **P-TWX-26** | `U` 口徑下 arm-3 的 inner-val econ **低於** `V`，且 AUC 下降 ≥ 0.03（失去盤中七欄） | G0 日內段 −25 bps/day；§4 續抱日內腿 −60 bps/slot-day；G1 U 臂隱含 IC 0.003 |
| **P-TWX-27** | 池定義三者中，成交額 top-60 的續抱會計 median 最高；波動池的鎖漲停率使其 buyable-filtered econ 反而最低 | §5.10.5 |

### 5.10.7 抗過擬合消融（2026-09-04 用戶同意；inner-val、配 junk 臂；量 val−train 差距與 val econ）

| # | 消融 | 內容 | 預測 |
|---|---|---|---|
| 1 | symbol-block bagging | 10 個 HGB，各自只用隨機 70% 的名字訓練，預測取平均 | AUC 差 0.045 → ≤ 0.03；val econ 持平或略升 |
| 2 | 特徵每日橫斷面 rank 化 | 27 欄逐日轉百分位（日層級欄除外） | 同上；跨 regime 折的離散度下降 |
| 3 | inner-val early stopping | 以 inner-val AUC 停樹（選擇在 inner-val，合法） | train 降、val 持平 |
| 4 | 強正則 | leaf 100→300、200 棵→100 棵 | train 降、val 不升 |

**共同預測（P-TWX-28）**：四者皆修不掉 inner-val 折 2 / test 折 1 的負值——那是 regime 依賴，不是樣本過擬合；
修法在曝險層（§5.10.8）。基準：Study A(408) 的 AUC train/val/test = 0.735 / 0.691 / 0.685，
續抱會計 median +71.5 / +38.7 / +27.7。

### 5.10.8 曝險層：beta 對沖臂（2026-09-04 裁決 15 納入，跑前凍結）

**動機**：續抱會計把 47% slot-day 變成 24h 多頭曝險，test 折 1（2022 熊市）−57.3%。label 方差 31% 是共同因子；
閾值執行器已兩度證明分不出「該抱／該賣」，故改在曝險層做結構性修正。

**對沖腿的代理**：以 **0050 在同一時窗的報酬**代理台指期（exec cache 有 0050 的 vw15 / vwpc，窗口對齊）。
基差風險與期貨 vs ETF 差異列為誠實邊界；成本以期貨計：每邊 0.5 bps（交易稅 0.002% + 手續費），不用股票的 58.5。

**兩個對沖臂 + 原臂並報**：

| 臂 | 對沖範圍 | 每日報酬 |
|---|---|---|
| `unhedged` | 無（= §5.7.1 續抱會計） | r_p |
| `hedge-intraday` | 只對沖續抱 slot 的日內腿（09:15→13:25），用 β·r_0050(W) | r_p − h·β·W_0050 − 對沖成本 |
| `hedge-24h` | 對沖全部持倉時段（日內 + 隔夜） | r_p − β·r_0050(同時段) − 對沖成本 |

h = 當日續抱 slot 佔比；β 二選一並報：**β=1**（零參數）與 **β̂**（各名字對 0050 的 60 日 rolling 日線 beta，t-1 可知，
取部位平均）。對沖名目每日重設，成本按名目變動量計。

**判準（inner-val，四折）**：對沖臂相對 `unhedged` 的 **Q1 提升**為主指標，median 不得下降超過對沖成本 + 0050 隔夜溢價
（DEV 約 +14%/yr）。同持續率隨機選股 null 同樣套對沖會計後重算（信用歸屬線不變）。

**預測（P-TWX-29）**：`hedge-24h / β=1` 把 inner-val 折 2 從 −27.9 拉回 −10 以內、Q1 由 +21.9 升至 ≥ +30，
median 下降 ≤ 15 pp（失去 0050 隔夜溢價 + 成本）；`hedge-intraday` 效果介於兩者之間；β̂ 不優於 β=1（估計噪音，§6.5 C 同構）。
四折之中共同因子解釋不了的個股日內回落（約 −60 bps/slot-day 的一半）仍留在 unhedged 與 hedged 兩臂的差之外。

### 5.10.9 混合池（用戶提案 2026-09-04，列為池定義消融的第四個值）

`gainer(t-1) top-m ∪ turnover top-(60−m)`，m ∈ {10, 20, 30}。日線普查見報告；重點：label 前 10 名會不成比例落在
漲幅榜那一半（方差大者佔據相對排名），AUC 會因「分辨兩群」而機械上升，**不代表**技能——比較只看 hit@k 倍數與
buyable-filtered econ，並附「label 來自哪一半」的比例。**混合池不是抗過擬合手段**（它改變母體，不降低模型方差），
是池定義的一軸。

## 5.11 附錄實驗 A′-pool-stability：候選池的變動速度是否為續抱會計旋轉成本的主因（2026-09-08，跑前凍結）

> campaign 已於 2026-09-07 結案 NoGo（[closure.md](closure.md)）。本節是**具名附錄實驗**，不重開 campaign；
> 全部 inner-val，四個 TEST 面與 FROZEN 不動（§5.7.5、L-TWX09）。工具：`tools/tw_xsec/g2_pool_stability.py`。

### 5.11.1 實驗規格（用戶原文，逐字）

- 全部 inner-val（folds.py 四折），續抱會計 f=0（g2_meta 的 simulate / section_c / section_d 機制），N ∈ {60, 100}，k ∈ {3, 5}，
  label=window K_label=10，pool_def=aprime（§5.8：20 日 1min 完備 + 13:00 鎖漲停雙邊剔除），成本 58.5 bps。
- 池軸四個值：
  (a) turnover top-N（現行，board_turnover_prev）
  (b) 常客名單 W=60：過去 60 個交易日在 turnover top-N 出現 ≥ 10 天的名字，t-1 可知，逐日滾動；名單超過 N 時依 60 日出現天數取前 N
  (c) 常客名單 W=120，d ≥ 20，同上
  (d) turnover top-360（衛生 floor 與 aprime 遮罩照用；k 仍為 3/5）
- 每格報：池每日進出名字數、旋轉率、成本腿、V 腿、W 腿、hold f=0 逐折 + median + Q1、同持續率 sticky-random null（100 draws）mean/p95、
  roll null p95、0050 o/n 與 0050 24h（基準腿必須用未遮罩資料）、pool EW 24h。
- 預註冊預測（寫進 §5.11）：(b)(c) 旋轉率由 0.67 降到 0.5 以下、成本腿縮 ≥ 30 pp，但 V 腿同步縮，median 淨變化在 ±10 pp；
  (d) 的 Q1 不高於 N=100 現行值 +30.6。
- kill criterion：沒有任何池同時 Q1 > +30.6 且 median ≥ +44.1（現行 N=100 k=5 的 A′ 讀數）→ 關閉池定義軸，寫入 closure.md Open threads。
- 現行 A′ 讀數（對照用）：N=60 k=5 hold f=0 逐折 +153.0 / −52.4 / +3.4 / +56.6，median +30.0，Q1 −10.6，旋轉率 0.67，
  成本腿 −95.7，V 腿 +45.9，W 腿 −14.1；N=100 k=5 逐折 +63.2 / +2.2 / +40.1 / +48.0，median +44.1，Q1 +30.6；
  0050 24h 逐折 +10.5 / −48.1 / +33.8 / +25.7。跑出 (a) 後先確認與這些數字逐位相同，再看其他池。

### 5.11.2 預註冊預測（編號，事後逐條對照）

| ID | 預測 |
|---|---|
| **P-TWX-30** | (b)(c) 的旋轉率由 0.67 降到 **0.5 以下** |
| **P-TWX-31** | (b)(c) 的成本腿縮 **≥ 30 pp**（相對 (a) 同 N 同 k） |
| **P-TWX-32** | (b)(c) 的 V 腿同步縮，hold f=0 **median 淨變化在 ±10 pp** |
| **P-TWX-33** | (d) 的 Q1 **不高於** N=100 現行值 +30.6 |

**Kill criterion**：沒有任何池（(b)(c)(d) 的任一 N×k 格）同時 Q1 > +30.6 且 median ≥ +44.1 → 關閉池定義軸，寫入 closure.md Open threads。
若有格子過 → 寫「接進前向 paper-trade 與現行版並排」。

### 5.11.3 實作註記（跑前寫定，屬預註冊的一部分）

1. **池只換隸屬、特徵不換**：`g2_probe.build(board=...)` 的 `board` 只決定池隸屬 `M`（`board.where(ok & V.notna()).rank ≤ N`）；
   27 欄特徵中的 turnover 榜位欄（`to_rank` 等）仍以 `board_turnover_prev` 計算，`to_days20` / `entries20` 沿用 `M` 定義（隨池而變）。
   如此孤立「池」這一軸，selector 的資訊集不變。
2. **常客名單的歷史隸屬**：第 s 日的「在 turnover top-N」= `board_turnover_prev` 在 `pool_mask(aprime)` 下的 rank ≤ N
   （不含 `V.notna()`，因後者需 s+1 資料）；第 t 列的出現天數 = 該布林序列 `shift(1).rolling(W).sum()`，
   `attrs['known_at']='close_t_minus_1'`，過 `assert_no_lookahead(·,'pm')`。天數 < d 者為 NaN（不入池）；
   天數相同者以 turnover(t-1) 高者優先（名單超過 N 時「依出現天數取前 N」的 tiebreak）。
3. **折幾何對齊**：(b)(c)(d) 一律沿用 (a) 同 N 的 DEV 索引（(d) 沿用 (a) N=100），使四折 inner-val 窗逐日相同；
   工具印出各池在 DEV 上 `M ≥ 20` 的天數比例。
4. **基準腿**：0050 的 V / W 一律取未遮罩資料（L-TWX08），工具印出 0050 o/n 與 24h 逐折並與 §5.11.1 對照。
5. **null 的 rng**：sticky-random 100 draws 與 roll null 逐格重抽（seed 42），數值不會與 `g2_meta` §D 逐位相同；
   hold f=0 / 腿拆解為確定性（HGB `random_state=0`），(a) 必須逐位相同。
6. **紅線**：不跑 `g2_5_folds` 不帶 `--no-test`、不跑 `g2_meta` section E、不讀 `fold.test` / FROZEN。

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
| **P-TWX-11** | Phase 0 探針的 board-top-10 隸屬**可預測**（AUC 四折 median > roll-null p95）——榜有記錄在案的結構（成交額榜日對日重複率 77.0%） | G1 §2.3 / §5 |
| **P-TWX-12** | 但 Y2 在 58.5 bps 下 **k=1 淨負**——DEV 的 IC_need 0.081 高於 `L-CAA04` 天花板 ~0.05 的 1.6× | §5.2.4 / `L-CAA04` |
| **P-TWX-13** | `label=board` 的 AUC **高於** `label=window`（board 是更乾淨、更持續的現象），但每單位 AUC 的變現效率 window 較高（oracle 573.7 vs 320.5） | §5.2.2 oracle |
| **P-TWX-14** | 小池較優：`N∈{30,40}` 的 net 高於 `N=100`，方向與 IC_need 表一致 | §5.2.4 |
| **P-TWX-15** | `K_label=10` 的 AUC 高於 `K_label=5`（正例多、梯度穩），但兩者 Y2 淨值差落在噪音內 | 不平衡溫和（`L-IMB01`） |
| **P-TWX-10** | Study B（+51 檔、覆蓋 0.80）的 base 與 IC_need 相對 Study A 的變動**小於 noise floor**（即 universe 偏誤不 binding）；若變動顯著則 A 的全部結論須重讀 | 未知方向的偏誤，此為預註冊的雙向賭注 |
| **P-TWX-16** | §5.3.1 對帳：差距**主要來自 buyable filter**（模型偏好已鎖漲停的名字）——`gap_open`/`morn_drift`/`mid_drift` 直接辨識已在漲停價的名字，而這些名字在真 top-10 中過度代表（鎖死漲停隔日續漲） | G1 §8；Phase 0 §4「挑的是已經在跑的名字」 |
| **P-TWX-17** | `s1-thresh`（只用 Stage 1 機率棄權）**贏不了同 f 隨機 null**——隸屬機率高的名字正是雙峰的那群，機率本身不分離「續攻」與「急殺」 | Phase 0 §4 雙峰診斷 |
| **P-TWX-18** | `meta-slot`/`meta-day` 於 f≈0.4–0.6 **過同 f 隨機 null p95**，且 median ann 較 no-abstain 提升 ≥ +5 pp；**但仍不過 +13.9% 的 0050 同窗線** → 本輪不花 test 面 | saga 一貫 oracle 捕獲率 10–20%（P-TWX-8/9）；G2.5 gate 的美股增量確有但薄 |
| **P-TWX-19** | 同 f 隨機 null 自身即大幅優於 no-abstain（f=0.6 時 ≥ +10 pp）——即「少旋轉」的機械紅利佔棄權層總增量的大半 | 旋轉本身 −33.59 bps/day（G2.5 §1） |
| **P-TWX-20** | `+ind` 的 ΔAUC median < +0.01、econ 提升落在 `junk-ind` 的 |Δ| 內——日層級美股主要是 gate 資訊（§6.5 B），產業間的橫斷面差異在隔夜窗小 | §6.5 A/C；Phase 0 §4 瓶頸不在特徵 |
| **P-TWX-21** | `+v5` 的 ΔAUC ≤ +0.01 且 econ 不優於 `junk-v5`；`v5-only` **劣於** `base`（丟掉榜動態與盤中形狀） | Phase 0 §4；n_eff≈1432 的 curse（L-HP02） |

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
  **偏誤已量化（2026-09-01；2026-09-04 更正）**：2019+ 成交額榜 top-100 出現過 **1099 檔**，其中僅
  385 檔有 1min，**board-slot 覆蓋率 0.591**。**更正**：此數字受 `norm_symbol` bug 影響（上櫃股全部被判缺），修正後為 0.712，補完 batch 1 後 0.852（[symbol_norm_bug](reports/symbol_norm_bug.md)）。缺的**不是雜魚而是榜上常客**——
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
| universe | 現有 408 檔（**bug 下的 universe**；修正後 580） | batch 1：+32 檔真缺 → 612 檔、覆蓋 0.852（2026-09-03 完成）；batch 2：+581 檔 → 覆蓋 1.000（**2026-09-06 完成**；Study A′ 2026-09-07 執行，見 `reports/study_a_prime.md`） |
| 起算日 | 2019-01（現有 1min 起點） | **同一起點**（新標的必須回補至 2018-12，見下） |
| 協定 | G1 → G2.5 → G2，本檔全部規格 | **逐字相同**，不得調整任何參數 |
| 時序 | **立即執行** | 資料補齊後執行 |
| 判準 | 自身 gate | **與 A 的差異**是否超過 noise floor（P-TWX-10） |

**紅線**：新補標的**必須回補到與現有資料相同的起點**。起點不齊會直接複現
`L-UG02`（per-symbol 相對時間折把「歷史長度」偽裝成「分佈穩定」，longhist 假槓桿），
使 A/B 差異無法歸因於 universe 本身。

**Study B 不是 Study A 的延伸而是重跑**：同一套預註冊協定、同一組預測、獨立的
results 列。A/B 差異本身是一個讀數（universe 偏誤的量級），無論正負都寫入 closure。

## 前向凍結裁決紀錄（HH-774，append-only）

> 只追加、不改寫。每筆寫明日期與 issue；本節 commit 早於第一筆重訓／復現讀數。

### F1 — E1 N100k5 rank-ize、續抱 f=0（HGB）凍結設定（2026-10-13，HH-783）

**研究讀數（對帳目標）**：`reports/study_a_prime.md` §7.1 `rank` N=100 列——inner-val 續抱 f=0、k=5、@58.5（`g2_meta.simulate`，all-True act），
逐折 +77.8 / +21.3 / +17.5 / +88.7，中位 +49.6、Q1 +20.3（ann %）。注意這是 **inner-val** 讀數（草稿 §1 寫成「TEST 中位」是筆誤；TEST 面已於 g2_meta §E 花掉）。
當年 run：`g2_aprime_overfit.py --pool-def aprime`，程式碼 b708762（報告完成 commit；`g2_aprime_overfit.py` 自 86fee7f 未變）。

| 項 | 凍結值 | 理由 |
|---|---|---|
| 模型 | `HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, min_samples_leaf=100, l2_regularization=1.0, random_state=0, early_stopping=False, max_iter=n_trees)` | Phase 0 arm-3 超參數逐字；唯一改動是關掉 `early_stopping='auto'`（當年 >10000 列即啟用、隨機 10% 列驗證） |
| 特徵 | `g2_probe.build()` 27 欄（b708762 版），逐日橫斷面百分位 rank（`g2_aprime_overfit.rankize`，`mkt_gap`／`us_SOXX`／`us_SPY` 不 rank） | 研究配方 |
| 池 | `--pool-def aprime`，b708762 的 `tools/tw_xsec`（舊 turnover 軸）；**不用現行共用碼** | 草稿 §10 結論 |
| label | window（V = vw15(t+1)/vwpc(t)），K_label=10，N=100 | 研究配方 |
| `n_trees` | **規則**：取「當年配方逐字復現」（見下）在 N=100 rank 四折的實際 `n_iter_` 中位數，`floor(中位 + 0.5)`；四折全到 200 上限則為 200。解出的值另起一筆 F2 追加後才訓練 | 當年 200 只是上限、實際棵數由隨機列早停決定且未記錄；以當年實際棵數凍結最接近研究模型。規則先於任何讀數寫定，`n_iter_` 不是對帳指標 |
| 前向訓練窗 | DEV 內 label 不觸及 FROZEN 的最後 515 個交易日（＝inner-train 長度 `TRAIN_LEN − PURGE − TEST_LEN`）；截至 DEV 倒數第二天（DEV 最後一天的 V label 用到 2025-01-02 → FROZEN，剔除） | 與研究每折 inner-train 同長，樹數規則在這個樣本量上才成立；不碰 FROZEN 面 |
| 重訓頻率 | 不重訓（單次凍結；前向期間模型固定，要重訓另開 issue） | 前向要驗的是凍結模型本身 |
| seed／決定性 | `random_state=0`；`OMP_NUM_THREADS=4`；`early_stopping=False`；列序＝stack 的 (date, sym) 排序 | HGB 沒有 deterministic 參數（HH-695 keep-gate） |
| 函式庫 | scikit-learn 1.8.0（`uv.lock` 自 6870927 起；HH-782 查證） | — |
| 輸入 | `Datas/tw_xsec_exec.pkl`（sha `9b6f5b19…`）、`Datas/us_daily.pkl`（sha `ebadd242…`，b708762 的 `us_probe` 讀這份 Alpaca 快取）、`tw_daily.bars`（DB，限 `date ≤ 2026-09-04`）→ 重建 `tw_xsec_aprime_stack.pkl`，重建後 sha 記進 F2 | 當年 stack 兩台都沒有（草稿 §6′）。當年 `load_daily_panels` 不帶 `end`、讀到 run 當下；2026-09-07 15:30（台北）前 DB 最新一天是 09-04。`end` 在 back-adjust 之前套用（與現行 loader 同語意）。2026-10-13 查 `tw_daily.bars`：`price_basis` 全為 NULL（未經 `rebuild_tw_daily_raw.py`） |

**儀器復現（先於對帳）**：在重建的 stack 上以**當年配方逐字**（`make_hgb()`，`early_stopping='auto'`、`max_iter=200`）跑 N=100 rank 四折，
逐折 hold f=0 與研究讀數比：|差| ≤ 0.1 pp（報告取到 0.1）全過才算 stack 重建成功。**不過 → E1 判「不可用（儀器未復現）」**，
不管下一步對帳結果，也不改重建方式湊數（要改先開 `role:research_engineer` 子 issue 證明 bug）。

**對帳（凍結配方）**：每折以凍結配方（固定 `n_trees`、不早停）在該折 rank-ize 的 inner-train 上重擬、在 inner-val 上算 hold f=0 k=5 @58.5，
與研究逐折讀數比。前向模型本身訓練在 DEV 尾段、對四折的 inner-val 都是樣本內，不能直接拿來打分——對帳只驗「配方」，
並檢查讀回的前向模型 `get_params()` 與凍結配方一致、`n_iter_ == n_trees`。

| 容差項 | 值 | 理由 |
|---|---|---|
| `median_abs` | 10.0 pp | §7.2 的 junk 臂帶寬 ±10 pp：pipeline 改動對噪音臂的效果量級 |
| `q1_abs` | 10.0 pp | 同上 |
| `per_fold_abs` | 25.0 pp | 2.5 倍 junk 帶寬；§7.2 的 pipeline 改動在單折上動到 ±67 pp，單折只擋極端偏移 |

不可用＝如實記錄，不改判準、不調參湊數（HH-774）。

### F2 — E1 stack 重建、儀器復現與 `n_trees` 解值（2026-10-13，HH-783）

- **stack 重建**：`forward_freeze_e1.py rebuild`（b708762 的 detached worktree，`tw_daily.bars` 3,267,099 列、最新 2026-09-04）→
  `tw_xsec_aprime_stack.pkl` sha256 `59b14e8d24f439cbb1d5506faf34a493c5e6b56ac73f60ee63dc7d1a7d02157d`；N=100 DEV 1433 天 2019-01-29..2024-12-31、143,300 列、27 欄。
  當年 `us_probe` 頂層 `import requests`（只在 US 快取不在時才連 Alpaca），現行 venv 沒有 → 以空模組代替，並先 assert `Datas/us_daily.pkl` 存在
- **儀器復現（F1 判準 |差| ≤ 0.1 pp）：PASS**——逐折 +77.8405 / +21.2964 / +17.4566 / +88.7330 vs 研究 +77.8 / +21.3 / +17.5 / +88.7（|差| ≤ 0.044）。
  當年實際 `n_iter_` 79 / 146 / 105 / 153
- **`n_trees` 解值（F1 規則）**：中位 125.5 → `floor(125.5 + 0.5)` = **126**
- **前向訓練窗**：2022-11-14 → 2024-12-30（515 天，DEV 最後一天 2024-12-31 剔除）
- 以上只是 F1 規則的代入，不改任何判準；本筆 commit 早於凍結配方的第一筆重訓／對帳讀數

### F3 — E1 修正池重凍結設定（2026-10-14，HH-890；TWD-DAT-004 D3）

**為什麼重凍結**：HH-800 裁決前向登錄一律用修正池；HH-830（TWD-DAT-004，HH-880 Approve）D1 留登錄、D2 錨點 +49.6 → **+52.6**、
D3 前向模型在修正池上重凍結。F1／F2 那份（舊池，`e1_xsec_n100k5`）**不註冊**（使用者 2026-10-14 裁決），config 與快照保留、不覆寫。
新 config `configs/forward_freeze/e1_xsec_n100k5_fixpool.yaml`，entrypoint `tools/forward_freeze_e1_fixpool.py`。

| 項 | 凍結值 | 理由 |
|---|---|---|
| 池 | `pool_mask(fixes=POOL_FIXES)`＝`turnover_raw`、`floor_raw_prev`、`lock_same_track`，現行共用碼（PLATFORM_VERSION ≥ 1.8.0） | HH-800／D3 |
| stack | HH-790 `build_stack(fixes=POOL_FIXES)`；輸入同 TWD-DAT-004：`tw_xsec_exec.pkl` `9b6f5b19…`、`us_daily.pkl` `ebadd242…`、`tw_daily.bars` 限 `date ≤ 2026-09-04` 並 pin `content_sha256` `a1248da7…`（HH-830 T0） | TWD-DAT-004 的 A／B 組讀數就是在這個 stack 上量的；pin 擋住 DB 回補 |
| 模型／特徵／label／seed／決定性／函式庫 | 同 F1（HGB 超參數、27 欄 rank-ize、window label K_label=10、`random_state=0`、`early_stopping=False`、`OMP_NUM_THREADS=4`、scikit-learn 1.8.0） | 只換池，不換配方 |
| `n_trees` | **126**（沿用 F2） | F1 規則是「取研究那一次 run 的實際棵數」；修正池的研究讀數是 20 種子，每個種子的棵數都不同（四折中位 100.5～146），沒有單一的那一次可取。TWD-DAT-004 B 組量的凍結配方就是 126 棵，沿用才讓 B 組讀數直接適用；重解 `n_trees` 等於換配方 |
| 前向訓練窗 | 同 F1 規則（DEV 尾段 515 天、剔除 DEV 最後一天）；預期 2022-11-14 → 2024-12-30（HH-830 T0：修正池 DEV 1433 天、四折 iv 日期與舊池相同）。實際值在 F4 記錄，不符則 `train` 拒跑 | — |
| frozen test | 2025-01-02 → 2026-08-27（`design.md:142`，同 F1），無例外 | HH-872 |

**儀器復現（先於對帳）**：在重建的 stack 上以研究配方逐字（`make_hgb()`、seed 0）跑四折，與 HH-830 `t0/a_full_s00.json` 逐折比：
|差| ≤ 0.01 pp 且每折 `n_iter_` 相同才算 stack 重建成功（T0 取到小數 4 位）。**不過 → 不往下跑**，開 `role:research_engineer` 子 issue 查，不改重建方式湊數。

**對帳基準（D2，不以單一 B 讀數為中心）**：TWD-DAT-004 修正池 A 組 20 種子分布（`t0/summary.json` `pools.full`）。

| 統計量 | 基準（config） | 種子 IQR | IQR 寬 |
|---|---|---|---|
| 中位 M（`reference.median`） | **+52.5559** | +47.9858～+59.0863 | 11.10 |
| Q1（`reference.q1`，逐折 Q1 的種子中位） | **+22.8072** | +19.9167～+30.1720 | 10.26 |
| 逐折（`research_hold_by_fold`，各折種子中位） | +89.0672 / +15.1901 / +28.7552 / +84.9889 | 各折 IQR 寬 12.33 / 11.38 / 11.30 / 21.01 | 最大 21.01 |

`tools/forward_freeze` 原本以逐折研究讀數的中位／Q1 當中心（四折種子中位的中位是 +56.87，不是 D2 的 +52.6），
所以本張加了 `reconcile.reference`：中位／Q1 的中心改用種子分布統計量，逐折研究讀數只用於 `per_fold_abs`。
reference 與容差一樣寫進 `freeze.json`，訓練後改 reference，`reconcile`／`register` 都會拒絕。

**容差**：沿用 F1，一個值都不動——`median_abs` 10.0、`q1_abs` 10.0、`per_fold_abs` 25.0。
HH-880 finding #4：IQR 是帶寬的**下限**，不是全寬。三項的全寬（2 × 容差）20 / 20 / 50 都不小於對應的種子 IQR 寬 11.10 / 10.26 / 21.01，
所以 F1 的值不需要放寬，也沒有理由收緊（refit 雜訊之外，F1 的 junk 帶寬理由照樣成立）。

**事先已知的讀數（如實揭露）**：凍結配方是決定性的（HH-830 `b_determinism.json` 最大差 0），而 TWD-DAT-004 B 組
（`t0/b_full_s00.json`）已經在同一個 stack 上跑過凍結配方：逐折 +97.9990 / +24.7592 / +26.8105 / +92.6938，中位 +59.75、Q1 +26.30。
所以本張對帳的重訓讀數在凍結前就可預期。為了不讓已知讀數影響判準，容差一律沿用 F1、中心一律取 A 組分布統計量（issue 指定），本節不新增任何可調的值。

**前向 kill 帶**：由 ForwardLedger（HH-777 的 E1 配方 stage）訂；寬度下限是 A 組種子 IQR 11.10 pp，再加上前向窗口的抽樣雜訊（HH-880 finding #4）。本張不訂 kill 帶。

不可用＝如實記錄，不改判準、不調參湊數（HH-774）。

### F4 — E1 修正池 stack 重建與儀器復現（2026-10-14，HH-890）

- **stack 重建**：`forward_freeze_e1_fixpool.py rebuild`（host-mac-a，現行共用碼 08470d6）→ `tw_xsec_aprime_fixpool_stack.pkl`
  sha256 `cea6072cac358fbc4298903a02623b58d09c646ca07d584b2a44fd2971e4e4c6`；`tw_daily.bars` 3,267,099 列、`content_sha256` `a1248da7…`（pin 通過）；
  N=100 DEV 1433 天 2019-01-29..2024-12-31、143,300 列、27 欄。同機連續重建兩次，位元組相同
- **儀器復現（F3 判準 |差| ≤ 0.01 pp 且 `n_iter_` 相同）：PASS**——研究配方 seed 0 逐折 +78.2920 / +10.8743 / +15.3460 / +90.2104，
  `n_iter_` 79 / 138 / 119 / 121，與 HH-830 `t0/a_full_s00.json` 逐位相同
- **前向訓練窗**：2022-11-14 → 2024-12-30（515 天），與 F3 預期相同
- 以上只是 F3 規則的代入；config 的 stack sha 由 `null` 補成上值，`snapshot` 逐檔驗。本筆 commit 早於凍結配方的第一筆重訓／對帳讀數
