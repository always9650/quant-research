# tw_stock_strong_move — 設計（台股日線「強走勢」尾部 selector × H=20 持有窗）

> 分支 `worktree/tw-strong-move-campaign`（base = `tw-daily`）。全離線、無 RL、無 GPU。
> **預註冊文件**：G0 已於討論階段執行（[g0_hsweep](reports/g0_hsweep.md)），G1 起的判準於本檔凍結後才執行。
> 用戶裁決日 2026-09-08（§2）。繼承 [tw_stock_xsec_daily](../tw_stock_xsec_daily/closure.md) 的儀器與 L-TWX01~09。

## 1. 動機 — 這是哪一個新格子

tw_stock_xsec_daily 結案 NoGo 的死因不是訊號（AUC 0.68、hit 2.6×、4/4 過 null）而是**變現**：持有 1 日、
每日全旋轉付 −96～−143%/yr 成本，加上續抱把日內段負期望納入。本 campaign 只改一個軸——**持有期 H**——並讓
label 隨之改為「多日尾部」：

| tw_xsec 的假設 | 本 campaign |
|---|---|
| H = 1（隔夜段） | **H = 20**（G0 掃 1/5/10/20/40/60 後選定；旋轉成本降為 1/20） |
| label = 明日隔夜相對報酬 top-decile | label = **H=20 pm-to-pm 相對報酬前 2%**（尾部隸屬，非排序） |
| 評估含 rank-IC / AUC | **precision@k、尾部 lift、日組合勝率、net econ**；全池 IC 只做診斷（G0 已證其為零或負） |
| 池 aprime、pm 窗進場、雙軌價格、folds 協定 | 逐字沿用 |

G0 的事實基礎（[g0_hsweep §2](reports/g0_hsweep.md)）：mom20 / mom60 前 10 檔於 H=20 扣 58.5 bps 後 +38 / +43%/yr、
四折全過隨機 null p95、mom20 四折全贏 0050；熊市折（2022）絕對值 ≈ 0 但相對 0050 +30 pp；訊號只在 D10 與更深尾；
逐筆中位數為負、均值靠右尾；收益全在隔夜腿。

### 已知的不利先驗（正面對決）

| Lesson | 內容 | 本 campaign 的差異 / 對策 |
|---|---|---|
| L-TWX01 | 動能載於隔夜、反轉載於日內；持有窗納入日內段 = 付方差買負期望 | G0 證實多日持有下日內腿仍負（H=20 −540～−590 bps），但隔夜腿 +900 以上足以覆蓋；成本攤提後淨正。**不做**日內出場再進場（成本不可行） |
| L-TWX07 | 橫斷面 selector 的 regime 依賴修不掉 | H=20 動能尾部在熊市折的行為是「相對贏、絕對平」，與 H=1 的「跟著市場崩」不同；G1 逐折必報**絕對與相對**兩個數 |
| L-TWX09 | DEV 四個 TEST 面已花，同跨度新 label 皆 in-sample | 本 campaign **不宣稱 test 面證據**；四折 test 只作「檢疫區」聚合讀數，選擇只在 inner-val；乾淨裁判 = frozen ≥2025 單次具名消費 + 前向 |
| L-CAA02 / L-UNI-02 | 選股 k=1 弱訊號翻就崩；零參數規則三度勝 ML | G1 規則載體先立基準線；G2 ML 只有同時贏規則、null、0050 才算數；**k=5 不用作主判準**（滑價與集中風險），主 k=10 |
| L-3C03 / L-HP02 | 加特徵 / 調參必配 junk 對稱臂 | G2 全程 junk 臂 |
| L-TM01 | 肥左尾是方向錯誤固有分佈，vol 不可分離 | 本 label 的逐筆分佈是**右尾彩票**，與 BTC 的左尾不同；仍不宣稱尾部管理，只報 q1 / q3 / 日組合勝率 |

## 2. 用戶裁決（2026-09-08）

| # | 裁決 |
|---|---|
| 1 | 目標市場 = **台股日線**（`tw_daily.bars` + `tw_xsec_exec.pkl` 13:00 快照）；不做美股互為 hold-out |
| 2 | 先**比較持有期長短收益**再定 H → G0 掃描後 **H=20 為主軸**；H=10 / 40 為對照臂（不選點） |
| 3 | 進出口徑：訊號於 13:00(t) 已知 → 買 pm 窗 VWAP(t) → 賣 pm 窗 VWAP(t+H)；**永不開盤買** |
| 4 | 池 = `aprime`（衛生 floor + 20 日 1min 完備 + 13:00 未鎖漲停）；0050 基準腿未遮罩（L-TWX08） |
| 5 | 成本三檔並報：58.5（**主判準**）/ 47.1 / 38.0 bps 來回；滑價尺度另加（§3） |
| 6 | 以 worktree 開本 campaign 目錄；G0 腳本自 scratchpad 遷入 `tools/tw_strong_move/` |

## 3. 樣本規格與資料分級

```
DEV     1452 天 2019-01-02..2024-12-31   TRAIN 711 / PURGE 21 / TEST 175 / STRIDE 175, K=4
                                          inner: inner-train 515 / PURGE 21 / inner-val 175
        test 窗：f1 2022-02-18..10-31（熊市） f2 ..2023-07-26  f3 ..2024-04-17  f4 ..2024-12-31
FROZEN  ≥2025-01-02                       零接觸，單次具名消費（L-FT01 / L-TWX09）
```

- **PURGE 須改為 ≥ H+1 = 21 → 41**：label 跨 20 個交易日，現行 PURGE 21 不足以隔開 train 尾與 val 頭的 label
  重疊。實作：`folds.py` 參數化 `PURGE`，本 campaign 用 41（TRAIN_LEN 不變、TEST_LEN 不變）。**G1 前完成。**
- 重疊 cohort：每日開一批持 H 日，獨立視窗數 ≈ 天數 / H；175 天 test 窗 ≈ 9 個。逐折讀數要配 **block bootstrap
  （block = H）** 的 CI，不用逐日 t 值。
- 滑價：`rs*`（窗內價格 sd / 均價）× 0.5 作單邊尺度，進出兩腿各加；G1 起 econ 表**含滑價**與**不含**並報。
- sticky 會計：連續入選者不重新交易；G1 起與全旋轉並報，主判準取 sticky。
- 倖存者偏誤（約 7 檔下市）與 2019–2024 偏多頭樣本：不可消除，寫進 §8。

## 4. Label 規格

### 4.1 定義

對每個 (t, sym)，sym ∈ pool(t)：

```
r_H(t, sym)   = vwpc_a(t+H, sym) / vwpc_a(t, sym) − 1          H = 20；t+H 無 bar 時退回 adj_close
rel_H(t, sym) = r_H(t, sym) − mean_{pool(t)} r_H(t, ·)
y(t, sym)     = 1  iff  rel_H(t, sym) 在 pool(t) 內 ≥ 第 98 百分位（前 2%）
```

- **為何 2%**：G0 十分位曲線 D1–D9 平坦、D10 跳起、前 1% 是 D10 的 2～3 倍；2% 對 560 檔池 ≈ 11 檔/日，
  與主 k=10 的部署密度一致。前 1% / 5% 為 label 消融臂（inner-val，配 junk）。
- **為何 relative**：G0 共同因子（池等權）在 H=20 佔 +122 bps/trade，減掉後 label 才是 selector 的責任範圍；
  絕對報酬版只用於 econ 表。
- **為何不加路徑條件**（最大回撤 / triple-barrier）：L-LR01 已證重定義進場母體不可轉移；先用最簡 label，
  路徑條件只作事後診斷（入選者的 H 內最大回撤分佈）。
- **可執行性**：pool(t) 已剔除 13:00 鎖漲停與無 bar 者（L-TWX02 / L-TWX06）；買入窗 buyability 稽核
  （`g1_baselines.flags`）逐筆並報。

### 4.2 評估指標（同一模型兩組）

| 組 | 指標 | 用途 |
|---|---|---|
| 可預測性 | **precision@k**（k=10，每日）、tail lift = precision@k / 0.02、per-fold 分佈 | 主判準；AUC 只作參考（G0 已證 IC 對尾部無感） |
| 可變現性 | 日組合 top-k EW 的 H 日 net %/yr（sticky、含滑價、58.5 bps）、逐折絕對與相對 0050、q1 / q3 / %days>0、block-bootstrap CI | gate |

## 5. Gate 階梯與預註冊 kill criteria

| Gate | 內容 | 通過判準 | 未過 |
|---|---|---|---|
| **G0** 持有期掃描 | 10 載體 × 6 H × k 掃描、腿分解、尾部形狀 | 已完成：H=20 選定，mom20/mom60 為規則載體候選 | — |
| **G1** 基準線（規則載體） | mom20 / mom60 top-10（k=5/20 對照）、H=20（10/40 對照）、sticky + 滑價 + 三檔成本、PURGE 41 折、block bootstrap；三條線：(a) 隨機 k 檔 null（逐折 p95）(b) 0050 同窗未遮罩（絕對與相對）(c) 池等權 | **兩個載體至少一個**：四折 sticky 含滑價 net 中位 > null p95、Q1（四折第 2 低）> 0、相對 0050 ≥3/4 折 | 記 Lesson；H 軸關閉，不投 G2 |
| ↳ 結果（2026-09-08） | [g1_rules](reports/g1_rules.md) | **雙 PASS**：mom20 +34.4 / Q1 +30.4 / 3/4；mom60 +29.7 / +19.4 / 3/4；P-TSM-01、02 成立。G2 門檻 = mom20 k=10 H=20 | CI 含 0、maxDD −44～−47%：G2.5 與 G2 平行 |
| **G2** 尾部分類器 | LightGBM binary（y = 前 2%），pooled panel，特徵逐日 rank 化（§5.1）；**junk 對稱臂**（等維隨機特徵）+ **positive control**（合成 label）；選點只在 inner-val；主判準 precision@10 與 econ | inner-val 四折：precision@10 中位 > G1 最佳規則載體的 precision@10 **且** > junk 臂 p95；econ sticky 含滑價 net 中位 > G1 最佳規則載體，Q1 > 0 | 記 Lesson；ML 無立項資格，G1 規則載體為本 campaign 交付 |
| ↳ 結果（2026-09-08） | [g2_tail_clf](reports/g2_tail_clf.md) | **FAIL**：precision@10 中位 0.095 > 載體 0.089 > junk p95 0.027（過），但 econ 中位 **+12.5 < 同面載體 +15.3**、僅高 junk p95 中位 +11.6 0.9 pp、roll null 只過 1/4；P-TSM-03 成立、P-TSM-04 部分成立 | ML 無立項資格；G1 規則載體為交付，G3 不啟動；候選 L-TSM01~04 |
| **G2.5** 市場層棄權 | 單變數 gate（市場寬度或 0050 相對 60 日均線），自由度 ≤ 2；shuffled-z 循環滾動 null（L-RC01） | 棄權後四折 Q1 提升且中位不降，過 null p95 | 棄權軸關閉 |
| ↳ 結果（2026-09-09） | [g2_5_market_gate](reports/g2_5_market_gate.md) | **FAIL 且方向相反**：24/24 格中位下降、maxDD 比同比例隨機棄權與純降曝險**都更深**、水下期 481→633~696 天、0/24 過 null；進場日報酬對市場強度負相關（Spearman −0.10~−0.22） | **棄權軸關閉**；候選 L-TSM05~08。反向臂為事後探索、非證據，僅可預註冊給 frozen / 前向 |
| **G3** RL sizing | 僅 sizing / 棄權，不選股 | 需 G2 過 | **不啟動**（G2 FAIL，2026-09-08） |

### 5.1 G2 特徵（第一版凍結，加維度須配 junk）

多尺度動能 mom5/20/60/120、mom120s20、hi250、volsurge、20 日波動、換手率 rank、產業相對強度
（`tw_industry.py`，mom20 減產業中位）、市場寬度（池內 mom20 > 0 比例，日級廣播）。全部逐日池內 rank 化
（**執行註記**：市場寬度是日級純量，逐日池內 rank 化會把它變成常數，故實作上不 rank、原值傳入；junk 臂同樣保留一條日級隨機欄以維持結構對稱）。
**不用** v5 日線 143 欄（G2-P2 已證 junk）、不用 1min 特徵。

### 5.2 必配對照（每個 gate）

- 隨機 k 檔 null（逐折 p95，200 draws）與 circular-roll null（≥20 offsets，L-UNI-06）
- junk 對稱臂（G2）、positive control（G2）
- 四檢查：per-year / median-per-symbol / %pos / 去極端年（去 f4 2024 再讀一次）
- 逐折**絕對**與**相對 0050** 並報；block bootstrap（block=H）CI

### 5.3 test 面與 frozen 的紀律

- DEV 四折 test 面在 tw_xsec 已花（L-TWX09）：本 campaign 的四折 test 聚合讀數只作**檢疫區參考**，不作 gate 證據；
  gate 全在 inner-val。
- FROZEN ≥2025 只允許**單次具名消費**：以凍結的 (載體 / 模型, k=10, H=20, sticky) 一次讀，預註冊預測寫在 §6 後才開。
  消費後任何調整皆 in-sample。**2026-09-09：已消費**（[prereg](reports/frozen_prereg.md) → [result](reports/frozen_result.md)）。
  3 個具名臂、5 條預註冊預測；主臂 mom20 存活（+117.2%/yr、過 null、相對 0050 +65.4 pp，P-FZ-01 成立）但
  **輸給自己的 roll null 且同期 0050 自己 +51.8%/yr**，P-FZ-02/03/04 失敗。
  **2025-01-02..2026-08-06 此後永久 in-sample**；剩餘乾淨面只有 2026-09-03 之後自然累積的日子與 Study B 的 +51 檔。
- 前向 paper-trade 自 campaign 開始日起逐日記錄（與 tw_xsec 的 N100k5 前向並行）。

## 6. 預註冊預測（P-TSM，執行前凍結，事後逐條對照）

| # | 預測 | 若不成立 | 結果 |
|---|---|---|---|
| P-TSM-01 | PURGE 41 + sticky + 滑價後，mom20 或 mom60 top-10 H=20 四折中位 net 仍 > null p95，但數字較 G0 全旋轉版下降 ≤ 30% | 若降 > 50%：G0 讀數主要是 cohort 重疊與滑價假象，H 軸關閉 | **成立**（−9% / 0%，G1） |
| P-TSM-02 | 熊市折 f1 的相對 0050 超額 > +20 pp 於兩個載體皆成立 | 若 < 0：regime 依賴同 L-TWX07，記 Lesson | **成立**（+23.5 / +37.1 pp，G1） |
| P-TSM-03 | G2 LightGBM precision@10 > 規則載體 ≤ +30% 相對提升；junk 臂 precision@10 ≈ 0.02 × (1 + 池偏差) | ML 增量 > +50%：先過洩漏審計（紅線 2） | **成立**（precision +6%、econ −18%；junk p95 0.027 = 基準×1.30，未觸審計，G2） |
| P-TSM-04 | 前 1% label 的 precision 更高但 econ Q1 更差；前 5% 反之 → 2% 維持 | 若 5% 全面優於 2%：改主 label 但只在 inner-val，並記錄 | **部分成立**：自身基準 lift 1%>2%>5%（5.4/4.6/3.2×）、econ 中位 5% 最高 +22.6，但 Q1 仍 2% 最高（+12.3 vs +11.8）→ 2% 維持（G2） |
| P-TSM-05 | 去 f4（2024）後四折中位 net 仍 > 0 | 若轉負：讀數為單年行情，NoGo |

## 7. 紅線（沿用 tw_xsec §7，違反即報告作廢）

1. 排序訊號嚴格早於買入窗（`assert_no_lookahead`；G2 特徵一律 `known_at` 標記）。
2. 與家族史矛盾的突正讀數先過洩漏審計（L-S3-01）。
3. 雙軌價格不可混用：板 / 訊號用 raw、報酬用 adjusted。
4. 漲停以 13:00 快照判定並在池層剔除（L-TWX02）。
5. 統計 GT 必附特徵歸因（L-XT01）。
6. 0050 基準腿永遠未遮罩（L-TWX08）；任何新工具先 sanity-check 0050 逐折數字與 G0 §3.6 相同。
7. **label 跨 H 日 → PURGE ≥ H+1**；任何 fold 工具在 PURGE < 41 下產出的 G1+ 讀數作廢。

## 8. 已知的誠實邊界

- **全部 DEV 讀數 in-sample**（L-TWX09）；G0 掃了 300 格。乾淨證據只有 frozen 單次消費與前向。
- **滑價與市場衝擊**：只有窗內 sd 作尺度；動能尾部多為熱門中小型股，k=5 讀數尤其不可信。
- **倖存者偏誤**：`tw_daily.bars` 約 7 檔下市；動能 top-k 偏向倖存者的方向未知。
- **樣本偏多頭**：2019–2024 池等權自身 net +8～+12%/yr；去極端年檢查為必配。
- **逐筆分佈為彩票**（中位負、勝率 0.48）：實盤回撤深度未量；G1 補日組合層的最大回撤與連續虧損期。
- **exec cache 起於 2019**：H=20 的 mom120 類訊號 warmup 吃掉 2019 上半年。

## 9. 工具鏈

| 檔 | 職責 |
|---|---|
| `tools/tw_strong_move/common.py` | `load_panels`（雙軌 panel + exec cache 對齊 → `Datas/tw_strong_move_panels.pkl`）、`fwd_ret`、`signals`（零參數載體）、`net_yr`、`random_topk_null` |
| `tools/tw_strong_move/g0_hsweep.py` | G0 持有期掃描（本檔 §5 G0；輸出 `reports/g0_hsweep.tsv`） |
| `tools/tw_strong_move/g0_tail.py` | G0 尾部集中度追加（k 掃描、逐筆分佈、十分位曲線、日組合勝率） |
| `tools/tw_strong_move/g1_rules.py` | G1 規則載體：PURGE 41、sticky、滑價、三檔成本、隨機 / roll null、0050、block bootstrap、buyability、四檢查、日組合回撤（輸出 `reports/g1_rules.tsv`） |
| `tools/tw_xsec/folds.py` | `folds(n_dev, purge=21)` 參數化（本 campaign 用 41；預設不變，既有呼叫者不受影響） |
| 沿用 `tools/tw_xsec/` | `common.py`（池、雙軌、前視 assert、成本檔）、`build_exec.py`、`g0_census.align`、`folds.py`、`g1_baselines.flags`（buyability）、`tw_industry.py` |
| `tools/tw_strong_move/g4_frozen.py` | FROZEN 單次具名消費：3 個預註冊臂、`frozen_index` 解封、成本階梯、隨機 / roll null、0050 未遮罩、block bootstrap、日組合路徑、逐年；`--span dev` 為讀取前的會計驗證（輸出 `reports/frozen_result_*.tsv`） |
| `tools/tw_strong_move/g3_intraday_census.py` | 盤中普查（用戶 2026-09-09 指定，非 gate 階梯）：當日來回 vw30→vwpc / pmid_a→vwpc、當沖成本檔 43.5/32.1/23.0、跳空 / 動能 / 量能規則分位、隨機 k null、空方鏡像（輸出 `reports/g3_intraday_census.tsv`） |
| `tools/tw_strong_move/g2_5_market_gate.py` | G2.5 市場層棄權：breadth / ma60 × 6 門檻、資本中性會計、同比例隨機棄權 null、circular-roll null（L-RC01）、scaled 同曝險線、進場日條件報酬歸因、`--direction above` 反向探索臂（輸出 `reports/g2_5_market_gate.tsv`） |
| `tools/tw_strong_move/g2_tail_clf.py` | G2 尾部分類器：LightGBM binary、label 1/2/5%、junk 對稱臂、positive control、label-shuffle tripwire、fixed-tree、隨機 k / roll null、0050、block bootstrap、四檢查、挑選成分歸因（輸出 `reports/g2_tail_clf.tsv`） |
