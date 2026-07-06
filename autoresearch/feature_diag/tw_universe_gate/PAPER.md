# 標的物池篩選不是分佈穩定槓桿：雙側對照、fold 幾何假影與 L1/L2 的量級分離

**作者**：RLHF_Quant autoresearch（2026-07-04）
**關鍵詞**：universe selection、分佈漂移、domain-classifier、混淆變因、fold 幾何、互資訊下界、台股日線

---

## 摘要

量化資料管線的訓練池組成（L1）常被直覺地當作分佈穩定性的操控軸：「挑掉行為不穩的股票，
train/test 落差就會縮小」。先前工作（tw_dist_stable）已證明日線的池「配比」（balanced/full）
非槓桿，但留下一個未測缺口：**以 per-symbol 漂移統計量為依據的 drift-targeted 選股**是否
是真槓桿？本文以 1308 檔還權息台股日線、四個 trial 的全對照設計回答此問題，並刻意把
「selection 規則只能用 Train 前段、以 Train 後段驗證 persistence、test 僅凍結驗收一次」
寫進協定。

四項主要發現：(1) **度量的層級鏡像**——per-symbol 層級的聯合 domain-classifier AUC 結構性
飽和（中位數 1.0，排序力＝噪音），可用的 per-symbol 漂移度量是效果量 KL；此與 pooled 層級
「逐特徵 KL 全顯著無鑑別力、聯合 AUC 才可讀」恰成鏡像。且 per-symbol KL 帶歷史長度混淆
（ρ=−0.49），未校正會虛增漂移排序的 persistence 近半（0.30/0.39 → 0.12/0.20）。
(2) **drift-targeted 選股雙側證死**：低漂移與高漂移 400 檔池的 pooled train-internal AUC
皆落在 size-matched random 帶（0.813–0.822）內——個股漂移傾向雖有統計上真實的 persistence，
它 persist 的東西不是 pooled 度量所量的東西；pooled 漂移主體是全市場共同的 regime 非穩態。
(3) **唯一帶外候選是量測假影**：長歷史池（longhist）呈 dose-response 的 AUC 改善
（n=200 時 −0.057），但把所有標的截尾至等長視窗後效應**翻號**（+0.04），且在固定日期的
Train→Test 邊界上消失（三池 ±0.006）——per-symbol 相對時間折的 fold 幾何把「歷史長度」
偽裝成「分佈穩定」。(4) **凍結測試的量級裁決**：Train→Test domain-AUC 上 L1 軸效應 ≤0.02、
L2 軸（full109→stable49）同一邊界 −0.21，相差一個數量級；且 train-internal 晚折 MI 的池間
排序（longhist200 全 horizon 制霸）在 OOS 完全消失。stable49 的「免費 OOS 改善」在三種池
組成上第三次複現。結論：**L1 唯一 defensible 的規則是衛生性 floor（coverage／流動性／
排除晚上市），統計性選股不加值；RL 判定維持 NoGo**。

---

## 1. 引言

### 1.1 問題與動機

RL 量化訓練池同時混雜高波動股、殭屍股、績優權值股與景氣循環股；train/valid/test 之間的
分佈落差常被歸咎於「池裡有太多行為不穩的名字」。saga 先前兩輪已確立：日線分佈穩定的唯一
強槓桿是特徵選擇（L2，domain-AUC 0.989→0.807），L1 池「配比」非槓桿、L3 normalization 弱。
但前作的 L1 掃描只測了 balanced/full × 含不含晚上市四個變體——**沒有測過任何「以個股
漂移統計量為依據」的原則性選股規則**。若 per-symbol 漂移傾向是股票的 persistent 屬性，
那麼一個只用 Train 內部資料校準的 Universe Selection Gate 理論上可以壓低池層級漂移。

本文的目標不是「讓 test 變好看」，而是誠實回答：這個直覺**是否為真、有多大、機制是什麼**。
協定上有三道紅線：selection 統計量只算自各標的 Train 前段（Q0/Q1），persistence 以不重疊
的 Train 後段（Q2/Q3）驗證；每個候選池配 size-matched random 對照與 high-drift 對抗對照；
test（post-2022）僅在預註冊判讀規則寫定後凍結接觸一次。

### 1.2 貢獻

1. **Per-symbol 漂移度量學**：證明 per-symbol 聯合 domain-AUC 結構性飽和不可用、效果量 KL
   可用但帶歷史長度混淆（需 n-decile 內 rank 校正）；給出「度量可用性取決於樣本結構層級」
   的鏡像證據（與前作 L-DS-M2 互補）。
2. **Drift-targeted 選股的雙側否定**：low/high 兩個方向的選擇皆無法把 pooled AUC 移出
   random 帶——把「池篩選非槓桿」從「配比不動」強化為「per-symbol 統計選擇也不動」。
3. **Fold 幾何假影的定位與否證流程**：dose-response → calendar 對齊翻號 → 固定日期邊界
   消失的三步歸因，示範如何在接觸 test 之前預測並在 test 上確認一個假槓桿。
4. **L1/L2 量級分離的凍結證據**：同一 Train→Test 邊界上 L1 ≤0.02 vs L2 −0.21；
   並第三次複現 stable49 免費 OOS 改善（跨三種池組成）。

---

## 2. 相關工作（saga 脈絡）

- **tw_dist_stable**（直接前作）：還權息修復、L1 配比非槓桿、L2 唯一強槓桿（stable49）、
  L3 弱；§5.5 證漂移主體是 within-name regime 非穩態而非組成漂移；§5.7 校準 frontier 規則
  （晚折 MI floor + 最低 AUC）。本文直接繼承其資料基底、度量與 frontier 決策規則。
- **tw_1min_featfilter**：pilot MI 排序不可靠、資格判定必須全基底——本文把此 lesson 推廣到
  池比較（per-symbol anchor-IC floor 與 train-internal MI 池排序雙雙失效）。
- **tw_supervised 系列**：「balanced ~300 檔優於全市場 1336 檔」的操作點結論——本文的
  池規模效應（池變小 → pooled AUC 反升）為其提供分佈層級的對照面。

---

## 3. 資料與方法

### 3.1 資料與基底

前作 canonical 還權息宇宙（`Datas/{SYMBOL}_1day_OHLCV.npy`，total-return back-adjust），
排除晚上市（`first_t ≥ 2022`）並要求 Train 覆蓋 ≥600 根 → **1308 檔**。特徵為 v3 processor
全 109 特徵（zscore rolling、hard clip）與 stable49 子集；Train/Test 切分固定
`train_end = test_start = 2022-01-01`。Train 內部沿用 per-symbol 3 等時折（pooled 評估）
與 4 等分位 Q0..Q3（per-symbol 統計量）。

### 3.2 Per-symbol 指標表（T001）

每檔 × {full109, stable49}：聯合 domain-AUC（輕量 HGB、Q0 vs Q1 與 Q2 vs Q3）、逐特徵
1-d binned KL 平均（同前作估計式）；行為欄位全部 train-only（CAGR、vol、maxDD、trend R²、
zero-return 佔比、train-archetype 重算、median dollar volume 自 raw npy）；資訊 proxy 為
8 個 anchor 特徵（stable49 成員）對 forward-5 log return 的逐 Q Spearman IC。
**Selection window = Q0/Q1；persistence holdout = Q2/Q3（不重疊）**。

### 3.3 候選池與對照（T002/T003）

Drift score = per-symbol KL 在 **n_train_bars 十分位內**的 pct-rank（full109 與 stable49
兩觀測集平均；§4.1 說明為何必須 n 內校正、為何不用 AUC）。候選：full_all、balanced400、
lowdrift400、highdrift400（對抗）、ldrift_mifloor400（per-symbol IC floor）、
ldrift_strat400（archetype 配額）、ldrift_liq400（流動性 p25 floor）、longhist400
（coverage 對照）、rand400×3（size-matched null）；T003 加 longhist/lowdrift/rand 的
{200,700} 階梯與 **tail-600 calendar 對齊對照**（每檔截尾至最後 600 根 Train bar 再切折）。

### 3.4 池層級評估（Train 內部）

單次 pooled 載入（1.63M 列）後，候選＝列遮罩、特徵集＝欄遮罩：pooled domain-AUC
（fold0 vs fold2，200k row cap，所有 400-池嚴格同 n）、mean KL、H(y) 逐折、晚折 MI_LB
（HGB fit fold0+1 → readout fold2，per-symbol tercile edges 僅早折擬合，h∈{1,5}，
T003 加 h20）、行為多樣性（archetype entropy + CAGR×vol 分位格）。null band（8-offset
label-roll）錨定 full_all|full109。Frontier 決策規則沿用前作：MI ≥ full floor 中取最低 AUC。

### 3.5 凍結驗收（T004，test 唯一一次）

判讀規則於接觸 test 前寫定（ug_003 §4）：{full_all, longhist200, rand200_s0} ×
{full109, stable49}，Test MI_LB（h∈{1,5,20}，20-offset label-roll null + positive
control）+ **Train→Test pooled domain-AUC**（同 panel，flag-gated 擴充）。預先承諾：
(i) longhist 的 OOS 改善須同時 > full_all 與 > rand200 才算選擇特異；(ii) 三池
Train→Test AUC 若在 ±0.01 內 → 假影歸因獲 OOS 確認；(iii) 不以 test 回調任何規則，
本 trial 後結案。

---

## 4. 結果

### 4.1 Per-symbol 漂移度量學：飽和、混淆與弱 persistence（T001）

**聯合 AUC 飽和**。per-symbol domain-AUC 分佈 p10/p50/p90 = 0.9995/1.0/1.0（full109）——
單一標的兩個相鄰年度 block 對 GBDT trivially separable（任一慢特徵即可近完美分離），
排序力為純噪音（sel↔hold persistence ρ=0.017，p=0.53）。**可用度量是效果量 KL**
（p10/p50/p90 = 0.285/0.332/0.387，有分散度）。此與 pooled 層級恰成鏡像：那裡逐特徵
邊際檢定全顯著無鑑別力、聯合 AUC 才可讀（前作 L-DS-M2）。

**歷史長度混淆**。KL score 與 n_train_bars 的 ρ=−0.488（histogram 估計式的小樣本上偏），
且 n 對 selection 與 holdout 兩窗同向作用——**raw persistence（ρ=0.304/0.387，
full/stable49）被混淆虛增近半**；n-decile 內 rank 校正後 persistence 降至
**0.122/0.197**（n=1308，p<1e-5/1e-12），bottom-half 精確度僅 54–55%。校正後的 score
與流動性（−0.148，偏高流動性方向）、波動（+0.082）、anchor IC（+0.028）、n（−0.011）
近正交——不是變相挑殭屍股或 low-vol。

**T001 gate 判定**：selection 軸有統計上真實但弱的 persistent 訊號 → 續跑，但預期 pooled
效果量有限。

### 4.2 Drift-targeted 選股：雙側證死（T002）

11 候選 × {full109, stable49}（stable49 欄為非飽和可讀區）：

| 候選 | AUC | mean_kl | 晚折 MI mean(h1,h5) |
|---|---:|---:|---:|
| full_all (1308) | 0.8069 | 0.0349 | 0.0166 |
| balanced400 | 0.8145 | 0.0402 | 0.0161 |
| **lowdrift400** | **0.8184** | 0.0354 | 0.0157 |
| **highdrift400（對抗）** | **0.8101** | 0.0376 | 0.0175 |
| ldrift_mifloor400 | 0.8333 | 0.0401 | 0.0138 |
| ldrift_strat400 | 0.8166 | 0.0357 | 0.0151 |
| ldrift_liq400 | 0.8140 | 0.0349 | 0.0131 |
| longhist400 | **0.7931** | **0.0321** | 0.0156 |
| rand400 ×3 | 0.8129–0.8216 | 0.0353–0.0360 | 0.0159–0.0173 |

- **lowdrift400 落在 random 帶正中央；highdrift400 亦在帶內**——選擇的兩個方向都動不了
  pooled 漂移，軸死而非「規則不夠好」。機制與前作 §5.5 一致：pooled 漂移是全市場共同
  regime 分量（2017→2021 的 vol-regime 波打到每一檔），個股 idiosyncratic 漂移傾向是
  二階小量。T001 的 persistence 真實，但**它 persist 的東西不是 pooled 度量所量的東西**。
- **池規模效應**：full_all(1308) 低於所有 400-池——「把池變小」本身就輕度提高 pooled
  可分性（跨檔混合稀釋時間結構）。任何 L1 比較不帶 size-matched null 都會誤讀。
- **ldrift_mifloor400 反例**：以 per-symbol anchor-IC 設資訊 floor 反把池推向高活躍名字
  （0.8333，帶外偏糟）——資訊資格判定不可下放到 per-symbol 層（featfilter lesson 的池版本）。
- 多樣性全候選未塌（archetype entropy 1.21–1.39/1.386，CAGR×vol grid 25/25）。

### 4.3 唯一帶外候選的機制分離：fold 幾何假影（T003）

**階梯（自然設計）**：longhist{200,400,700} AUC = 0.7791/0.7931/0.7928，對應 random 帶
均值 0.836/0.816/0.808 → Δ = **−0.057/−0.023/−0.015**，dose-response 存在；lowdrift200
（最強濃度）僅 −0.017 且 h20 MI 全場最差。**longhist200 的晚折 MI 全 horizon 制霸**
（h1 0.0259／h5 0.0179／h20 **+0.0104**，全場唯一 h20 轉正；非池規模效應，rand200 無此
現象）。自然設計 frontier PICK = longhist200。

**Calendar 對齊對照（tail-600）**：每檔截尾至最後 600 根（≈2019H2–2021，全池折窗
calendar 同質）後——full_all 0.8305、rand400 0.8312–0.8401、**longhist400 0.8783**。
longhist 的 −0.023 優勢**翻號為 +0.04 劣勢**：自然設計下的低 AUC 是 **fold 幾何假影**
——長歷史 → 每折跨更長 calendar → 折內異質性稀釋早/晚可分性；同視窗下老牌股反而更漂
（COVID→2021 行情對 old-economy 名字是更大的 regime 轉動）。由此對凍結測試做出可否證
預測：Train→Test 邊界是固定 calendar 日期＝天然 calendar-matched，longhist 的優勢應消失。

### 4.4 凍結測試：假影確認與量級裁決（T004，test 唯一一次）

**Test MI_LB（nats；posctrl 全 cell ≈ +1.09 → probe powered）**：

| cell | h1 | h5 | h20 |
|---|---:|---:|---:|
| full_all × full109 | +0.01346 | +0.00672 | −0.01484 |
| full_all × stable49 | +0.01653 | +0.00916 | −0.00115 |
| longhist200 × full109 | +0.01571 | +0.00715 | −0.00896 |
| longhist200 × stable49 | +0.01567 | +0.00874 | +0.00007 |
| rand200_s0 × full109 | **+0.01715** | +0.00621 | −0.01702 |
| rand200_s0 × stable49 | **+0.01857** | **+0.00923** | −0.00268 |

- **Rule 1（選擇特異性）不成立**：longhist200 在 h1/h5 反輸 random 對照——train-internal
  的 MI 制霸不轉移 OOS，亦屬樣本內／fold 幾何結構。唯一殘跡是 h20「較不負」
  （0.001–0.003 nats ＝ null band 寬度量級，不可操作）。
- **Rule 2（假影歸因）獲 OOS 確認**：Train→Test domain-AUC——full109 三池 0.8824/0.8871/
  0.8887（±0.006）；stable49 三池 0.6665/0.6870/0.6778（longhist −0.011~−0.021，
  預註冊 ±0.01 規則邊緣）。
- **量級裁決**：同一邊界上 **L2 軸 = −0.21**（0.889→0.678）、L1 軸 ≤0.02——相差一個
  數量級，L1 連「輔助槓桿」都勉強。
- **附帶複現**：stable49 在每個池、每個 h 的 OOS MI ≥ full109（h20 −0.001 vs −0.015）
  ——「分佈穩定特徵選擇＝免費 OOS 改善」第三次複現（1361 檔日線 → 40 檔 1min → 本輪
  1308 檔三種池組成）；full_all×stable49 h1 +0.01653 與前作 +0.01563 一致。
- GO/NoGo 語意不變：h1/h5 統計 GO（≈1.4% H(y)，經濟邊際）、h20 NoGo。

---

## 5. 討論

### 5.1 為什麼池篩選動不了 pooled 漂移

三個獨立量測收斂到同一結構：(i) 雙側選擇皆落 random 帶；(ii) per-symbol 漂移 persistence
弱（n-adj ρ≈0.12–0.20）；(iii) 前作 §5.5 的 gap 歸因（組成漂移貢獻 0.003–0.006）。
台股日線的分佈漂移是**全市場共同 regime 非穩態**——它不是「某些股票的屬性」，而是打在
每一檔上的共同分量；從池裡移除任何子集都同樣攜帶它。分佈穩定性必須在特徵空間（L2）處理，
因為只有特徵選擇能把「對 regime 敏感的座標」整個拿掉。

### 5.2 Fold 幾何與 L1 量測紀律

本文最重要的方法學產出是一條負面紀律：**per-symbol 相對時間折會把「歷史長度」偽裝成
「分佈穩定」**。它以兩種形態出現——per-symbol KL 的 n 混淆（虛增 persistence 近半）與
pooled 層級的 longhist 假槓桿（dose-response 俱全、卻在 calendar 對齊後翻號）。若本
campaign 省略 random 對照或 truncation 對照，longhist 會以「AUC −0.057 且 MI 制霸」的
完美姿態進入結論。L1 診斷的最低標配：size-matched random null、雙側對抗對照、
calendar-matched 重測、n-decile 內 rank。

### 5.3 Train-internal 資訊排序對池比較失效

longhist200 的晚折 MI 全 horizon 制霸在 frozen OOS 完全消失，per-symbol anchor-IC floor
更直接反向。與 featfilter 的「pilot MI 排序不可靠」合併成一條通則：**MI/IC 的資格判定
只能在部署等價的基底與邊界上做**——train-internal 的池間 MI 差異主要反映 fold 幾何與
標籤結構，不是可轉移的資訊差異。

### 5.4 對 RL 管線的實務含義

(i) 池規則採**衛生 floor**：排除晚上市、Train 覆蓋 ≥600 根、流動性 ≥p25——三者皆不動
任何度量（free），但排除不可交易與不可量測的名字；(ii) 觀測預設 stable49（三次複現的
免費改善）；(iii) 不要為分佈穩定做統計性選股，也不要期待改池能改變 h1/h5 經濟邊際的
本質——**RL NoGo 維持**，前進方向仍是 regime-conditioning 與觀測模態外移。

### 5.5 限制

- Persistence 與候選規則建立在單一市場單一頻率（TW 日線）；1min 的池軸未測（該頻率漂移
  載體不同構，見 featfilter）。
- 倖存者快照上限仍在：無已下市標的可納入，「衛生 floor」無法防倖存者偏誤本身。
- tail-600 對照同時改變折窗長度與 calendar 對齊，兩者未再分離；但 T004 的固定日期邊界
  提供了獨立的 calendar-matched 確認，結論不依賴單一對照。
- random 帶僅 3 seeds（效果量遠大於帶寬的 longhist 判讀不受影響；lowdrift200 的 −0.017
  邊際判讀受限）。
- 晚折 MI 為單 seed HGB；frozen 的 null band（20 offsets）與 posctrl 補足了 OOS 端的
  power 佐證。

---

## 6. 結論

在 1308 檔還權息台股日線上，我們以雙側對照證明 drift-targeted 標的物池篩選不是分佈穩定
槓桿，把唯一的表面例外（長歷史池）歸因為 per-symbol 相對折的 fold 幾何假影，並在一次性
凍結測試上確認：Train→Test 邊界的 L1 效應 ≤0.02、L2 效應 −0.21。個股漂移傾向存在但弱、
且不投影到池層級；train-internal 的 MI 池排序不可信。L1 的正確角色是衛生性 floor，
分佈穩定的操控權在特徵空間。stable49 的免費 OOS 改善第三次複現；方向 edge 的經濟量級
不變，**不投 RL**。

**未來工作**：(1) regime-conditioning（以 regime 狀態切換觀測/池，而非單一靜態池）；
(2) 觀測模態外移（跨資產／order book／on-chain）；(3) 若重訪 L1，先在 1min 部署頻率上
原生重測（漂移載體不同構）。

> **加註（2026-07-06）**：(3) 之 1min L1 重訪已被 L-L3S01（1min 主漂移=fill-order
> pipeline artifact，應以 prefill 修復而非換池）與 L-AS01（1min 方向+sizing 雙重經濟
> veto）降級為**不立案**。

---

## 附錄

### A. 工具
- `tools/feature_diagnostics/dist_stable/universe_gate.py`：`metrics`（per-symbol 漂移/
  行為/資訊/流動性表 + persistence 摘要）、`sweep`（單次 pooled 載入的候選池評估，
  `--ladder-sizes`／`--align-tail-bars`／`--feature-sets`）。
- `tools/feature_diagnostics/dist_stable/final_mi_probe.py` 擴充（flag-gated，預設行為
  不變）：`--symbols-json`（顯式池凍結驗收）、`--train-test-auc`（同 panel 的 Train→Test
  pooled domain-AUC）。
- 特徵 cache 沿用 dist_stable 日線 v3 zscore cache（1331 檔，Train-internal rows）。

### B. 關鍵設定
- 切分：`train_end = test_start = 2022-01-01`；pooled 3 等時折；per-symbol 統計 4 分位
  （selection=Q0/Q1、holdout=Q2/Q3）。
- 資格：排除 late-entry、`min_train_bars=600` → 1308 檔。
- Drift score：per-symbol mean KL 之 n_train_bars 十分位內 pct-rank（full109 與 stable49
  平均）；per-symbol AUC 僅記錄不入 score。
- 池評估：AUC max_pool 200k；MI fit/read cap 150k/300k；tercile edges 僅早折；
  null 8 offsets（train-internal）／20 offsets（frozen）；HGB 同前作附錄 B。
- Frozen 預註冊：ug_003 §4（判讀規則先於 test 接觸寫定）。

### C. 可複現
四個 trial 的 JSON（`ug_001_metrics_summary.json`、`ug_002_sweep.json`、
`ug_003_{ladder,trunc}.json`、`ug_004_frozen_*.json`）、per-symbol 表（`symbol_metrics.csv`）、
預註冊清單（`t004_universes/`、`t004_feature_sets.json`）、報告（`reports/ug_00{1..4}.md`）
皆位於 `autoresearch/feature_diag/tw_universe_gate/`；決策骨架見 `research_tree.md`，
終態見 `closure.md`（baseline.md §C-5 L-UG01~04）。
