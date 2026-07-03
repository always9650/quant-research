# 在分佈漂移下重建一個分佈穩定的台股日線資料集：原則性篩選與誠實的方向可預測性判定

**作者**：RLHF_Quant autoresearch（2026-06-30）
**關鍵詞**：分佈漂移、domain-classifier、還權息、互資訊下界、regime 非穩態、台股

---

## 摘要

監督式與強化式量化研究常隱含「訓練／測試同分佈」假設，但金融時間序列的特徵分佈隨
市場 regime 強烈漂移，使樣本內表現無法外推。本文不以「找到方向 alpha」為目標，而是
系統性地問一個前置問題：**能否用原則性方法，從一個大型台股日線宇宙中，重建一個
Train/Test 分佈差異最小、且行為多樣性未塌的資料集？並對其做誠實的方向可預測性判定？**

我們對 1443 檔台股日線（含上市與上櫃）建立 label-agnostic 的標準化資料管線，並沿四個
操控軸（池組成 L1、normalization L3、特徵 L2、頻率 L4 之 L1–L3）逐步單一變數地量化
分佈穩定性。穩定性以 **pooled domain-classifier AUC**（跨 Train 內部時間子折的 P(x)
可分離度，→0.5 為佳）為主度量，輔以逐特徵 1-d binned KL、標籤邊際熵 H(y)、條件
sign-flip 率。最後在嚴格隔離的測試期（2022 後）以 **Barber–Agakov 互資訊下界（MI_LB）**
搭配多 offset label-roll 虛無分佈與 positive control，對最佳資料集掃描預測 horizon
做方向 Go/NoGo。

三項主要發現：(1) **資料衛生是被忽略的致命前提**——來源資料庫為未還權息原始價，99.2%
標的帶有除權息／分割／減資的人為跳躍，污染標籤與特徵並製造假性漂移；我們以 total-return
比例後複權修復。(2) **分佈穩定性的唯一強槓桿是特徵選擇（L2）**：移除長視窗與絕對波動
水位特徵可將 domain-AUC 從 0.989 降至 0.807；池組成（L1）非槓桿，normalization（L3）
為弱槓桿且其聯合與邊際度量會相互矛盾。完全分佈穩定（AUC→0.5）對台股日線不可達。
(3) **誠實判定**：在乾淨且分佈穩定的資料集上，短 horizon（h=1,5）方向具備統計上顯著
但幅度極小（≈H(y) 的 1.4%）的 OOS 訊號，長 horizon（h=20）為 NoGo；該訊號通不過台股
交易成本門檻，故為「真實但經濟邊際」而非可部署 alpha。此外，**分佈穩定的特徵選擇不犧牲
反而略升 OOS 互資訊**，是一個免費的泛化改善。

---

## 1. 引言

### 1.1 問題與動機

量化策略的失敗多半不在「模型不夠強」，而在「訓練分佈與部署分佈不同」。在我們先前一系列
研究（下稱 saga）中，反覆得到的核心結論是：台股日線方向預測為 NoGo，瓶頸是**觀測資訊量
＋ regime 非穩態**，而非表徵深度；更多資料只壓低樣本內膨脹、不產生 OOS edge。然而過去
資料集的挑選是 ad hoc（手挑標的、無依據），無法分辨「失敗來自資料分佈漂移」還是「失敗
來自訊號本不存在」。

本文因此把研究對象從「模型」轉向「資料集本身」：先用可量化、可否證的方式找出
**conditional P(y|x) 最穩定的 regime／特徵／宇宙**，組出分佈差異最小的資料集，再對它做
誠實判定。成功標準是「乾淨可信的分佈穩定資料集 + 誠實 Go/NoGo」，而非方向轉 Go。

### 1.2 貢獻

1. 揭露並修復一個影響整條 saga 的資料衛生問題（未還權息），並量化其規模。
2. 提出以 domain-classifier 聯合 AUC 為主度量的分佈穩定性診斷框架，沿四軸逐步單一變數
   地定位真正的穩定性槓桿。
3. 給出台股日線「完全分佈穩定不可達、但特徵選擇可大幅改善」的定量結論，並在分佈層級
   （非僅 IC 層級）證實 saga 的 regime 非穩態瓶頸。
4. 以 MI_LB + label-roll null + positive control 做出短／長 horizon 分離的誠實方向判定，
   並證明分佈穩定的特徵選擇是免費的 OOS 改善。

---

## 2. 相關工作（saga 脈絡）

- **單因子 IC 天花板**：OHLCV 衍生特徵的複合與非線性組合打不破單因子天花板（IC ~0.06）。
- **偏差–方差跨市場分解**：BTC「樂觀偏誤」本質是 regime 非穩態；方差由 regime 漂移主導，
  加樣本無用。
- **台股監督式基線**：監督式組合不破單因子天花板；台股的失效模式是「方向翻轉」而非幅度
  縮水；balanced ~300 檔是最佳操作點，但全市場 1336 檔反更差。
- **supervised-LSTM 與 Kronos 嵌入探針**：RNN／預訓練 Transformer 在方向上皆落入虛無
  分佈，瓶頸在觀測模態而非序列表徵深度。

本文承接上述，但**首次把焦點放在資料集的分佈穩定性本身**，並引入 domain-classifier 作為
分佈漂移的主度量。

---

## 3. 資料與前處理

### 3.1 宇宙

來源為私有雲 PostgreSQL 的 `tw_daily.bars` 寬表，經 `DataLoader` 取得。全宇宙
**1443 檔**（871 檔 `.TW` 上市 + 572 檔 `.TWO` 上櫃），涵蓋 2012-01 至 2026-06，
每檔中位數約 2293 根日 K。

兩項枚舉發現校正了原始研究設計：

- **倖存者快照**：以 `last_t` 判定，僅約 7 檔屬已下市；資料庫本質是「現存可交易標的」
  快照，**無法藉「納入已下市標的」消除倖存者偏誤**。真正可量測的跨 split 組成漂移是其
  鏡像——IPO 左截斷（69 檔 `first_t ≥ 2022`，僅存在於測試期）。
- **跨頻命名不一致**：日線帶後綴、1 分 K 不帶；正確去後綴後 daily∩min = 577/580。
  loader 既有 `.replace(".tw","")` 會破壞 572 檔 `.TWO`（latent bug，本輪記錄、未於日線
  路徑觸發）。

### 3.2 還權息：被忽略的致命前提

來源價為**未還權息原始價**。以台股 ±10% 日漲跌幅限制為判據——正常交易日 close-to-close
簡單報酬必落在 ±10% 內，**唯有公司行為（除權息／分割／減資）能讓 |簡單報酬| > 10%**
（因漲跌幅限制是對「除權息參考價」而非前收）。掃描全宇宙：

> **1432/1443 檔（99.2%）至少有一根 |簡單報酬| > 10% 的 bar；其中 ~94% 落在 10–15%
> （除權息級），~2% > 30%（分割／減資／壞 tick，如 0050 的 4:1 分割使單根 -75%、把
> 年化波動從 ~0.16 灌成 0.50）。**

我們以 **total-return 比例後複權**修復：偵測 `|close_t/close_{t-1} − 1| > 10.5%`
（在簡單報酬空間，避免對數門檻誤判合法跌停 -10% → log -0.105），向前以缺口比例調整使
事件日調整後報酬歸零（標準的僅憑 OHLC 之總報酬重建）。此法的限制是：(i) 對同時含市場
真實波動的除權息日會略過度平滑（≤10%，每年 ~2 次，可接受）；(ii) <10% 的一般股息無還權
資料無法剝離，保留為正常報酬（誠實限制）。修復後全 1443 檔殘留 >10.5% bar = 0
（716 檔受影響、共 2435 事件）。

> **方法學警示**：整條既有 saga 的台股日線結果跑的是未還權息資料，其觀察到的「方向翻轉」
> 失效模式可能部分是除權息參考價重設的人為產物，與還權息後結果不可直接對比。

### 3.3 資料管線

每檔以 `force_raw` 落地為 canonical 的還權息 `Datas/{SYMBOL}_1day_OHLCV.npy`（原始
OHLCV，未來才衍生標籤；`np.load` mmap 串流以降記憶體與私有雲負載）。特徵與 normalization
變體於診斷工具內即時計算（v3 processor）。時間切分固定（`train_end = test_start =
2022-01-01`，Train 內再以時間順序切 train/valid），**絕不為降漂移挑 split**（前視紅線）。

---

## 4. 方法

### 4.1 分佈穩定度量（Train 內部、不碰測試）

穩定性一律在 Train 內部時間子折衡量（pre-2022 分 3 等時段，fold0=早、fold2=晚），測試期
僅於最終驗收使用。

- **主度量——pooled domain-classifier AUC**：以 HistGradientBoosting 區分「早子折 vs
  晚子折」的特徵向量，pooled 跨標的；AUC→0.5 表無 P(x) 漂移（高維 KL 因維度詛咒不直接估，
  改用此判別器代理，依設計取捨）。
- **輔助**：逐特徵 1-d binned KL(P_late‖P_early)（mean_kl）、標籤邊際熵 H(y) 及其漂移、
  條件 sign-flip 率（特徵與標籤 Spearman IC 之符號在早→晚是否翻轉）。
- **防塌**：行為多樣性覆蓋（archetype 熵 + (CAGR,vol) 分位格覆蓋），僅驗證不控制。

### 4.2 操控軸（逐步單一變數）

- **L1 池組成**：{balanced 400, full 1443} × {含/不含晚進場}。
- **L2 特徵**：特徵視窗上限 cap ∈ {0,50,20,10,5} + 砍特定高漂移特徵。
- **L3 normalization**：{zscore（rolling）, percentile_rank（expanding 5000 / rolling 250）}。

### 4.3 最終誠實判定（MI_LB，測試期）

對最佳資料集，於測試期（post-2022）做方向 Go/NoGo：

- **標籤**：未來 h 根對數報酬的三分位（3 類、以 Train 分位邊界擬合）→ 邊際平衡，利於
  乾淨的 Barber–Agakov 互資訊下界 `MI_LB = H(y) − CE`。
- **預測器**：HistGradientBoosting 於 pooled Train 擬合、於 pooled Test 讀出 MI_LB。
- **虛無分佈**：將 Train 標籤相對特徵滾動 ≥20 個 offset 後重訓（破壞特徵↔標籤對齊、保留
  標籤邊際與自相關），取 95th 百分位為門檻。
- **Positive control**：合成標籤 = 某特徵欄的三分位（兩 split 皆存在的已知訊號），其
  MI_LB 應遠超虛無 → 證明 probe 在此樣本數下有 power（排除 underpowered 的假 NoGo）。
- **判定**：Go ⟺ 真實 MI_LB > 虛無 95th 百分位 **且** > 0。

此 harness 沿用 saga 既有實作（`mi_lower_bound` / `null_band` / 三分位標籤），並刻意採
tabular 而非 LSTM（saga 已證 RNN ≈ tabular，tabular 為誠實基線）。

---

## 5. 結果

### 5.1 L1 池組成：非槓桿

| 變體 | n_sym | domain_auc | mean_kl |
|------|------:|-----------:|--------:|
| balanced_incl | 400 | 0.9903 | 0.110 |
| balanced_excl | 400 | 0.9890 | 0.107 |
| full_incl | 1443 | 0.9893 | 0.113 |
| full_excl | 1374 | 0.9893 | 0.113 |

AUC≈0.99 跨全部變體 → 池組成不動分佈穩定。其中 `full_incl ≡ full_excl`（所有度量逐位元
相等），因晚進場標的在 Train 期無資料而被略過——**late-entry 軸對 Train 內部度量結構性
失效**，其效應僅在 Train→Test 邊界可見。行為多樣性全變體未塌。

### 5.2 L2 特徵：唯一強槓桿（0.989 → 0.807）

| 特徵集 | n_feat | domain_auc | mean_kl |
|--------|------:|-----------:|--------:|
| 全特徵（cap 0） | 109 | 0.9893 | 0.113 |
| cap 50 | 80 | 0.9746 | 0.061 |
| cap 20 | 52 | 0.9713 | 0.051 |
| cap 10 | 27 | 0.9705 | 0.068 |
| cap 5 | 26 | 0.9705 | 0.070 |
| **cap 20 − {weekday, Volatility_Ratio, Gap_Volatility}** | **49** | **0.8068** | **0.0356** |

砍長視窗特徵把 mean_kl 砍半、AUC 降至 ~0.971（看似 floor）；但再砍 3 個特徵（純日曆
artifact weekday、絕對波動水位 Volatility_Ratio / Gap_Volatility）AUC 驟降至 **0.807**——
floor 是被少數高漂移特徵撐住的。剩餘漂移擴散化（最大單特徵 KL 僅 0.14，分散於 Body /
Upper_Shadow / Lower_Shadow / OC_Gap / HL_Gap 等 K 棒形狀特徵），屬 vol-regime 驅動的
廣泛 residual。

> **校準升級（2026-07-02）**：本節原始程序（window-cap + 觀察 top-drift KL 斷層 +
> 手動砍 3 特徵）屬肉眼工程做法，事後已升級為無肉眼的校準統計程序（§5.7）：兩個
> 單軸選擇器（逐特徵 roll-null 漂移門、domain-classifier RFE）被證明**退化**（純穩定
> 性目標由空集最小化、無內在停止點），而加入 Train 內部晚子折 MI floor 的**穩定性×
> 資訊 frontier 規則**在 20 個候選集中恰好選回本表的 49-set（audit AUC 0.8068 精確
> 重現）——肉眼選擇的**最優性**被校準程序重現，其隱含的資訊保留約束被顯式化。

### 5.3 L3 normalization：弱槓桿，且度量相互矛盾

| normalize | 全特徵 AUC / mean_kl | 最佳 L2 子集 AUC / mean_kl |
|-----------|---------------------:|---------------------------:|
| zscore（rolling） | 0.9893 / 0.113 | **0.8068 / 0.036** |
| percentile_rank（expanding 5000，預設） | 0.9985 / 0.200 | — |
| percentile_rank（rolling 250，公平） | 0.9853 / 0.077 | 0.8996 / 0.019 |

預設 percentile_rank 在日線上實為 expanding rank（參考集隨時間成長），**注入時間性、反而
更糟**（AUC 0.999）。公平的 rolling-250 在 1-d marginal 上優於 zscore（mean_kl 0.077 <
0.113），**但在聯合 domain-AUC 上反而更差**（最佳子集 0.900 > 0.807）：rank 化使邊際均勻、
卻保留／引入可被判別器利用的聯合時間結構。依主度量（聯合 AUC），**zscore 勝**。

> **統一正規化對照（2026-07-02，flag-gated 衛生檢查）**：v3 processor 對 RSI_/
> BB_Position_/BB_Width_/Regime_ 豁免二次正規化。取消豁免（全特徵 rolling zscore +
> tanh soft-bound，刻意不用 rank 以避免重現本節 expanding-rank 教訓）後：full-109 AUC
> 幾乎不動（0.9899 vs 0.9893），但 49-set 聯合 AUC **反升至 0.8481**（vs 0.8068），
> frontier 最優點兩軸皆被 baseline 支配（0.8437/+0.0159 vs 0.8068/+0.0169，見 §5.7）
> → **否決**。對已有界/自正規化特徵二次 rolling 正規化製造新的可判別時間結構——
> 豁免清單是設計 feature 而非 bug，與本節「變換可注入聯合結構」的教訓一致。

### 5.4 最終誠實判定（MI_LB，測試期，最佳資料集 = full + zscore + 49 特徵）

| h | real MI_LB（nats） | null p95 | null mean | posctrl | 判定 |
|--:|-------------------:|---------:|----------:|--------:|:--|
| 1 | **+0.0156** | −0.0045 | −0.0051 | +1.092 | **GO** |
| 5 | **+0.0091** | −0.0043 | −0.0047 | +1.092 | **GO** |
| 20 | −0.0007 | −0.0020 | −0.0027 | +1.092 | NoGo |

Positive control MI_LB ≈ +1.09 ≈ H(y) 上限（ln 3 ≈ 1.099）的 99% 且遠超虛無 →
**probe 大幅有 power，NoGo 非 underpowered**。短 horizon（h=1,5）真實 MI_LB 清過 20-offset
label-roll 虛無 95th 百分位且為正 → 統計上有真實方向訊號；長 horizon（h=20）為 NoGo。

**穩定特徵選擇 vs 全特徵（OOS MI_LB）**：

| h | stable 49-feat | full 109-feat |
|--:|---------------:|--------------:|
| 1 | **+0.01563** | +0.01488 |
| 5 | **+0.00908** | +0.00552 |
| 20 | **−0.00074** | −0.01407 |

分佈穩定的特徵選擇在每個 horizon 上 OOS 互資訊 **≥** 全特徵（h=5 明顯勝、h=20 全特徵
過擬合至 -0.014 而穩定子集僅 -0.0007）。

### 5.5 跨 Train→Test 邊界的分佈歸因（事後描述性）

> **紅線框定**：§5.1–5.3 的分佈穩定「特徵選擇」全程僅用 **Train 內部時間子折**（前視紅線）。
> 本節分析**觸及測試期**（Train vs Test 直接比較），定位為 Go/NoGo 完成後的**事後描述性
> 驗證**，其結果**未、也不可**回頭聲稱參與任何特徵選擇或建模決策。目的僅在回答一個
> §4 方法無法回答的問題：§5.1 已證「late-entry 軸對 Train 內部度量結構性失效」，那麼
> 跨 split 的組成漂移在**測試期邊界**上究竟貢獻多少？

**方法**。對全宇宙 1443 檔跑 v3 processor（zscore rolling window = max(window_sizes) = 100、
hard clip[-3,3]，同 campaign 預設），於 `train_end = 2022-01-01` 切分，逐特徵並列兩種量測：

- **pooled**：所有標的所有 bar 合併為單一 Train dist vs Test dist，**含**全部 1443 檔（即含
  IPO 左截斷/倖存者等組成漂移）。mean/std/min/max 為 streaming 精確值，p1/p50/p99 由每檔
  ≤100 列子抽樣估計。
- **逐標的**：每檔各自算 Train/Test（需 Train ≥ 50、Test ≥ 20 finite 列），再跨標的取
  median/IQR，**隔離** within-name 時間漂移。此門檻使 n_sym = 1361（被排除的 82 檔含
  69 檔 IPO 左截斷，僅存在於測試期）。
- **歸因**：`gap = Δmean_pooled − 逐標的中位 Δmean`，作為組成漂移的代理（pooled 多吃了被
  逐標的量測排除的 82 檔）。

| 特徵集 | pooled 平均 \|Δmean\| | 逐標的中位漂移平均 \|·\| | gap 平均 \|·\|（組成漂移代理） |
|--------|------------------:|--------------------:|--------------------------:|
| stable_49 | 0.0170 | 0.0188 | **0.0031** |
| full_109 | 0.0365 | 0.0405 | **0.0056** |

四點發現：

1. **漂移是 within-name regime 非穩態，不是組成漂移**。pooled ≈ 逐標的（兩者平均 |Δmean|
   高度一致），gap 平均僅 0.003（stable_49）/ 0.006（full_109），逐特徵 gap 幾乎全 < 0.06。
   即便 pooled 多吃了被排除的 82 檔 late-entry，結構仍不變 → **組成漂移貢獻極小；漂移是
   「同一批股票各自隨市場狀態漂」**。這定量回填了 §5.1「late-entry 軸僅在 Train→Test 邊界
   可見」的懸念：即使在該邊界上，其效應也小到可忽略。
2. **漂移集中在 L2 砍掉的那一類特徵**。full_109 pooled Δmean 最大者為 MS_Range_1440
   (−0.62)、BB_Width_100 (−0.36)、MS_Range_240 (−0.25)、BB_Width_50 (−0.19)、
   Regime_VolHigh_* (+0.11~0.12)——正是長視窗與絕對波動水位/regime tag，即 §5.2 移除的特徵。
   這**在 Test 邊界上事後印證了 §5.2 的 Train-only 篩選方向**。
3. **regime shift 鐵證**。Regime_VolHigh_20 0.444→0.560；Regime_Quad_20_BearHigh
   0.197→0.271 (+7.4pp)；Regime_Quad_20_BullLow 0.264→0.196 (−6.9pp)；73.9% 標的個別
   VolHigh 漂 > 0.1。→ Test 期（2022 後）全市場一致從「多頭低波」轉「熊市高波」。
4. **長窗 *_1440 在日線有 warmup 尺度假影（非真訊號漂移）**。MS_Return_1440 / MS_BodyRatio_1440
   的 Train std ≈ 0.24（0.2456 / 0.2400）但 Test std ≈ 1.08（1.1112 / 1.0804）——因 1440-bar
   窗在日線 ≈ 5.7 年，Train（2012 起）到 ~2017 才滿窗，前半段特徵被壓成近常數。這給
   「L2 砍長窗」加了一個**比「漂移大」更硬的理由**：Train/Test 尺度天生對不齊，非市場漂移。

（明細三表——pooled 範圍、逐標的漂移、gap 歸因 × stable_49/full_109——見
`train_test_feature_dist.md`；重生腳本 `tools/.../dist_stable/train_test_dist.py`。）

### 5.6 L4 頻率階梯：分佈穩定性 vs 頻率（同基底單一變數）

沿頻率軸把 L1–L3 診斷再跑一次。固定 **40 檔基底**（37 `.TW` + 3 `.TWO`，所有頻率共用
以保單一變數；基底受 1min v3 處理成本 ~267s/檔上限約束，呼應 saga「40 檔子集」intraday
先例），以 **session-aware 重採樣**（每日 09:00–13:30 獨立分桶，無跨隔夜黏桶）+ 日級公司
行為 back-adjust 產各頻率 raw npy，**固定同一組 v3 特徵定義**（只動頻率）。跑到 1DAY /
60MIN / 15MIN / 5MIN 四級（1MIN 因成本 ~8-9hr 且僅延續同一單調線而停跑）。

| 頻率 | full-AUC | stable-AUC | full mean_kl | MI h1 / h5 / h20 |
|------|--------:|-----------:|-------------:|:--|
| 1DAY  | 0.9997 | 0.890 | 0.121 | +0.0004 GO / −0.027 / −0.047 |
| 60MIN | 0.9985 | 0.901 | 0.056 | +0.0094 GO / −0.002 / −0.020 |
| 15MIN | 0.937 | 0.846 | 0.037 | **+0.028 GO / +0.013 GO / +0.003 GO** |
| 5MIN  | 0.903 | 0.870 | 0.020 | −0.016 / **+0.025 GO / +0.007 GO** |

三點發現：(1) **降頻→分佈更穩**——full-AUC 與 mean_kl 皆單調下降（與直覺相反）：日線 domain-AUC
近 1.0 是被 §5.5 的 regime 級非穩態撐起，分K 每根 bar 平均掉跨 session 的 regime 漂移，早/晚
子折可分性隨之崩落——即在頻率軸上再確認「日線分佈不穩的主因是 regime」，拉高頻率是另一條
降 AUC 的路徑。(2) **降頻→統計 MI 變強但不可交易**——15min 三個 horizon 全 GO（日線僅 h1），
但幅度極小（15min h1 ≈ H(y) 的 2.6%）且本質是微結構均值回歸（saga 已量化 TW 1-min 均值回歸
11–27bps ≪ 60bps 成本 = bid-ask bounce，5min h1 翻負是最細尺度反持續指紋）。(3) **L2 分佈穩定
特徵子集跨頻率不變**——stable-AUC 在 1DAY→5MIN 的 288× 跨度上維持 ~0.85–0.90，§5.2 日線選出的
穩定特徵是**頻率不變的**（延伸 §6.2 的免費泛化性質）。

**判定：L4 交易性 NoGo**（所有 intraday 方向 GO 皆 microstructure/不可交易），但分佈穩定性
結構為正向發現——穩定性隨頻率單調改善（源自稀釋 regime，非增加訊號），且不買到可交易性。
細節見 `l4_frequency_ladder.md`。

### 5.7 L2 校準選擇器：方法嚴謹度升級（事後補充，2026-07-02）

把 §5.2 的肉眼程序升級為校準統計程序（工具 `l2_selector.py` / `mi_frontier.py`；
全程 Train 內部早/晚子折，Test 僅用於最後的不變性驗收；細節與全表見
`l2_methods_upgrade.md`，完整學術體例寫作見姊妹篇 `PAPER_L2_selector.md`）。
三個組件、三個結論：

**(a) 逐特徵 roll-null 漂移門——退化**。Null 與 Final 的 label-roll null 同構（每檔
循環滾動子折標籤，保留自相關、破壞日曆對齊，20 replicates）。pooled n≈1.5M 下 89 個
可量測特徵**全數** real KL > null p95 → 字面規則給出空集；weekday 正控被正確標記
（ratio 11.0）。且 null-normalized ratio 排序與 raw KL 排序**不同構**（長窗高自相關
特徵 null 肥、ratio 反小），ratio 分佈無斷層——**肉眼「KL 斷層」讀的是 raw KL，混雜
漂移幅度與自相關結構，逐特徵邊際程序無法校準出 49-set**。

**(b) domain-classifier RFE——單調、無平台**。Permutation-importance 貪婪剔除 80
rounds：AUC 0.987→0.662 一路單調。同基數（49）時 RFE 集比 reference_49 更穩
（0.7533 < 0.8068）**但晚子折 MI +0.0106 遠低於 floor**——兩個單軸選擇器暴露同一
結構：**空集就是完美穩定，純穩定性目標退化**；肉眼 49-set 隱含編碼了資訊保留約束。

**(c) 穩定性×資訊 frontier——校準決策規則選回 49-set**。資訊錨＝晚子折（fold2）
MI_LB（fit 於 fold0+1，per-symbol 三分位標籤只用早折擬合邊界）；規則＝「MI ≥
full-109 floor（+0.01633）的候選中取最低 domain-AUC」。20 個候選（RFE 軌跡每 5
rounds + reference_49 + cap20 + full_109）中 **PICK = reference_49**（0.8068 /
+0.01694）；MI 斷崖在 ~65–69 特徵（rfe_r40 +0.0158 → r45 +0.0120 跌破 floor）。
**肉眼選擇的最優性被無肉眼程序重現**；成員資格非唯一（RFE 路徑產生更穩但丟訊號的
替代集）。

**BB_Width ablation（#1 對照）**：僅把 BB_Width_ 族改走正規化（其餘不動）：
stable-49 不變（0.8130 vs 0.8068，如預測——BB_Width_50/100 已被 window-cap 排除）；
但 full-109 **也不變**（0.9895 vs 0.9893）——「skip 特徵中唯有 BB_Width raw 經未穩定
化漂移貢獻 domain-AUC」的前提被否證：在 AUC≈0.99 飽和區其漂移貢獻與其他長窗通道
**冗餘**，單通道 ablation 讀不出貢獻。

**重現性與不變性驗收**：reference 49-set 全強度 audit AUC = 0.8068 精確重現；Final
MI_LB h=1 經顯式特徵清單路徑重跑 = +0.01563 / null95 −0.00447 / posctrl +1.092 →
GO（= §5.4 已發表值）。**升級後 Go/NoGo 不變**（h1/h5 統計 GO、h20 NoGo、不可交易
定位不變）。

---

## 6. 討論

### 6.1 統計顯著 ≠ 可交易

h=1 的 MI_LB +0.0156 nats 僅為 H(y) 的約 1.4%，是極微弱的方向訊號。台股約 0.6% 的來回
成本對日頻換手的微弱訊號幾乎必然吃光，故本訊號定位為「**真實但經濟邊際的短期統計訊號**」，
非可部署 alpha。此與 saga「唯一正 OOS edge 在 h1」一致，並延伸至 h5（可能因還權息 + 分佈
穩定特徵選擇清乾淨了訊號）。

### 6.2 分佈穩定特徵選擇是免費的泛化改善

非穩態長視窗特徵在 Train 上提供更多過擬合維度，OOS 反而更差；移除它們同時降低分佈漂移
**並**改善 OOS 互資訊。這把 saga「更多特徵／資料 = OSS 更差」精煉為一條可操作原則：
**以分佈穩定性為準則的特徵選擇，是一種無代價的正則化**。

### 6.3 兩個穩定性度量會打架

聯合 domain-AUC 與 1-d marginal mean_kl 可給出相反排序（L3 案例）：normalization 可使每個
邊際更均勻、卻保留聯合時間結構。實務上應以聯合度量為主；單看 marginal KL 會被「邊際穩定
但聯合可分」的變換誤導。

§5.7 把此教訓推進兩步：(1) 大 n（~10⁶）下逐特徵邊際漂移檢定全數顯著、無鑑別力，漂移
判定必須在聯合度量＋效果量 frontier 上做；(2) **分佈穩定性本身不是合法的單獨目標函數**
——空集最穩，任何原則性特徵選擇器都需要顯式的資訊保留錨（晚子折 MI floor），否則
選擇程序退化。

### 6.4 在分佈層級證實 regime 非穩態瓶頸

完全分佈穩定（AUC→0.5）對台股日線不可達，殘留漂移擴散於 vol-regime 驅動的 K 棒形狀特徵。
這在**分佈層級**（而非僅 IC 層級）證實了 saga 的核心結論：瓶頸是 regime 非穩態。

### 6.5 限制

- 還權息僅修復 >10.5% 的公司行為跳躍；<10% 一般股息無資料無法剝離。
- domain-classifier 為單一容量設定；AUC 在高位（~0.97–0.99）對某些軸鑑別力較低，故輔以
  逐特徵 KL。
- 標籤採三分位（平衡 H(y)）而非嚴格符號；兩者在對稱分佈下接近但非等價。
- late-entry 軸的真實效應**已由 §5.5 初步回填**（事後描述性）：跨 Train→Test 邊界的組成
  漂移貢獻極小（gap 平均 |·| 0.003–0.006），漂移主體是 within-name regime 非穩態。

---

## 7. 結論與未來工作

我們交付了一個**乾淨（還權息）、原則性建構的分佈穩定台股日線資料集**（full + zscore +
49 個短視窗特徵，domain-AUC 0.807，行為多樣性未塌），並對其做出**誠實的方向判定**：
短 horizon 具統計顯著但經濟邊際的訊號、長 horizon NoGo、可交易性門檻未通過。沿途
量化並修復了一個影響整條 saga 的還權息資料衛生問題，並確立「分佈穩定特徵選擇是免費
OOS 改善」。依既有原則，**不加冕、不投 RL**。

**未來工作**：(1) 在 Train→Test 邊界正式量測 late-entry 組成漂移（**已回填，見 §5.5**：
組成漂移貢獻極小，漂移主體為 within-name regime 非穩態）；(2) 將分佈穩定特徵
選擇套用於頻率階梯（**已完成，見 §5.6**：修 `.TWO` loader bug + session-aware 1min→{5,15,60min}
重採樣；降頻→分佈更穩但統計 MI 增量為不可交易的微結構均值回歸，L2 子集頻率不變；
1MIN 因成本停跑）；(3) regime-conditioning 而非單一資料集；(4) 把焦點移出 OHLCV 觀測模態
（L2/on-chain／跨資產橫斷面），呼應 saga「瓶頸在觀測模態」的方向——**依 §5.6 頻率軸再確認，
此為唯一未被否證的前進方向**。

---

## 附錄

### A. 工具
- `tools/feature_diagnostics/dist_stable/build_universe.py`：Stage 0 轉檔 + manifest +
  total-return back-adjustment。
- `tools/feature_diagnostics/dist_stable/domain_diag.py`：L1/L2/L3 分佈漂移診斷（domain-AUC
  + KL + H(y) + sign-flip + 行為多樣性）。
- `tools/feature_diagnostics/dist_stable/final_mi_probe.py`：Final MI_LB 方向 Go/NoGo
  （null + positive control）。
- `tools/feature_diagnostics/dist_stable/train_test_dist.py`：§5.5 事後描述性——跨 Train→Test
  邊界的 pooled vs 逐標的分佈歸因（重生 `train_test_feature_dist.md`）。
- `tools/feature_diagnostics/dist_stable/build_intraday.py`：§5.6 L4——session-aware 1min→
  {5,15,60min} 重採樣 + 日級 back-adjust，產各頻率 raw npy（`domain_diag.py` / `final_mi_probe.py`
  以 `--kline-freq` 消費）。loader `.TWO` 1MIN bug 一併修復（`modules/load_data.py`）。
- `tools/feature_diagnostics/dist_stable/l2_selector.py`：§5.7——(a) roll-null 逐特徵
  漂移門 + (b) domain-classifier RFE（permutation importance + 1-SE 式選集）。
- `tools/feature_diagnostics/dist_stable/mi_frontier.py`：§5.7——(c) 穩定性×資訊
  frontier（晚子折 MI floor + 最低 AUC 決策規則）。`final_mi_probe.py` 增
  `--feature-list-json`（顯式特徵清單驗收）與 `--normalize-skip-prefixes`
  （v3 flag-gated 正規化豁免覆寫，預設行為零變化）。

### B. 關鍵設定
- 切分：`train_end = test_start = 2022-01-01`；Train 內 `train_valid_split_rate = 0.7`。
- processor：v3（109 特徵全集）；normalize：zscore（rolling，window = max(window_sizes)）。
- domain-classifier：HGB，max_iter 200、max_depth 4、min_samples_leaf 200；pooled ≤200k 列。
- MI_LB：HGB readout；null 20 offsets；標籤三分位（Train-fit）；horizons {1,5,20}。

### C. 可複現
所有結果 JSON 與報告位於 `autoresearch/feature_diag/tw_dist_stable/`；canonical npy 由
`build_universe.py` 重生；宇宙釘選於 `universe_manifest.csv`。
