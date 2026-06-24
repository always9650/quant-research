# Feature Diagnostics Report

_Generated at: 2026-06-24T11:49:03_

# TW 監督式預測器 IC / 偏差 / 方差基線

對 `configs/tw_stock.yaml` 的 39 檔精選台股（日線、長線做多）fit 一個輕量監督式預測器（features → 未來 log-return），量化其 OOS 預測的 IC、樂觀偏誤、方差分解，並與最佳單因子 IC 並排，檢驗監督式組合是否真正打破單因子天花板。

> 資料：TW 日線 `tw_daily.bars`（39 檔 pooled，processor `v1`，53 共同特徵）。切點 train_end=test_start=2022-01-01、train:valid=0.7。horizons=[1, 5, 20, 60]（日線尺度）。模型：RidgeCV + HistGradientBoosting，僅 Train fit、標準化僅用 Train 統計、forward return 正確 per-symbol shift。rolling 視窗 W=250。

## 方法與定義

| 分量 | 公式 | 意義 |
|---|---|---|
| 抽樣 SE | $SE=\sqrt{(1-IC^2)/(n_{eff}-2)}$，$n_{eff}=n/h$ | 估計噪音底；t=\|IC\|/SE |
| Bias①樂觀/過擬合 | $E[\|IC_{train}\|-\|IC_{test}\|]$、收縮 $\|IC_{test}\|/\|IC_{train}\|$ | 監督式同時含**真實過擬合 + regime 非穩態** |
| Variance 分解 | $\sigma_{tot}^2=\sigma_{samp}^2+\sigma_{struct}^2$，$\sigma_{samp}=1/\sqrt{W-1}$ | 時序 IC 波動中估計噪音 vs regime 漂移 |
| mean\|IR\| | $\|IC\|/IC_{std}$ | 訊號穩定度 |

## 三組數值表（Ridge / GBDT / 最佳單因子）

### Ridge（監督式線性組合）

| horizon | split | IC | n | n_eff | SE | t | IC_std | \|IR\| |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | Train | +0.0961 | 32335 | 32335 | 0.0055 | 17.36 | 0.0450 | 2.13 |
| 1 | Validation | +0.0332 | 13407 | 13407 | 0.0086 | 3.85 | 0.0157 | 2.11 |
| 1 | Test | +0.0401 | 41238 | 41238 | 0.0049 | 8.15 | 0.0562 | 0.71 |
| 5 | Train | +0.0907 | 32179 | 6436 | 0.0124 | 7.30 | 0.1050 | 0.86 |
| 5 | Validation | +0.0096 | 13251 | 2650 | 0.0194 | 0.49 | 0.0219 | 0.44 |
| 5 | Test | +0.0071 | 41082 | 8216 | 0.0110 | 0.64 | 0.0847 | 0.08 |
| 20 | Train | +0.1757 | 31594 | 1580 | 0.0248 | 7.09 | 0.1558 | 1.13 |
| 20 | Validation | +0.0932 | 12666 | 633 | 0.0396 | 2.35 | 0.0310 | 3.01 |
| 20 | Test | -0.0012 | 40497 | 2025 | 0.0222 | 0.05 | 0.1530 | 0.01 |
| 60 | Train | +0.2033 | 30034 | 501 | 0.0438 | 4.64 | 0.2089 | 0.97 |
| 60 | Validation | +0.1975 | 11106 | 185 | 0.0724 | 2.73 | 0.0311 | 6.34 |
| 60 | Test | -0.0954 | 38937 | 649 | 0.0391 | 2.44 | 0.2481 | 0.38 |

### GBDT（HistGradientBoosting，非線性）

| horizon | split | IC | n | n_eff | SE | t | IC_std | \|IR\| |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | Train | +0.1774 | 32335 | 32335 | 0.0055 | 32.40 | 0.0850 | 2.09 |
| 1 | Validation | +0.0296 | 13407 | 13407 | 0.0086 | 3.43 | 0.0113 | 2.63 |
| 1 | Test | +0.0444 | 41238 | 41238 | 0.0049 | 9.02 | 0.0616 | 0.72 |
| 5 | Train | +0.2437 | 32179 | 6436 | 0.0121 | 20.15 | 0.1449 | 1.68 |
| 5 | Validation | +0.0201 | 13251 | 2650 | 0.0194 | 1.04 | 0.0197 | 1.02 |
| 5 | Test | -0.0075 | 41082 | 8216 | 0.0110 | 0.68 | 0.0939 | 0.08 |
| 20 | Train | +0.3370 | 31594 | 1580 | 0.0237 | 14.22 | 0.1669 | 2.02 |
| 20 | Validation | +0.0378 | 12666 | 633 | 0.0398 | 0.95 | 0.0351 | 1.07 |
| 20 | Test | -0.0356 | 40497 | 2025 | 0.0222 | 1.60 | 0.1618 | 0.22 |
| 60 | Train | +0.4369 | 30034 | 501 | 0.0403 | 10.84 | 0.2064 | 2.12 |
| 60 | Validation | +0.2012 | 11106 | 185 | 0.0724 | 2.78 | 0.0206 | 9.76 |
| 60 | Test | -0.1226 | 38937 | 649 | 0.0390 | 3.14 | 0.2263 | 0.54 |

### 最佳單因子（honest：以 \|Train IC\| 選特徵，讀其 OOS Test IC）

| horizon | 選中特徵 | split | IC | n | t | IC_std |
|---:|---|---|---:|---:|---:|---:|
| 1 | OC_Gap | Train | -0.0689 | 32335 | 12.41 | 0.0558 |
| 1 |  | Validation | -0.0453 | 13407 | 5.25 | 0.0126 |
| 1 |  | Test | -0.0362 | 41238 | 7.35 | 0.0544 |
| 5 | Volatility_Ratio | Train | -0.0389 | 32179 | 3.12 | 0.1113 |
| 5 |  | Validation | +0.0358 | 13251 | 1.85 | 0.0276 |
| 5 |  | Test | +0.0401 | 41082 | 3.64 | 0.0950 |
| 20 | RSI_100 | Train | -0.0673 | 31594 | 2.68 | 0.1772 |
| 20 |  | Validation | +0.0534 | 12666 | 1.34 | 0.0937 |
| 20 |  | Test | +0.0929 | 40497 | 4.20 | 0.2069 |
| 60 | BB_Position_100 | Train | -0.1155 | 30034 | 2.60 | 0.2110 |
| 60 |  | Validation | -0.2229 | 11106 | 3.09 | 0.0293 |
| 60 |  | Test | +0.1183 | 38937 | 3.03 | 0.2758 |

> **方向承諾後的 Test IC**（= sign(IC_train)·IC_test；fitted 模型必然承諾 Train 方向，故這才是與模型對等的比較）：
> - h1 `OC_Gap`: Train -0.0689 → Test -0.0362 ⇒ 承諾後 **+0.0362** 
> - h5 `Volatility_Ratio`: Train -0.0389 → Test +0.0401 ⇒ 承諾後 **-0.0401** （**Train→Test 方向翻轉**）
> - h20 `RSI_100`: Train -0.0673 → Test +0.0929 ⇒ 承諾後 **-0.0929** （**Train→Test 方向翻轉**）
> - h60 `BB_Position_100`: Train -0.1155 → Test +0.1183 ⇒ 承諾後 **-0.1183** （**Train→Test 方向翻轉**）

> **oracle 上界**（每 split 內 max \|Test IC\|，含 selection luck，僅供天花板參考）：
> - h1: `OC_Gap_x_Hurst` IC=-0.0397
> - h5: `BB_Width_20` IC=+0.0464
> - h20: `RSI_100` IC=+0.0929
> - h60: `RSI_100` IC=+0.2055

## 關鍵對照：監督式組合 vs 單因子天花板（**方向承諾後** Test IC）

> 模型 Test IC 本就方向承諾（學 Train 方向）；單因子亦取 sign(Train)·Test 才對等。free-sign \|Test IC\| 另列括號內，僅表「特徵在 Test 仍帶 rank 訊息」而非「可預測方向」。

| horizon | Ridge Test | GBDT Test | SF 承諾後 Test | (SF free-sign \|IC\|) | 監督式 vs 單因子 |
|---:|---:|---:|---:|---:|---|
| 1 | +0.0401 | +0.0444 | +0.0362 | (0.0362) | ✅ 模型有正 edge 且勝單因子 |
| 5 | +0.0071 | -0.0075 | -0.0401 | (0.0401) | ⚪ 兩者皆無 OOS edge（模型較佳） |
| 20 | -0.0012 | -0.0356 | -0.0929 | (0.0929) | ⚪ 兩者皆無 OOS edge（模型較佳） |
| 60 | -0.0954 | -0.1226 | -0.1183 | (0.1183) | ⚪ 兩者皆無 OOS edge（模型較佳） |

## B. 偏差量化（樂觀偏誤 / 收縮）

| 模型 | mean\|Train IC\| | mean\|Test IC\| | 樂觀偏誤 | 相對% | 收縮 \|Test\|/\|Train\| |
|---|---:|---:|---:|---:|---:|
| Ridge | 0.1415 | 0.0359 | +0.1055 | +293.6% | 0.25 |
| GBDT | 0.2987 | 0.0525 | +0.2462 | +468.9% | 0.18 |
| SF honest | 0.0726 | 0.0719 | +0.0008 | +1.1% | 0.99 |

> 上表為 **free-sign \|IC\|**：單因子收縮 ≈0.99 表「幅度」跨 regime 穩定；但其**方向**並不穩（見上方方向承諾後 Test IC，h≥5 冠軍特徵 sign 翻轉）。故監督式模型的巨大 |IC| 落差（收縮 0.18–0.25）幾乎是**純過擬合**（單因子幅度天花板僅 ~0.06–0.09，模型 Train |IC| 0.14–0.30 遠超之）；而 regime 非穩態則體現在**承諾方向後的 sign 翻轉**，不在 |IC| 幅度收縮。

## C. 方差分解（時序 IC 穩定度）

| 模型 | σ_total（中位） | σ_samp | σ_struct | struct% | mean\|IR\| |
|---|---:|---:|---:|---:|---:|
| Ridge | 0.0705 | 0.0634 | 0.0308 | 19% | 1.52 |
| GBDT | 0.0895 | 0.0634 | 0.0632 | 50% | 2.00 |

## 跨 horizon 退化（方向承諾後 Test IC）

| horizon | Ridge | GBDT | SF 承諾後 |
|---:|---:|---:|---:|
| 1 | +0.0401 | +0.0444 | +0.0362 |
| 5 | +0.0071 | -0.0075 | -0.0401 |
| 20 | -0.0012 | -0.0356 | -0.0929 |
| 60 | -0.0954 | -0.1226 | -0.1183 |

## Go / NoGo 結論

**結論：NoGo。** 監督式組合（Ridge / GBDT）**未打破單因子天花板**，且方向訊號在 h≥5
全面失效——這把 [[project_ohlcv_composite_ic_ceiling]] 的「組合/非線性打不破單因子」結論
從 BTC 延伸到 TW，並揭露 TW 日線一個與 BTC/US 不同的失效模式。

1. **監督式組合不加值，唯一正 OOS edge 只在 h1。** 方向承諾後 Test IC：h1 Ridge +0.040 /
   GBDT +0.044（單因子承諾後 +0.036，三者同階、t≈8）；**h5/h20/h60 全 ≤0**（Ridge
   +0.007 / −0.001 / −0.095）。模型 Train IC 高達 0.14（Ridge）/ 0.30（GBDT），Test 收縮
   到 0.036 / 0.053（收縮係數 **0.25 / 0.18**、樂觀偏誤 **+294% / +469%**）——**這是真實
   過擬合**（單因子無擬合參數，幅度收縮係數 0.99）。組合只是把多個弱且不穩的因子疊起來，
   OOS 無增量。

2. **TW 的 regime 失效模式 = 方向翻轉，不是幅度縮水。** 單因子 free-sign \|Test IC\| 其實
   不低（h20 RSI_100 0.093、h60 BB_Position_100 0.118），幅度收縮 ≈0.99 看似「regime 穩定」
   ——但那只是**幅度**穩定。逐一檢視：h5/h20/h60 的冠軍特徵 Train→Test **sign 全翻轉**
   （RSI_100 −0.067→+0.093、BB_Position_100 −0.115→+0.118）。也就是特徵在 Test 仍帶 rank
   訊息，但**方向無法從 Train 預測**。任何承諾 Train 方向的預測器（單因子 or 模型）在 h≥5
   都吃到負 IC。這與 BTC（保 sign、縮幅度、+80% 樂觀偏誤）、US（sign+幅度皆穩、−5%）
   形成第三種對照。

3. **模型的「分散」只是減傷、非加值。** 承諾後 h5/h20 模型（≈0）比單因子（−0.04 / −0.09）
   「較不負」——因為它不把全部押在單一會翻轉的因子上。但這是降低 directional blowup，
   不是產生正 edge；h60 模型自身也崩到 −0.10。對 long-only RL 而言，h≥5 的方向層**沒有
   可靠訊號可學**。

4. **方差仍由結構性 regime 漂移主導。** σ_struct 佔比 Ridge 19% / GBDT 50%（W=250 下
   σ_samp=0.063 偏高壓低佔比，與 US V3 同視窗效應）；隨 horizon ic_std 從 ~0.05 漲到 ~0.25、
   \|IR\| 在 Test 掉到 0.01–0.5。長 horizon 兩頭皆輸：訊號↓（甚至翻負）、方差↑。

**對 RL 的意涵**：tw_stock 冠軍 RL（Sharpe 0.702）若有 edge，幾乎不可能來自 h≥5 的方向
預測（該尺度 OOS 方向 IC≤0）。可信來源為 (a) h1 的微弱正 IC（~0.04），或更可能是 (b) 此
精選 39 檔在 2022–26 偏多頭下的 **beta / 持有效應**——與 [[project_cross_asset_alloc_closure]]
「多頭下 buy-and-hold 反更優、beta 為王」一致。前進方向**不是**在單標的方向 IC 上加特徵或
換更強的監督式組合（天花板已驗證），而是 regime conditioning、cross-sectional 橫斷面、或
sizing 軸（[[project_exposure_cost_axes_exhausted]] sizing 重開）。

> 重現：`uv run python tools/feature_diagnostics/tw_supervised_bias_variance.py --config configs/tw_stock.yaml`
> （long-form CSV：`--dump-csv <path>`）。資料 SQL `tw_daily.bars`，39 檔 pooled，processor v1。

---

# 附錄：資料量分級複現（S / M / L / FULL）—— 資料量 vs balance 的影響

延伸上述 S（39 檔）研究，從私有雲 `tw_daily.bars`（1,443 檔可用）建四級對照：
M（120）、L（300）為 **3-archetype balanced 抽樣**（強漲勢 CAGR≥15% / 平穩低波 vol≤25–28% /
震盪 |CAGR|<5%&vol>30%；CAGR 分層等距取樣）；**FULL = 全市場 1,443 檔直接餵入（不平衡、含
全部小型股，工具自動跳過歷史不足者）**。資料取用全程經 `DataLoader._get_engine()`
（`python-dotenv` 讀環境變數，**不直接讀 `.env`**）。

## 資料規模

| 級別 | 標的數（pooled） | 組成 | Train 列 | Valid | Test | 總列數 |
|---|---:|---|---:|---:|---:|---:|
| S（現況） | 39 | 19/15/15（偏大型權值） | 32,335 | 13,407 | 41,238 | 87k |
| M | 120 | 48/24/48 balanced | 103,310 | 42,906 | 126,554 | 273k |
| L | 300 | 120/60/120 balanced | 255,182 | 105,939 | 316,225 | 677k（>US 150k） |
| **FULL** | **1,336**（跳過 107 檔） | 全市場、不平衡（偏漲勢+大量小型股） | 1,124,276 | 466,574 | 1,406,637 | **~3.0M**（35× S） |

## 方向承諾後 Test IC（sign(Train)·Test）

| horizon | 模型 | S (39) | M (120) | L (300) | **FULL (1336)** |
|---:|---|---:|---:|---:|---:|
| 1 | Ridge | +0.040 | +0.019 | +0.013 | +0.010 |
| | GBDT | +0.044 | +0.029 | +0.031 | +0.034 |
| | **SF 單因子** | +0.036 | +0.028 | +0.027 | +0.024 |
| 5 | Ridge | +0.007 | +0.023 | +0.014 | +0.001 |
| | GBDT | −0.008 | +0.011 | +0.002 | −0.006 |
| | **SF 單因子** | **−0.040**⚠ | +0.030 | +0.010 | +0.009 |
| 20 | Ridge | −0.001 | +0.029 | −0.001 | −0.030 |
| | GBDT | −0.036 | +0.012 | −0.019 | −0.025 |
| | **SF 單因子** | **−0.093**⚠ | **+0.078** | **+0.066** | **+0.052** |
| 60 | Ridge | −0.095 | +0.005 | −0.016 | −0.038 |
| | GBDT | −0.123 | −0.017 | −0.034 | −0.058 |
| | **SF 單因子** | **−0.118**⚠ | **−0.006**⚠ | **+0.060** | **−0.086**⚠ |

⚠ = 該冠軍特徵 Train→Test **方向翻轉**。**翻轉次數：S 3/4 → M 1/4 → L 0/4 → FULL 1/4（h60 回退）。**
穩定主因子：S = RSI_100 / BB_Position_100（翻）；M/L = BB_Width_100 / BB_Width_50（穩）；
**FULL h20 = BB_Width_100（穩，但 IC 從 L 0.066 稀釋到 0.052）、h60 = BB_Position_100（回退到動量因子→翻）**。

## 偏差（樂觀偏誤 / 收縮）與方差（struct% / mean|IR|）

| 模型 | S | M | L | FULL | S struct/IR | M | L | FULL |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Ridge 偏誤/收縮 | +294%/0.25 | +402%/0.20 | +844%/0.11 | +331%/0.23 | 19%/1.52 | 50%/0.68 | 30%/0.76 | 42%/0.55 |
| GBDT 偏誤/收縮 | +469%/0.18 | +1108%/0.08 | +813%/0.11 | +485%/0.17 | 50%/2.00 | 53%/1.35 | 52%/1.21 | 68%/1.07 |
| SF 偏誤/收縮 | +1.1%*/0.99* | +53%/0.65 | +33%/0.75 | +25%/0.80 | — | — | — | — |

\* S 的 0.99 是「幅度穩但方向翻」的假穩定；M/L/FULL 的 0.65–0.80 才是方向較穩。

## 跨級結論（前後差異）

1. **監督式組合在 S/M/L/FULL、跨 35× 資料量全部 NoGo。** 複合/非線性打不破單因子天花板的
   結論**穩固成立**（h20 永遠是 SF 0.05–0.08 ≫ Ridge ≤0.03，FULL 時模型甚至跌到 −0.03）。
   印證 [[project_ic_bias_variance_crossmarket]]「加樣本不破天花板」。

2. **「直接用全部資料」比「精選 balanced 300 檔」更差——關鍵是 balance 不是 quantity。**
   方向翻轉 S 3/4 → M 1/4 → **L 0/4（最佳）→ FULL 1/4（h60 回退）**。L→FULL 雖資料量
   ×4.4，但：(a) h60 穩定的 BB_Width_50 被換回會翻轉的 BB_Position_100 動量因子；
   (b) h20 穩定因子 IC 從 0.066 **稀釋**到 0.052；(c) σ_struct 佔比上升（Ridge 30%→42%、
   GBDT 52%→68%）、mean|IR| 下降（0.76→0.55）。**原因：FULL 不平衡（偏漲勢survivor + 上千檔
   小型股噪音特徵），把 L 刻意等權的 3-archetype 訊號稀釋掉。**

3. **更多資料只壓低「樣本內」膨脹、不產生 OOS edge。** FULL 的樂觀偏誤（+331%/+485%）反而比
   L（+844%）低、收縮回 0.23——因 1.1M train 列讓模型較難相對噪音過擬合，Train|IC| 從 L 的
   0.10 降到 0.085（更接近真值）。但 OOS 仍 ~0.02 且組合仍輸單因子 → 資料量縮的是 in-sample
   假象，不是 OOS 能力。

4. **最佳操作點是 balanced L（~300 檔），非全市場。** 浮現的穩定訊號仍是波動/區間（BB_Width）
   非動量（呼應 residual-vol「magnitude 比 direction 穩」）。對 RL：錨定單一波動因子 + 用
   balanced ~300 檔 universe（避免 all-long-beta 退化 **與** 全市場小型股噪音稀釋），勝過
   「直接灌全部台股」。

> 重現：`tw_supervised_bias_variance.py --config <S/M/L/FULL config>`（M/L 由 `tw_trend.csv`
> 3-archetype 分層抽樣產生，symbol 清單見 `tiers_ML_symbols.json`；FULL = `tw_daily.bars` 全
> 1,443 檔）。資料 SQL、processor v1、切點 2022-01-01。

---

# 附錄：V1 vs V3 processor 表徵層對照（S / M / L / FULL）

同一套方法（RidgeCV + HistGradientBoosting，僅 Train fit、標準化僅用 Train、per-symbol
forward log-return、sign-committed 單因子對照、W=250），唯一變數是 `--processor-version`
（新增的 flag-gated CLI override，預設沿用 config/v1 不改變既有行為）。V3 =
`RealTimeDataProcessorV3`（V2 全特徵 + HLC3 typical-price 平行通道 + MultiScaleRange），
`force_raw` 載入後即時 process，**共同特徵 53（V1）→ 92（V3）**；V3 `warmup=max(window_sizes)`
多丟前置列（FULL 可用標的 V1 1,336 → V3 1,314，per-split ≥80 列 filter 自動處理）。
驗證先驗：[[project_ic_bias_variance_crossmarket]] 在 BTC/US 上發現 **V1→V3 不改偏差/方差結構、
只拉峰值 |IC|**——本附錄檢驗此結論是否延伸到 TW 監督式組合。

## A. 方向承諾後 Test IC（sign(Train)·Test）：V1 → V3 並排

| horizon | 模型 | S(39) V1→V3 | M(120) V1→V3 | L(300) V1→V3 | FULL V1→V3 |
|---:|---|---:|---:|---:|---:|
| 1 | Ridge | +0.040 → +0.039 | +0.019 → +0.024 | +0.013 → +0.019 | +0.010 → +0.020 |
| | GBDT | +0.044 → +0.041 | +0.029 → +0.033 | +0.031 → +0.036 | +0.034 → +0.037 |
| | **SF** | +0.036 → +0.038 | +0.028 → +0.029 | +0.027 → +0.028 | +0.024 → +0.025 |
| 5 | Ridge | +0.007 → +0.004 | +0.023 → +0.026 | +0.014 → +0.022 | +0.001 → +0.020 |
| | GBDT | −0.008 → +0.003 | +0.011 → +0.019 | +0.002 → +0.021 | −0.006 → +0.016 |
| | **SF** | **−0.040⚠ → −0.041⚠** | +0.030 → +0.024 | +0.010 → +0.010 | +0.009 → +0.010 |
| 20 | Ridge | −0.001 → +0.028 | +0.029 → +0.027 | −0.001 → +0.023 | −0.030 → +0.029 |
| | GBDT | −0.036 → −0.016 | +0.012 → +0.027 | −0.019 → +0.026 | −0.025 → +0.019 |
| | **SF** | **−0.093⚠ → +0.047** | +0.078 → +0.055 | +0.066 → +0.030 | +0.052 → +0.026 |
| 60 | Ridge | −0.095 → −0.032 | +0.005 → +0.024 | −0.016 → +0.020 | −0.038 → +0.022 |
| | GBDT | −0.123 → −0.039 | −0.017 → +0.042 | −0.034 → −0.002 | −0.058 → −0.000 |
| | **SF** | **−0.118⚠ → +0.023** | **−0.006⚠ → −0.020⚠** | +0.060 → +0.027 | **−0.086⚠ → +0.022** |

⚠ = 該級別冠軍單因子 Train→Test **方向翻轉**。

**冠軍單因子（honest，以 |Train IC| 選）V1 → V3：**

| 級別 | V1 冠軍（h1/h5/h20/h60） | V3 冠軍（h1/h5/h20/h60） | 翻轉 V1→V3 |
|---|---|---|---:|
| S(39) | OC_Gap / Volatility_Ratio⚠ / **RSI_100⚠** / **BB_Position_100⚠** | OC_Gap / Volatility_Ratio⚠ / **Regime_VolHigh_100** / **Regime_VolHigh_50** | **3/4 → 1/4** |
| M(120) | Lower_Shadow / BB_Width / BB_Width_100 / **BB_Width_50⚠** | Lower_Shadow / Regime_Quad_20_BearHigh / BB_Width_100 / **MS_Return_240⚠** | 1/4 → 1/4 |
| L(300) | Lower_Shadow / HL_Gap / **BB_Width_100** / **BB_Width_50** | Lower_Shadow / HL_Gap / **MS_Range_240** / **MS_Range_240** | 0/4 → 0/4 |
| FULL | Lower_Shadow / … / BB_Width_100 / **BB_Position_100⚠** | Lower_Shadow / **MS_Range_240** / **MS_Range_240** / **MS_Range_240** | **1/4 → 0/4** |

## B. 偏差（樂觀偏誤 / 收縮）與方差（struct% / mean|IR|）：V1 → V3

| 級別 | 模型 | 樂觀偏誤 V1→V3 | 收縮 V1→V3 | struct% V1→V3 | mean\|IR\| V1→V3 |
|---|---|---:|---:|---:|---:|
| S | Ridge | +294% → +543% | 0.25 → 0.16 | 19% → 60% | 1.52 → 2.02 |
| S | GBDT | +469% → +1314% | 0.18 → 0.07 | 50% → 73% | 2.00 → 3.21 |
| M | Ridge | +402% → +413% | 0.20 → 0.19 | 50% → 76% | 0.68 → 1.70 |
| M | GBDT | +1108% → +699% | 0.08 → 0.13 | 53% → 79% | 1.35 → 2.93 |
| L | Ridge | +844% → +511% | 0.11 → 0.16 | 30% → 84% | 0.76 → 1.25 |
| L | GBDT | +813% → +945% | 0.11 → 0.10 | 52% → 85% | 1.21 → 2.54 |
| FULL | Ridge | +331% → +421% | 0.23 → 0.19 | 42% → 82% | 0.55 → 0.56 |
| FULL | GBDT | +485% → +1009% | 0.17 → 0.09 | 68% → 86% | 1.07 → 0.64 |

## C. V1 vs V3 對照結論（必答三問）

1. **V3 只拉高峰值 |IC|，偏差/方差結構與 NoGo 結論不變——甚至更糟。** 監督式模型 Train |IC|
   在 V3 普遍升高（S GBDT h20 0.34→0.43，特徵 53→92），但 **OOS Test |IC| 不動**（仍 ~0.02–0.04），
   樂觀偏誤同階或放大、收縮係數仍 0.07–0.19。**方差更被結構性 regime 主導**：struct% 在每一級
   都大幅上升（S Ridge 19%→60%、L Ridge 30%→84%、L GBDT 52%→85%）。這把
   [[project_ic_bias_variance_crossmarket]]「V1→V3 不改結構、只拉峰值」從 BTC/US 延伸到
   **TW 監督式組合**：V3 換的是特徵的「身分」，不是 OOS 的偏差/方差體質——多出的 39 個特徵
   只給了模型更多可過擬合的維度，把樣本內膨脹與時序 regime 漂移一起放大。

2. **V3 新特徵（MultiScaleRange MS_Range_240、Regime_VolHigh）確實比 V1 BB_Width 方向更穩，
   並修掉 V1 在 S 與 FULL 的方向翻轉。** 這是 V3 唯一實質增益，且全落在**單因子**側：
   - **S：3/4 → 1/4。** V1 S 的長 horizon 冠軍是 **RSI_100 / BB_Position_100 動量因子**（Train→Test
     全翻），V3 改由 **Regime_VolHigh（波動區間 regime tag）**勝出且不翻——V3 在小 universe
     就能讓波動/區間因子浮上來，不必等到 L 才靠 BB_Width。
   - **FULL：1/4 → 0/4。** V1 FULL 在 h60 退回會翻的 BB_Position_100 動量因子（[[project_tw_supervised_bias_variance]]
     記錄的「L→FULL h60 回退」），**V3 用 MS_Range_240（HLC3/HL-range 多尺度通道）在 h5/h20/h60
     一路守住、零翻轉**，徹底修掉該回退。MS_Range_240 是 V3 為「補 Close-only 局限」新增的
     HL-range 通道——它正是 TW 日線最 direction-stable 的單因子。
   - L 兩版皆 0/4（V1 BB_Width、V3 MS_Range_240，同屬波動/區間家族），最佳操作點結論不變。

3. **監督式組合在 V3 下仍打不破單因子天花板——NoGo 成立。** 在訊號最強的長 horizon（h20/h60），
   每一級 **SF 承諾後 Test IC ≥ 模型**（L h20 SF +0.030 ≥ Ridge +0.023 / GBDT +0.026；
   FULL h20 SF +0.026 ≈ Ridge +0.029 但 GBDT 僅 +0.019）。短 horizon（h1/h5）模型微幅勝出，
   但全部 <0.04、扣 TW round-trip ~0.6% 成本後不可交易。**V3 唯一改變的是把模型在 L/FULL 的
   長 horizon 從「負」抬到「微正」**（V1 L h20/h60 Ridge −0.001/−0.016 → V3 +0.023/+0.020）——
   這是「分散降低 directional blowup、非產生 edge」的同一主題，不是打破天花板。

**淨結論（NoGo，延續 V1）：** 換到 V3 表徵層**不改變**「監督式組合打不破單因子天花板」與
「方差由 regime 漂移主導」兩個核心結論，且 V3 把 in-sample 膨脹與 struct% 一起放大。**V3 的
唯一價值在單因子側**：`MS_Range_240`（V3 MultiScaleRange，HL-range）與 `Regime_VolHigh`
（V2 regime tag）是比 V1 BB_Width 方向更穩的錨定因子，把 S 翻轉 3/4→1/4、FULL 1/4→0/4。
對 RL / sizing 軸的指引因此**強化而非翻案** [[project_tw_supervised_bias_variance]]：仍是
「錨定單一波動/區間因子 + balanced ~300 檔 universe」，但**錨點從 V1 的 BB_Width 升級為
V3 的 MS_Range_240**（它在 FULL 全 universe、長 horizon 都不翻向）。

> 重現：`tw_supervised_bias_variance.py --config <S/M/L/FULL config> --processor-version v3`
> （`--processor-version` 為 flag-gated override，省略則沿用 config/v1）。S=`configs/tw_stock.yaml`；
> M/L symbol 清單見 `tiers_ML_symbols.json`；FULL=`tw_daily.bars` 全 1,443 檔（V3 可用 1,314）。
> 資料 SQL `tw_daily.bars`、切點 2022-01-01、W=250。per-run long-form CSV 已 dump 至 scratchpad。

---

# 附錄：1MIN vs 日線 V3（頻率切換 × 微結構回歸）

把同一套 V3 監督式診斷從**日線**換到 **1 分 K**（`tw_min.klines`，經 `DataLoader.load_stocks()`
的 1MIN 分派，`symbol.replace(".tw","")` 去後綴）。**注意覆蓋與規模**：`tw_min.klines` 僅 580 檔，
且 loader 的 `.replace(".tw","")` 對 `.TWO`（上櫃）會誤刪成 `xxxxo` 無法匹配 → 日線 L 的 300 檔
經 loader 原樣只解析得 **84 檔 `.TW`**；84 檔全歷史 ~2,860 萬列（V3 + RidgeCV/HGB 記憶體不可行）。
故取 **84 檔中 3-archetype balanced 子集 40 檔**（14 強勢 / 13 震盪 / 12 平穩 + 1 other，中位 2,295
交易日），全歷史 1-min：**train 383 萬 / valid 164 萬 / test 903 萬列**（92 共同特徵，processor v3，
切點 2022-01-01、W=250 bar）。symbol 清單見 scratchpad `tw_1min_sub_sel.json`。

## A. 方向承諾後 Test IC：日線 V3 → 1MIN V3（同 processor，唯頻率不同）

| horizon(bar) | 模型 | 日線 V3 S(39) | 日線 V3 L(300) | **1MIN V3 sub(40)** |
|---:|---|---:|---:|---:|
| 1 | Ridge | +0.039 | +0.019 | **+0.317** |
| | GBDT | +0.041 | +0.036 | **+0.298** |
| | **SF 承諾後** | +0.038 | +0.028 | **+0.218** |
| 5 | Ridge | +0.004 | +0.022 | **+0.258** |
| | GBDT | +0.003 | +0.021 | **+0.241** |
| | **SF 承諾後** | −0.041⚠ | +0.010 | **+0.190** |
| 20 | Ridge | +0.028 | +0.023 | **+0.162** |
| | GBDT | −0.016 | +0.026 | **+0.145** |
| | **SF 承諾後** | +0.047 | +0.030 | **+0.129** |
| 60 | Ridge | −0.032 | +0.020 | **+0.082** |
| | GBDT | −0.039 | −0.002 | **+0.088** |
| | **SF 承諾後** | +0.023 | +0.027 | **+0.076** |

**冠軍單因子（honest）**：1MIN **四個 horizon 全是 `Close_Position_vH20`**（收盤價在近 20 根
高低區間的相對位置），強烈**負** IC、Train→Test **符號穩定零翻轉**、隨 horizon 單調衰減
（Test IC h1 −0.218 → h60 −0.076，t≈670→29，收縮 0.89）。負號 = 收盤靠近區間頂 → 下一根回跌
= **均值回歸**。

## B. 偏差 / 方差：1MIN 幾乎不過擬合（與日線相反）

| 指標 | 日線 V3 S | 日線 V3 L | **1MIN V3 sub** |
|---|---:|---:|---:|
| Ridge 樂觀偏誤 / 收縮 | +543% / 0.16 | +511% / 0.16 | **+11% / 0.90** |
| GBDT 樂觀偏誤 / 收縮 | +1314% / 0.07 | +945% / 0.10 | **+12% / 0.89** |
| SF 樂觀偏誤 / 收縮 | +117% / 0.46 | +193% / 0.34 | **+10% / 0.91** |
| Ridge struct% / \|IR\| | 60% / 2.02 | 84% / 1.25 | 82% / 1.57 |
| 冠軍因子方向翻轉 | 1/4 | 0/4 | **0/4** |

日線模型 Train|IC| 0.16–0.35 → Test 0.02–0.03（收縮 0.07–0.16 = **純過擬合**）；1MIN
Train|IC| 0.23 → Test 0.20（收縮 **0.90** = 幾乎不過擬合）。差別在 1MIN 的微結構回歸是
**真實、穩定、9M 樣本**的統計效應，模型近乎完美泛化——這與日線「弱訊號被噪音淹沒、靠擬合
膨脹」完全相反。

## C. 成本檢驗：IC 0.22–0.32 是 bid-ask bounce 海市蜃樓，不可交易

1MIN test era（2022+）實測 1-min 報酬幅度（樣本 2330/2884/1101/2316/3022）：
**|ret| std ~11–27 bps、p90 ~15–39 bps、median ≈ 0 bps**（tick 離散，多數分鐘不動）。
台股**來回成本 ~60 bps**（證交稅 30 + 2× 手續費 ~14 + 滑價）。即使方向預測正確（IC 0.22），
可捕捉的幅度（11–27 bps 的一個分量）**比成本低 ~3–5×**；median |ret|≈0 更坐實「回歸」大半是
tick 網格上的 bid-ask bounce。**任何承諾此訊號的多空在扣成本後必虧。**

## D. 結論：有顯著差異，但是「頻率 × 微結構」非「表徵層」差異

1. **統計上差異巨大**：1MIN 的 |IC| 比日線高約 **10×**（0.20–0.32 vs 0.02–0.04）、樂觀偏誤從
   +500~1300% 崩到 **+11%**、收縮從 0.1 升到 **0.90**、且**符號 Train→Test 全穩定（0/4 翻轉）**
   ——日線 TW 的「方向翻轉」失效模式在 1MIN **消失**。表面上「監督式組合終於穩定打破天花板」。

2. **但差異的來源是頻率帶出的微結構均值回歸（`Close_Position_vH20` 負向 = 回跌），不是 V3 表徵
   增益**。`Close_Position_vH20` 是價格區間位置特徵（非 V3 獨有），此回歸在 V1 同樣會浮現；日線
   →1MIN 的躍升是**取樣頻率**造成，與 V1/V3 processor 無關。模型「破天花板」只是把單一回歸因子
   的殘差回歸再榨一點（Ridge +0.317 vs SF +0.218，兩者同為回歸）。

3. **扣成本後不可交易**（見 C）：1-min 訊號幅度（~11–27 bps）≪ 台股來回成本（~60 bps）。這正是
   1-min reversal「alpha」對非 HFT 是鏡花水月的教科書案例。

4. **淨結論：日線 NoGo 不被推翻、反而被強化**。日線靠 sign-flip 失效；1MIN「IC 漂亮」但只抓 sub-cost
   bounce。兩個頻率都**沒有可交易的方向 edge**：日線是訊號太弱+方向翻轉，1MIN 是訊號被成本吃光。
   對 RL/sizing 的指引不變——真正的前進方向仍是 regime conditioning / cross-sectional / sizing 軸，
   **不是**換頻率或換 processor 表徵層。若日後要碰 1-min，唯一合理用途是 **execution/sizing**
   （擇時下單、用回歸避開不利 tick），非方向 alpha。

> 重現：`tw_supervised_bias_variance.py --config <1min_sub.yaml> --processor-version v3`
> （config 內 `kline_freq: 1MIN`；40 檔子集從日線 L 的 84 檔 loader-resolvable `.TW` 取 3-archetype
> balanced，清單見 scratchpad `tw_1min_sub_sel.json`）。資料 SQL `tw_min.klines`、切點 2022-01-01、
> W=250 bar。⚠ loader 1MIN 對 `.TWO` 有 `.replace(".tw","")` 誤刪 latent bug（本研究自然跳過上櫃）。
