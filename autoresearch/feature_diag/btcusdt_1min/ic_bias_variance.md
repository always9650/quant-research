# IC 偏差–方差量化（Bias–Variance Decomposition）

對過去特徵診斷實驗的 Information Coefficient（每特徵 vs 未來 log-return 的 Spearman IC）
做偏差/方差的正式量化，並跨 **BTC V1 / BTC V3 / US V3** 三組對照。

> 產生日期 2026-06-24。資料：BTC V1 = 既有 `ic_long.csv`（74 特徵，1-min）；
> BTC V3 = `bclass/ic_full_v3_ret.csv`（107 特徵，1-min）；US V3 = 25 檔美股日線
> pooled（processor V3，本次新算，CSV 在 scratchpad）。所有 IC 為**單變量 Spearman**
> （無擬合參數），split 切點 train_end=test_start=2022-01-01、train:valid=0.7。

## 方法與定義

IC 估計 $\hat{\rho}$ 的偏差/方差在此拆成三個可量化分量：

| 分量 | 定義 / 公式 | 意義 |
|---|---|---|
| **抽樣 SE**（估計噪音底） | $SE=\sqrt{(1-\rho^2)/(n_{eff}-2)}$，$n_{eff}=n/h$（重疊修正） | 單次全樣本 IC 估計的隨機誤差；t = \|IC\|/SE |
| **Bias①樂觀/過擬合** | $E[\lvert IC_{train}\rvert-\lvert IC_{test}\rvert]$、收縮係數 $\lvert IC_{test}\rvert/\lvert IC_{train}\rvert$ | 樣本內 IC 被高估多少（此處 IC 無擬合參數 → 實為 **regime 非穩態**，見結論） |
| **Bias②朝零衰減** | mean\|Test IC\| vs strong 門檻 0.02 | 真實訊號被結構天花板壓制的程度 |
| **Variance 分解** | $\sigma_{tot}^2=\sigma_{samp}^2+\sigma_{struct}^2$，$\sigma_{samp}=1/\sqrt{W-1}$（rolling 窗 $W$） | 時序 IC 波動中，多少是估計噪音、多少是真實 regime 漂移 |

rolling 視窗：1-min 用 W=1000、日線用 W=250。$\sigma_{tot}$ 取所有 (特徵×horizon) rolling SD 的中位數。

## 三組總覽

| 指標 | BTC V1 (1-min) | BTC V3 (1-min) | US V3 (daily, 25 sym) |
|---|---:|---:|---:|
| 特徵數 | 74 | 107 | 107 |
| mean\|Train IC\| | 0.0182 | 0.0208 | 0.0156 |
| mean\|Test IC\| | 0.0099 | 0.0116 | **0.0165** |
| **Bias① 樂觀偏誤** | **+0.0083 (+83%)** | **+0.0092 (+80%)** | **−0.0008 (−5%)** |
| 收縮係數 \|Test\|/\|Train\| | 0.62 | 0.60 | **0.95** |
| 訓→測變號率 | 1.9% | 1.1% | — |
| **σ_total**（時序 SD） | 0.063 | 0.070 | 0.097 |
| ├ σ_samp（噪音） | 0.032 (25%) | 0.032 (20%) | 0.063 (43%) |
| └ **σ_struct（regime）** | **0.055 (75%)** | **0.062 (80%)** | **0.073 (57%)** |
| 訊噪比 σ_total/mean\|IC\| | 4.6× | 4.4× | 6.0× |
| mean\|IR\| | 0.20 | 0.22 | 0.15 |

## A. 抽樣 SE 與顯著性（per split × horizon）

因 n 達百萬（BTC）或十萬（US pooled），抽樣 SE 很小 → IC「不為零」可信；問題在 horizon。

**BTC V3** | Test：h1 t=9.6、h5 t=8.1、h30 t=3.7、h60 t=2.4、**h240 t=0.66（沉入噪音）**。
（V1 同形：Test h1 t=8.4 … h240 t=0.57。）

**US V3** | Train：h1 t=4.0、h5 t=2.7、h20 t=1.3、h60 t=0.8。
Test：h1 t=1.56、h5 t=0.99、h20 t=0.64、h60 t=0.48 — **Test 全程 t<1.6**（test 僅 25k 列、SE 大）。

## B. Bias 量化

- **BTC（V1/V3 一致）**：樣本內 IC 系統性高估 **~80%**，收縮到 **0.60×**；但訓→測**變號率僅 1–2%**
  → 偏誤是「幅度縮水」非「方向翻轉」（弱但不假）。
- **US V3**：樂觀偏誤 **≈0（−5%、收縮 0.95）**，Test IC 甚至略高於 Train。
  → 美股日線特徵的排序力**跨 2022 regime 邊界穩定**，與 BTC 形成強烈對比。
- **Bias② 朝零衰減**：三組 mean\|Test IC\| 0.0099/0.0116/0.0165 均 < strong 門檻 0.02
  → 多數特徵被 OHLCV 結構天花板（~0.06）壓向零。

## C. Variance 分解

三組的時序方差皆**由結構性 regime 漂移主導（57–80%），而非估計噪音**：

- BTC V1/V3：σ_struct 佔 75–80%（W=1000 → σ_samp 只 0.032）。
- US V3：σ_struct 佔 57%（W=250 較小 → σ_samp 抬到 0.063，佔 43%；屬視窗效應非本質差異）。
- 三組 mean\|IR\| 僅 0.15–0.22 → 訊號普遍弱而不穩。

**隨 horizon 惡化（σ_struct↑、IR↓）：**

| horizon | BTC V3 ic_std | BTC V3 σ_struct | BTC V3 \|IR\| | US V3 ic_std | US V3 \|IR\| |
|---|---:|---:|---:|---:|---:|
| 1 | 0.033 | 0.011 | 0.31 | 0.052 | 0.19 |
| 5 | 0.063 | 0.055 | 0.30 | 0.097 | 0.16 |
| 30 / 20 | 0.116 | 0.112 | 0.22 | 0.152 | 0.12 |
| 60 | 0.121 | 0.117 | 0.17 | 0.178 | 0.13 |
| 240 | 0.111 | 0.106 | 0.10 | — | — |

## 結論

1. **「樂觀偏誤」的本質是 regime 非穩態，不是經典過擬合。** 此處 IC 為單變量、無擬合參數，
   故 BTC 的 Train>Test 80% 落差來自**訊號在 2022 後 regime 衰減**；US 日線同一邊界幾乎無落差
   → **BTC 1-min 方向訊號高度 regime 依賴，US 日線相對穩定**。這是跨市場最關鍵的差異。

2. **表徵升級（V1→V3）不改變偏差/方差結構。** V3 拉高了**峰值** IC（top 特徵 ~0.058、mean\|Test\|
   0.0099→0.0116），但樂觀偏誤（+80%）、結構方差佔比（75→80%）、IR（~0.21）幾乎不動
   → 印證 [[project_ohlcv_composite_ic_ceiling]]：更豐富的特徵打不破天花板/regime 不穩。

3. **方差由 regime 漂移主導（57–80%），加樣本沒用。** n 已達百萬，σ_samp 不是瓶頸；要降方差須
   **regime conditioning 或換資料模態**，而非更大樣本或更多特徵。

4. **長 horizon 兩頭皆輸**：訊號↓、方差↑、顯著性沉入噪音（h≥240 t<1）。方向研究應聚焦短中 horizon
   並接受其弱 IR。

> 與既有 lesson 一致：表徵/label 微調打不破天花板（[[project_ohlcv_composite_ic_ceiling]]、
> [[project_ic_label_cost_vol_validation]]）；真正前進方向是 cross-asset 橫斷面與 intraday 成本尺度，
> 非繼續在單標的方向 IC 上加特徵。
```
重現：
  BTC V1  → autoresearch/feature_diag/btcusdt_1min/ic_long.csv
  BTC V3  → autoresearch/feature_diag/btcusdt_1min/bclass/ic_full_v3_ret.csv
  US V3   → scratchpad/bv_us.py（25 檔 universal/*_1day.npy，processor V3，pooled）
```
