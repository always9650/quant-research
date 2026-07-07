# DataProcessor V3 特徵規格 — BTCUSDT 1MIN（OHLC-only，無 Volume）

> 產生器：`modules/processors/realtime_dataprocessor_v3.py`（`RealTimeDataProcessorV3`）
> 資料源：`Datas/BTCUSDT_1min_raw.npy`（2017-08-17 ～ 2025-05-02，4,044,729 bars，欄位 Date/OHLC，**無 Volume** → VolumeFeatures / MicrostructureFeatures 不啟用）
> 撰寫日期：2026-07-06；對應 B 類 audit 後的現行程式碼（見文末「與舊 cache 的差異」）

## Pipeline 順序

```
raw OHLC
  → _precompute_shared_indicators   (ATR_14 / NATR_14 / Returns / HLC3 / SMA / STD / BB 上下軌，含 HLC3 平行版)
  → 各 feature group compute()      (TechnicalIndicators → PriceFeatures → StatisticalFeatures → TimeFeatures
                                     → RegimeFeatures → MultiScaleReturns → StatisticalFeaturesHLC3 → MultiScaleRange)
  → interaction features            (Momentum/HL_Gap/OC_Gap × Hurst 三值狀態)
  → _normalize_features             (rolling zscore(100) + hard clip ±3；豁免前綴見下)
  → 裁掉 warmup 前 100 bars → ffill().fillna(0)
```

中間 helper 欄（`SMA_*`、`STD_*`、`BB_Upper/Lower_*`、`ATR_14`、`NATR_14`、`HLC3`、`Returns*`、`Hurst_100`）**不輸出**。

## 正規化雙路徑（決定輸出範圍的關鍵）

本次組態：`normalize_method=zscore`（rolling window = max(window_sizes) = **100 bar**）、`clip_strategy=hard`（±3）、豁免前綴 = `RSI_, BB_Position_, BB_Width_, Regime_`（`normalize_skip_prefixes` 預設值）。

| 路徑 | 適用特徵 | 輸出範圍 |
|------|---------|---------|
| **豁免（保留原尺度）** | 名稱以 `RSI_` / `BB_Position_` / `BB_Width_` / `Regime_` 開頭者 | 各自原生範圍（見各表） |
| **rolling zscore(100) + clip** | 其餘全部特徵（含 Skew/Kurt 三值狀態、weekday/hour/minute） | **[-3, 3]**，warmup 殘餘 NaN → ffill → 0 |

⚠️ 兩個已知語意陷阱：
1. **三值狀態特徵被二次 z 化**：`Skew_State_*` / `Kurt_State_*`（含 HLC3 版）原生 ∈ {-1,0,1}，經 rolling zscore 後不再是離散三值，而是「狀態相對近 100 bar 平均的偏離」。
2. **時間特徵被局部 z 化**：`weekday` 在 1MIN 上 100-bar 窗內幾乎恆定 → z ≈ 0，僅在換日瞬間跳大值後被 clip；`hour`/`minute` 呈鋸齒 artifact。時間特徵的原始週期語意在 V3 1MIN 輸出中**實質已失真**。

## 輸出欄位總覽

`Date`（Unix 秒）+ `Open/High/Low/Close`（**原始價格，未正規化**）+ **94 個特徵**，共 99 欄。

---

## 1. TechnicalIndicators（18 欄，Close 基準）

| 特徵 | 計算 | 用意 | 輸出範圍 |
|------|------|------|---------|
| `BB_Width_{20,50,100}` | (BB上軌−下軌)/SMA ÷ NATR_14 百-bar 長期均值 | 布林帶寬相對長期波動水位 → 波動壓縮/擴張（squeeze）狀態 | 豁免；≥0 無上界（典型 O(1)–O(10)） |
| `BB_Position_{20,50,100}` | Close 在帶內位置 → rolling(w) 百分位 rank | 超買/超賣位置的無單位排名 | 豁免；**[0,1]** |
| `RSI_{20,50,100}` | 標準 RSI ÷ 100 | 漲跌力道比；多窗覆蓋短中期 | 豁免；**[0,1]** |
| `RSI_Momentum_20` | RSI_20 一階差分 | RSI 動能（轉折偵測） | 豁免（`RSI_` 前綴）；[-1,1]，實務 \|x\| ≪ 0.2 |
| `Momentum_Acceleration` | RSI_Momentum_20 再差分 | RSI 二階差分（加速度） | zscore；**[-3,3]** |
| `BB_Position_Momentum_{20,50,100}` | BB_Position_w × RSI_Momentum_20 | 位置 × 動能交互（B8 修正：per-window，原全綁 BB_Position_100） | 豁免（`BB_Position_` 前綴）；~[-1,1] 內小值 |
| `Volatility_Ratio` | STD_20/STD_100 → rolling(252) 百分位 rank | 短/長波動比排名 → 波動 regime 切換 | zscore；**[-3,3]** |
| `Momentum` | Close 10-bar 報酬 → rolling(252) 百分位 rank | 中期動量的近期相對強度 | zscore；**[-3,3]** |
| `Momentum_Bull_Regime` | Momentum × 1{Close > MA200} | 只在多頭 regime 保留動量值（regime-gated 動量） | zscore；**[-3,3]** |
| `Momentum_Bear_Regime` | Momentum × 1{Close < MA200} | 只在空頭 regime 保留動量值 | zscore；**[-3,3]** |

## 2. PriceFeatures（25 欄）

| 特徵 | 計算 | 用意 | 輸出範圍 |
|------|------|------|---------|
| `Return_{1,5,10,20}` | **有號** pct_change(N)（B6 修正，原 abs 洗掉方向） | 多尺度短期報酬；zscore(100) 後近似「波動標準化報酬」 | zscore；**[-3,3]** |
| `{Open,Low,Close}_Position_vH{20,50,100}` | col ÷ rolling max(High,w) → rank(pct,w) | 價格相對近期高點的位置（回撤深度/創高接近度） | zscore；**[-3,3]** |
| `Low_Position_{20,50,100}` | Low ÷ rolling max(Close,w) → rank(pct,w) | 下影相對收盤高點位置（下探強度） | zscore；**[-3,3]** |
| `MA_Distance_{20,50,100}` | \|Close−SMA\|/SMA 的 diff → bollinger_normalize(20,k=2) 夾 [0,1] | 乖離「變化率」落在自身波動帶的位置 | zscore；**[-3,3]** |
| `HL_Gap` | (High−Low) rolling(50) rank | 單根振幅的近期排名（相對波動） | zscore；**[-3,3]** |
| `OC_Gap` | (Close−Open) rolling(50) rank | 有號實體方向強度排名 | zscore；**[-3,3]** |
| `Upper_Shadow` / `Lower_Shadow` | 上/下影線長度 rolling(50) rank | K 線拒絕價位訊息（賣壓/買盤試探） | zscore；**[-3,3]** |
| `Body` | \|Close−Open\| rolling(50) rank | 實體大小排名（決斷力） | zscore；**[-3,3]** |
| `Gap_Volatility` | ((High−Low)/Close) rolling(50) std（B7 修正為相對振幅，scale-free） | 振幅的波動（波動之波動） | zscore；**[-3,3]** |

## 3. StatisticalFeatures（6 欄，Close 報酬）

| 特徵 | 計算 | 用意 | 輸出範圍 |
|------|------|------|---------|
| `Skew_State_{20,50,100}` | winsorize(5/95%) rolling skew → 對自身 250-bar 分位判 {+1: >q0.8, −1: <q0.2, 0} | 報酬偏度 regime（崩跌尾 vs 噴出尾），相對自身歷史而非絕對值 | zscore；**[-3,3]**（原生三值被二次 z 化，見上方陷阱 1） |
| `Kurt_State_{20,50,100}` | 同上，rolling kurtosis | 肥尾 regime（極端事件密度） | zscore；**[-3,3]** |

> B1 audit：`Autocorr_State_*` / `Autocorr_20_Stability` 已移除（Close 與 Returns 兩種輸入皆 no-power，Test |IC| < 0.005）。`Hurst_100` 仍計算但**不輸出**（B2：連續值 no-power，僅供 interaction 當 gate）。

## 4. Interaction（3 欄，orchestrator 產生）

| 特徵 | 計算 | 用意 | 輸出範圍 |
|------|------|------|---------|
| `Momentum_x_Hurst` | Momentum × Hurst 三值狀態（Hurst_100 > 0.1 → +1、< −0.1 → −1、否則 0） | 只在趨勢持續性 regime 下放行動量訊號（高 IR 交互，audit B2 實測 Test \|IC\| 0.021） | zscore；**[-3,3]** |
| `HL_Gap_x_Hurst` | HL_Gap × 同上狀態 | 趨勢 regime 下的振幅訊號 | zscore；**[-3,3]** |
| `OC_Gap_x_Hurst` | OC_Gap × 同上狀態 | 趨勢 regime 下的方向實體訊號 | zscore；**[-3,3]** |

> 注意此處 Hurst 估計為 lag-variance log-log 斜率 ÷2 的變體，中心不在古典 0.5，±0.1 門檻是經驗值。

## 5. RegimeFeatures（18 欄，V2 新增；全部豁免正規化）

| 特徵 | 計算 | 用意 | 輸出範圍 |
|------|------|------|---------|
| `Regime_Trend_{20,50,100}` | sign(Close − SMA_w)，0 併入 +1 | 趨勢方向 tag | **{-1, +1}** |
| `Regime_VolHigh_{20,50,100}` | ATR_w 的 rolling(5000) 百分位 > 0.66 | 高波動 tag（1MIN 5000 bar ≈ 3.5 天回看） | **{0, 1}** |
| `Regime_Quad_{w}_{BullHigh,BullLow,BearHigh,BearLow}` | 趨勢 × 波動 4 象限 one-hot（B3 修正：原 float 0..3 隱含假序數） | 讓每個 regime 各自攜帶符號，供模型直接條件化 | 各 **{0, 1}** |

## 6. MultiScaleReturns（5 欄，V2 新增）

| 特徵 | 計算 | 用意 | 輸出範圍 |
|------|------|------|---------|
| `MS_Return_{1,5,30,240,1440}` | **有號** log(C_t / C_{t−p}) | 微觀(1m)→小時(30/240)→日(1440) 動量階梯；log 可跨期加總 | zscore；**[-3,3]** |

## 7. StatisticalFeaturesHLC3（6 欄，V3 新增）

| 特徵 | 計算 | 用意 | 輸出範圍 |
|------|------|------|---------|
| `Skew_HLC3_State_{20,50,100}` | 同 §3 但輸入為 HLC3=(H+L+C)/3 的報酬 | typical price 報酬比 Close 報酬少 bid-ask bounce 噪音，偏度 regime 更平滑 | zscore；**[-3,3]** |
| `Kurt_HLC3_State_{20,50,100}` | 同上 | HLC3 版肥尾 regime | zscore；**[-3,3]** |

> B5 audit：`BB_Width_HLC3_*` / `BB_Position_HLC3_*` / `RSI_HLC3_*` / `Momentum_HLC3` **已全數退役**（與 Close 版 |spearman| 0.95–0.999 近全共線，只擴大 obs space 不帶新訊息）。B1-HLC3：`Autocorr_HLC3_State_*` 移除（no-power）。HLC3 家族現僅存 Skew/Kurt 狀態 6 欄。

## 8. MultiScaleRange（10 欄，V3 新增）

| 特徵 | 計算 | 用意 | 輸出範圍 |
|------|------|------|---------|
| `MS_Range_{1,5,30,240,1440}` | log(rolling max(High,p) ÷ rolling min(Low,p)) | intrabar/跨 bar 真實波動幅度，補 Close-only MS_Return 看不到的 range 資訊；TW 日線實證為方向最穩單因子（MS_Range_240） | zscore；**[-3,3]**（原生 ≥0） |
| `MS_BodyRatio_{1,5,30,240,1440}` | (C_t − C_{t−p}) ÷ (rolling H−L range) | 方向效率：位移佔掃過範圍比例（趨勢 vs 震盪） | zscore；**[-3,3]**（原生 ~[-1,1]；p=1 且 H=L 的零振幅 bar → NaN → ffill） |

> ⚠️ 前科：TW 1MIN featfilter campaign 實證 `MS_BodyRatio_1/5` 為 1MIN 主要分佈漂移源（KL 0.372，tick 粒度/activity 漂移，zscore 救不了），已列 TW 拒絕清單。**BTC 1MIN 是否同病是本次檢測實驗的重點驗證項之一。**

## 9. TimeFeatures（3 欄）

| 特徵 | 計算 | 用意 | 輸出範圍 |
|------|------|------|---------|
| `weekday` | dt.weekday ÷ 6 | 週內效應 | zscore；**[-3,3]**（1MIN 上實質失真，見陷阱 2） |
| `hour` | dt.hour ÷ 23（`enable_hour_minute_features=true`） | 日內時段效應（crypto 8h 結算週期） | zscore；**[-3,3]**（鋸齒 artifact） |
| `minute` | dt.minute ÷ 59 | 小時內位置 | zscore；**[-3,3]**（鋸齒 artifact） |

---

## Warmup 與缺值行為

- 前 **100 bars**（max window）直接裁掉。
- 裁切後殘餘 NaN（長窗特徵：`MS_*_1440` 前 1440 bar、`Regime_VolHigh` 的 5000-bar 分位前段、`Momentum`/`Volatility_Ratio` 的 252-bar rank 前段、`Skew/Kurt` 的 250-bar 分位前段）→ `ffill().fillna(0)`，**資料頭部存在一段以 0/前值填充的非真實區**，下游切 train 時建議再棄頭 ≥ 5000 bars。
- raw 檔存在時間缺洞（exchange 停機等）時不補洞直接相鄰計算 —— L-FF01 教訓：fill 順序是 1MIN 漂移的 pipeline artifact 載體（TW 實證），BTC 版本檢測時需留意。

## 與舊 cache（2026-05-30 建，104 特徵）的差異

本次重建反映 B 類 audit 全部修正，**舊 104 特徵 → 新 94 特徵**：

| Audit | 變更 | 影響欄位 |
|-------|------|---------|
| B1 | 移除 no-power Autocorr 家族（Close/Returns 兩輸入皆 Test \|IC\| < 0.005） | −`Autocorr_State_{20,50,100}`、−`Autocorr_20_Stability` |
| B1-HLC3 | 同上，HLC3 版 | −`Autocorr_HLC3_State_{20,50,100}` |
| B2 | 連續 Hurst no-power，僅保留為 interaction gate 輸入 | −`Hurst_100`（輸出移除，內部仍算） |
| B3 | 名目象限 float 0..3 改 one-hot（消除假序數） | −`Regime_Quadrant_{w}` × 3 → +`Regime_Quad_{w}_{4 labels}` × 12 |
| B5 | HLC3 技術指標與 Close 版近全共線，退役 | −`BB_Width/BB_Position/RSI_HLC3_{20,50,100}`（9 欄）、−`Momentum_HLC3` |
| B6 | `Return_N` 由 abs 改**有號**（方向即 alpha） | 同名欄語意變更 |
| B7 | `Gap_Volatility` 改相對振幅（scale-free，消除價格水位非穩態） | 同名欄語意變更 |
| B8 | `BB_Position_Momentum_{w}` 改用 per-window BB_Position | 同名欄語意變更（原三欄近重複） |
| B10 等 | rolling-rank/trend-MA 視窗參數具名化（預設值不變，行為零變化） | 無 |
| — | `normalize_skip_prefixes` flag-gated 可覆寫（本次用預設，行為零變化） | 無 |
