# DataProcessor V4 特徵規格 — BTCUSDT 1MIN（OHLC-only，無 Volume）

> 產生器：`modules/processors/realtime_dataprocessor_v4.py`（`RealTimeDataProcessorV4`，繼承 `RealTimeDataProcessorV3MTF` → `RealTimeDataProcessorV3`）
> 資料源：`Datas/BTCUSDT_1min_raw.npy`（Date/OHLC，**無 Volume** → VolumeFeatures / MicrostructureFeatures / VWDirMom 不啟用）
> 撰寫日期：2026-07-15；對應現行程式碼（B 類 audit 後）。**定位 = Layer-1 IC/MI 研究版，不進訓練**
> 姊妹文件：[v3_feature_spec.md](v3_feature_spec.md)（繼承家族的逐欄定義以該文件為準）｜[v5_feature_spec.md](v5_feature_spec.md)

## 設計原則（對 V3_MTF 的差異）

| 動作 | 內容 | 依據 |
|------|------|------|
| **保留** | V2 strong-test core（Technical / Price / Statistical / Time）+ Regime + MultiScaleReturns + interaction | V3 既有證據 |
| **保留** | MTF broadcast（永遠 append 最後） | 跨 TF 是唯一被驗證能抬升 IC/MI 的槓桿（L-MO08/09：best broadcast MI 0.0402、joint +1.43pp） |
| **剪除** | TechnicalIndicatorsHLC3 / StatisticalFeaturesHLC3（6 欄） | 與 Close 版共線，IC 差 < 0.001（v2_vs_v3_comparison） |
| **剪除** | MultiScaleRange（10 欄） | MS_Range 無向量 → 方向全 no_power |
| **新增** | 四個有號 / 頻域家族（Signed / Ehlers / Spectral / Wavelet；§4–§7） | v2_vs_v3_comparison §7.3 點名未實作 + 頻域假說；皆 causal 零 look-ahead |

## Pipeline 順序

```
raw OHLC
  → _maybe_prefilter                (enable_prefilter，預設關 → 無作用)
  → _precompute_shared_indicators   (沿用 V3：ATR_14/NATR_14/Returns/HLC3/SMA/STD/BB，
                                     HLC3 helper 欄仍計算但 V4 已無群組消費)
  → 各 feature group compute()      (TechnicalIndicators → PriceFeatures → StatisticalFeatures
                                     → TimeFeatures → RegimeFeatures → MultiScaleReturns
                                     → SignedStructure → Ehlers → Spectral → Wavelet
                                     → MultiTFBroadcast(最後))
  → interaction features            (Momentum/HL_Gap/OC_Gap × Hurst 三值狀態)
  → _normalize_features             (rolling zscore(100) + hard clip ±3；豁免前綴見下)
  → 裁掉 warmup 前 1440 bars → ffill().fillna(0)
```

輸出欄位排序沿用 V3 的確定性排序；四個新家族與 MTF 走 generic fallback（依 feature_groups append 順序排在 `minute` 之後）。

## 正規化雙路徑

組態同 V3：`normalize_method=zscore`（window = max(window_sizes) = **100 bar**）、`clip_strategy=hard`（±3）；豁免前綴 = `RSI_, BB_Position_, BB_Width_, Regime_` **+ `MTF_`**（V3_MTF 擴充：MTF 欄於源 TF 端已正規化，本地 skip）。

| 路徑 | 適用特徵 | 輸出範圍 |
|------|---------|---------|
| **豁免** | `RSI_*` / `BB_Position_*` / `BB_Width_*` / `Regime_*` / `MTF_*` | 各自源尺度（MTF 見 §8） |
| **rolling zscore(100) + clip** | 其餘全部，**含四個新家族** | **[-3, 3]** |

⚠️ 新增語意陷阱（延續 v3 spec 的陷阱 1/2）：

3. **Ehlers / Wavelet_D 被二次正規化**：`Ehlers_*` 與 `Wavelet_D{j}` 在群組內部已除以自身 rolling std（各 100 bar），downstream 再被 zscore(100)。最終語意是「內部標準化值相對其近 100 bar 平均的偏離」，不是原始的標準化距離。
4. **非負能量欄被 z 化**：`Wavelet_D{j}_Energy`、`Band_Power_Ratio`（log 比值）原生非對稱分佈，z 化後為「相對近期水位的偏離」——絕對能量水位資訊被移除（與 v3 的 MS_Range 同型）。

## 輸出欄位總覽

`Date` + `Open/High/Low/Close`（原始價格）+ **106 個特徵**，共 111 欄（2026-07-15 MTF 死欄剔除後；剔除前 108 特徵）。

| 家族 | 欄數 | 定義出處 |
|------|------|---------|
| TechnicalIndicators | 18 | [v3_feature_spec.md §1](v3_feature_spec.md) |
| PriceFeatures | 25 | v3 spec §2 |
| StatisticalFeatures | 6 | v3 spec §3 |
| Interaction | 3 | v3 spec §4 |
| RegimeFeatures | 18 | v3 spec §5 |
| MultiScaleReturns | 5 | v3 spec §6 |
| TimeFeatures | 3 | v3 spec §9 |
| **SignedStructure（V4 新增）** | **8** | 本文件 §4 |
| **Ehlers（V4 新增）** | **3** | §5 |
| **Spectral（V4 新增）** | **1** | §6 |
| **Wavelet（V4 新增）** | **9** | §7 |
| **MTF broadcast** | **7** | §8（2026-07-15 剔除 2 死欄後） |

（v3 spec 的 §7 StatisticalFeaturesHLC3 與 §8 MultiScaleRange 在 V4 **不存在**。）

---

## 4. SignedStructureFeatures（8 欄，OHLC-only）

週期 `signed_structure_periods = [5, 30, 240, 1440]`；全部有號、causal。

| 特徵 | 計算 | 用意 | 輸出範圍 |
|------|------|------|---------|
| `ATRNormReturn_{5,30,240,1440}` | (C_t − C_{t−p}) ÷ (ATR_p·√p + ε)；ATR_p = TrueRange rolling(p).mean（min_periods=p/4） | 波動標準化**有號**動量：p-bar 位移除以 random-walk 尺度的典型 range，跨 regime / 跨 horizon 可比 | zscore；**[-3,3]** |
| `WickAsym` | ((H−max(O,C)) − (min(O,C)−L)) ÷ (H−L)；零振幅 bar → NaN | 單根 K 線攻防不對稱（上影 vs 下影），**保留符號**（既有 Upper/Lower_Shadow 的 rank 化把符號洗掉，此欄補回） | zscore；**[-3,3]**（原生 ~[-1,1]） |
| `WickAsym_{20,50,100}` | WickAsym rolling(w).mean | 平滑版影線不對稱（持續性賣壓/買盤） | zscore；**[-3,3]** |

> `VWDirMom_{p}`（量價同向動量，`sign(Return_1)×Volume_z` rolling mean）為 Volume-gated，本資料源**不輸出**。相關參數 `signed_volume_z_window=240` / `signed_volume_z_clip=5.0` 僅在 OHLCV 源生效。

## 5. EhlersFeatures（3 欄）

因果 IIR 遞迴（`scipy.signal.lfilter`），只用過去樣本、零 look-ahead。參數：`ehlers_ss_period=10`（SuperSmoother 低通）、`ehlers_hp_period=48`（Roofing 高通）、`ehlers_norm_window=100`。

| 特徵 | 計算 | 用意 | 輸出範圍 |
|------|------|------|---------|
| `Ehlers_SS_Dist` | (Close − SuperSmoother₁₀(Close)) ÷ rolling_std(Close,100) | 價格對去噪趨勢線的偏離（趨勢乖離，有號） | zscore；**[-3,3]**（二次正規化，陷阱 3） |
| `Ehlers_SS_Slope` | ΔSuperSmoother₁₀ ÷ rolling_std(Close,100) | 去噪趨勢的方向與斜率 | zscore；**[-3,3]** |
| `Ehlers_Roofing` | SuperSmoother₁₀(HighPass₄₈(Close)) ÷ rolling_std(自身,100) | band-pass 週期帶：濾掉 <10 bar 噪音與 >48 bar 趨勢，孤立可交易 cycle 帶（L-MO05-rev/L-MO06：alpha 集中低頻帶、1MIN 高頻噪音主導） | zscore；**[-3,3]** |

## 6. SpectralFeatures（1 欄，預設）

trailing 256-bar log-return 視窗（`spectral_windows=[256]`）：去均值 → Hann taper → rFFT → 丟 DC bin。頻帶切點 `spectral_low_band=0.10` / `spectral_high_band=0.25`（×Nyquist）。

| 特徵 | 計算 | 用意 | 輸出範圍 |
|------|------|------|---------|
| `Band_Power_Ratio_256` | log(低頻帶功率和(f<0.10) ÷ 高頻帶功率和(f≥0.25)) | 趨勢 vs 噪音的頻譜摘要：高 = 低頻/趨勢主導、低 = 白噪音震盪；與 Hurst 語意近親的 regime 訊號 | zscore；**[-3,3]** |

> **B4 audit**：`Spectral_Entropy_{W}` / `Spectral_Centroid_{W}` / `Dominant_Period_{W}` 已降級**不輸出**（BTC 1MIN 全 horizon×split no-power：max |IC| < 0.01、MI ≈ 0.0006 nats，經 256/1440/10080 視窗掃描確認；`bclass/B4_spectral_demote.md`）。compute() 仍計算四項（共用 FFT，成本低），供 flag `enable_spectral_cycle_drift=True` 加開 `Cycle_Drift_{W}` / `Centroid_Drift_{W}`（= Dominant_Period / Centroid 的 rolling(240) std，週期漂移探針用；**預設關**，不影響既有 cache）。

## 7. WaveletFeatures（9 欄）

causal à-trous（stationary）小波多解析度分解，輸入 log(Close)。母小波 `wavelet_name=db4`（取 `dec_lo` 低通濾波器、單位 DC 增益歸一）、`wavelet_levels=4`。

**洩漏安全**：嚴格 backward taps `A_j[t] = Σ_k h[k]·A_{j−1}[t − k·2^{j−1}]`（係數只依賴 ≤ t 的樣本）；**刻意不用** `pywt.swt`（其對稱中心化濾波器會讀未來樣本）。detail `D_j = A_{j−1} − A_j`，近似 dyadic 頻帶（D1≈2–4 bar、D2≈4–8、D3≈8–16、D4≈16–32 bar 週期）。

| 特徵 | 計算 | 用意 | 輸出範圍 |
|------|------|------|---------|
| `Wavelet_D{1..4}` | D_j ÷ rolling_std(D_j, 100) | 各頻帶的**有號** band-pass 值（該帶當下的方向擺動）；MTF broadcast 的原理性推廣（MTF=粗糙低通，此為直接分帶） | zscore；**[-3,3]**（二次正規化，陷阱 3） |
| `Wavelet_D{1..4}_Energy` | rolling_mean(D_j², 60)（`wavelet_energy_window=60`） | 各頻帶能量 → per-band 波動/regime | zscore；**[-3,3]**（原生 ≥0，陷阱 4） |
| `Wavelet_AppSlope` | Δ(最終 approximation A₄) | 去噪後 log 價格的趨勢斜率——**有號**低頻動量 | zscore；**[-3,3]** |

## 8. MultiTFBroadcastFeatures（7 欄；V3_MTF 起有；2026-07-15 剔除 2 死欄後）

1MIN OHLC `resample(TF)`（first/max/min/last）→ 對每個源 TF 建**子 V3 processor**（`enable_mtf_broadcast=False` 防遞迴、Volume/hour_minute 關）完整跑 V3 pipeline → 取特徵欄 **shift(1)**（bar t 只看最後一根**已完成**高 TF bar）→ ffill 回 1MIN index → fillna(0)。輸出命名 `MTF_{feat}_{TF}`；**本地 normalize skip**（源 TF 端已 zscore / 豁免）。

預設 7 條 specs = Phase 2'(b) MVP 冠軍（`broadcast_mi_D60_valid.tsv`）扣除 2 個確認死欄（見下），可由 `mtf_broadcast_specs` 覆寫為任意 (TF, feature) 對：

| 特徵 | 源 TF | 源特徵語意 | 輸出範圍（實測既有 cache） |
|------|-------|-----------|---------------------------|
| `MTF_Open_Position_vH100_1D` | 1D | 開盤價相對 100 **日** 高點位置 | [-3,3]（源 TF zscore） |
| `MTF_Skew_State_20_1D` | 1D | 20 日報酬偏度 regime | [-3,3] |
| `MTF_MS_Range_1440_1D` | 1D | 1440 **日**（≈4 年）rolling range——超長週期波動水位 | [-3,3]；頭部多年 warmup |
| `MTF_Regime_VolHigh_20_1D` | 1D | 日線高波動 tag | **{0,1}**（`Regime_` 豁免） |
| `MTF_MS_Range_240_12h` | 12h | 240 根 12h（=120 天）range | [-3,3] |
| `MTF_BB_Width_50_12h` | 12h | 12h 布林帶寬/波動水位 | 原生尺度 ≥0（`BB_Width_` 豁免；實測 ~2.7–10.2） |
| `MTF_Skew_HLC3_State_100_6h` | 6h | 6h HLC3 報酬偏度 regime | [-3,3] |

> ⚠️ **歷史死欄（2026-07-15 已自 DEFAULT_SPECS 剔除、不替換）**：原第 2/8 條 specs `MTF_BB_Width_HLC3_20_1D` 與 `MTF_Hurst_100_6h`——B 類 audit 後子 V3 已不再輸出 `BB_Width_HLC3_*`（B5 退役）與 `Hurst_100`（B2 退役，僅內部供 interaction），`feat not in tf_out.columns` 走 fallback 恆填 0.0（於舊 v5 cache 實測全程 std=0）。**以舊 9 條 specs 建置的 cache（v3_mtf / 2026-06-08 vintage v5）仍含這兩恆零欄**，消費前應剔除；2026-07-15 後重建的 cache 不再含。
>
> ⚠️ **頭部長零區**：1D 子 V3 自身 warmup = 100 根**日** bar（≈144k 個 1MIN row），加上源特徵自身視窗（如 vH100 再 +100 日）→ MTF 1D 欄在資料頭部有**遠長於本體 warmup（1440 bar）的 0 值區**（實測 row 100k–200k 段 `MTF_Open_Position_vH100_1D` 仍為 0）。切早期 train 窗時必須意識到這一段是填充值不是訊號。

---

## Warmup 與缺值行為

- warmup = `max(max(window_sizes)=100, max(spectral_windows)=256, max(signed_structure_periods)=1440)` = **1440 bars**，直接裁掉。
- 裁切後殘餘 NaN → `ffill().fillna(0)`。長尾（同 v3 spec）：`Regime_VolHigh` 5000-bar 分位、`Momentum`/`Volatility_Ratio` 252-bar rank、Skew/Kurt 250-bar 分位；**V4 特有**：MTF 1D/12h/6h 欄的源 TF warmup（見 §8 警告）。下游建議棄頭 ≥ 5000 bars；若消費 MTF 1D 欄，建議棄頭 ≥ 150k bars 或逐欄檢查非零起點。
- `enable_prefilter` 預設關；開啟時僅特徵輸入被去噪，成交價與 label 永遠用 raw。

## 現行 cache 狀態

- `Datas/` **目前無 `BTCUSDT_1min_v4.npy`**；需要時以 `tools/process2npy.py`（`processor_version=v4`）建置，輸出 `{SYMBOL}_{FREQ}_v4.npy` + 同名 `.txt` 欄位清單。
- `Datas/BTCUSDT_1min_v3_mtf.npy`（112 特徵）為 **pre-audit vintage**（仍含 7 個已退役 Autocorr 欄），與現行程式碼輸出不一致，勿直接當 V4 的對照基準。
