# Processors 子模組（`modules/processors/`）

> 文中以反引號標示的路徑一律以 repo 根為基準。總覽見 [`../README.md`](../README.md)。

所有 processor 繼承 `BaseFeatureGroup`，介面為 `compute(df, hp) → df` 及 `get_feature_definitions(hp) → List[str]`。

**V1 ～ V5 並列**：由 `hp.data.processor_version`（`v1` / `v2` / `v3` / `v3_mtf` / `v4` / `v5`）控制；`make_env.py` 與 `tools/process2npy.py` 依此分派。V1 為穩定 baseline（不修改）；V2 為突破特徵表徵瓶頸的實驗版；V3 = V2 全特徵 + HLC3 typical price 平行通道 + MultiScaleRange；V3_MTF = V3 + 多 timeframe broadcast；V4 = V3_MTF 骨幹剪除已證無增量群組（HLC3×2 / MultiScaleRange）+ 有號/頻域四家族（**Layer-1 IC/MI 研究版，不進訓練**）；V5 = 全特徵聯集（V4 家族 + 接回 V3 平行通道 + ResidualFeatures + 選用 Kronos，**kitchen-sink 訓練就緒版**，剪除交給下游序列預檢/RL）。繼承鏈 V5 → V4 → V3_MTF → V3，正規化與確定性欄位排序全部沿用 V3；皆可隨時 rollback 至前一版。

| 檔案                                     | 產生的特徵                                                                                               |
| ---------------------------------------- | -------------------------------------------------------------------------------------------------------- |
| `realtime_dataprocessor.py`              | **V1 主協調者**（穩定 baseline）— 執行所有群組，預先計算 SMA/BBands/Returns/ATR/NATR，新增互動特徵；warmup 為 hard-coded 20 |
| `realtime_dataprocessor_v2.py`           | **V2 主協調者**（實驗版）— 同 V1 + 新增 RegimeFeatures / MultiScaleReturns / MicrostructureFeatures；warmup=`max(window_sizes)`；支援 `percentile_rank` normalize 與 soft/winsorize clip |
| `realtime_dataprocessor_v3.py`           | **V3 主協調者** — V2 全特徵 + HLC3 typical price 平行通道（TechnicalIndicatorsHLC3 / StatisticalFeaturesHLC3）+ MultiScaleRange；由 `enable_hlc3_indicators` / `enable_hlc3_statistical` / `enable_hl_range_returns` 控制 |
| `realtime_dataprocessor_v3_mtf.py`       | **V3_MTF 主協調者** — V3 + MultiTFBroadcastFeatures（永遠 append 在最後）；`MTF_` 前綴欄位於源 TF 端已正規化，本地 normalize 階段 skip |
| `realtime_dataprocessor_v4.py`           | **V4 主協調者**（Layer-1 IC/MI 研究版，不進訓練）— 繼承 V3_MTF，重建 feature_groups：保留 V2 strong-test core（Technical/Price/Statistical/Time + Regime + MultiScaleReturns），**剪除** TechnicalIndicatorsHLC3 / StatisticalFeaturesHLC3（與 Close 版共線，IC 差 <0.001）與 MultiScaleRange（無向量→全 no_power），**新增**四個有號/頻域家族（SignedStructure / Ehlers / Spectral / Wavelet），MTF broadcast 保留在最後；warmup=`max(window_sizes, max(spectral_windows), max(signed_structure_periods))`（預設 1440） |
| `realtime_dataprocessor_v5.py`           | **V5 主協調者**（全特徵聯集、訓練就緒版）— 繼承 V4，把 V4 剪掉的三個 V3 群組**接回**，構成真正全聯集：V2 core + Regime/MSReturns + HLC3×2/MSRange + Signed/Ehlers/Spectral/Wavelet + **ResidualFeatures**（V5 新增 vol 幅度通道）+ KronosFeatures（預設關，需外部 npy）+ MTF broadcast（最後）+ Volume-gated 群組；不以 IC/MI 剪除，判斷交給下游序列聯合預檢與 RL；warmup 另納入 `max(multi_scale_return_periods)` 與 `max(residual_windows)`（預設 1440）；BTC 1MIN OHLC-only 預設 **139 特徵**（2026-07-15 MTF 死欄剔除後；規格見 `autoresearch/feature_diag/btcusdt_1min/v5_feature_spec.md`） |
| `base_processor.py`                      | 抽象基類 `BaseFeatureGroup`、`DataProcessorBase`                                                         |
| `core/price_features.py`                 | Returns、Return_N、MA_Distance、HL_Gap、OC_Gap、影線、實體、位置特徵                                    |
| `core/technical_indicators.py`           | BB_Width、BB_Position、RSI、RSI_Momentum、Momentum、Volatility_Ratio、市場狀態特徵                      |
| `core/statistical_features.py`           | Skew_State、Kurt_State、Autocorr_State、Autocorr_20_Stability、Hurst_100                                |
| `core/volume_features.py`                | Volatility、Volume_Change、VWAP_Distance、Volume_Position（僅在有 Volume 欄位時啟用）                   |
| `core/time_features.py`                  | weekday、hour、minute（由 `enable_hour_minute_features` 控制）                                           |
| `core/regime_features.py`                | **V2 新增** — Regime_Trend_{w}、Regime_VolHigh_{w}、Regime_Quadrant_{w}（per window 4 象限），由 `enable_regime_features` 控制；亦被 Layer 1 診斷工具重用 |
| `core/multi_scale_returns.py`            | **V2 新增** — MS_Return_{p}（有號 log return），週期由 `multi_scale_return_periods` 設定，預設 [1,5,30,240,1440] |
| `core/microstructure_features.py`        | **V2 新增** — Volume_Burst_Z_{w}、OFI_Proxy_{5,30}、Kyle_Lambda_{w}、VolMomentum_5_30（需 Volume 欄位） |
| `core/multi_scale_range.py`              | **V3 新增** — HL range / body ratio 多尺度通道，補 Close-only 局限，由 `enable_hl_range_returns` 控制 |
| `core/technical_indicators_hlc3.py`      | **V3 新增** — HLC3 typical price 版 BB_Width / BB_Position / RSI / Momentum，由 `enable_hlc3_indicators` 控制 |
| `core/statistical_features_hlc3.py`      | **V3 新增** — HLC3 報酬版 Skew / Kurt / Autocorr 狀態特徵，由 `enable_hlc3_statistical` 控制 |
| `core/multi_tf_broadcast.py`             | **V3_MTF 新增** — `MTF_{feat}_{TF}`：1MIN 重採樣至高 TF 計算 V3 特徵、`shift(1)` 保證只看最後一根已完成高 TF bar（防洩漏）、ffill 回 1MIN；預設 7 條 specs（Phase 2'(b) MVP 冠軍扣除 2 確認死欄，2026-07-15：1D×4、12h×2、6h×1），可由 `mtf_broadcast_specs` 覆寫任意 (TF, feature) 對 |
| `core/signed_structure_features.py`      | **V4 新增** — ATRNormReturn_{p}（ATR·√p 標準化有號動量）、WickAsym / WickAsym_{w}（有號影線不對稱，保留 Upper/Lower_Shadow rank 化丟失的符號）、VWDirMom_{p}（量價同向動量，需 Volume）；週期由 `signed_structure_periods` 控制 |
| `core/ehlers_features.py`                | **V4 新增** — Ehlers_SS_Dist / Ehlers_SS_Slope / Ehlers_Roofing（因果 IIR SuperSmoother 與 Roofing band-pass，`scipy.signal.lfilter`，零 look-ahead） |
| `core/spectral_features.py`              | **V4 新增** — Band_Power_Ratio_{W}（trailing-window rolling FFT，log 低頻/高頻能量比）；Entropy/Centroid/Dominant_Period 經 B4 audit no-power 降級**不輸出**（compute 仍算，供 `enable_spectral_cycle_drift` 加開 Cycle_Drift_{W} / Centroid_Drift_{W}，預設關） |
| `core/wavelet_features.py`               | **V4 新增** — Wavelet_D{j} / Wavelet_D{j}_Energy / Wavelet_AppSlope（causal à-trous 小波多解析度分解；**嚴格 backward taps**，刻意不用會讀未來樣本的 `pywt.swt`） |
| `core/residual_features.py`              | **V5 新增** — Resid_{f}_Abs / Resid_{f}_Std_{w} / Trailing_RV_{w}（causal prefilter 殘差能量，**vol 幅度通道**；方向 IC no_power 屬正常、用途=vol-aware sizing，且 vol 面被 Trailing_RV 支配——見 residual_vol_ic closure），由 `enable_residual_features` 控制 |
| `core/kronos_features.py`                | **V5 選用** — Kronos_h240（Kronos-mini@1hour 預測 240-bar log return，`floor("1h")` 對齊最後已完成小時 bar 防洩漏）；預設關，需先以 `process2npy_kronos.py` 產生外部 npy |
| `core/prefilter.py`                      | `apply_causal_filter()` — 12 種因果去噪 filter（sma/ema/zlema/kama/butter/supersmoother/median/kalman/hp/wavelet/fft）；由 `enable_prefilter` 於特徵計算前作用於 Close/OHLC（V3+ `_maybe_prefilter`，預設關）；亦被 ResidualFeatures 複用同一數學 |
| `core/window_size_processor.py`          | **已棄用**的舊版視窗型 processor                                                                         |

## V2 / V3 新增 DataConfig 欄位

| 欄位 | 預設 | 說明 |
|------|------|------|
| `processor_version` | `v1` | 切換 v1 / v2 / v3 processor |
| `normalize_method` | `zscore` | V2+ 額外支援 `percentile_rank`（長視窗 rolling rank，跨 regime 穩定） |
| `clip_strategy` | `hard` | V2+ 限定：`hard`（V1 等價）/ `soft`（`3*tanh(x/3)` 保留排序）/ `winsorize`（±2.5）/ `none` |
| `long_window_rank` | 5000 | `percentile_rank` 用的長視窗 bar 數 |
| `enable_regime_features` | True | V2+ 是否啟用 regime tag features |
| `enable_multi_scale_returns` | True | V2+ 是否啟用 multi-scale return features |
| `enable_microstructure_features` | True | V2+ 是否啟用 microstructure features（需 Volume） |
| `multi_scale_return_periods` | `[1,5,30,240,1440]` | V2+ multi-scale return 週期列表 |
| `regime_atr_high_quantile` | 0.66 | V2+ regime split 的 ATR percentile 門檻 |
| `enable_hlc3_indicators` | True | **V3** — 是否啟用 HLC3 typical price 版 BB/RSI 指標 |
| `enable_hlc3_statistical` | True | **V3** — 是否啟用 HLC3 報酬版 Skew/Kurt/Autocorr 統計特徵 |
| `enable_hl_range_returns` | True | **V3** — 是否啟用 MultiScaleRange（HL range / body ratio）通道 |

## V3_MTF / V4 / V5 新增 DataConfig 欄位

| 欄位 | 預設 | 說明 |
|------|------|------|
| `enable_mtf_broadcast` | True | **V3_MTF+** — 是否啟用多 timeframe broadcast（v3_mtf / v4 / v5 生效） |
| `mtf_broadcast_specs` | 9 條冠軍 specs | **V3_MTF+** — (source_TF, feature) 對列表；輸出 `MTF_{feat}_{TF}`，可任意覆寫 |
| `enable_prefilter` | False | **V3+** — 特徵計算前對價格序列因果去噪；成交價與 label 永遠用 raw |
| `prefilter_method` / `prefilter_window` / `prefilter_param` / `prefilter_cols` | `ema` / 20 / 0.0 / `close` | prefilter 的 filter 種類、主整數參數、次要浮點參數、作用欄位（`close` 或 `ohlc`） |
| `enable_signed_structure` | True | **V4+** — 是否啟用 SignedStructureFeatures |
| `signed_structure_periods` | `[5,30,240,1440]` | **V4+** — ATRNormReturn / VWDirMom 的週期列表；為 warmup 主導項之一 |
| `signed_volume_z_window` / `signed_volume_z_clip` | 240 / 5.0 | **V4+** — VWDirMom 的 Volume Z-score 視窗與 clip（僅 Volume 存在時生效） |
| `enable_ehlers_features` | True | **V4+** — 是否啟用 EhlersFeatures |
| `ehlers_ss_period` / `ehlers_hp_period` / `ehlers_norm_window` | 10 / 48 / 100 | **V4+** — SuperSmoother 低通週期 / Roofing 高通週期 / 正規化 rolling-std 視窗 |
| `enable_spectral_features` | True | **V4+** — 是否啟用 SpectralFeatures（rolling FFT） |
| `spectral_windows` | `[256]` | **V4+** — trailing FFT 視窗列表；多尺度探針可設 `[256,1440,10080]` |
| `spectral_low_band` / `spectral_high_band` | 0.10 / 0.25 | **V4+** — Band_Power_Ratio 的低/高頻帶切點（×Nyquist） |
| `enable_spectral_cycle_drift` / `spectral_drift_window` | False / 240 | **V4+** — 加開 Cycle_Drift / Centroid_Drift（flag-gated，不影響既有 cache） |
| `enable_wavelet_features` | True | **V4+** — 是否啟用 WaveletFeatures（causal à-trous，需 PyWavelets） |
| `wavelet_name` / `wavelet_levels` / `wavelet_energy_window` / `wavelet_norm_window` | `db4` / 4 / 60 / 100 | **V4+** — 母小波 / 分解層數 J / detail 能量視窗 / signed detail 正規化視窗 |
| `enable_residual_features` | True | **V5** — 是否啟用 ResidualFeatures（vol 幅度通道；False 時 v5 行為與接線前一致，消融用） |
| `residual_filters` | `[ema60,kalman,hp,butter,supersmoother]` | **V5** — causal filter label 列表（數學複用 `residual_vol_ic.py`） |
| `residual_windows` | `[30,240]` | **V5** — 殘差 rolling std 與 Trailing_RV 視窗；納入 warmup |
| `enable_kronos_features` | False | **V5 選用** — Kronos forecast-as-feature（需外部 npy） |
| `kronos_npy_path` | `Datas/BTCUSDT_kronos_1h240.npy` | Kronos 預測 npy 路徑（`tools/process2npy_kronos.py` 產生） |
| `normalize_skip_prefixes` | `RSI_,BB_Position_,BB_Width_,Regime_` | **V3+**（flag-gated）— 正規化豁免前綴；V3_MTF+ 自動再加 `MTF_` |
| `diag_skip_tail_fill` | False | **V3+**（診斷專用）— True 時尾端不做 ffill/fillna，保留 NaN 缺口供離線工具複現 |

> **V4/V5 定位差異**：V4 是「剪枝 + 新家族」的 Layer-1 IC/MI 研究版（減少 obs 稀釋、突顯新訊號家族的邊際貢獻），**不進訓練**；V5 是「全聯集」訓練就緒版（不做先驗剪除，交給序列聯合預檢 / RL / drop_column 消融決定）。兩者共用 V3 的正規化、排序與 generic fallback 邏輯。

## 輸出契約（V1／V2／V3，單元測試鎖住）

以下兩節由 `tests/test_processors.py` 以合成 OHLC 鎖住（不讀 `Datas/`）；改動 processor 時先確認不違反。

### §P1 輸出形狀

- `process(df)` 丟掉前 `warmup_period` 列（V1 固定 20；V2／V3 = `max(window_sizes)`），輸出列數 = 輸入列數 − `warmup_period`
- 輸出欄 = 原始價格欄（`Date`／`Open`／`High`／`Low`／`Close`）＋ `num_columns` 個特徵欄，特徵欄名不重複；
  無 Volume 欄時 `num_columns` 與實際特徵欄數一致（V1 有 Volume 時不一致，見上方 V1 的已知限制）
- 輸出不含 NaN 或 inf
- 同一輸入跑兩次，輸出逐位相同

### §P2 無未來資料（look-ahead）

- 第 t 列的特徵只能用到第 t 列（含）以前的價格：把輸入截斷在第 k 列後再處理，前面共同日期的每一列、每一欄都與用完整資料處理的結果相同
- 等價檢查：只改第 k 列以後的價格，第 k 列以前的輸出不變
