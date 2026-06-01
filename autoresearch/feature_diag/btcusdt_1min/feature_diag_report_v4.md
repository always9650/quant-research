# V4 DataProcessor — Layer-1 IC/MI Diagnostic Report

_Generated: 2026-06-01 (worktree `worktree/v4-dataprocessor-freq-features`)_

Dataset: `BTCUSDT_1min_raw.npy` (4,044,729 bars, OHLC only — no Volume column).
Splits: Train 1,604,629 / Validation 687,699 / Test 1,752,400 (date split per config).
Horizons: 1 / 5 / 30 / 60 / 240 bar forward log-return. IC = Spearman.

V4 = **V3_MTF backbone**（保留唯一驗證有效的 MTF broadcast 槓桿）
**剪除** HLC3 mirror / StatisticalFeaturesHLC3 / MultiScaleRange（L-MO04 證實共線/no_power）
**新增** 4 個有號 + 頻域特徵家族（皆 causal，已通過 leakage 單元測試）：

| 群組 | 新增特徵 | 設計依據 |
|------|---------|---------|
| SignedStructureFeatures | `ATRNormReturn_{5,30,240,1440}`、`WickAsym`、`WickAsym_{20,50,100}`、（Volume-gated）`VWDirMom_{p}` | v2_vs_v3_comparison §7.3 點名未實作 |
| EhlersFeatures | `Ehlers_SS_Dist`、`Ehlers_SS_Slope`、`Ehlers_Roofing` | 因果 IIR DSP（John Ehlers）|
| SpectralFeatures | `Spectral_Entropy_256`、`Spectral_Centroid_256`、`Dominant_Period_256`、`Band_Power_Ratio_256` | trailing-window rolling FFT |
| WaveletFeatures | `Wavelet_D{1..4}`、`Wavelet_D{1..4}_Energy`、`Wavelet_AppSlope` | causal à-trous 小波 MRA（PyWavelets）|

> **方法說明**：本報告以 targeted probe（`tools/feature_diagnostics/v4_new_family_ic.py`）
> 直接評估 4 個新家族的 IC/MI。標準 `run_all.py` 在 4M bars 因 DataFrame 碎片化 +
> StatisticalFeatures `rolling.apply`（Hurst/Skew/Kurt）而病態緩慢；新家族自給自足（僅需 OHLC）
> 且向量化，故獨立評估。V2/V3 baseline IC 已記錄於 `feature_diag_report_v2/v3.md`，直接對照。
> 特徵以 V4 相同方式正規化（rolling z-score over max(window_sizes) + clip）後再算 IC。

> **缺 Volume**：raw cache 無 Volume 欄 → `VWDirMom_{p}` 與 microstructure 未評估（與 V2/V3 gate 相同處理）。

---

## 1. V4 新家族 — |Test IC| @ h=30（降序）

| feature | group | Train IC | Valid IC | **Test IC** | MI_test | flag |
|---|---|---:|---:|---:|---:|---|
| ATRNormReturn_1440 | SignedStructure | -0.0452 | -0.0302 | **-0.0380** | 0.0032 | strong_test |
| ATRNormReturn_240 | SignedStructure | -0.0543 | -0.0289 | **-0.0343** | 0.0018 | strong_test |
| ATRNormReturn_30 | SignedStructure | -0.0406 | -0.0463 | -0.0238 | 0.0009 | ok |
| Wavelet_D4 | Wavelet | -0.0352 | 0.0105 | -0.0208 | 0.0006 | ok |
| Wavelet_D1 | Wavelet | -0.0427 | -0.0485 | -0.0195 | 0.0008 | ok |
| ATRNormReturn_5 | SignedStructure | -0.0429 | -0.0458 | -0.0187 | 0.0005 | ok |
| Wavelet_D3 | Wavelet | -0.0282 | -0.0056 | -0.0174 | 0.0006 | ok |
| Wavelet_D2 | Wavelet | -0.0234 | -0.0286 | -0.0163 | 0.0005 | ok |
| Ehlers_SS_Slope | Ehlers | -0.0289 | -0.0423 | -0.0150 | 0.0005 | ok |
| Ehlers_SS_Dist | Ehlers | -0.0347 | -0.0366 | -0.0120 | 0.0004 | ok |
| Ehlers_Roofing | Ehlers | -0.0174 | -0.0419 | -0.0111 | 0.0004 | ok |
| Wavelet_AppSlope | Wavelet | -0.0080 | -0.0077 | -0.0082 | 0.0004 | ok |
| Wavelet_D2_Energy | Wavelet | 0.0110 | 0.0041 | 0.0060 | 0.0025 | ok |
| Spectral_Centroid_256 | Spectral | 0.0071 | -0.0023 | -0.0044 | 0.0004 | no_power |
| WickAsym | SignedStructure | -0.0020 | -0.0070 | -0.0043 | 0.0027 | no_power |
| Spectral_Entropy_256 | Spectral | -0.0004 | 0.0092 | -0.0017 | 0.0004 | no_power |
| Dominant_Period_256 | Spectral | -0.0013 | -0.0025 | 0.0040 | 0.0003 | no_power |
| Band_Power_Ratio_256 | Spectral | -0.0031 | 0.0056 | 0.0031 | 0.0004 | no_power |
| Wavelet_D{1,3,4}_Energy | Wavelet | — | — | ≤ 0.0042 | ≤ 0.0037 | no_power |
| WickAsym_{20,50,100} | SignedStructure | — | — | ≤ 0.0023 | ≤ 0.0003 | no_power |

**flag summary @ h=30**：strong_test **2** / ok **11** / no_power **11**（共 24 特徵 × 5 horizon = 120 rows）。

## 2. 對照 baseline（直接可比，同 forward-return IC）

| 特徵 | Test IC @ h=30 | 來源 |
|---|---:|---|
| RSI_100（V2/V3 冠軍）| **-0.0577** | feature_diag_report_v2 |
| MS_Return_1440（既有）| -0.0370 | feature_diag_report_v2 |
| MS_Return_240（既有）| -0.0357 | feature_diag_report_v2 |
| **ATRNormReturn_1440（V4 新冠軍）** | **-0.0380** | 本報告 |
| **ATRNormReturn_240（V4 新）** | **-0.0343** | 本報告 |

→ **V4 最強新特徵 ATRNormReturn_1440（0.0380）≈ 既有 MS_Return_1440（0.0370）**，
且 **< V2 RSI_100（0.0577）**。ATRNormReturn_240 ≈ MS_Return_240。
ATR·√p 標準化**沒有**在既有同週期 MS_Return 之上增加方向訊息——抓的是同一個 p-bar 低頻漂移。

## 3. 核心發現

1. **新家族未突破 1MIN 資訊天花板。** 最強新特徵 |IC| 0.038 < RSI 家族 0.058，且與既有
   MS_Return 同數量級 → 無增量單變量方向訊號。MI_test 全部 ≤ 0.0037。

2. **頻域變換在 1MIN 是弱到 no_power**（含使用者指定的小波 MRA）：
   - Wavelet_D1–D4：|IC| 0.016–0.021（ok 但弱），本質是 band-pass 化的報酬，與 MS_Return 同源。
   - Ehlers SuperSmoother / Roofing：|IC| 0.011–0.015（弱）。
   - Spectral entropy / centroid / period / band-ratio：**全部 no_power**——1MIN 頻譜被噪音主導。

3. **精準延伸 L-MO04 / L-MO05-rev**：不只「過去 OHLC 的無狀態變換」觸頂，**頻域（傅立葉/小波）
   無狀態變換在 1MIN 取樣下同樣觸頂**。關鍵洞察：**低通濾波 1MIN ≠ 在 1D 取樣**——噪音早已
   嵌進 1MIN 序列，事後濾波無法救回。唯一有效的仍是 **MTF broadcast（真正跨 TF 取樣，
   best MI 0.04，L-MO09）**。

4. **「低頻帶 alpha 較多」獲得旁證**：最低頻的新特徵（ATRNormReturn_1440、Wavelet_D4）
   恰是新家族中最強的，符合 L-MO06 的頻段-alpha 分佈；但在 1MIN 取樣下仍被 ~0.04 封頂。

## 4. Layer-1 Gate 判定

`data_research.md` 通過條件：`mean |IC|(test, h=30) ≥ baseline + 0.005`。
V4 新家族最強 0.038 < V2 baseline 0.058 → **未達 gate**。

**Verdict：NoGo（作為 1MIN IC 突破）**。但作為 Layer-1 研究結論有價值：
- ATR-normalized return / wick asymmetry / Ehlers / Spectral / Wavelet 五類，**無一在 1MIN
  提供獨立於既有 MS_Return / RSI 的增量 IC**。
- 證實頻域路徑（傅立葉/小波）受同一取樣率天花板限制。

## 5. 建議下一步

1. **不**將 V4 推入訓練（與 phase3_decision.md 的結構性轉向一致）。
2. 若要驗證頻域的真正價值：**在更高 TF（4H/1D）取樣上計算這些頻域特徵**，而非在 1MIN
   事後濾波——對應 phase3_decision.md 的「結構性轉向更高 TF 取樣」主路徑。
3. 可選的低成本後續：把 ATRNormReturn_1440 / Wavelet_D4 納入 **MTF broadcast 來源**
   （在 1D/6H 上計算再 broadcast 回 1MIN），用 L-MO10 式 joint-GBM 測其是否獨立於現有 9 個
   MTF features——這是唯一可能讓這些低頻變換產生增量的途徑。

## 6. 新增 Lesson 建議（待整合 baseline.md）

> **L-MO12（建議）**：V4 新增「有號 + 頻域」特徵家族（ATR-normalized signed return /
> signed wick asymmetry / Ehlers 因果 DSP / rolling-FFT 頻譜描述子 / causal à-trous 小波 MRA）
> 在 BTCUSDT 1MIN 的 Layer-1 IC 全面 NoGo：最強 ATRNormReturn_1440 |IC_test|=0.038
> ≈ 既有 MS_Return_1440（0.037）、< RSI_100（0.058）；頻域家族弱到 no_power（Spectral 全 no_power，
> Wavelet/Ehlers ≤ 0.021）。**升級 L-MO04**：不只 OHLC 無狀態變換，**頻域（傅立葉/小波）無狀態變換
> 在 1MIN 取樣下同樣觸頂同一 information ceiling**——低通濾波 1MIN ≠ 在 1D 取樣，噪音已嵌入。
> 印證 phase3_decision.md：突破須走「更高 TF 取樣」或在高 TF 上算頻域特徵再 broadcast，
> 而非在 1MIN 事後做頻域變換。Leakage 單元測試確認 4 群組皆 causal。
