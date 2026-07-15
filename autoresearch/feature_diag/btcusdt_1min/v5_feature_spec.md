# DataProcessor V5 特徵規格 — BTCUSDT 1MIN（OHLC-only，無 Volume）

> 產生器：`modules/processors/realtime_dataprocessor_v5.py`（`RealTimeDataProcessorV5`，繼承 V4 → V3_MTF → V3）
> 資料源：`Datas/BTCUSDT_1min_raw.npy`（Date/OHLC，**無 Volume** → Volume-gated 群組不啟用）
> 撰寫日期：2026-07-15；對應現行程式碼。**定位 = 全特徵聯集（kitchen-sink）訓練就緒版**：不以 IC/MI 做先驗剪除，把「哪些訊號可用」的判斷交給下游序列聯合預檢 / RL / drop_column 消融
> 姊妹文件：[v3_feature_spec.md](v3_feature_spec.md)｜[v4_feature_spec.md](v4_feature_spec.md)（本文件只詳寫 V5 獨有部分，其餘逐欄定義以該兩份為準）

## 組成 = V3 全集 ∪ V4 新家族 ∪ V5 補洞

| 來源 | 內容 | 欄數 |
|------|------|------|
| V3 全集（含 V4 剪掉、V5 **接回**的三群） | Technical 18 + Price 25 + Statistical 6 + Interaction 3 + Regime 18 + MSReturns 5 + Time 3 + **StatisticalFeaturesHLC3 6 + MultiScaleRange 10** | 94（[v3 spec](v3_feature_spec.md) 全部 9 節） |
| V4 新家族 | SignedStructure 8 + Ehlers 3 + Spectral 1 + Wavelet 9 + MTF broadcast **7**（2026-07-15 剔除 2 死欄後） | **28**（[v4 spec](v4_feature_spec.md) §4–§8） |
| **V5 新增** | ResidualFeatures（vol 幅度通道） | **17**（本文件 §R） |
| V5 選用 | KronosFeatures（`enable_kronos_features`，**預設關**） | (+1)（§K） |

**輸出欄位總覽**：`Date` + `Open/High/Low/Close`（原始價格）+ **139 個特徵**，共 144 欄（Kronos 開啟時 +1）。

每個家族獨立 flag-gated（`enable_hlc3_indicators` / `enable_hlc3_statistical` / `enable_hl_range_returns` / `enable_signed_structure` / `enable_ehlers_features` / `enable_spectral_features` / `enable_wavelet_features` / `enable_residual_features` / `enable_mtf_broadcast` / `enable_kronos_features`）→ 天生支援遮欄式精確 A/B 消融（v5_bigwindow gate_004 的 residual ablation 即此機制）。

## Pipeline 順序

```
raw OHLC
  → _maybe_prefilter                (預設關)
  → _precompute_shared_indicators   (V3 版：含 HLC3 SMA/BB 平行欄，V5 的 HLC3 群組會消費)
  → 各 feature group compute()      (TechnicalIndicators → PriceFeatures → StatisticalFeatures
                                     → TimeFeatures → Regime → MSReturns
                                     → TechnicalIndicatorsHLC3(B5 後輸出空) → StatisticalFeaturesHLC3
                                     → MultiScaleRange → SignedStructure → Ehlers → Spectral
                                     → Wavelet → Residual → [Kronos] → MTF(最後))
  → interaction → _normalize_features (zscore(100) + hard ±3；skip 前綴同 V4 含 MTF_)
  → 裁掉 warmup 前 1440 bars → ffill().fillna(0)
```

欄位排序：V3 確定性排序（Tech → Price → Stat → Interaction → Regime → MSReturns → HLC3 Stat → MSRange → Time），之後 generic fallback 依 append 順序：Signed → Ehlers → Spectral → Wavelet → **Residual → [Kronos]** → MTF。

warmup = max(window_sizes 100, spectral 256, signed 1440, multi_scale_return_periods 1440, residual_windows 240) = **1440 bars**。

## 正規化

同 V4：zscore(100) + hard clip ±3；豁免前綴 `RSI_, BB_Position_, BB_Width_, Regime_, MTF_`。**Residual 全家族與 Kronos 都走 zscore 路徑**。v3 spec 陷阱 1/2 與 v4 spec 陷阱 3/4 全部適用；新增：

5. **Resid/Trailing_RV 的水位資訊被 z 化移除**：原生為非負波動幅度（有絕對水位語意），zscore(100) 後變成「波動相對近 100 分鐘水位的偏離」。若下游要做 vol-targeting / sizing，**應從 raw 重算 Trailing_RV，不要消費此處的 z 化版本**。
6. **Kronos_h240 是階梯函數**（每小時更新一次、小時內恆定），被 zscore(100 分鐘) 後主要放大「換小時瞬間的跳變」，語意類似 v3 陷阱 2 的時間特徵失真。

---

## §R. ResidualFeatures（17 欄，V5 新增）

殘差能量家族 = **vol 幅度通道**，補 V4 只有「殘差方向」（Ehlers_SS_Dist、Wavelet detail）的缺口。數學**逐式複用**離線探針 `tools/feature_diagnostics/residual_vol_ic.py`（`apply_causal_filter` + 同一 FILTERS 表 + 同一 rolling 公式），確保 processor 輸出與離線 IC 結果一致。全部 causal。

`residual_filters = [ema60, kalman, hp, butter, supersmoother]`（filter 內部參數：ema span60 / kalman(20, Q=0.01) / hp(λ=1600) / butter(cutoff 0.05) / supersmoother(20)）；`residual_windows = [30, 240]`；resid = Close − causal_filter(Close)。

| 特徵 | 計算 | 用意 | 輸出範圍 |
|------|------|------|---------|
| `Resid_{f}_Abs` ×5 | \|resid\| 瞬時幅度 | 當下偏離去噪線的能量 | zscore；**[-3,3]**（原生 ≥0，陷阱 5） |
| `Resid_{f}_Std_{30,240}` ×10 | resid rolling(w).std（min_periods=w/4） | 殘差能量的短/長窗水位 → vol regime | zscore；**[-3,3]** |
| `Trailing_RV_{30,240}` ×2 | √(Σ r₁² over w)，r₁=log return | trailing realized vol——**最強最便宜的 vol 錨** | zscore；**[-3,3]** |

> ⚠️ **研究 caveat（residual_vol_ic closure + v5_bigwindow gate_004，避免誤用）**：
> 1. 殘差能量是「**波動**」訊號（realized-vol Spearman IC 0.6–0.8），對「**方向**」是死的（IC≈0.01）——這些欄在方向 IC 上 no_power 屬**正常**，不是 bug；gate_004 的 A/B ablation 已證對方向 probe（GBDT 與 tinyTF 序列模型皆然）零增量。
> 2. 它**不優於**最樸素的 `Trailing_RV`（vol IC 0.798 > 殘差最佳 0.696）——filter 那一步零加值；保留殘差版僅為全聯集母體完整性。
> 3. **用途定位 = vol-aware position sizing**；正式 sizing 首選 Trailing_RV（且用 raw 版，見陷阱 5）。
> 4. 刻意**不產生** `Resid_{f}_Mom`（有號 rolling mean）——已證對方向/波動皆零增量。
> 5. `enable_residual_features=False` 時 v5 輸出與接線前完全一致（消融用）。

## §K. KronosFeatures（1 欄，選用；預設關）

| 特徵 | 計算 | 用意 | 輸出範圍 |
|------|------|------|---------|
| `Kronos_h240` | 讀外部 npy（`kronos_npy_path`，由 `tools/process2npy_kronos.py` 產生）的 Kronos-mini@1hour 預測 240-bar log return；每個 1MIN bar 以 `floor("1h")` 對齊**最後已完成**小時 bar（防洩漏），小時內恆定 | 預訓練 TS 模型 forecast-as-feature | zscore；**[-3,3]**（陷阱 6） |

> ⚠️ kronos_embed campaign 結案：Kronos forecast/embedding 兩路皆 NoGo（real Δ 落 null 內）；此欄保留為母體完整性與未來重測掛點，**預設關**、無 npy 時填 NaN→0。

## MTF broadcast（沿用 v4 spec §8；死欄已於 2026-07-15 剔除）

原 9 條 DEFAULT_SPECS 中 `MTF_BB_Width_HLC3_20_1D` 與 `MTF_Hurst_100_6h` 為確認死欄（audit 退役源特徵後 specs 過期，fallback 恆 0），已於 2026-07-15 自 `multi_tf_broadcast.py` DEFAULT_SPECS **剔除（不替換）** → 現行 **7 條有效 specs**。以舊 DEFAULT_SPECS 建置的 cache 仍含該兩恆零欄，消費前需剔除。MTF 1D 欄另有 ~100+ 天的頭部零值區（源 TF warmup），細節見 [v4_feature_spec.md §8](v4_feature_spec.md)。

## Warmup 與缺值行為

- 前 **1440 bars** 裁掉；殘餘 NaN → `ffill().fillna(0)`。
- 長尾同 v3/v4 spec（`Regime_VolHigh` 5000-bar、rank 類 252/250-bar、**MTF 1D 欄 ~150k rows**）。下游棄頭建議 ≥ 5000 bars（gbdt 系列 campaign 慣例 HEAD_DROP=5000）；消費 MTF 1D 欄需另行檢查非零起點。

## Cache vintage 對照（重要）

| 事項 | 舊 vintage（2026-06-08 建） | 現行程式碼重建（2026-07-15 後） |
|------|-----------------|---------------|
| 特徵數 | 124 | **139** |
| Residual 17 欄 | ✗ 無（接線前） | ✓ 有 |
| MTF specs | 9 條（含 2 恆零死欄） | **7 條**（死欄已剔除不替換） |

> 另：v5_bigwindow campaign 報告中的「v5 母體 151 欄」為該 campaign 的變體建置（residual ON + 其他組態差異），與本規格的預設 139 不同；引用數字時需對清楚 vintage。gbdt_3class_v5 campaign（2026-07-15）起 `Datas/BTCUSDT_1min_v5.npy` 為 139 特徵新 vintage。
