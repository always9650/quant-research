# B 類 IC/MI 研究 — B4：Spectral entropy/centroid/dominant 降級（v4 專屬）

> Config: `btcusdt_1min` ｜ processor_version: **`v4`** ｜ 2026-06-06
> Branch: `feat/bclass-ic-mi-features`
> PRE: `ic_full_v4_pre.csv`(111 特徵) ｜ POST: `ic_full_v4_b4.csv`

## 結論（一句話）

**v4 spectral 四項在所有 horizon×split 的 |IC| 皆 < 0.02 且 MI ≈ 0（~0.0006 nats），跨窗 256/1440/10080 一致。依 audit 與用戶拍板：降級（移出輸出）最弱三項 `Spectral_Entropy` / `Spectral_Centroid` / `Dominant_Period`，保留最強且可解釋的 `Band_Power_Ratio`（趨勢vs噪音）。**

## 量測（v4, Test split, window 256）

| 特徵 | max \|IC\|（任何位置） | max MI (Test) |
|---|---|---|
| Spectral_Entropy_256 | 0.0094 @Valid h60 | 0.0006 |
| Spectral_Centroid_256 | 0.0083 @Test h60 | 0.0007 |
| Dominant_Period_256 | 0.0059 @Valid h60 | 0.0007 |
| **Band_Power_Ratio_256（保留）** | **0.0117** @Valid h60 | 0.0008 |

## 兩項補充證據（用戶 2026-06-06 要求）

**Q1 不同 TF/窗**（[v4_window_sweep_ic.tsv](../v4_window_sweep_ic.tsv) + [multi_scale_cycle_ic_mi.tsv](../multi_scale_cycle_ic_mi.tsv)）：
- 窗 256 / 1440 / 10080 皆測過。最強為週級窗 `Spectral_Centroid_10080` h240 |IC|=0.0162（全 spectral 最高）——**仍 < 0.02**。
- 本次 256 結果與過去**完全吻合**（Band_Power_Ratio_256 h60 過去 0.0103 vs 本次 0.0102；Centroid_256 h60 過去 -0.0084 vs 本次 -0.0083）→ 量測可信。

**Q2 MI（非線性）**：
- 四項 MI_test 全 ≈ 0（0.0006~0.0008 nats）→ IC 的 no-power 被 MI **證實**，非 IC 漏掉的非線性訊號。
- Band_Power_Ratio 的 IC 邊際優勢（0.011 vs 0.008）**未被 MI 背書**（0.0008 vs 0.0006）。
- 保留 band_ratio 的理由改為：audit 原意 + IC 最強 + 跨 split 同號（Test+Valid h60 皆 +0.01）+ 可解釋（低/高頻功率比）+ 單欄成本低。

## 落地

- [spectral_features.py](../../../../modules/processors/core/spectral_features.py) `get_feature_definitions()`：移除 `Spectral_Entropy_{w}` / `Spectral_Centroid_{w}` / `Dominant_Period_{w}`，保留 `Band_Power_Ratio_{w}`（+ drift 若啟用）。
- `compute()` **不動**：FFT 為共用成本，四描述子皆便宜，保留以維持 `enable_spectral_cycle_drift` 選項（Cycle_Drift/Centroid_Drift 依賴 dom_period/centroid）。
- v4 num_columns 111→108（移 3）。SpectralFeatures 為 **v4 專屬**（v2/v3 不含）→ 不影響本 campaign 主體 v2。

## 驗證

v4 POST `ic_full_v4_b4.csv`：僅 3 項移除，Band_Power_Ratio 與其餘特徵 IC 不變。

## 後續

剩版本專屬待辦：v3 HLC3-autocorr（B1 平行）、B5（HLC3 共線，v3）、B9（資料缺口/embargo，與 W1 連動）。
