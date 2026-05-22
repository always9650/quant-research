# V2 vs V3 Feature Diagnostics — Layer 1 Comparison

_Generated: 2026-05-20_

Dataset: `BTCUSDT_1min_OHLCV.npy` (4,044,729 bars)
Config: `configs/btcusdt_1min.yaml` + `--data.enable_data_volume true`
Horizons: 1 / 5 / 30 / 60 / 240 bar 未來 log return
Source reports: `feature_diag_report_v2.md`, `feature_diag_report_v3.md`

V3 在 V2 基礎上**新增** 29 個 OHL-augmented 特徵（保留 V2 全數 Close-only 特徵）：

| 群組 | 新增特徵 |
|------|---------|
| TechnicalIndicatorsHLC3 | `BB_Width_HLC3_{20,50,100}`、`BB_Position_HLC3_{20,50,100}`、`RSI_HLC3_{20,50,100}`、`Momentum_HLC3` |
| StatisticalFeaturesHLC3 | `Skew_HLC3_State_{20,50,100}`、`Kurt_HLC3_State_{20,50,100}`、`Autocorr_HLC3_State_{20,50,100}` |
| MultiScaleRange | `MS_Range_{1,5,30,240,1440}`、`MS_BodyRatio_{1,5,30,240,1440}` |

---

## 1. Flag 分布總覽（per feature × horizon row）

| flag | V2 (455 rows / 91 feat) | V3 (600 rows / 120 feat) | 增量 |
|------|------:|------:|------:|
| ok | 213 | 281 | +68 |
| strong_test | 61 | 91 | +30 |
| no_power | 174 | 220 | +46 |
| regime_flipped | 7 | 8 | +1 |

新增特徵 29 × 5 horizon = 145 rows，其中 strong=+30 / ok=+68 / no_power=+46 / flipped=+1。**約 31.7% (46/145) 新特徵被判為 no_power**，與 V2 整體 no_power 比例 38.2% (174/455) 相當，未顯著改善。

## 2. Top 20 by |Test IC| at h=30 — 新增特徵是否擠進前段？

V2 Top 20 全部由 RSI/Regime_Trend/Regime_Quadrant/MS_Return/BB_Position/OFI_Proxy/Momentum 主導。

V3 新增進 Top 20 的 OHL-augmented 特徵：

| 特徵 | Train IC | Valid IC | Test IC | 對應 V2 同名 Close 版 IC |
|------|--------:|--------:|--------:|--------|
| RSI_HLC3_100 | -0.0786 | -0.0376 | **-0.0577** | RSI_100 = -0.0577（**完全相同**）|
| RSI_HLC3_50 | -0.0778 | -0.0439 | **-0.0516** | RSI_50 = -0.0513（差距 0.0003）|
| RSI_HLC3_20 | -0.0719 | -0.0587 | **-0.0433** | RSI_20 = -0.0431（差距 0.0002）|
| MS_BodyRatio_1440 | -0.0456 | -0.0313 | **-0.0369** | MS_Return_1440 = -0.0370（**幾乎相同**）|
| MS_BodyRatio_240 | -0.0547 | -0.0310 | **-0.0350** | MS_Return_240 = -0.0357 |
| MS_BodyRatio_30 | -0.0476 | -0.0466 | **-0.0270** | MS_Return_30 = -0.0258 |
| BB_Position_HLC3_100 | -0.0382 | -0.0414 | **-0.0262** | BB_Position_100 = -0.0262（**完全相同**）|

**HLC3 vs Close 的 IC 差異普遍 < 0.001 — 訊號高度共線。** 對 RL policy 輸入而言，這 9 個 HLC3 mirror 特徵帶來的邊際資訊量約等於 0，但會擴大 obs space → 增加 Transformer 注意力分配壓力。

`Momentum_HLC3` (-0.0114 Train) 也與 `Momentum` (-0.0322 Train) 同數量級，沒有「OHL 帶來新動能訊號」的證據。

## 3. MultiScaleRange (MS_Range_* / MS_BodyRatio_*) 拆解

- **MS_Range_{1,5,30,240,1440}**：5 個全部 no_power（|IC| < 0.005 in all splits）。
  原因：`log(rolling_max(H) / rolling_min(L))` 是**無向量**（≥ 0），無法預測有向報酬。
  另 `MS_Range_240` 有 7.51% clip_ratio，唯一 clip_loss flag。
- **MS_BodyRatio_{30,240,1440}**：IC 與 `MS_Return_{same p}` 幾乎一致（差距 0.001~0.012）。
  原因：分子相同（`Close_t - Close_{t-p}`），分母從 `Close_{t-p}` 換成 H-L range — 對排序相關性影響微小。
- **MS_BodyRatio_{1, 5}**：no_power（短週期 body 比 range 小，雜訊主導）。

## 4. HLC3 StatisticalFeatures 全部 no_power

`Skew_HLC3_State_*` / `Kurt_HLC3_State_*` / `Autocorr_HLC3_State_*` 全部 9 個皆進入 no_power 列表，與 V2 的 Close 版 Skew/Kurt/Autocorr_State 同樣無預測力。**用 HLC3 報酬序列取代 Close pct_change 對統計特徵無幫助。**

## 5. Regime-split 穩定性

| 指標 | V2 | V3 |
|------|---:|---:|
| regime_unstable（跨象限變號）| 35 | 43 |
| no_power（所有象限 \|IC\|<0.005）| 4 | 5 |

V3 多出的 8 個 unstable 全部來自新增的 HLC3 mirror：`BB_Position_HLC3_100/20/50`、`BB_Width_HLC3_100/20/50`、`MS_Range_240/1440`、`Autocorr_HLC3_State_{20,50}`。沒有任何新增特徵展現比 V2 對應特徵更佳的 regime 穩定性。

## 6. Info Loss

| flag | V2 | V3 |
|------|---:|---:|
| ok | ~92 | 119 |
| clip_loss | 0 | 1（MS_Range_240, 7.51%）|

幾乎所有特徵在 zscore + hard clip(±3) 下都 ok。V3 多出的 1 個 clip_loss 來自 MS_Range，可在 V3 改用 `soft` / `winsorize` clip 策略修正。

## 7. 結論與建議

**核心發現**：新增 29 個 OHL-augmented 特徵中，**約 70% 與 V2 既有 Close-only 特徵共線或無預測力**，邊際資訊增益 ≈ 0。

| 類別 | n | 結論 |
|------|--:|------|
| HLC3 BB/RSI/Momentum (9) | 9 | IC 與 Close 版差異 < 0.001 → 高度共線 |
| HLC3 Skew/Kurt/Autocorr (9) | 9 | 全部 no_power |
| MS_Range_* (5) | 5 | 全部 no_power（無向量無法預測方向）|
| MS_BodyRatio_* (5) | 5 | 3 個 marginal 但與 MS_Return 共線；2 個 no_power |
| Momentum_HLC3 (1) | 1 | 與 Momentum 共線 |

**建議**：

1. **不推薦** 直接以 V3 替換 V2 進入 PPO 訓練 — obs_space 擴大 32% 但訊號未變強，會稀釋注意力。
2. 若仍要實驗 OHL 通道，建議走「**精選子集 + drop V2 對應**」：
   - 留：`MS_BodyRatio_{30,240,1440}`（取代 MS_Return 同 p）
   - 留：`BB_Position_HLC3_20`（regime-split 看略優於 BB_Position_20，但邊際）
   - 移除：所有 HLC3 mirror RSI/BB_Width、所有 HLC3 Statistical、所有 MS_Range
3. **更值得探索的方向**（不在本次 V3 範疇）：
   - **Range-normalized return**：`(Close_t - Close_{t-p}) / ATR_p` — 用波動度標準化方向訊號
   - **Wick asymmetry**：`(High_t - max(Open,Close)) - (min(Open,Close) - Low_t)`，捕捉 intrabar 攻防失衡（單根 K 線層級，非 multi-scale）
   - **Volume-weighted price action**：例如 OFI/VWAP 距離已存在，可再加 `Volume × |Return|` 類動量
4. 若要進入 Phase B 訓練 V3 baseline，建議**先以「精選子集」變體建立 V3a，與 V2 在固定 PPO 超參下 A/B 對比 Sharpe / EV / Sortino** — 不要直接用本次的全量 V3。
