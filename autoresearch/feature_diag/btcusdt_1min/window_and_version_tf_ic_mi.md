# 頻域視窗掃描 × Processor 版本跨 TF IC/MI — Layer 1

_Generated: 2026-06-03_

Dataset: `BTCUSDT_1min_raw.npy`（4,044,729 bars，force_raw）
Splits（hardcode，對齊 `multi_tf_full_features_ic.py`）：train ≤ 2020-09-09 / valid → 2022-01-01 / test ≥ 2022-01-01
IC = Spearman（test split）；MI = histogram-based（20 bins，test split）
本報告回答兩個使用者提問，並補做一個研究史缺口。

---

## 0. 兩個提問 + 一個缺口

| # | 問題 | 工具 | 對應 §|
|---|------|------|------|
| Q1 | 拉長 rFFT 視窗 W（256→2048）能否間接代替換 kline_freq？ | `tools/feature_diagnostics/v4_new_family_ic.py`（`--data.spectral_windows`） | §1 |
| Q2 | Wavelet 有無視窗預設？加深層級能否補方向？ | 同上（`--data.wavelet_levels 8`） | §2 |
| 缺口 | 「**各 processor 版本 × resample TF** 的 IC/MI 比較」是否做過？ | **新增** `tools/mcts_oracle/multi_tf_processor_version_ic.py` | §3 |

> **研究史核實**：過去所有跨 TF 實驗都是「**固定一個版本掃多個 TF**」——
> `multi_tf_full_features_ic.py` = V3-only（[phase2a_multi_tf_full_features_ic.md](../../btcusdt_1min_mcts_oracle/reports/phase2a_multi_tf_full_features_ic.md)），
> `oracle_mi_tf.py` = V4-only（[oracle_mi_cross_tf.md](../../btcusdt_1min_mcts_oracle/reports/oracle_mi_cross_tf.md)）。
> 「**固定 TF 比較 V2/V3/V3_MTF/V4**」的矩陣**從未做過**——本報告 §3 首次補上。

---

## 1. Q1 — rFFT 視窗 W 掃描（1MIN，V4 Spectral 家族）

`spectral_windows = [256, 512, 1024, 2048]`，輸出 [v4_window_sweep_ic.tsv](v4_window_sweep_ic.tsv)。
各描述子取最佳 horizon 的 |IC_test|：

| 描述子 | W=256 | W=512 | W=1024 | W=2048 | 趨勢 |
|--------|------:|------:|------:|------:|------|
| Spectral_Entropy | 0.0050 | 0.0053 | 0.0059 | **0.0121** | 單調↑ (~2.4×) |
| Spectral_Centroid | 0.0084 | 0.0025 | **0.0207** | 0.0085 | 非單調 |
| Dominant_Period | 0.0040 | 0.0094 | 0.0057 | 0.0092 | 平 |
| Band_Power_Ratio | 0.0103 | 0.0058 | 0.0106 | 0.0096 | 平 |

全部 MI_test ≈ 0.0006–0.0015（≈0）。

**判讀（先驗被證實）**：
- `Spectral_Entropy` 確實隨 W 單調上升（0.0050→0.0121），印證「長 W 捕捉更低頻 regime」；但最強的 `Spectral_Centroid_1024 = 0.0207` 仍卡 no_power/ok 邊界，**離 resample 到 1D 的 0.234 差一個數量級**。
- IC 只在最長 horizon（h=240）才浮現 → 訊號是對「低頻報酬」，而 **W 不換 target**，拿不到 resample 的紅利。
- 四描述子皆**無方向**（regime 標籤），MI≈0 → W 再長補不出方向。

→ **拉長 W ≠ 換 kline_freq**。resample 的 IC 紅利來自「**換預測目標 + 聚合去噪(decimation)**」，非「看更長歷史」。

---

## 2. Q2 — Wavelet 視窗預設與層級掃描

Wavelet 無單一 W，其「尺度/視窗」由三參數控制（[params.py:155-166](../../../modules/processors/core/wavelet_features.py)）：
`wavelet_levels`(J，預設 **4**) + `wavelet_energy_window`(60) + `wavelet_norm_window`(100)。
加深 J = 捕捉更低頻。設 `wavelet_levels=8` 一次算出 D1–D8：

| 特徵 | \|IC_test\| | h* | MI_test | flag |
|------|------:|---:|------:|------|
| **Wavelet_D1**（最高頻、最淺） | **0.0269** | 5 | 0.0009 | ok |
| Wavelet_D4 | 0.0222 | 60 | 0.0004 | ok |
| **Wavelet_AppSlope**（signed 低頻趨勢） | 0.0247 | 240 | **0.0015** | ok |
| Wavelet_D6 | 0.0179 | 240 | 0.0011 | ok |
| Wavelet_D7 | 0.0034 | 240 | 0.0010 | **no_power** |
| Wavelet_D8 | 0.0079 | 60 | 0.0008 | ok |

**判讀**：
- **加深層級無效**：最強反而是最淺的 `Wavelet_D1`(0.0269)；深層 D5–D8 多衰減至 no_power。1MIN 的低頻 alpha 沒因加深而解鎖。
- 唯一較有希望的是 signed 的 `Wavelet_AppSlope`（0.0247 @ h=240，wavelet 家族 MI 最高），符合「signed 低頻動量 > 無向頻譜描述子」，但仍弱。
- 對照 cross-TF：1D 上 `Wavelet_D2` 是 oracle-MI 第 1（0.0591）→ 印證「取樣率天花板」而非「變換能力」：小波在**對的 TF** 有訊號，在 1MIN 上加層救不回。

**Q1+Q2 合論**：全體最強新特徵是 signed 的 **`ATRNormReturn_1440 = 0.0385（strong_test）`**，贏過所有 spectral/wavelet → 缺的是**方向（有號）**，不是**頻率視窗長度**。

---

## 3. 缺口 — Processor 版本 × resample TF 矩陣

工具 `multi_tf_processor_version_ic.py`，輸出 [version_x_tf_ic_mi.tsv](version_x_tf_ic_mi.tsv)。
HORIZONS=[1,5,30]，per cell 取 max|IC_test| 與其 MI、max MI、n_strong（|IC|≥0.03 的 feature×horizon 數）。

> MTF broadcast 把 base resample 到絕對 TF(1D/12h/6h)；base ≥ 6h 時退化 → v3_mtf 跳過（≡ v3）。

### 3.1 max|IC_test| 矩陣（完整）

| TF | n_total | v2 | v3 | v3_mtf | v4 | 最強特徵(版本) |
|----|------:|----:|----:|----:|----:|------|
| **1min** | 4,044,729 | **0.0577** | **0.0577** | **0.0577** | **0.0577** | RSI_100 / RSI_HLC3_100（四版本同值） |
| 15min | 269,560 | 0.0562 | 0.0565 | 0.0565 | 0.0562 | MS_BodyRatio_5 (v3) |
| 30min | 134,738 | 0.0613 | 0.0625 | 0.0625 | 0.0613 | MS_BodyRatio_1 (v3) |
| 1hour | 67,329 | 0.0836 | 0.0836 | 0.0836 | 0.0836 | Regime_VolHigh_20（共用） |
| 6hour | 11,155 | 0.1530 | 0.1530 | (≡v3) | 0.1530 | Hurst_100（共用） |
| 1day | 2,716 | 0.1761 | 0.2339 | (≡v3) | **0.3176**※ | v2:Autocorr_State_20 / v3:MS_Range_1440 / v4:WickAsym_100 |

※ v4 @ 1day n=1376（warmup=signed_periods max 1440 截斷），test 窗口較小且後移 → 與 v3(n=2716) **非完全同尺度**，0.3176 可信度打折。

> **1MIN 鐵證**：四版本 max|IC| **全 0.0577、maxMI 全 0.0172**。換 broadcast（v3_mtf）或 v4 signed+freq 家族在部署 TF **完全不抬升方向 ceiling**；v4 n_strong 反降（27→21，剪 HLC3 + 加多為 no_power 的頻域）。

### 3.2 maxMI / n_strong（版本增量在這裡顯現）

| TF | maxMI v2→v3→(mtf)→v4 | n_strong v2→v3→(mtf)→v4 |
|----|------|------|
| 15min | 0.0231 → 0.0231 → 0.0231 → 0.0231 | 42 → 61 → 61 → 54 |
| 1hour | 0.0259 → 0.0296 → 0.0394 → 0.0394 | 48 → 63 → 67 → 66 |
| 6hour | 0.1253 → 0.1253 → — → 0.1394 | 37 → 65 → — → 71 |
| 1day | 0.4147 → 0.4147 → — → 0.4830 | 104 → 151 → — → 160 |
| 1min | 0.0172 → 0.0172 → 0.0172 → 0.0172 | 18 → 27 → 27 → 21 |

### 3.3 結論

1. **max|IC| 主要由 TF 決定，不由版本決定**：1min/15min/1hour/6hour 四版本 max|IC| 持平（共用同一最強特徵）——印證 L-MO05-rev：訊號 ceiling 是取樣率問題，非特徵工程問題。
2. **1MIN（部署 TF）換版本完全無效**：v2=v3=v3_mtf=v4=0.0577、maxMI=0.0172。**v3_mtf broadcast 不抬升 1MIN ceiling**（回答 L-MO09 的 IC 對應：joint-GBM +1.43pp 來自邊際資訊疊加，非單一特徵 IC 天花板上移）；v4 在 1MIN 甚至 n_strong 下降。
3. **版本增量只在「高 TF + MI/n_strong」顯現**：
   - 1hour MI 0.026→0.039（broadcast 把 6h Hurst 帶進 → +0.010），n_strong 48→67。
   - **1day**：max|IC| v2 0.176 < v3 0.234 < v4 0.318，v4 最強是 signed 的 `WickAsym_100`（有 warmup caveat）；MI 0.415→0.483 → V4 signed/freq 家族在**高 TF** 確實加值（呼應 1D Wavelet_D2 oracle-MI 第 1）。
4. **15min broadcast 不加分**（v3_mtf ≡ v3）：base 太低時被廣播的高 TF 特徵 IC 不及本地特徵。

**整體**：版本 × TF 矩陣定量證實「**訊號住在 TF 軸、不住在版本軸**」。要拿方向 edge 必須換取樣尺度（或新資料），在 1MIN 上換 processor 版本是死路。與 L-MO16 結案一致。

### 3.4 多尺度週期特徵探針（§4 audit 建議 (b)）

對照「矩陣 (a) = 換 TF 重採樣」，這裡測「**(b) 單一 1MIN TF 上同時放 intraday/daily/weekly 頻域 cycle 描述子 + cycle drift**」是否補方向。
工具 `multi_scale_cycle_probe.py`，windows=[256(≈4.3h)/1440(daily)/10080(weekly)]，新增 flag-gated `Cycle_Drift_{W}` / `Centroid_Drift_{W}`（Dominant_Period / Centroid 的 rolling std = cycle drift/persistence）。輸出 [multi_scale_cycle_ic_mi.tsv](multi_scale_cycle_ic_mi.tsv)（18 feat × 5 horizon = 90 rows）。

| Top 特徵 | horizon | \|IC_test\| | MI_test | flag |
|---|---:|---:|---:|---|
| Spectral_Centroid_10080（weekly） | 240 | **0.0162** | 0.0015 | ok |
| Cycle_Drift_10080（weekly drift） | 240 | 0.0121 | 0.0016 | ok |
| Band_Power_Ratio_10080 | 240 | 0.0107 | 0.0016 | ok |
| Band_Power_Ratio_256（intraday） | 60 | 0.0102 | 0.0006 | ok |

flag 統計：**strong_test = 0 ｜ ok = 14 ｜ no_power = 76**。全體 MI ≈ 0.0006–0.0019（≈0）。

**判讀**：
- **加 daily/weekly 視窗 + cycle drift 在 1MIN 全 marginal**：最強 0.0162（weekly centroid @ h=240），**連 1MIN 既有 ceiling 0.0577 都打不過**，更遠不及 resample 到 1D 的 0.234。
- 方向上合理（最強落在 weekly window × 最長 horizon = 低頻 cycle 對低頻報酬），但量級微不足道。
- **cycle drift（我新加）同樣弱**（0.0121, MI 0.0016）→ 「週期漂移」資訊在 1MIN 也不帶方向。
- 延伸 L-MO12：「噪音已嵌入序列、事後濾波救不回」對 **daily/weekly 尺度 + drift** 同樣成立。**多尺度週期特徵 (b) 補不上方向 edge，與多 TF resample (a) 的「訊號住 TF 軸」結論收斂於同一根因**。

---

## 4. 對 baseline.md 的新增 Lesson（見 §C）

- **L-MO17**：1MIN 上的「同序列頻域再表徵」三路皆 marginal/無向/MI≈0——拉長 rFFT W(0.0050→0.0121)、加深 wavelet J(最淺 D1 反最強)、多尺度週期 daily/weekly window + cycle drift(最強 0.0162 仍 < 1MIN ceiling 0.0577)。signed(ATRNormReturn 0.038) > 全頻域。皆不能代替 resample。
- **L-MO18**：版本 × resample TF 矩陣——max|IC| 由 **TF 軸**決定不由**版本軸**；1MIN 四版本全 0.0577（v3_mtf broadcast 不抬升部署 TF ceiling）；版本增量(MI/n_strong/高 TF signed WickAsym)只在高 TF 顯現。
