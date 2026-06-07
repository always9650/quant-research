# Residual-as-Volatility IC/MI Probe — Experiment (1)

**Campaign**: `exp/btc1m-residual_vol_ic` | **Date**: 2026-06-06
**Question**: 所有先前 Layer-1 研究都把 filter 殘差以**有號 forward return（方向）**評分，結論
`no_power` → 視為 noise 丟棄。但殘差從未對**波動**標的測過。本實驗以 realized-vol 標的
重評「被丟棄的 prefilter 殘差」與「既有 V4 殘差特徵」，驗證殘差是否為波動訊號。

對齊原則（_common.md §3，observation/feature 改動 → P-RL-02；立項 edge → P-RL-10）：
本實驗為 Layer-1 離線診斷，**未改動 RL observation**；結論若採用（vol-sizing）才觸發 P-RL-02/P-RL-08，
屆時於對應 trial 補完整對齊表。

---

## 1. Setup

- **工具**：`tools/feature_diagnostics/residual_vol_ic.py`（新增）+ `_lib.compute_realized_vol()`（新增）。
- **資料**：`BTCUSDT_1min_raw.npy`（4,044,729 bars，OHLC）。每 split 取**最近 60 萬列 tail**
  （tractability；prefilter campaign 同等做法）。Train/Valid/Test = 600k/600k/600k。
- **雙標的**（每 horizon h ∈ {5,15,30,60}，皆 forward、無洩漏）：
  - `dir` = `log(close_{t+h}/close_t)`（有號 — 控制組）
  - `vol` = `sqrt(Σ_{i=1..h} r_{t+i}^2)`（realized vol — 本實驗主標的）
- **特徵三塊**：
  - **A 被丟棄的 prefilter 殘差**：`resid = Close − causal_filter(Close)`，filter ∈ {ema60, kalman,
    hp(λ=1600), butter(0.05), supersmoother}；衍生 `Resid_{f}_Std_{30,240}`（vol 候選）、
    `Resid_{f}_Abs`（瞬時幅度）、`Resid_{f}_Mom_{30,240}`（有號 — 方向控制）。
  - **B 既有 V4 殘差特徵**：`Wavelet_D{1..4}`、`Wavelet_D{j}_Energy`、`Ehlers_SS_Dist`、`Ehlers_Roofing`。
  - **S Sanity 基準**：`Trailing_RV_{30,240}`（trailing realized vol；vol-persistence 錨點，
    若不亮即 pipeline 壞）。
- **指標**：Spearman IC（rank，scale-invariant）× 3 split + histogram MI（test split）。
- **無洩漏驗證**：`compute_realized_vol` 單元 smoke test 通過（手算逐點相符，尾端 h 列為 NaN）。
- TSV：`autoresearch/feature_diag/btcusdt_1min/residual_vol_ic.tsv`。

## 2. 結果

### 2.1 Headline — mean |IC_test| by kind（全 horizon）

| kind | n | mean \|IC_dir\| | **mean \|IC_vol\|** | mean MI_dir | mean MI_vol |
|------|--:|---:|---:|---:|---:|
| **vol**（殘差 Std/Abs/Energy） | 84 | 0.0074 | **0.6099** | 0.0173 | 0.0893 |
| mom（殘差有號 momentum） | 40 | 0.0263 | 0.0421 | 0.0094 | 0.0454 |
| signal（Wavelet detail / Ehlers band） | 32 | 0.0196 | 0.0176 | 0.0026 | 0.0087 |

→ 殘差**幅度**通道：方向 IC 0.007（死）→ 波動 IC **0.610**（活），**82×**。
殘差**有號/band-pass**通道（mom/signal）：對 vol 無增益（與 dir 同數量級）。
**結論：殘差的「能量」是訊號，殘差的「方向」不是** —— 與本實驗假設完全一致。

### 2.2 個別特徵 @ h=30（|IC_vol| 降序，節錄）

| feature | family | IC_dir | **IC_vol** | MI_vol | flag |
|---|---|---:|---:|---:|---|
| `Trailing_RV_30` | **sanity** | 0.014 | **0.798** | 0.334 | vol_strong |
| `Wavelet_D1_Energy` | v4_existing | 0.010 | 0.775 | 0.072 | vol_strong |
| `Trailing_RV_240` | sanity | 0.011 | 0.742 | 0.296 | vol_strong |
| `Wavelet_D2_Energy` | v4_existing | 0.009 | 0.726 | 0.062 | vol_strong |
| `Resid_hp_Std_30` | **prefilter:hp** | 0.011 | **0.696** | 0.219 | vol_strong |
| `Resid_kalman_Std_30` | prefilter:kalman | 0.009 | 0.684 | 0.212 | vol_strong |
| `Resid_ema60_Std_30` | prefilter:ema60 | 0.009 | 0.665 | 0.194 | vol_strong |
| `Resid_*_Abs`（各 filter） | prefilter | ≤0.008 | 0.41–0.49 | 0.03–0.10 | vol_strong |
| `Wavelet_D1`（有號 detail） | v4_existing | -0.027 | -0.013 | 0.007 | vol_weak |
| `Ehlers_SS_Dist`（有號殘差） | v4_existing | -0.018 | -0.008 | 0.002 | vol_weak |

flag @ h=30：vol_strong **25** / vol_ok 7 / vol_weak 7。

## 3. 核心發現（含反轉）

1. **命題literal成立**：被丟棄的 prefilter 殘差幅度（`Resid_hp_Std_30` 等）對未來 realized vol
   IC≈0.70，遠高於其方向 IC≈0.01。先前所有 `no_power` 判定是**標的近視**——只測方向，沒測幅度。
   「Noise 沒用」對方向成立、**對波動完全不成立**。

2. **⚠️ 反轉一：殘差對 vol 並非增量。** 最強的不是任何 filter 殘差，是**最樸素的 `Trailing_RV_30`
   （IC_vol 0.798）**，贏過所有殘差（最佳 0.696）。殘差 std ≈ 被濾掉的高頻能量 ≈ 短窗 realized vol，
   兩者近共線；**「把殘差放回去」不是 win，「加任何一個 vol 特徵」才是，而最簡單的那個（trailing RV）最強。**
   filter 那一步對 vol 預測**沒有加值**。

3. **⚠️ 反轉二：可預測 vol ≠ 方向 edge。** 全部 vol 特徵的 |IC_dir| ≤ 0.04，根因 A（DA=0.50）
   原封不動。把波動預測到 IC 0.70，不會生出任何方向訊號。

4. **MI 旁注**：`Resid_ssmoother/butter_Std` 出現 IC_vol≈0.70 但 MI_vol≈0.0001 的內部矛盾，
   為 lfilter 殘差重尾分布使 20-bin histogram 塌縮的 artifact；rank-based IC 才是此處可信指標
   （kalman/hp/ema 殘差 IC 與 MI 一致皆高，互為佐證）。

## 4. 判定

- **作為「殘差=波動訊號」假設**：**Keep（confirmed）**。波動通道真實且極強（IC 0.6–0.8）。
- **作為「殘差含被丟棄的獨佔 alpha」**：**GateFail**。殘差對 vol 不優於 trailing RV，對 dir 無力。
- **可行性 gate**：唯一出路是 **vol-targeting position sizing**（用可預測的 vol 縮放部位），
  而最該用的 vol 特徵是 `Trailing_RV`（最強且最便宜），**不是**重建 filter 殘差。

## 5. 建議下一步（優先序）

1. **【最便宜、定生死】** 把 `Trailing_RV_{30,240}` 加進 V2 production 特徵集，跑一個
   vol-aware sizing 的 RL trial（重開的 sizing 軸）：以預測 vol 反向縮放 position_ratio，
   看**風險調整後報酬（Sharpe/Sortino）**能否在 DA=0.50 下轉正。此即 Experiment (3)。
2. 若 (1) 有效 → 再比較「trailing RV vs 殘差 vol vs Wavelet_Energy」當 sizing 訊號是否有差（預期無）。
3. **不**投入重建 prefilter 殘差為特徵——反轉一證明零增量。

## 6. 新 Lesson 建議（待整合 baseline.md §C）

> **L-MO19（建議）**：filter 殘差幅度（`Close−filter(Close)` 的 rolling std / energy）在 BTC 1MIN
> 對**未來 realized vol** 的 Spearman IC 達 0.6–0.8（vs 對方向 IC≈0.01）——先前 `no_power` 判定僅因
> 標的為有號 return。**修正先前「殘差=noise」措辭**：殘差是強波動訊號、弱方向訊號。但 (a) 不優於
> 最樸素的 `Trailing_RV`（IC_vol 0.798 > 殘差 0.696），filter 步驟零增量；(b) vol 可測不解 DA=0.50。
> 行動含意：若要用波動，加 `Trailing_RV` 做 vol-sizing，勿重建殘差特徵。Layer-1 雙標的探針
> `residual_vol_ic.py` 為可重用資產。
