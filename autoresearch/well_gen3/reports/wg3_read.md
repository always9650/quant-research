# wg3_read — (b) 真獨立新井輪：0/4 全滅（預測 3/4 命中），三格關格＋一個移植教訓

> 日期：2026-08-31　|　spec：`PROMPT_well_gen3.md`（P-WG3-1..5 分析前凍結，commit 9008605）
> 工具：`tools/well_gen/wg3_run.py`　|　紀律：dev < 2024-12-11、零 frozen 接觸、null 實跑
> 儀器修正記錄：C4 首跑 2021/POOLED 出 NaN＝σ* 誤從 pred 過濾後資料計算（2021 train 空集）；
> 修正為 σ* 取完整段表後重跑，讀數乾淨。修正不改任何判準。

## 0. 一句話結論

四格全 FAIL 且死因各自乾淨：**E1/E2 美股軸移植失敗**（機制不跨資產類別自動移植——這是本輪
最有價值的教訓）；**C4 sizing forecast 軸關格**（EWMA nowcast 已是充分統計量）；**C5 Lévy area
兩面皆 null**（根因 A 家族性證據 +1）。wg1/wg2 的正資產（W1v2、R2）不受影響。

## 1. E1 equity ms-agree — FAIL（P-WG3-1 反預測）

| 量 | 值 |
|---|---|
| base（cae_004 載體@5bps，2000-12→2024-12 全窗） | Sharpe 0.394、ann +8.8% |
| agree（sign r_120d == sign r_250d 才持倉） | Sharpe 0.389、ann +8.0%、曝險 **79%** |
| null p95（shifted sig120 ×20） | 0.765 → **agree 連隨機濾網分佈都不及** |

**死因（教訓核心）**：crypto 版成立的前提是 168h/720h 兩尺度真正涵蓋不同 regime
（不一致率 ~35%、濾網 binding）；美股 120d/250d 同屬慢頻、符號一致率 79% → 濾網幾乎不 binding，
過濾掉的 21% 又不含資訊（連 shifted-null 的隨機過濾都比它強）。
**機制移植前必先量「濾網 binding 率」與尺度分離度**（L-WG3-01）。
註：base 0.394 低於 cae_004 記載 0.827——本輪為 2000–2024 全窗（含 dot-com/GFC），
cae_004 為 crypto-joint 窗（2017+）；口徑差異非重放錯誤。

## 2. E2 equity meta-abstain — FAIL（P-WG3-2 邊際預測，落 fail 側）

pooled（2018→2024-12-10）ΔSharpe **−0.013**（0.685→0.672）、年折 wins 3/7、null p95 +0.058。
過熱迴避載體（crypto C1 的 trend_r6 機制）不轉移到美股日線動量段——美股慢頻動量的
壞段結構與 crypto 4H 不同源。E 股軸雙格同輪死 → **wg1/wg2 兩機制均為 crypto-4H-特定，
非 universal**。

## 3. C4 vol-forecast sizing — FAIL（P-WG3-3 命中）

| fold | nowcast | forecast | Δ |
|---|---|---|---|
| 2021 | 1.858 | 1.589 | −0.269 |
| 2022 | 0.817 | 0.844 | +0.027 |
| 2023 | 1.238 | 1.279 | +0.040 |
| 2024 | 0.821 | 0.726 | −0.095 |
| **POOLED** | **1.182** | **1.129** | **−0.053** |

wins 2/4。HGB 六特徵（EWMA/RV_6/RV_42/RV_180/|r_6|/|r_42|）預測下一 24h RV 換 sizing 分母，
無增量——**24h horizon 上 EWMA nowcast ≈ 充分統計量**（vol 高持續性）。
**sizing-forecast 軸 crypto 執行域關格**（L-WG3-02）。

## 4. C5 path-signature（Lévy area）— FAIL（P-WG3-4 命中）

| 面 | ic_levy | null p95 | partial（控制項殘差化） | partial null p95 | 控制項 IC | gate |
|---|---|---|---|---|---|---|
| 方向 | +0.004 | 0.017 | +0.004 | 0.017 | r_64 +0.015 | fail |
| vol | −0.010 | 0.0096 | −0.0095 | 0.0096 | **QV +0.147** | fail（partial 差 0.0001） |

n=19,881（universe9 pooled、非重疊）。方向面深在 null 內＝**順序編碼不破 OHLCV 方向天花板
（根因 A 家族性證據 +1）**；vol 面被 QV 完全支配（residual_vol_ic「vol 面被 Trailing_RV 支配」
三度複現）。C5 關格，不進 v6 processor 討論（L-WG3-03）。

## 5. P-WG3-1..5 與裁決落點

P-WG3-1 **反預測**（E1 死）；P-WG3-2/3/4 命中；P-WG3-5 不觸發（無 W4v2）。
- **關格**：E 股軸移植（E1+E2）、sizing-forecast（C4）、path-signature（C5）。
  wg1 登記表五格全數處理完畢（C1-C3 已升格、C4/C5 本輪關）。
- **Lessons（candidate）**：
  - **L-WG3-01**：機制移植不跨資產類別免費——先量濾網 binding 率/尺度分離度再開格；
    「在 A 資產類別過 gate」不構成「在 B 類別可用」的證據。
  - **L-WG3-02**：24h sizing 分母 EWMA nowcast 充分；forecast 軸關（弱 null 超越型 gate 都過不了）。
  - **L-WG3-03**：Lévy area 順序編碼兩面 null＝根因 A 不是特徵家族問題而是資訊上限問題的
    再一證；vol 面永遠先對照 QV/Trailing_RV。
- **北極星帳面**（wg1→wg3 三輪總結）：真獨立第二軸（美股）的**載體增強路線死**，但
  該軸本身仍活（W4 原載體 premium 未受影響）；crypto 軸收穫 W1v2＋R2 兩記錄件。
  下一輪新井生成應回到「新 label／新目標框架」象限（關係型 R2 已開一扇門），
  或處理 wg2 遺留裁決（W1v2/R2 live-forward 換裝）。

## 6. 產出物

`wg3_{e1,e2,c4,c5}.tsv`、`tools/well_gen/wg3_run.py`。
