# Design — well_gen10（path-signature 編碼 × 關係型 label 井；北極星「新編碼」方向，用戶裁決順序第三）

> **預登記凍結（2026-09-07；設計選項 Q1～Q4 採建議欄，由執行 agent 依 wg9 closure open thread 決定，未另請示——用戶「執行下一步」授權）**。零 RL、零 frozen 讀取（dev ≤ 2024-12-10；W1 段 ts + 24h ≤ 2024-12-11）。
> 打破的共同假設：「特徵 = summary statistics（均值 / 方差 / 極值）」→ **path / log-signature** 抓事件順序與跨通道交互（Lévy area 等）。
> 承接紅線：表徵軸對**方向類**標籤已收口（L-XDA01 / L-SSL01）；W1 段級第二模型三種自身目標（vol 狀態 / 損益符號 / 不利偏移）全收口（L-WG7-01 / L-WG8-01 / L-WG9-01）。→ 本井 label 一律**關係型**（橫斷面 / lead-lag），方向 label 只作已知 null 參照列、不進經濟 gate。

## 承接
- L-WG9-01：summary-stat 路徑家族（MAE / MFE / 首觸 / range）對 W1 棄權零價值，資訊 = vol timing；signature 井若仍用自身目標則預期同構 → 改關係型目標。
- L-XDA01：日線 cross-sectional（cs5 / cs20）與 pool 標籤於跨標的 attention 全 null（觀測無訊號，日線 summary 特徵）。本井在 **4h 路徑**上以 signature 重測橫斷面標籤：若仍 null，「觀測無訊號」推廣到路徑順序資訊。
- wg2 R2 conviction（frozen +0.581，觀察清單）：BTC 衝擊（|r_btc| > 1.5σ）後 alt 反向 = 已知 lead-lag 事實 → 本井以 BTC 通道進 signature，分層報 BTC 衝擊層。
- cross_asset_alloc（tilt Δ+0.129 OOS）：配置層唯一 standing edge 是「固定方向 + 軟 tilt」→ P2 經濟臂採 **W1v2_full 之上的橫斷面 tilt**，不開放方向。

## 設計選項（建議欄 = 採用）
| # | 問題 | 採用 |
|---|---|---|
| Q1 label | 主 `cs24` = 1[seg_fwd_i − mean_j seg_fwd_j > 0]（同 ts 的 U9 成員 ≥ 5，橫斷面超額符號）；次 `ll24` = 1[seg_fwd_i − seg_fwd_BTC > 0]（alt 相對 BTC，排除 BTC 自身）；次 `csrank24` = 橫斷面 rank 三分位（fold-train 定切點）；參照 `dir24` = 1[seg_fwd_i > 0]（已知 null，不進 P2） |
| Q2 編碼 | log-signature level 3（全座標，含 Lévy area），4 通道路徑：t（0→1）、logP_asset/σ_asset、logP_BTC/σ_BTC、vol clock（累積 r²/(W·σ²)）；窗 W=42 根 4h（168h，與 W1 look-back 同）→ 84 維；加短窗 W=6（24h）level 2 → 20 維。純 numpy（Chen 恆等式 + 截斷 tensor log），不依賴外部套件 |
| Q3 臂 | **S0** = 同窗 summary-stat（asset / BTC / 相對 6·18·42 根報酬 /σ、RV 比、range、drawdown、橫斷面 z、breadth、mom_strength、vol_size、flip_age、sigma_ratio）；**SIG** = signature 104 維；**SIG+S0**。邊際 = (SIG+S0) − S0 > +0.002 於 ≥ 2 折。不設 ssl 臂、不用事件旗標 |
| Q4 經濟臂（僅 cs24 或 ll24 於 SIG 或 SIG+S0 過 Go 且邊際成立） | (a) 橫斷面 tilt on **W1v2_full**：pos_i × (1 + λ·2(P_i − P̄_ts))，λ ∈ {0.5, 1}（主 1），Σ\|pos\| 每日重正規化至 tilt 前總量；(b) 純橫斷面 long-short（市場中性）：w_i ∝ P_i − P̄_ts，Σ\|w\| = 1，段頻率換倉、maker 2 bps + funding；null = P 於**同 ts 內置換** 300 次 + ex-2021 專屬 null；四檢查、成本解耦、左尾共現、CVaR5；另報 W1v2_nokeep / W1v2 載體 |

## 預先登記（凍結）
### 資料 / 單位
W1 dev 段表（`wg8_common.load_segments`，19,978 段）；路徑 `Datas/universal/{SYM}_4hour.npy`（W1 同源 Close，wg9_common.load_ohlc）；BTC 通道以 ts 對齊（ffill）；決策時刻 ts+4h = 窗末 bar 收盤已知；折界 = wg8 `seg_folds`（valid 2021-01-01 / 2022-04-26 / 2023-08-19，purge 1 日）。
### 讀出 / 判定
同 HGB + 85/15 時序 temperature 校準；label-roll null 20；Go = mi_med > null95 ∧ > +0.002 ∧ folds_pass ≥ 2；SIG 邊際 = (SIG+S0) − S0 > +0.002 於 ≥ 2 折。**主判定只認 cs24**；ll24 / csrank24 只作穩健性，單獨過 Go 不觸發 P2（避免多重比較）。
分層：|r_168h| 三分位（wg8/wg9 高層為觀察層）、BTC 衝擊層（決策時刻前 24h |r_btc| > 1.5σ_btc，R2 條件）。
### 控制
P1_flat（S0 線性 + 噪音）；**P3_plant = 1[Lévy area(asset, BTC) 於 42 根窗 > fold-train 中位] + 噪音**（順序型結構：SIG 必解、S0 預期不可解）。
### 預測（凍結，不得事後改）
- **P-1** S0 於 cs24 ≈ null（L-XDA01 於 4h 複現）；dir24 三臂全 ≤ null（已知）。
- **P-2** SIG − S0 邊際 ≤ +0.002 於 cs24 / ll24（順序資訊對橫斷面亦無訊號）；P3_plant SIG ≥ +0.05 三折、S0 ≤ null（編碼有力）。
- **P-3** BTC 衝擊層 ll24 的 MI 高於全體（R2 事實再現）但層內 n 小（≈ 5–8% 段），不足以撐 Go。
- **P-4** 若進 P2：純橫斷面 L/S maker+funding Sharpe ≤ 0（換倉吃光）；tilt on W1v2_full Δ ≤ null p95。
- **P-5** 出水條件（唯一反預測路徑）：cs24 於 SIG+S0 過 Go 且邊際 ≥ 2 折 **且** tilt on W1v2_full > null p95、ex-2021 > 專屬 null、逐年多數 → 順序資訊 = 新井。
### STOP
P0 路徑 / 橫斷面 label 審計（BTC 對齊無前視、成員數、基率、signature 基本恆等：level-1 = 窗總增量、Lévy area 反對稱）→ P1 三臂 × 四 label × 兩分層 + 控制 → P2（僅主 label 過 Go）→ 每 Phase report 後 STOP。工具 `tools/well_gen/wg10_*.py`（import 重用 wg8/wg9 common），`/worktree` 執行，合併需裁決。
