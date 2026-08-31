# wg2_read — 升格輪：四 gate 全 PASS，W1v2 dev 配方立案＋R2 conviction 記錄件

> 日期：2026-08-31　|　spec：`PROMPT_well_gen2.md`（P-WG2-1..5 分析前凍結，commit 818be1a）
> 工具：`tools/well_gen/wg2_run.py`（八臂消融＋經濟化）、`wg2_supp.py`（SUPPLEMENTARY）
> 紀律：dev < 2024-12-11、零 frozen 接觸；C1 σ* 已改 per-fold train-window（wg1 瑕疵修正）。

## 0. 一句話結論

**G-A1a/b/c＋G-A2 四 gate 全 PASS**：W1v2 dev 配方（overlay+agree+abstain）2021–24 Sharpe
**1.530** vs W1 現行 overlay 1.199（Δ+0.33、曝險 55%）；C2 經濟化 conviction 臂**連 taker 都正**
（maker 0.460/+16.9%、taker 0.370/+13.6%）但 2024 年≈0（衰減註記）。全部 dev 讀數，
**驗證路徑=live-forward**（W1 OOS 已消費），不加冕。

## 1. A1 八臂交互消融（2021–2024 共同窗；含 keep 臂只在 meta 窗有定義）

| 臂 | Sharpe | ann% | 曝險 | 全 dev Sharpe |
|---|---|---|---|---|
| 1 base（sign-only） | 1.104 | 94.8 | 100% | 0.849 |
| 2 overlay（W1 現行） | 1.199 | 90.7 | 100% | 1.078 |
| 3 agree | 1.498 | 107.7 | 66% | 1.189 |
| 4 abstain | 1.269 | 95.5 | 83% | — |
| 5 ov+agree | 1.463 | 94.8 | 66% | 1.364 |
| 6 ov+abstain | 1.325 | 88.2 | 83% | — |
| 7 agree+abstain | **1.630** | 101.7 | 55% | — |
| **8 full（升格候選）** | **1.530** | 87.3 | 55% | — |

**Gates**：
- **G-A1a PASS**：full 1.530 > overlay 1.199 且 > max(臂5,臂6)=1.463。
- **G-A1b PASS**：ov+agree 1.463 > overlay 1.199 且 > shifted-sig720 null p95 1.121（overlay 載體重算）——**agree 在完整載體上存活**。
- **G-A1c PASS**：full−(ov+agree) 折勝 3/4（+0.030/+0.012/−0.139/+0.352）、pooled +0.067 > permuted-keep null p95 +0.035——**abstain 入配方**。

**臂 7 > 臂 8 的誠實處理**：agree+abstain（無 overlay）點估計最高（1.630），但 S1 逐年
Δ(7−8) = +0.046/−0.144/−0.041/+0.095——2/4 各向、量級噪音等級 → **overlay 在雙濾網下邊際≈0
（冗餘而非拖累）**。依預註冊語意配方仍取臂 8（與 W1 凍結配方連續）；臂 7 記為觀察值，
若要改採須自帶確認輪（不在本輪選格，防 selection）。

**交互性（P-WG2-1）**：單項 Δ 之和（overlay+0.10、agree+0.39、abstain+0.17 ≈ +0.66）>
full 實得 +0.43 → **次可加確認**（三機制母體部分重疊：過熱段∩不一致段∩高 vol 段）。

## 2. A2 lead-lag 經濟化（2 臂預登記，不掃參數）

| 臂 | 成本 | Sharpe | ann% | 換手/段 | null p95 | gate |
|---|---|---|---|---|---|---|
| R1 always-on | maker2 | 0.141 | +14.7 | 1.041 | 0.433 | fail |
| R1 | taker7 | −0.040 | −4.2 | | | |
| **R2 conviction**（\|r_btc\|>1.5σ） | maker2 | **0.460** | **+16.9** | **0.178** | 0.301 | **PASS** |
| R2 | taker7 | **0.370** | +13.6 | | | |

R1 如預測死於換手（cost drag ≈ 全 IC）；**R2 conviction 濾網把換手砍 6×，edge/cost 反轉**，
成 saga 罕見的 taker-也正載體。**S2 時間穩健性（supplementary）**：逐年 Sharpe
2018 +0.82／2019 −0.44／2020 +0.57／2021 +0.83／2022 +0.14／2023 +0.64／**2024 −0.04**
——非純早期紅利（2021/2023 仍強）但**衰減跡象明確、最近一年≈0** → 記錄件帶衰減註記，
live-forward 期望值收斂為中性偏正。

## 3. P-WG2-1..5 裁決

| 預測 | 裁決 |
|---|---|
| P-WG2-1 次可加、full 1.2–1.4 | 機制成立（次可加 +0.43 < Σ+0.66）；量級 1.530 略超預測帶（有利向） |
| P-WG2-2 agree 在完整載體存活 | **成立**（G-A1b） |
| P-WG2-3 abstain 邊際縮水、可能不過 null | 縮水成立（+0.139→+0.067）但**過了** null（有利向半否證） |
| P-WG2-4 兩臂全 FAIL | **半否證**：R1 FAIL ✓、R2 PASS（連 taker 正）反預測；S2 衰減折扣 |
| P-WG2-5 產物=W1v2 記錄件非加冕 | 成立；G-A1c PASS → abstain 入配方（臂 8） |

## 4. 裁決落點（spec §4）

1. **W1v2 dev 配方立案（記錄件）**：`pos = sign(r_168h) × 1[sign(r_720h)同號] × 1[meta-keep]
   × clip(σ*/σ, 0.25, 1.5)`；2021–24 dev Sharpe 1.530 vs W1 1.199、曝險 55%、ann 87%。
   是否把 live-forward 監測從 W1 換成 W1v2（或並列）→ **交用戶裁決**。
2. **R2 conviction lead-lag 記錄件**：跨標的反轉、taker 容忍、頻率低（~11% 段）、
   2024≈0 衰減註記；可作 W1 家族的**互補疊加流**候選（與 TSMOM 反向持倉重疊度待驗）。
3. 誠實邊界：全 dev；2021–24 窗含 2021 大牛（該年各臂 Sharpe 2.6+ 灌水位）；
   臂 8 對臂 7 的 overlay 冗餘註記；R2 僅 2 臂預登記無掃描（無 selection），但單點證據。

## 5. 產出物

`wg2_a1.tsv`、`wg2_a2.tsv`、`_wg2_supp.tsv`、`tools/well_gen/wg2_{run,supp}.py`。
下一輪：(b) 真獨立新井輪（C4 vol-label／C5 path-signature／非 crypto 資產類別）依用戶裁決排程。
