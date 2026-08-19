# Stage 4 — 慢 cell DQfD+BC 注入 h-sweep 裁決報告

> 前作：[stage3_distill_finetune.md](stage3_distill_finetune.md)（lookahead 糾偏、B2 撤銷、
> 全 grid 0/152）、[stage2_dqfd_cell1515.md](stage2_dqfd_cell1515.md)（DQfD forcing 零保留）。
> 執行：2026-08-19/20，worktree `s4-hsweep-bc`（7 訓練 ×3M steps ≈ 15.5hr wall-clock）。
> 用戶裁決重開 RL 注入軸：BC/模仿 loss 解禁（2026-08-18）+ demo 換慢頻帶
> （h∈{60,120,240} 受限 oracle）+ 用戶追加不區分 fold 臂（2026-08-19）。
> 讀數 TSV：[stage4_results.tsv](stage4_results.tsv)（198 列）、
> [stage4_agreement.tsv](stage4_agreement.tsv)、[stage4_split_selection.tsv](stage4_split_selection.tsv)。

## TL;DR

**P1（機制）成立——saga 注入軸首次「教得進去且記得住」**：6 個 run 全部一致率
69–88%（獨立基線 ~50%；Stage 2 純 forcing = 40.4%≈基線），終態（forcing 歸零
1.5M steps 後）不回退；換倉間隔中位隨 h 單調上升。保留機制 = **BC loss 錨**
（λ 恆 0.1 不歸零），不是 forcing 劑量。

**P2（經濟）押錯側觸發，複製鏈結果分裂**：
- h60/h120 如押注全滅（h60 帶 17/18 破產；h120 正尖峰全單月集中）。
- **h240/F3 seed 複製成立（≥2/3）**：s0 最乾淨（best +108.1、四執行器全過 gate、
  帶 17/18 正中位 +57、三件套全過）、s42 過（hyst gate + 三件套）、s123 gate 過
  但鄰點孤立。**saga 歷來 RL 臂首次在完整 L-S2-04 紀律下的 seed 複製正讀數。**
- **跨 fold（F4）轉移失敗**：帶 3/18 正中位 −13.7、best 為孤立點（鄰點跨零）、
  split 後半僅 +4.3（前半載荷）→ fold-win 在 L-S2-04 下不成立。

**裁決：不升格部署候選**（跨 regime 未證，家族紀律單 regime 帶不足）；注入軸
重定性關閉——「機制有效、edge 為 regime 條件性動量先驗」（L-S4-01/02/03），
與根因 A 相容：BC 提供行為歸納偏置，繞過而非突破 obs 訊號天花板。
部署候選維持 R-CT01（首選）/ R-DC01（備援）。

**用戶加測（不區分 fold = F4 幾何最大訓練集）的 overfitting 答案：無好轉、無延遲**
——train 軌跡與 gap 曲線幾乎重合（+15% 資料無感），valid 帶反而更弱（regime 差）。

## §1 設計與工程（全 flag-gated，commits `f7ea620`/`4ccc921`/`e51e0d5`+）

- **demo**：`s2_make_demo.py --h-list` 參數化 min-hold（Δ 固定 15）→
  `Datas/s4_demo_{F3,F4}_h{60,120,240}.parquet`（schema 同 s2；σ̂ 不入 reward）。
  自洽 assert 全過（L-S3-03 義務）：(i) DP≡1min 重放 1e-8；(ii) 15min demo 換倉
  間隔中位 6/11/22 bars ≥ h/15=4/8/16；(iii) fold-valid 段同 cell DP net 與
  `premium_dh_grid.tsv` 逐 bp 吻合（F3 (15,60) 417,514 / (15,240) 265,844 /
  F4 (15,240) 159,293 bps；h120 grid 無 cell 僅 DP 自洽）。
- **BC 輔助損失**（`MaskablePPOWithDemo` + `DemoMaskableRolloutBuffer`，新 flag
  `dqfd_bc_coef`）：L = PPO_loss + λ_BC·CE(π(s), a_demo)；λ_BC = 1.0 → 0.1 線性
  於 [0, 1.5M]，之後**恆 0.1 不歸零**（保留錨，對照 L-S2-01）。
  **執行者裁量（記錄）**：spec「僅對強制窗樣本計算」與「loss 錨不歸零」在 forcing
  p→0@1.5M 後互斥（強制窗消失則錨自動歸零）；實作為 BC 作用於**全 demo 覆蓋樣本**
  （train 段逐 bar 查表、mask 合法、sentinel −1 排除），預登記意圖以此成立。
- forcing 沿 Stage 2（W=16、p 0.02→0@1.5M）；reward = `raw_pnl_dense`（S3 flag
  首次量產）+ shaping 關；`bankruptcy_threshold` 沿預設 0.2（用戶紅線）；
  `min_holding_period` 0（h 不進 env）；ent_coef 0.05、3M steps、15MIN env、
  obs = 15min v5 cache。破產計數入 TB（`rollout/bankruptcy_*`）。
- **裁決儀 `s4_arm_replay.py`**（1min replay_1x、taker 7bps/side 同座標）：
  τ∈{0.5,0.6,0.7} sweep（分析欄）、train 段重放、**截斷覆蓋段會計**（修 Stage 2
  Addendum 第 7 點低估）、換倉間隔欄；以 Stage 2 A1/F3 best 復現 +52.69
  （紀錄 +52.63，差異=會計修正）驗證。smoke `test_s4_smoke.py` 15/15。

## §2 機制驗證（P1）——[stage4_agreement.tsv](stage4_agreement.tsv)

| run | 退火中(0.82M) | 退火尾(1.47M) | **終態(3M)** | policy gap_med vs demo |
|---|---|---|---|---|
| F3 h60 | 69.4% | 76.8% | **76.3%** | 8–9 vs 6 bars |
| F3 h120 | 80.6% | 75.8% | **76.2%** | 15 vs 11 bars |
| F3 h240 s42 | 84.8% | 88.3% | **83.6%** | 21 vs 22 bars |
| F4 h240（nofold） | 79.5% | 81.4% | **78.7%** | 25 vs 22 bars |
| F3 h240 s123 / s0（終態） | — | — | **79.5% / 78.8%** | 20 / 22 bars |

（獨立基線全部 ~50%。）全部 >55% 門檻、終態不回退 → **P1 成立且跨 fold/seed
複製**。熵型態：ln3 無塌縮（Stage 2）→ BC 拉至 ~0.6 nats；遲滯執行器從全退化
（0–14 trades）恢復至 1,300–2,250 trades（**P4 成立**）。P3（破產）：h60 訓練
累計 26 次後趨零、h120/h240 訓練 0 次（**成立**）；valid 重放破產僅 h60（17/18
ckpt）與 h120 早段（4/18），h240 全 0。

## §3 經濟裁決（P2）——F3 三臂（[stage4_results.tsv](stage4_results.tsv)）

### 3.1 ckpt 帶總覽（18 顆週期 ckpt argmax，valid）

| 臂 | 兩平需求 edge（§B 先驗） | 正值 | 破產 | net 中位 | range |
|---|---|---|---|---|---|
| h60 | 0.30（最難） | 1/18 | **17/18** | −145.3 | [−252, +28] |
| h120 | 0.215 | 7/18 | 4/18 | −15.9 | [−160, +54] |
| h240 | 0.152（最易） | **11/18** | **0/18** | **+25.2** | [−41, +81] |

單調劑量反應與兩平門檻排序完全一致：demo 頻帶越慢 → 成本壓力越低、訓練越穩、帶越正。

### 3.2 h60 / h120：NoGo

h60：best train +464 → valid −99（全執行器 −99~−116）、19 顆全負且 valid 全破產
——過擬合斷崖 + 成本地板。h120：best argmax +53.9（p=0.005）但 conc 0.524 觸線、
鄰點 −9.6/+37.1 不同號（L-S2-04(b) 殺）；帶上所有正值 ckpt conc >0.50。

### 3.3 h240/F3：三 seed 全表（best ckpt，valid 全段）

| seed | best steps | argmax | hyst0.6 | hyst0.7 | conc(argmax) | gate | (a) split h1/h2 | (b) 鄰點 | (c) train | fold-win |
|---|---|---|---|---|---|---|---|---|---|---|
| 42 | 901,120 | +87.4 | **+89.5** | **+94.1** | 0.504 | hyst PASS | +96.5/+78.0 ✓ | +1.8/+47.7 ✓ | +413 ✓ | **✓** |
| 123 | 409,600 | **+61.4** | +45.2 | +44.2 | 0.283 | 全執行器 PASS | +44.1/+78.5 ✓ | −21.8/+0.5 ✗ | +258 ✓ | （孤立點） |
| 0 | 1,064,960 | **+108.1** | +120.0 | +97.6 | 0.387 | 全執行器 PASS | +125.4/+90.4 ✓ | +70.0/+104.9 ✓ | +453 ✓ | **✓** |

帶結構：s42 11/18 正（med +25.2）、s123 8/18（med −3.2）、**s0 17/18（med +57.3）**。
**seed 判準（≥2/3 維持 fold-win 含 s42）：成立**（s42、s0 乾淨過；s123 gate 過但
(b) 敗）。AL = +28.0；capture ratio（/oracle premium 1,472@h240）≈ 6–7%。

月度歸因（s42 argmax）：2021-01 +7,946（50.4%，多空雙賺 +5,042/+2,904）、
2021-05 +5,322（崩盤月空邊 +4,382 vs AL −3,443）、Feb/Mar≈0、Jun −470
——**高 |trend| 月的動量捕捉**，非單邊 beta；集中度是結構性弱點。
三 seed best 全落 **0.4M–1.1M steps（BC 高劑量段）**，非退火尾——demo 行為本身
即最好的 policy，後續 on-policy 更新只在侵蝕它（final 全部劣於 best）。

### 3.4 跨 fold 轉移（F4 = 不區分 fold 臂，valid 2021H2）

| 量 | F3 s42 | **F4** |
|---|---|---|
| best argmax | +87.4（conc 0.504） | +46.5（conc 0.40，**gate 形式 PASS**） |
| 帶（18 ckpt） | 11/18 正，med +25.2 | **3/18 正，med −13.7** |
| (a) split h1/h2 | +96.5/+78.0 | +88.4/**+4.3**（前半載荷） |
| (b) best 鄰點 | 同號 ✓ | −10.9/+25.2 **跨零 ✗** |

F4 best 是負中位帶上被 eval 撿中的孤立點，PnL 集中 2021Q3 前段
→ **fold-win 在 L-S2-04 前置下不成立，跨 regime 轉移未證**。

### 3.5 overfitting 雙軌（用戶加測問題：資料量↑是否好轉/延遲？）

| 量 | F3 h240（train 至 2021-01） | F4/nofold（train 至 2021-07，+15% 資料） |
|---|---|---|
| train 軌跡 | +80 → +517 單調 | +64 → +509 單調（**重合**） |
| gap@1.5M / 終點 | +457 / +478 | +441 / +540（**重合**） |
| valid 帶 | med +25.2、11/18 正 | med −13.7、3/18 正 |

**答案：無好轉、無延遲。** in-sample 記憶速度與資料量無關（15min×3M steps ≈25
epochs 的結構性過擬合）；valid 帶差異來自 regime（2021H1 trend vs 2021H2 盤整），
非資料量。h240 的 valid 帶全程 0±50 震盪無斷崖（對照 h60 崩潰型）——慢頻帶把
過擬合的變現壓力擋在成本線外，但也沒有隨訓練變好的跡象。

## §4 預登記預測對照（§F，先押後對答案）

| # | 預測 | 實測 | 判定 |
|---|---|---|---|
| P1 | 一致率 >55% 且換倉間隔隨 h 上升 | 69–88%、8/15/21 bars 單調、終態不回退 | ✓ |
| P2 | 三臂 best 無一過 econ gate + 勝 AL | h60/h120 ✓；h240 過（hyst/argmax）→ 觸發複製：F3 seeds 2/3 ✓、F4 ✗ | **押錯側**（半） |
| P3 | 破產 BC 錨定下降、中後期趨零 | h60 26 次後趨零；h120/h240 訓練 0 | ✓ |
| P4 | MSP 恢復、遲滯執行器不再全滅 | hyst 1,300–2,250 trades、多次 gate PASS | ✓ |

## §5 裁決

1. **不升格部署候選**。h240 訊號在 F3（2021H1）seed 複製成立，但 F4（2021H2）
   帶負、best 孤立、前半載荷——單 regime 帶不滿足家族部署紀律（tw_regime L-RC01、
   FOMC L-FM 同款教訓：regime 條件性讀數不外推）。R-CT01/R-DC01 維持。
2. **注入軸重定性關閉**：不是「教對課+能記住仍不敵 obs 天花板」的 terminal 關閉
   （預登記 P2 全滅版），而是「**機制有效、edge 為 regime 條件性**」——BC 把 demo
   的慢頻動量行為刻進 policy（機制里程碑），該行為在 trend regime 變現、盤整
   regime 失效。與根因 A 相容：BC 提供的是**行為歸納偏置**（先驗結構），繞過而
   非突破 obs 訊號天花板；obs 仍不含「當前是否 trend regime」的可靠訊號，故
   policy 無法自行擇時。
3. 慢頻動量先驗的規則化形式已有佔位：crypto_universal 的 rule TSMOM（4H、L=168h，
   OOS +12.6%/yr）——h240 BC 行為是其 6hr-hold 快表親；「用 RL 學到規則早已
   提供的東西」再次成立（L-CA 系家族結論）。
4. test 2022+ 全程未觸碰；一切讀數為 dev 段（≤2021）。

## Lessons

- **L-S4-01（注入機制正解）**：行為端 forcing 退火歸零 = 零保留（L-S2-01）；
  **loss 端 BC 錨恆值不歸零 = 終態一致率 76–88%**。「教對課」（demo 頻帶匹配
  成本結構：h-sweep 劑量反應與兩平門檻排序一致）與「能記住」（λ_BC 恆 0.1）
  缺一不可。RL 注入類實驗的機制驗證（一致率 vs 獨立基線）必須前置於績效判讀。
- **L-S4-02（行為先驗的 regime 條件性）**：demo-taught 慢頻動量在高 |trend| 月
  變現（F3：Jan 50%+May 34%）、盤整段失效（F4 帶負、後半 +4.3）；三 seed best
  全落 BC 高劑量段（0.4–1.1M）且 final 全劣於 best——on-policy 更新持續侵蝕
  demo 行為，「繼續訓練」不是改善方向。注入的天花板 = 先驗本身的 alpha，
  不是學習演算法。
- **L-S4-03（overfitting 與資料量）**：+15% 訓練資料下 train/gap 軌跡重合——
  15min env 3M steps 的 in-sample 記憶是結構性的，資料量不改善不延遲；
  best-on-valid 選模的 winner's curse 面常在，L-S2-04 三件套 + 帶結構
  （正值佔比/中位）+ 跨 fold 帶必須整套跑完才可談複製。

## 產出

- code：`f7ea620`（BC loss + demo 參數化 + smoke 15/15）、`4ccc921`（config）、
  裁決儀/runner/修正 commits（`git log worktree-s4-hsweep-bc`）
- TSV：[stage4_results.tsv](stage4_results.tsv)、[stage4_agreement.tsv](stage4_agreement.tsv)、
  [stage4_split_selection.tsv](stage4_split_selection.tsv)
- demo：`Datas/s4_demo_F3_h{60,120,240}.parquet`、`Datas/s4_demo_F4_h240.parquet`
- checkpoints：`saved_models/s4_bc_F3_h{60,120,240}_s42/`、`s4_bc_F3_h240_s{123,0}/`、
  `s4_nofold_h240_s42/`
- 訓練紀錄：`logs/s4_run.log`、`logs/s4_phase2.log`（worktree）
