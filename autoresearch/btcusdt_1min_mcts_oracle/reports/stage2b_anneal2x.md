# Stage 2b — DQfD 退火時程 2× 消融（6M steps / 退火至 3M）裁決報告

> ⚠ **糾偏（2026-08-18/19）**：本報告引用的 B2 標尺（+81.7/+82.6）為 Stage 1 儀器
> lookahead 幻影（修正後全負）；「B2 部署候選地位不變」一句已由 Stage 3 撤銷。
> 本輪 RL 讀數本身乾淨，L-S2-05（時程軸關閉）獨立成立。
> 詳見 [stage3_distill_finetune.md](stage3_distill_finetune.md)。

> 前作：[stage2_dqfd_cell1515.md](stage2_dqfd_cell1515.md)（Stage 2 G1 結案 + 2026-08-17 Addendum）。
> 命題（用戶裁決的單變數延伸）：其他一切凍結，僅 `total_timesteps` 3M→6M、
> `dqfd_anneal_end_steps` 1.5M→3M——**退火時程拉長 2× 是否改變結局？**
> 執行：2026-08-17/18，臂 = A1-6M × {F3, F4}，seed 42，sequential。
> 讀數 TSV：[stage2b_results.tsv](stage2b_results.tsv)（79 列）＋三件套
> [stage2b_split_selection.tsv](stage2b_split_selection.tsv) /
> [stage2b_demo_agreement.tsv](stage2b_demo_agreement.tsv) /
> [stage2b_train_replay.tsv](stage2b_train_replay.tsv)。

## TL;DR — 預登記預測全數成立，時程軸關閉（L-S2-05）

**「拉長有效」四判準（§E 預登記）全不成立：①fold-win 0/2；②正格點帶 0 條（週期
ckpt 72/72 全負，連 3M 版的孤立正尖峰都沒有）；③split-selection 存活正讀數 0
（F3 前半選 @1.15M +42.3 → 後半 −51.8；F4 前半選 best@0.25M +10.5 → 後半 −44.0）；
④demo 一致率三點全 ≈ 統計獨立基線（excess ≤ +3.3pp，遠低於 55% 線）。**
Stage 2b 依結案條款收口：退火時程不是 Stage 2 失敗的解釋變數，DQfD 注入在
p_start 0.02 / W=16 強度下對終態 policy 無可測貢獻（不論退火長短）。
Stage 2 G1 ruling（B2 升格部署候選）不變。後續 = Stage 3（distill-then-finetune）
或依用戶裁決。

## §1 主結果對照（argmax；net bps/day @1×，1min replay_1x taker 7bps/side）

| 量 | F3 3M（Stage 2） | **F3 6M（本輪）** | F4 3M（Stage 2） | **F4 6M（本輪）** |
|---|---|---|---|---|
| 週期 ckpt 正/總 | 1/18（+7.9 孤立） | **0/36** | 0/18 | **0/36** |
| 週期 ckpt 中位 | ≈ −47 | **−56.2** | ≈ −47 | **−49.8** |
| best 存檔重放 | +52.6 @2.21M（gate PASS*） | **+20.2 @0.74M**（gate FAIL：conc 0.655；< AL +28.5） | −14.9 @2.13M | **−5.4 @0.41M** |
| final 重放 | −99.6 @3.01M | −36.3 @5.90M（proxy†） | −12.8 @3.01M | **−47.2 @6.01M** |
| fold-win | 0 | **0** | 0 | **0** |

\* Stage 2 Addendum 已重定性為選擇偏差實證（train −19.8、鄰點 −78/−47、跨 fold 12/12 死）。
† F3 run 漏帶 `--run.save_final_model true`（工程遺漏，F4 已補），以最後週期 ckpt @5,898,240 作 final proxy。

疊圖（按退火進度分數 steps/anneal_end 對齊）：[stage2b_anneal2x_overlay.png](stage2b_anneal2x_overlay.png)
——兩種時程在兩 fold 上型態相同：高變異游走、幾乎全負、與 B2/AL 差距整條曲線未收窄。

## §2 預登記預測對照（§E，2026-08-17 先押後測）

| # | 預測 | 實測 | 判定 |
|---|---|---|---|
| P1 | 無 fold-win | 0/2（所有 79 列 fold_win=False） | ✓ |
| P2 | 曲線仍高變異游走、無 ≥3 連續正格點帶 | 72/72 週期 ckpt 全負（0 個正格點，遑論帶） | ✓ |
| P3 | demo 一致率三點 ≈ 獨立基線 | F3：+3.3/+1.3/−0.3pp；F4：−0.2/+1.0/+1.0pp（vs 55% 判準線） | ✓ |
| P4 | train 段重放仍全負 | 大體 ✓；**唯一例外** F3 best@0.74M train **+11.0**（完整 rollout 無破產）——但該讀數 < AL、鄰點不穩、非 split-selection 選中模型，無經濟意義 | ✓（帶注記） |

## §3 反選擇偏差三件套（L-S2-04 首次全套執行）

| 件 | F3 6M | F4 6M |
|---|---|---|
| (a) split-selection（前半選、後半判） | 選 @1.15M（h1 +42.3）→ **h2 −51.8** | 選 best@0.25M（h1 +10.5）→ **h2 −44.0** |
| (b) 鄰點穩定（±1 格點同號） | best@0.74M 鄰點 −17.9 / −53.0 → **FAIL** | best@0.41M 為 best-save 非格點；最近格點 @0.33M −42.9 / @0.49M −26.0 → **FAIL** |
| (c) train 段重放為正 | best@0.74M **+11.0**（唯一過此件者） | best@0.41M −7.0 → FAIL |

三件皆過者：**0 個模型**。h1/h2 逐 ckpt 明細見 [stage2b_split_selection.tsv](stage2b_split_selection.tsv)
——h1 與 h2 符號翻轉頻繁（F3 39 顆中 h1 正的 7 顆裡 6 顆 h2 為負），正讀數在半段間不轉移，
再次坐實 Stage 2 Addendum 的 winner's curse 診斷。

## §4 次級觀察（記錄，非 gate）

1. **時程拉長把「best」推向更早**：3M 版 best 落 1.5–2.2M（退火尾）；6M 版 best 落
   0.41–0.74M（退火早段，p_start 尚 ≈0.015+）。時間越長，on-policy 放血把 valid 讀數
   壓得越低，best-on-valid 便來自「還沒學壞」的早期——與「拉長退火讓 demo 增益自持」
   的假說方向相反。
2. **破產時鐘後移但未解除**（[stage2b_train_replay.tsv](stage2b_train_replay.tsv)）：
   6M/F3 早段 ckpt（0.74M/1.47M）train 段完整 rollout 無破產（3M 版 12/12 全破產）；
   但退火後段（3.11M/5.90M/final）仍提早破產終止（F4 final 僅 18k/133k bars）。
   reward 退化（episode 級 ≈ −10.8 常數）依然是主導病灶，僅發作時間隨時程稀釋。
3. **熵仍無塌縮**：兩 run 全程 ≈ ln3（first/mid/last −1.096/−1.089/−1.085），與 3M 版同
   ——L-S2-02（15MIN env 無熵崩潰）在 6M 尺度複現。
4. demo_forced_frac 0.2295 → 0 線性於 [0, 3M]，TB 實測與 schedule 吻合（覆寫生效驗證）。
5. 會計：提早破產 rollout 一律以截斷覆蓋段判讀（Addendum §B-7 慣例）。

## §4b Per-checkpoint P&L 分解：多/空分邊 × 持倉早/中/末期（2026-08-18 追加）

> [stage2b_decompose.tsv](stage2b_decompose.tsv)（129 列 = 6M 36+36 週期 ckpt + 3M 18+18 全補測
> + best/final 存檔；valid 段、1min 同儀器；工具 [stage2b_scripts/decompose_s2b.py](stage2b_scripts/decompose_s2b.py)，
> 方法同 Addendum decompose）。gross 分邊/分相位不含成本；cost drag = gross − net。

**週期 ckpt 中位數（valid，bps/day）**：

| fold/run | net | gross | 多邊 | 空邊 | 早期 | 中期 | 末期 | cost drag | 空邊正 ckpt |
|---|---|---|---|---|---|---|---|---|---|
| F3 3M | −47.7 | +5.7 | +14.9 | −7.4 | −8.2 | −0.2 | +17.8 | 56.3 | 7/18 |
| **F3 6M** | −56.3 | −9.2 | **+7.5** | **−15.9** | −8.2 | **−13.0** | +6.4 | 45.1 | 9/36 |
| F4 3M | −49.8 | +3.5 | +13.7 | −9.6 | +0.4 | −6.9 | +1.1 | 50.7 | 5/18 |
| **F4 6M** | −49.9 | −0.8 | **+9.5** | **−11.1** | −6.3 | **−11.6** | +13.9 | 50.7 | 6/36 |

**訓練進程三分段趨勢（F3 為例，週期 ckpt 中位）**：多邊 gross 隨訓練單調衰減
（3M：+26.8→+13.8→+5.7；6M：+17.6→+6.0→**+1.0**）；空邊 6M 中段惡化至 **−30.3**
（3M 同期 −11.5）；6M 末段（4.1–5.9M）連唯一正相位「末期」都轉負（−13.0）。

讀法：
1. **第一死因仍是換手成本**——cost drag 45–56 bps/day，而 gross 分量全部在 ±10–30
   bps/day 級；就算分邊/分相位全修好，net 也只在零附近。時程拉長未改變此結構
   （6M/F3 drag 略降 45.1 純因持倉略拉長 105→124 min，被 gross 同步縮水抵銷）。
2. **分邊：空（賣）邊是持續的 gross 出血源，且 6M 惡化 ~1.5–2×**（F3 −7.4→−15.9；
   win_short 0.41–0.43 恆低於多邊）；**多（買）邊 gross 恆為小正但隨訓練衰減**，
   6M 練越久縮越多（末段 +1.0 ≈ 歸零）——多邊的正貢獻本質是 2021 牛市 beta 殘餘，
   訓練越久策略越偏離「單純持多」反而流失。
3. **相位：進場時機差是跨時程不變式**——持倉早期一貫為負（−6~−24）、末期是唯一
   穩定正相位（spell 尾段靠趨勢回撈）；6M 額外把**中期拖成顯著負**（F3 −0.2→−13.0、
   F4 −6.9→−11.6），F3 末段訓練連末期優勢也消失。
4. best 存檔對照：3M best@2.21M 是「全分量皆正」的異常尖峰（L+71/S+21/三相位全正）；
   6M best@0.74M 的 +20.2 幾乎全靠末期（+88.7，早/中皆負）——結構上更接近
   「牛市 spell 尾段搭車」而非時機技能，與其 sub-AL 定性一致。

結論：6M 沒有任何一個分量改善——空邊更負、多邊更弱、中期轉負、末期優勢衰減；
死因排序（成本 > 空邊 > 進場時機，Addendum §B-6）在 2× 時程下保持且各項小幅惡化。

## §5 裁決與後續

- **Stage 2b 收口（NoGo）**：四判準全不成立 → 時程軸關閉。A0-6M 歸因臂與 seed 複製
  依預登記不啟動（無訊號可歸因）。
- Stage 2 既有結論全部保持：B2（τ0.6 監督執行器）部署候選地位不變；
  R-S2-A1F3 = 選擇偏差實證（Addendum 重定性）。
- **後續**：Stage 3（distill-then-finetune：B2 行為蒸餾起點 + KL 錨 +
  bankruptcy_threshold 0 + shaping 移除/消融 + 3 seeds + split-selection 選模）
  或依用戶裁決。

## Lessons

- **L-S2-05**：DQfD 退火時程（3M→6M steps、退火 1.5M→3M，2×）不是 Stage 2 失敗的
  解釋變數——72 顆週期 ckpt 全負、demo 一致率在退火中/尾/終態三點皆 ≈ 獨立基線、
  best-on-valid 反而前移至退火早段。「拉長示範注入」不改變 on-policy PPO 在此
  reward 幾何（episode 級近常數 + 換手成本 drag）下的放血終態；時程軸與
  demo-forcing 注入強度軸一併關閉。修 reward 幾何（bankruptcy/shaping）屬 Stage 3
  範圍，不得再以時程消融替代。

## 產出

- [stage2b_results.tsv](stage2b_results.tsv)（79 列：2 run ×（36 週期 + best 存檔 + final/proxy））
- 三件套 TSV + [stage2b_anneal2x_overlay.png](stage2b_anneal2x_overlay.png)
- 訓練：`saved_models/s2b_a1_{F3,F4}_s42_6M/`（F3 20:50–23:33、F4 23:37–02:27，各 ~2.8hr）
- 量測腳本：[stage2b_scripts/](stage2b_scripts/)（demo_agreement / split_selection /
  train_replay_s2b；方法同 [stage2_addendum/scripts/](stage2_addendum/scripts/)，split 版增 h1/h2 分段）
