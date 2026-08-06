# Reward Dist v3 — Walk-Forward 分割 + 遲滯門檻選模 + 監督臂 WF 復測

> 規格：[PROMPT_reward_dist_v3_wf_hysteresis.md](../PROMPT_reward_dist_v3_wf_hysteresis.md)（2026-08-05 立案）。
> 產出時間：2026-08-06。前作：[reward_dist_5arm.md](reward_dist_5arm.md)（v1）、[reward_dist_5arm_v2.md](reward_dist_5arm_v2.md)（v2）。
> 執行位置：worktree `worktree-target-state-v2`；seed 42 單 seed；test 2022+ 凍結未讀。

## TL;DR

**封口輪結論：v2 的單切分結論在 walk-forward 下成立；遲滯進 eval 選模「改變選哪個 checkpoint、不改無可交易訊號的終態」；監督臂 WF 復測方向經濟讀數四 fold 一致 ≈0。mcts_oracle 結案結論不變，重開條款不觸發。**

- **臂 A**：遲滯執行 F1/F4 全段零交易（p_dir 永不過 0.60）、F2 負值破產路徑；**F3 出現本輪唯一過 guard 正帶（a_hyst_n0.60 +0.0457 bps、112 trades、shift-null p=0.000）——但雙對照 1/2（輸 always-long 18×）且歸因集中度崩壞（2021-01 單月 = 總累積的 187%，2021-05 回吐 −15,242 bps、env 複利在此破產），重開條款不觸發**。
- **選模面新知識**：遲滯 eval 在 F2/F3 確實選出中後期、正 eval-Sortino 的 checkpoint（983K/3.93、2.79M/5.46），不再是 argmax 下的首評-0 checkpoint——「best 不是為 MSP 設計」的疑慮已正面回答：**選模對齊後選擇確實改變，重放終態不變**。
- **臂 B**：MSE 可轉移性 fold 異質（F1 贏 mean-baseline 0.62<0.94；F2/F3/F4 anti-transfer 1.5–4.5×），但**方向經濟讀數四 fold 一致死平**：gross −0.5~+1.3 bps、dir_hit 0.499–0.502、margin sweep 全分位平坦 ≈0.50、net −18~−32 bps（成本支配）。v2 的「anti-transfer」修正為「幅度可擬合、方向不可」——瓶頸仍是方向資訊（根因 A），且不是切分運氣。

## §0 切分語義修正（規格假設 vs 實測）

- 規格假設 valid =（train_end, test_start）區間 → **實測不符**。DataLoader 實際語義（`load_data.py prepare_all_data`）：
  `train_full = Date < train_end_date`；`train = train_full[:int(N·rate)]`；`valid = 其餘尾段`；`test = Date ≥ test_start_date`。
- 適配：per-fold CLI 覆寫 `train_end_date`（= fold valid 結束次日）+ **精確 `train_valid_split_rate`** 使 `int(N·rate)` 正落 fold 邊界（[wf_folds.json](../wf_folds.json)；以 v2 cache 4,044,629 bars 逐 fold 驗證，v3_mtf cache 同 bar 數同起點故兩臂通用）。`test_start_date` 維持 2022-01-01。
- **縫隙 gate（硬 gate）PASS**：union(D60_train, D60_valid) 2,292,328 列零重複；F2 縫 60 bars（2020-09-09 10:36–11:35，原 train parquet 尾端 D 根）＝規格預期；F4 尾端 60 bars（2021-12-31 23:00–23:59）＝label 宇宙尾端固有無效（v2 同剔除）；F1/F3 零空洞。剔除列不入任何 fold 指標；fold universe 內部原生分鐘縫（4–5 處/fold）於重放中 r=0 處理。

| Fold | train_end_date | rate | train bars | valid 區間（bars） |
|---|---|---|---:|---|
| F1 | 2020-07-01 | 0.8262330235 | 1,241,855 | 2020-01-01→06-30（261,178）含 2020-03 崩盤 |
| F2 | 2021-01-01 | 0.8503143491 | 1,503,033 | 2020-07-01→12-31（264,588）含切分縫 |
| F3 | 2021-07-01 | 0.8717552467 | 1,767,621 | 2021-01-01→06-30（260,037）牛頂+5月崩跌 |
| F4 | 2022-01-01 | 0.8845797626 | 2,027,658 | 2021-07-01→12-31（264,570）≈v2 valid 尾段 |

## §1 Smoke 硬 gate（開訓前，全過）

1. **flag=0 位元級回歸**：50K 短訓 ×2（baseline code vs 本輪 code），確定性 eval 配置（train_end 2018-01-01 + valid_segment_ratio 1.0 + interval 1）下 57 個 scalar tags（time/* 除外）**位元級一致**。附註：預設 1/12 隨機 eval 片段在跨進程間不重現（eval env RNG 未播種，既有行為、非本輪引入；v2 smoke 的 interval=10 下 50K 無 eval 事件故未觸及此路徑）。
2. **flag=0.6 重放一致**：eval 遲滯迴路 ↔ `threshold_hysteresis_rollout` 同 checkpoint 同段逐 bar 全等（ts/action/position）；n=0.34 強迫 38 筆進出場 + 破產終止點亦全等（狀態機全分支實測覆蓋）。
3. **狀態機單元測試 20/20**（`test_hysteresis_semantics.py`：進場/續持/出場/反手/遲滯 ≥ vs > 邊界/mask fallback）。

實作：`modules/hysteresis.py` 單一事實來源；`run.eval_hysteresis_n`（預設 0.0=關）>0 時 `MaskableEvalCallback` 以遲滯執行器取代 argmax `evaluate_policy`，metric 計算在執行後軌跡上，train env 不動（commit `c43ba91`）。

## §2 臂 A — RL WF 重訓 + 遲滯進 eval 選模（n=0.60）

### 2.1 fold×臂總表（統一 step_pnl 單利引擎；引用以 `wf_F{1..4}_summary.tsv` 為準）

| Fold | b_oracle | always_long | a_argmax(best) | a_final | hyst n0.60 | n0.65 | n0.70 |
|---|---:|---:|---:|---:|---:|---:|---:|
| F1 mean bps | +138.14 | +0.757 | −0.037(37tr) | −0.073(64tr) | **0(0tr)** | 0(0tr) | 0(0tr) |
| F2 mean bps | +90.11 | +1.982 | −0.086(69tr) | −0.080(65tr) | −0.089(94tr) | −0.078(56tr) | +0.009(10tr‹g) |
| F3 mean bps | +261.51 | +0.841 | **+0.036(59tr,p=.02)** | +0.007(13tr‹g) | **+0.046(112tr,p=.000)** | −0.024(100tr) | −0.012(86tr) |
| F4 mean bps | +122.37 | +0.640 | −0.007(12tr‹g) | −0.058(26tr‹g) | **0(0tr)** | 0(0tr) | 0(0tr) |

（‹g = 低於 50-trade guard；p = circular-shift null p-value，僅正且過 guard 臂計算）

### 2.2 選模面：遲滯 eval 選出的 best checkpoint 確實不同

| Fold | best @ steps | best eval Sortino | 判讀 |
|---|---:|---:|---|
| F1 | 163,840 | 0.000 | 首評 checkpoint（同 v2 argmax 型態） |
| F2 | 983,040 | **3.927** | 中期、正 Sortino——遲滯執行器在 eval 片段有真實交易 |
| F3 | 2,785,280 | **5.464** | 後期、正 Sortino |
| F4 | 163,840 | 0.000 | 首評 checkpoint |

「best 不是為 MSP 設計」（v2 追問開口 #2）正面回答：**把遲滯放進選模迴路後，一半 fold 的選擇確實改變（選出會被遲滯執行器觸發的 checkpoint），但全段重放終態不變**——F2 的 3.927 全段重放 −0.089 bps 且 35,664 bars 破產（eval 片段虛高第四度重現，L-D09/L-RD-V2 型態）；F3 見 §2.3。

### 2.3 F3 正帶歸因裁決（本輪唯一字面觸發；[wf_F3_attribution.tsv](wf_F3_attribution.tsv)）

a_hyst_n0.60：+0.0457 bps、112 trades（過 guard）、**circular-shift null p=0.000**（200 shifts 全不及觀測值）→ 預登記條款字面觸發，進入雙對照：

| 對照/歸因 | 讀數 | 判讀 |
|---|---:|---|
| always-long 純 beta | **+0.8426** | 觸發帶 +0.0457 = beta 的 **5.4%**——輸 18× |
| 同淨曝險常數 beta 期望 | +0.0022 | 觀測為其 20×——**非靜態 beta**（與 v2 keep-prev 假象不同源） |
| 組成 | L/S/F = 0.26%/0%/99.7% | 682 個 active bars（0.26% 覆蓋），active-mean +41.9 bps/bar |
| active-bar 分佈 | q01 −2,857 / q99 +3,619 bps | 42.5 曝險下的極端波動彩票座標；279 bars 單根 <−100bps |
| **歸因集中度** | 2021-01 = +22,161 bps = 總累積 +11,882 的 **187%** | 2021-05 回吐 −15,242 → **過 L-TM01 集中度 ≥50% 紅線失敗** |
| env 複利對照 | **破產**（PV 10000→1,338 @ bar 201,857/264,510） | 單利正 + 複利歸零並存：左尾在複利座標下致命 |
| 跨 fold 轉移 | F1/F4 零交易、F2 −0.089 | **1/4 fold 孤例**，單 seed |

**裁決：重開條款不觸發**。正值本質 = 高門檻極稀疏進場恰好命中 2021-01 的高波動分鐘序列（timing 相對自身 null 為真，但經濟量級為 beta 的 5%、複利座標下同軌跡破產、單月集中、跨 fold 不轉移）。a_argmax F3（+0.036、p=0.02）同歸因同判。另 F2 n0.70 +34% env 複利終值為 17 個持倉 bar / 5 筆 2–5 分鐘極短單的彩票路徑（10 trades ‹ guard，無宣稱資格）。

**caveat（判讀必引）**：遲滯執行下 p_dir 被持倉維度自我強化（v2 追問輪已證的 position-feedback 污染）——F3 的 682 個 active bars 中續持 bars 的 p_dir 讀數非獨立證據。

### 2.4 v2 單切分 ↔ WF 對照（a′ 臂）

| 量 | v2（單切分，3 seeds） | v3 WF（seed 42 × 4 folds） | 判讀 |
|---|---|---|---|
| best 終態 | s42 純 FLAT 零交易；s0/s123 78/53 trades 數天破產 | 12–69 trades；F1/F4 全段存活（近 FLAT）、F2/F3 破產或 ≈0 | 同一 ≈0 量級類 |
| mean bps | −0.015 ~ −0.032 | −0.086 ~ +0.046 | 同量級 ≈0，正值歸因否決 |
| 遲滯 rollout | （追問輪 off-label：全負/零） | eval 選模對齊後：F1/F4 0 trades、F2 負、F3 見 §2.3 | anti-transfer 非切分運氣 |

## §3 臂 B — 純監督 MSE 臂 WF 復測（8,000 steps/fold，seed 20260805）

### 3.1 per-fold 雙讀數（全 valid；per-fold curve 見 `wf_dumps/*/vstar_supervised_curve.tsv`≈scratchpad；重放以 `wf_F*_summary.tsv` 為準）

| Fold | mean-baseline MSE | final MSE / agree | bestagree（步數）MSE / agree | final dist S/F/L | bestagree dist S/F/L |
|---|---:|---|---|---|---|
| F1 | 0.943 | 0.675 / 0.440 | (5000) 0.620 / 0.458 | 56/12/32 | 53/9/38 |
| F2 | 0.265 | 1.194 / 0.390 | (1500) 0.985 / 0.465 | 38/23/40 | 63/8/29 |
| F3 | 0.991 | 3.289 / 0.382 | (1000) 2.740 / 0.432 | 42/24/33 | 50/14/36 |
| F4 | 0.236 | 0.467 / 0.361 | (3500) 0.355 / 0.448 | 49/28/23 | 75/11/14 |

| Fold | final gross/net bps（trades） | bestagree gross/net bps（trades） | dir_hit |
|---|---|---|---:|
| F1 | −0.53 / −31.7（17,479） | +0.17 / −31.1（16,943） | 0.499–0.500 |
| F2 | +0.37 / −24.1（15,098） | −0.13 / −32.0（17,038） | 0.500–0.501 |
| F3 | +0.42 / −29.4（18,675） | +1.29 / −28.4（17,047） | 0.500–0.502 |
| F4 | +0.41 / −17.7（12,185） | −0.18 / −18.0（10,852） | 0.501–0.502 |

### 3.2 判讀（v2 開口 #3 的三個子問題）

1. **anti-transfer 是切分運氣還是結構？→ 修正為「幅度/方向分離」**。MSE 面 fold 異質：F1 模型贏 mean-baseline（0.62 < 0.94，正轉移）、F2/F4 輸 1.5–4.5×、F3 輸 2.8–3.3×（v2 的 2.32 落此型）——**MSE anti-transfer 是 regime 相依的，不是普遍結構**。但**方向面四 fold 完全一致**：gross ≈0（−0.5~+1.3 bps，對照 oracle gross +142~+368）、dir_hit 0.499–0.502、margin sweep 六分位全平坦（`wf_F*_sup_margin.tsv`）。瓶頸不在「V* 幅度不可學」，在**方向資訊不存在於 observation**——根因 A 的監督面第三度背書。
2. **偏置是否追著 train regime 跑？→ 否，checkpoint 敏感性大於 regime**。SHORT 佔比 final 38–56%、bestagree 50–75%，同 fold 兩 checkpoint 差可達 26pp（F2：38→63；F4：49→75），無隨 expanding train 窗的單調結構。v2 的「SHORT 47% = train regime 印記」修正為：**偏置是訓練動態噪音，非穩定 regime 記憶**。
3. **任一 fold agree>0.55 且 gross 顯著正？→ 無**（max agree 0.465；gross max +1.29 未配顯著性、net 全深負）。預測 4 未觸發。

## §4 方法與忠實度

- 訓練：冠軍 CLI（lr 3e-4 / clip 0.10 / vf 0.3 / ff 256 / dropout 0.2 / 3M steps / noES）；`btcusdt_1min_target_state.yaml`（臂 A，v2 cache）與 `btcusdt_1min_v3mtf_auxhead_target_state.yaml` 同構骨架（臂 B，v3_mtf cache）；seed 42（A）/20260805（B）；全程 sequential 單一訓練進程；臂 A ~95 min/fold、臂 B ~25 min/fold。
- eval 遲滯：n=0.60 固定；eval 片段沿 v2 預設 1/12 隨機片段（選模程序與 v2 同構、僅執行器不同）；metric = sortino（config 原設）。
- 重放：v1/v2 統一 step_pnl 單利引擎（exposure 42.5、297.5 bps/leg、清算不建模 a fortiori）；fold universe 取自 parquet 聯集、−1 列剔除、縫界 r=0。
- dump：mode="eval" 全 fold valid；破產護欄終止照實記錄，其後 bars=FLAT；`predict_action` vs `action_type` 分歧率 F1/F2/F4=0、F3≤0.00006（破產邊緣開倉失敗，v2 同型）。
- 已知縫隙：①單利/複利座標分歧（F3 n0.60 單利 +1.19 vs env 複利破產；F2 n0.70 複利 +34% vs 單利 +0.24——兩向皆有，報告雙讀數並列）；②eval env RNG 跨進程不重現（§1.1 附註，fold 內選模一致性不受影響）；③臂 B margin 為回歸差值置信度，僅作 v2 對照沿用、不作 MSP 級宣稱（feedback_confidence_msp_standard）；④單 seed 預算設計，fold 間一致性即穩健性代理。

## §5 預登記預測對照（先押注後對答案）

| # | 預測 | 實測 | 判定 |
|---|---|---|---|
| 1 | 各 fold best 收斂 FLAT 點質量或極少交易 ≈0；遲滯選模改變「選哪個」不改「無訊號」終態 | best argmax 12–69 trades、−0.086~+0.036；F2/F3 選出中後期正 Sortino checkpoint 但全段重放仍 ≈0/破產 | ✓ |
| 2 | 遲滯全 fold 無過 guard 正帶；若正+guard+雙對照 → 登記重開 | F3 n0.60 正+guard+shift-null p=.000 **字面觸發**→ 雙對照 1/2（輸 always-long 18×）+ 集中度 187% 單月 + env 複利破產 → **否決** | 觸發後否決（v2 預測 3 同型重演） |
| 3 | 臂 B 每 fold anti-transfer；偏置隨 train regime 移動；WF 平均不改結論 | MSE anti-transfer 僅 3/4 folds（F1 正轉移）；偏置 checkpoint 敏感非 regime 單調；方向讀數四 fold 一致 ≈0 | 部分 ✓（結論不變、機制修正） |
| 4 | 臂 B 任一 fold agree>0.55 且 gross 過 guard 顯著正 → 登記檢視 | max agree 0.465；未觸發 | ✓ 未觸發 |
| 5 | 除非 2/4 觸發，不改結案結論；本輪=封口輪 | 2 觸發後否決、4 未觸發 | ✓ 結論不變 |

## §6 結論

1. **切分穩健性封口**：v2 單切分的全部核心結論（RL 臂 ≈0、FLAT ≈ 成本座標最優反應、資訊差=全部缺口）在 K=4 walk-forward 下逐 fold 成立。anti-transfer 不是 2020-09 切分縫的運氣。
2. **選模對齊封口**：遲滯門檻進 eval 迴路後，選擇行為真實改變（F2/F3 選出正 eval-Sortino 的中後期 checkpoint），但無一 fold 的全段重放改變終態——「off-label best」疑慮排除，**問題不在選模，在訊號**。
3. **F3 正帶 = 高門檻稀疏進場的單月波動彩票**：非 beta（同淨曝險期望 20× 差）、非全期 timing edge（187% 集中於 2021-01、May 回吐、複利破產、跨 fold 不轉移）。重開條款不觸發。**L-RD-V3：稀疏進場策略的 shift-null 顯著性必配歸因集中度檢查（單月/單事件 ≥50% 即棄）——null p=0.000 單獨不構成 Go**。
4. **監督臂機制修正**：「anti-transfer」細化為「幅度 regime 相依可擬合、方向普遍不可」；SHORT 偏置為訓練動態噪音非 regime 印記。監督鏈對 observation 方向資訊瓶頸（根因 A）的第三面背書。
5. **方法學資產**：`run.eval_hysteresis_n` flag（預設關、三重 smoke 驗證）與 per-fold WF 重放工具鏈（`wf_folds.json` 精確 rate 適配 + 縫隙 gate + 自動 shift-null）可重用於後續任何 BTC 1MIN walk-forward 量測。

## 產出

- 報告本檔 + [reward_dist_wf_hysteresis_curves.png](reward_dist_wf_hysteresis_curves.png)（2×4 fold 疊圖）
- `wf_F{1..4}_summary.tsv`（fold×臂總表）、`wf_F{1..4}_sup_margin.tsv`（臂 B margin sweep）、`wf_F3_attribution.tsv`（正帶歸因）、`wf_F{1..4}_step_series.npz`
- 工具/flag（commit `c43ba91`）；fold spec（commit `7093c5e`）
- checkpoints：`saved_models/wf_a_F{1..4}/`（best+final）；dumps/rollouts/監督臂 curve+ckpt 於 session scratchpad `wf_dumps/`（v2 慣例）
