# PROMPT — well_bcretest1 收尾（P3 break-even 篩子 × (b) 隨機起點建議預設 × (c) 結案合併）

> 用戶 2026-09-21 裁決：延續 well_bcretest1，執行 (a) P3、(b) `run.random_episode_start` 建議預設、(c) closure / baseline / 記憶 / 合併。
> 承接：P1 + supp-2、P2 已完成於 **worktree `.claude/tmp/wt-well-bcretest1`（branch `worktree/well-bcretest1`，base `autoresearch`，9 commits：217d77a spec → 38def8c / a2e7a3e P1 工具 → 80db5ec P1 exp → 9ed6411 env flag → 170e331 量測工具 → c509814 / f90ea88 種植標籤 → 6092b5a P2 exp）**。所有操作在該 worktree 內進行；Datas / .venv / oracle_signals 已 symlink。
> 執行前讀：`autoresearch/well_bcretest1/{design,research_tree}.md`、`reports/wbr1_p1_sep.md`（含 §8 supp-2）、`reports/wbr1_p2_bc_retest.md`、`autoresearch/_common.md`、baseline §B/§C 的 L-S6B-01/02/03、L-WTS1-01、L-AU1-01、L-LH1-01；記憶 project_well_bcretest1、feedback_math_notation_style、feedback_selection_convention、feedback_index_slimming。
> 敘述風格：沿 feedback_math_notation_style——假設與結論寫成符號與不等式（X 觀測、φ dataprocess、F = φ(X)、Y 標籤、μ / c / h / W）。討論切磋方式推進；每段給讀數 + 判讀 + 不同意之處。

## 已凍結的事實（不得回改）
- **P1**：I(Y₆ᵦ ; φ(X)) ≈ I(Y₆ᵦ ; X) ≈ I(Y₆ᵦ ; vol)。FEAT − VOL = +0.003；σ 標準化 raw −0.036～−0.043（儀器缺口：拿掉 vol 水位）；補回 log σ₂₄₀ + ATR15 後 raw ≈ FEAT ≈ VOL（帶內）；COMB 無互補；凍結規則 `mixed`、機制 C-A（post-hoc 標記）。
- **P1 supp-2（種植標籤）**：φ 對位置 / 動量 / 相對 vol 無損（≥ 0.96）；**絕對 vol 水位 0.87、3 根實體 0.91、15 根影線不對稱 0.85**（φ 有損 0.09–0.13）；丟掉的形狀與 Y₆ᵦ 無關。
- **P2**：隨機起點後 train 10 窗 recall@3 / chance 中位 0.78–1.06、valid ≈ 1×（P2-1 ✓）；固定起點前 50k ρ 25.8 / 11.4 → 0.6–1.7、agree 0.90 → 0.31–0.42（P2-2 ✓）；best1310k 久抱型 7 轉換/日（P2-3 部分 ✗）；經濟三口徑 rs = ref（ladder-argmax −60.6 vs −63.8、median 總損益 −15.0k vs −15.6k、破產 17/18）。eval `initial_balance` = 10,000 ⇒ Best `2955` = −70 %、`1999` = 破產。結論：6b 教材的 BC = 背得起、學不會；三個旋鈕（起點 / obs / bc_weight）皆已量為零，不再投訓練算力。

## (a) P3 — break-even 篩子入 `_common.md`（純文件，~40 分鐘）
1. 在 `_common.md` §3（RL 設計要領 Gate）之後新增 **§3.2「持有長度 break-even 篩子（P-ECON-01）」**：
   - 不等式 μ·W > 2c + h·W ⇔ **W > W* = 2c / (μ − h)**（μ 漂移、c 單邊成本、h 持倉成本，bps/h；W 持有小時；μ ≤ h 時 W* = ∞）。
   - 表：μ ∈ {0.3, 0.7, 1.5} × c ∈ {maker 2, taker 7} × h ∈ {0, 0.02, 0.1}（值：μ0.3 → 13.3/14.3/20.0 | 46.7/50.0/70.0；μ0.7 → 5.7/5.9/6.7 | 20.0/20.6/23.3；μ1.5 → 2.7/2.7/2.9 | 9.3/9.5/10.0）。
   - 來源註記：μ = W1 bps/day ÷ 24（dev 均值 ≈ 0.7、弱年 0.3、順勢好年 1.5；引 well_gen1 / rulelib P3 高原）；h ≈ 0.02 = wf1 funding 拖累 1.66 %/yr ÷ 8760；h = 0.1 = 保證金利息 + 高費率情境；c：L-S6M-01 maker 有效成本 ≈ taker（逆選擇），故 gate 一律以 taker 7 報、maker 併報。
   - 條款：**任何新提案（井 / 臂 / cell）在 design.md 預註冊時先報 (μ, c, h, W) 並過不等式**；μ 須以 placebo 配對的**條件均值**報（不得以全樣本均值頂替；引 L-WTS1-01 順勢子集 μ 未增大）；**先探討持倉成本 h 之下的可行性，避開 h 的方法（現貨對沖、收 funding 腿、保證金最小化）列為後續提案類別**，不與方向提案混列。
   - 事後對照表（一行一井）：S6 15min、wsat1、wts1、wv1、s6_maker1 各自的 (μ, c, h, W) 與 W*，顯示皆 W < W*（把死因統一成同一條不等式）。
2. baseline.md §C 新增 **L-WBR1-01**（一行索引，長文住 closure）：內容 = P1 + supp-2 + P2 三段結論；§B 飽和軸新增「6b 教材 BC 注入（起點 / obs / bc_weight 三旋鈕）」與「raw-vs-feature 於成本倍數標籤」；§D（若有 open thread 欄）新增「v5 保留未正規化 log σ 通道（φ 對絕對 vol 水位只保留 0.87）」。
3. commit：`docs(common): P-ECON-01 holding-length break-even filter` 與 `docs(baseline): well_bcretest1 — L-WBR1-01, saturated axes, open thread` 分開。
4. STOP → 報讀數。

## (b) `run.random_episode_start` 建議預設（零算力，~10 分鐘）
- **不改 yaml、不改 params 預設**（用戶 2026-09-21 裁決前的建議：只記錄）。在 closure.md「儀器產出」段與 baseline §B 寫明：**6b / S5 家族任何後續 BC / DQfD 訓練應開 `--run.random_episode_start true --run.min_episode_len 50000`**，理由 = 固定起點下 π 學到 π(a|t)（L-S6B-03）；並註記：開啟後新臂與舊 G3 臂不再逐 bit 可比（起點分佈不同，跨 campaign 比較須重跑對照）、eval / valid env 不受影響（smoke 已證）。
- 若用戶在新對話裁決「改 yaml」：只改 `configs/btcusdt_1min_s5.yaml` 的 `run:` 段加兩行，跑 `tools/mcts_oracle/test_wbr1_random_start_smoke.py --part a` 確認舊路徑（flag 關）SHA-256 不變、`--part b` 確認開啟行為；commit `config(s5): random_episode_start default on`；不重訓。

## (c) 結案與合併（~1 小時）
1. `autoresearch/well_bcretest1/closure.md`（< 3 KB，沿 well_trendsess1 格式）：裁決表（P1 GateFail-mixed / supp-2 Record / P2 GateFail）、預測對照（P1-0～P1-5、P2-1～P2-3）、可帶走的事實（① I(Y₆ᵦ;X) ≈ I(Y₆ᵦ;vol)，φ 有損但丟的與 Y₆ᵦ 無關；② 克隆率 = 起點記憶，隨機起點後 ≈ chance；③ 經濟三口徑不動、破產下限復現；④ 儀器：raw 視窗正規化須保留 scale 標量、克隆率標準儀 = `s6b_transition_timing --train-windows --shift-null`、eval initial_balance 10,000 口徑）、open thread（log σ 通道；ASIA maker 複驗不在本井）、飽和軸、工具清單、角色反思一段（儀器工程師角度的盲點：找漏水不找水；下一井建議換「組合經理」角度從已知水源 S 往回問 μ↑ / h↓ 的條件）。
2. research_tree.md 補 P3 節點與 closure 節點；`wbr1_results.tsv` 補 wbr1_p3 行（decision = Keep，report_link = `../_common.md#32`）。
3. 記憶同步：更新 `project_well_bcretest1.md`（狀態 → 結案、合併 hash）、MEMORY.md 一行；如有新 feedback（用戶對 (b) 的裁決）另存。
4. 合併：`git checkout autoresearch && git merge --no-ff worktree/well-bcretest1 -m "merge: worktree/well-bcretest1 into autoresearch"`，`git worktree remove .claude/tmp/wt-well-bcretest1`（先確認 symlink Datas / .venv / oracle_signals 為 untracked、不會被 commit），`git branch -d worktree/well-bcretest1`。**程式碼 commit（9ed6411 env flag、170e331 量測工具、38def8c / a2e7a3e / c509814 工具、smoke）依 §12.3 之後由用戶決定是否 cherry-pick 進 main**，本輪不動 main。
5. 最後回報：closure 摘要 + 合併 hash + 哪些 commit 可升 main + 下一井候選一句話（組合經理角度：從 S 往回找 μ 條件性 / h 消除結構，先過 P-ECON-01）。

## 紀律
零 frozen 讀取；零訓練；預測與已凍結事實不回改；spec / code / exp / docs 分層 commit；worktree 內操作、不 cd 回主 repo（除合併步驟）；索引檔瘦身（baseline / MEMORY 只留 ID + 一句話 + 連結）。
