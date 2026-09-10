延續 RLHF_Quant autoresearch 研究（branch: autoresearch；上一輪 label_hygiene1 結案 — κ 軸於 6b demo 家族收口 L-LH1-01，並撤回 L-S6B-02 的「1.76× 改善」）。回答與文件用繁體中文，git message 用英文。

先讀：`autoresearch/_common.md` §★ 與 §0 / §1.1；`baseline.md` ⚠️ 與 §C 的 **L-LH1-01 / L-S6B-01~02 / L-S5-01~03 / L-S2-04~05 / L-S4-04 / L-WS1-01 / L-WC1X-01 / L-XO01**；`label_hygiene1/closure.md` 與 `reports/lh1_p4_verdict.md`、`lh1_p1_collin.md`；`btcusdt_1min_mcts_oracle/reports/stage5_g3.md`（**特別是末段「§續跑佇列（2026-08-22/24）」17 臂表**）、`stage6b_g3.md`、`stage6b_g3b.md`；`PROMPT_stage6b.md` §9.3；memory `feedback_selection_convention` / `feedback_frozen_test_discipline` / `feedback_no_parallel_training`。

## 本輪定位

label_hygiene1 結案時留下兩個 open thread，本輪把它們一起做完。**兩軌都是零訓練的稽核，不是新臂。**

### 🔴 先看一件事：上一輪 P4 的線是用 3 個臂畫的，但可用的有 17 個

`stage5_g3_results.tsv` 有 **1,275 列 = 17 個 S5 G3 臂 × 75 列**（`ft/mfe/he` × `d1W{60,300}` × `n{2,3,5}`，缺 `ft_d1W60_n2`），全部 F3 × s42 × 3M、每臂 18 顆 ckpt 梯，`saved_models/s5_g3_*` 亦全部在（57 GB）。`stage5_g3.md` 正文只敘述 3 個臂，但末段「§續跑佇列」已列出 17 臂的 max/median 表——**lh1 P4 只取了那 3 個**，所以「median 口徑下四臂共線 CV 0.08、只有 Track I n=8 臂離群 2.1×」這個結論建立在 3 個 S5 點上。

**這是本輪最主要、最便宜的可證偽點。** §續跑佇列表已可見 `he_d1W60_n3` 的 median 是 **−410.3**，而 6b 的 demo n3 / n8 是 −313.9 / −316.1——**同 W 之下 6b 兩臂在絕對 net 上都比 S5 臂「更不糟」**。若在 17 臂上重估，lh1 的離群結論可能整條翻掉。

**配方可池化已驗證**：`s5_run_g3.sh` 與 `s6b_run_g3b.sh` 逐字同 config（`configs/btcusdt_1min_s5.yaml`）、同 `--network.dqfd_bc_use_weights true`、同 fold/seed 推導，**唯一差異是 demo parquet**（`s5_make_demo` vs `s6b_make_demo`）。故兩家族之間唯一可能的實質機制差異＝**demo 物化（active-0 全額 bc_weight ＋ `n_teach` 取代 `n_dir` 的降權分母）**，而那從未被量測過——lh1 只量了它的 **span**，沒量它的 **權重質量**。

### 🔴 治理紅線（違反即停工）

1. **零訓練、零 RL、零模型 inference、零 frozen 新讀取**（F3 valid = 2021-01-01～2021-06-30，全程 < 2022-01-01）。**不得呼叫 `main.py`，也不得載入 `saved_models/` 下任何 `.zip`**。本輪只讀凍結的 results/agreement TSV、`Datas/` 下的標籤與 demo parquet。
2. **不開新臂、不重開注入軸**（6b §9.5 已用盡）。本輪是對既有凍結產物的稽核。
3. **不覆蓋任何既有檔案**：新輸出一律 `*_au1_*`；凡重算既有已發表數字，必須先通過**逐 bit 對帳 gate**（見 L0 / C0）。不過 → 停工修復。
4. **若 L1 的結論與 L-LH1-01 相衝突，以本輪為準並在 baseline.md 明文修訂**——lh1 是自己上一輪的結論，不得因為是自己寫的就迴護。
5. **Track L1b（載入模型重放）本輪一律不做**，只在 L4 寫明觸發條件供用戶裁決。

用 `/worktree` 開 campaign，目錄 `autoresearch/audit1/`、工具 `tools/mcts_oracle/au1_*.py`（可 import `lh1_common` 的 span/對帳機器、`s5_costmult_labels`、`s5_g2_mi_probe.runs_of`）。執行前檢查無其他 `main.py` / `tools/well_gen` 程序在跑。

---

## 上一輪已確立、本輪視為既有事實（不需重新推導）

1. **三種選模口徑並存且結論方向相反**（L-LH1-01 (f)）：Best-artifact（`*_best` 檢查點）／ladder-argmax（ckpt × executor 梯最大值）／ladder-median。`stage6b_g3.md` 的 n=3「−406」是前者、`g3b` 的 n=8「−231.16」是中者，**「1.76× 改善」已撤回**；n=3 的 ladder-argmax 是 **−63.8、整個比較裡唯一未破產、覆蓋整段 180 天**。
2. **`cover_days` 36–180 天不等** ⇒ bankrupt 截斷下 bps/day **非尺度不變**。這一項 lh1 只點名、未量化。
3. **標籤層座標已備妥**（lh1 P1 機器可重用）：`density_runs`（`runs_of` 的 ±1 段數/fold）、`seg_len_mean`、`span_teach` / `span_act0` / `span_flat`。Track I 臂 span_teach 0.2466、active-0 0.0303、flat 0.7231；錨臂 0.5866 / 0.1641 / 0.2493。
4. **κ 與 active-0 兩個機制的標籤層footprint已被上界**：κ 在 n=8 只能動 ~5 % 的段（Jaccard 0.947）；active-0 佔 3.0 % 的 bar 且隨 n **下降**。故若 22 臂線上仍有殘差，它**不在標籤定義側**。
5. **時段軸空**：good 率逐小時 amp 2.72–3.41 pp **低於** vol-matched 替身中位 4.04–4.62（0/3 超 N2）。
6. **時鐘歸屬檢定的 placebo 現況**（`ws1_p1_dst.tsv` / `ws1_p3_supp.tsv` / `lh1_p3_dst.tsv`）：bookDepth（~151 k 小時列）placebo lag **0/0**、corr 0.967/0.974；極值（64,040 窗）placebo lag 0,0,0,**2**、corr 0.67–0.78；標籤判定（4,276 段）placebo lag **−4, −1, 1, 4, 12** 全散。**三個宣稱的樣本量差 35×，但從未有人算過這個檢定需要多少樣本。**

---

## Track L — 密度–經濟線的 22 臂重估【主軌】

**L0 — 資產盤點 + 對帳 gate**
- 列出所有有 ckpt 梯的 G3 臂：S5 17 臂（`stage5_g3_results.tsv`）、6b 4 臂（`stage6b_g3_results.tsv`）、g3b 1 臂（`stage6b_g3b_results.tsv`）＝ **22 臂**。逐臂報 rows / ckpt 數 / executor 集合 / `early_stop` 分佈 / `cover_days` 分佈。
- **配方同質性 gate（硬性）**：確認 22 臂全部 F3 × s42 × 3M × `btcusdt_1min_s5.yaml` × `dqfd_bc_use_weights true`，且唯一差異是 demo parquet。任一臂不符 → 該臂剔除出池並在報告載明；若 S5 第二波（08-23/24）與第一波不同配方 → **整個 Track L 停工**。
- **對帳 gate**：以本輪工具重算 `stage5_g3.md` §續跑佇列的 17 臂 max/median 表，逐值相符（±0.05 bps/day）；重算 6b 5 臂的已發表 net。不過 → 停工。
- 重算全部 22 臂的標籤層座標（沿用 lh1 P1 機器；S5 側讀 `Datas/s5_labels_F*_valid_d1.parquet` 的 18 欄，6b 側讀 `s6b_labels[_ext]_*`），與 lh1 P4 已算的 5 臂逐值相符。
→ `reports/au1_l0_audit.md` → **STOP**

**L1 — 單一口徑下的線（本輪主要讀數）**
對 22 臂 × 3 個選模口徑 × 3 個尺度口徑，畫同一條線：
- 選模口徑：`best_artifact` / `ladder_argmax` / `ladder_median`（後者為主報，最不受 L-S2-04 winner's curse 影響）。
- 尺度口徑：`bps/day over survival`（現行）／`total bps = net × cover_days`（總損益）／**`cover-normalised`**（把未覆蓋的天數視為破產後零曝險，於**固定 180.4 天全 valid 窗**上重述）。第三個是對既有事實 2 的第一次量化。
- 候選排序座標：`density_runs`、`span_teach`（曝險）、`density × seg_len`、`n_trades` 中位、`1 − flat_share` 中位。逐座標報 R²、Spearman、殘差。
- **主判準**：以 17 個 S5 臂擬合的線，6b 五臂的殘差是否落在 S5 殘差帶（bootstrap over ckpt ladder，B ≥ 1000）之內。**Track I 的 n=8 臂是否仍是離群點？給 CI，不給點估計。**
- 必附：`per1000seg` 這個座標在 17 臂上的 R²（lh1 用 3 點時看起來 CV 0.08，本輪檢驗它是不是 3 點的假象）。
→ `reports/au1_l1_line.md` → **STOP**

**L2 — 行為層區辨（零模型，只用 ladder 欄）**
results TSV 帶 `n_trades / long_share / flat_share / chg_gap_med_bars / chg_gap_mean_bars / steps_rolled / early_stop / cover_days`。
- 臂內：net 對這些座標的排序能力（每臂 75 列）；臂間：各臂 ladder 佔據的行為區域（凸包／分位盒）。
- **問題**：6b n=8 臂的 ladder 是否被關在一個 S5 臂到不了的行為角落（例如換手下限被教材密度綁死）？若是，「離群」是行為可達域問題而非成本結構問題。
- 交叉核對 `stage5_g3_agreement.tsv` / `stage6b_g3[b]_agreement.tsv` 的克隆率——n=8 臂的 0.978 在 22 臂分佈中是什麼位置。
→ `reports/au1_l2_behaviour.md` → **STOP**

**L3 — bc_weight 質量：兩個家族間唯一未量測的機制差異**
`s5_make_demo` 與 `s6b_make_demo` 對同一條 F3 train tape 給出不同權重（6b：active-0 全額 w=1、降權分母由 `n_dir` 改成 `n_teach = |{±1,3}|`）。demo parquet 全部在（S5 18 檔 `s5_demo_F3_*`、6b 5 檔 `s6b_demo_F3_*`）。
- 逐臂報：動作 0 / +1 / −1 的**權重質量**佔比（非 bar 佔比）、每個教材段的有效權重、權重的 Gini／熵、`n_teach` 與 `n_dir` 的分母差。
- **問題**：6b 家族的「動作 0 權重質量」相對同 W 的 S5 臂高多少？這個比值能否排序 L1 的殘差？
- 這是 lh1 P1 量了 span 卻沒量的那一半，也是 L1 若仍有殘差時**唯一剩下的標籤側候選**。
→ `reports/au1_l3_bcweight.md` → **STOP**

**L4 — Track L 裁決表**
L-LH1-01 的「四臂共線 + n8 離群 2.1×」在 22 臂上是否複現；若不複現，明文寫出 baseline.md 的修訂 diff。若仍複現，寫出 L1b（載入模型於固定窗重放）的**觸發條件與成本估計**供用戶裁決，本輪不做。

---

## Track C — 時鐘歸屬檢定的功效稽核【次軌，便宜】

**C0 — 對帳**：重跑 `ws1_p3_supp.lagtest` 於三份既有 profile，逐值複現 `ws1_p1_dst.tsv` / `ws1_p3_supp.tsv` / `lh1_p3_dst.tsv`。不過 → 停工。

**C1 — 功效曲線（模擬，零資料相依）**
給定 24-bin 的真實 profile 振幅 A、樣本數 N、與二項噪音，計算：
- `P(季節匹配 placebo 的 best_lag = 0)`（＝儀器可用的必要條件）；
- `P(植入的 1 小時位移被正確回收)`（＝檢定的實際功效）。
掃 N ∈ {1e3, 3e3, 1e4, 3e4, 1e5, 3e5} × A ∈ 實測範圍，輸出**最小 N 表**。

**C2 — 回頭稽核三個已發表的時鐘宣稱**
把 bookDepth（~151 k）／極值（64,040）／標籤判定（4,276）放上 C1 曲線，逐一裁定「該宣稱是否有資格下時鐘歸屬結論」。**特別檢查 `ws1_p3_supp.tsv` 的 `mae/std` placebo lag = 2 這一格**——L-WS1-01 的「極值時鐘釘死 UTC」是否應降級。

**C3 — 條件執行**：C1 若顯示放大母體可達門檻，則以 **train + valid 全 dev 窗 × 4 進場源 × n{2,3,5,8}**（可由 `Datas/lh1_geo_all.parquet` 直接擴充）重測標籤時鐘；若不可達，收口並把「最小 N 規則」寫成方法學 lesson。
→ `reports/au1_c*.md` → **STOP**

---

## 預登記預測（凍結，report 須附對照表）

- **P-AU1-1（主要可證偽點，攻擊自己上一輪的結論）**：在 17 個 S5 臂上，`per1000seg` 的 R² 顯著低於 `span_teach`（曝險）或換手座標 → **lh1 的「四臂共線 CV 0.08」是 3 點取樣的假象，「n=8 臂離群 2.1×」不複現**（其殘差落在 S5 bootstrap 帶內）。
- **P-AU1-2（部分已揭露，不計命中）**：ladder-median 口徑下，6b demo n3/n8（−313.9 / −316.1）在**絕對 net** 上優於同 W 的 S5 `he_d1W60_n3`（−410.3）。**此值已在 `stage5_g3.md` §續跑佇列表中可見，故為既有事實的形式化，report 須明確標註「已揭露、非預測」**（沿 L-WC1X-01 P-C-1 的處理）。
- **P-AU1-3**：cover-normalised（固定 180.4 天）口徑會把排序再改一次——早破產的臂在該口徑下明顯更差，且 `early_stop` 比 density 更能排序 net。
- **P-AU1-4**：L3 的「動作 0 權重質量」在 6b 家族顯著高於同 W 的 S5 臂（比值 ≥ 1.5×），但**該比值排不動 L1 的殘差**（即：機制差異真實存在，但不是經濟差異的載體）——與 lh1 P1「span 小、方向相反」同構。
- **P-AU1-5**：C1 給出的最小 N（placebo lag = 0 且功效 ≥ 0.8）**≫ 4,276**；bookDepth（151 k）過、極值（64,040）**邊際或不過**、標籤（4,276）不過 → L-WS1-01 的「極值時鐘釘死 UTC」需降級為「與 UTC 一致但功效不足以排除 NY」。
- **P-AU1-6**：22 臂上**不存在**任何一個把 net 排到 R² > 0.7 的單一座標（密度、曝險、換手皆否）→ 「demo 密度決定經濟」這條自 L-S5-03 起被反覆引用的機制敘述，本身是低解釋力的。

---

## 紀律

單變因；零訓練零 inference；commit 分 code / spec / report；每 Phase 寫 `reports/au1_*.md` 與 `.tsv`、更新 `research_tree.md` 與 `au1_results.tsv`（schema 依 `_common.md` §0.2）；任何重算須先過逐 bit 對帳 gate 才可採信；**任何經濟宣稱必須同時聲明選模口徑與尺度口徑**（`feedback_selection_convention`）；任何時段宣稱必附 UTC + NY 雙報與季節匹配 placebo；結案寫 `closure.md`（< 4 KB）+ `baseline.md` 新增 **L-AU1-01** 一行 + 對 **L-LH1-01 / L-S5-03 / L-WS1-01** 的必要修訂 + MEMORY 索引一行；worktree 合併需用戶裁決。
