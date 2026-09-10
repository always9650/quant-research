延續 RLHF_Quant autoresearch 研究（branch: autoresearch；上一輪 well_cap1 結案 — 注入軸關閉（強化版）、容量座標於 W1 × U9 收口）。回答與文件用繁體中文，git message 用英文。

先讀：`autoresearch/_common.md` §★ 與 §0 / §1.1；`baseline.md` ⚠️ 與 §C 的 **L-S5-01~03 / L-S6-01 / L-S6B-01~02 / L-S6C-01~04 / L-WC1X-01 / L-WS1-01 / L-S2-04 / L-S4-04 / L-TT01~03 / L-XO01 / L-RD-V3**；`well_cap1/closure.md` 與 `reports/wc1x_p5_verdict.md`；`well_session1/reports/ws1_p2_density.md` 與 `ws1_p3_extremum.md`；`btcusdt_1min_mcts_oracle/PROMPT_stage6b.md` **§1–§3、§9 全節**、`PROMPT_stage6b_g3b_density.md`（§10 addendum）、`PROMPT_stage5_costmult_demo.md` §2-3/§2-4、`reports/stage6b_g0g1.md` §2、`reports/stage5_g0g1.md` §2；memory `feedback_frozen_test_discipline` / `feedback_icmi_balanced_method` / `feedback_no_parallel_training`。

## 本輪定位（用戶裁決 2026-09-09）

用戶傾向從**潔淨度（κ）定義**這一側找下一步。本輪執行 **Step 1 = 標籤層診斷**，目的是把 well_cap1 closure 裡一句**未經量測的指名**變成量測：

> 「密度單調律不可跨家族外推：L-S5-03 內插在 940 段給 −45 ~ −52，實得 **−231（4.8×）**。單調性在 6b 家族內成立，但 **κ 濾波 + active-0 把成本曲線整體上移一個量級**。」

**沒有任何實驗把「κ 濾波」與「active-0」拆開過，也沒有量過那 4.8× 各由誰貢獻。這是整條 S5 → 6b → well_cap1 線目前最大的未量測環節。**

### 🔴 治理紅線（違反即停工）

1. **不重開注入軸**。Track I 已「關閉（強化版）」、`PROMPT_stage6b.md` §9.5 增臂條款**已用盡**，closure 明確不建議擴臂（含 n=12 / **κ=50** / F4 / seed 複製）。本輪是對**既有凍結標籤**的儀器診斷，**不是新臂**，故不觸 §9.5。
2. **零訓練、零 RL、零 frozen 新讀取**（dev < 2022-01-01 沿 6b；1-min 側 ≤ 2024-12-10 沿 ws1）。**不得呼叫 `main.py`**。
3. **任何重算都不覆蓋既有 cache**：沿 well_cap1 I0-b 的 ext 模式慣例，新輸出一律走新檔名（`*_lh1_*`），並以**逐 bit 對帳 gate** 驗證重疊格點與 `reports/stage6b_label_stats.tsv` / `stage6b_label_stats_ext.tsv` 相同。**不過 → 停工修復。**
4. **Step 2（若診斷指向重開一個格點）需另行預登記 addendum + 用戶明確裁決**，本輪一律不做、report 只列條件。

用 `/worktree` 開 campaign，目錄 `autoresearch/label_hygiene1/`、工具 `tools/mcts_oracle/lh1_*.py`（import `s5_costmult_labels` / `s6b_labels` / `s6b_make_demo`；1-min 時戳側 import `tools/well_gen/ws1_common`）。執行前檢查無其他 `main.py` 或 `tools/well_gen` 程序在跑。

---

## 上一輪已確立、本輪視為既有事實（不需重新推導）

1. **S5 與 6b demo 的唯一差別 = 6b 多加的兩道濾網**。S5 的 demo 段只有**一個構造保證** `gross ≥ B = n×c_rt`，**沒有 κ、沒有 L_min**；6b 拿 S5 的段當觸發，再套 ① `R ≥ B`（沿用，故 demo `bad① ≡ 0`）、② `MAE ≤ κR`（**6b 新增**，κ∈{0.30,0.40,0.50}）、③ `len ≥ L_min = 9`（he 段長恆 = W，不 bind）。
   **觸發數逐一吻合**（`he` d1W60 pooled 4 valid folds：S5 段數 11.2k/10.3k/7.4k vs 6b `n_trig` 11,164/10,257/7,441；coverage 0.88/0.75/0.51 vs 0.9/0.8/0.5）→ **「密度」是 good 段數，不是觸發數；good% 從 100% 掉到 60–92% 全部來自 κ。**
2. **`κR` 是比例容忍 ⇒ 分母效應**（ws1 P2 實測，`he` d1W60，κ=0.30）：n 2→5→8→12→16→20，good% 60.0 → 74.2 → 81.2 → 85.2 → 88.2 → 89.8%，`bad② MAE>κR` 40.0 → 25.8 → 18.8 → 14.8 → 11.8 → 10.2% 單調降，`bad① ≡ 0`、`bad③ ≡ 0`。機制 = n↑ → R↑ → κR 容錯帶跟著變寬。**「n 越高教材越乾淨」是分母效應，不是市場變好。** 這使 **good 標籤可能與「大幅度」共線**——本輪 P1 要量的就是這件事。
3. **副產物：density 對 n 非單調**（d15W300 n=1 的 307.8 段 < n=2 的 344.8）。機制 = `runs_of` 以「相同值的連續段」計數，B 降低使相鄰貪婪段更常同向而**合併成一條長 run**（`run_len_grids` 欄可見）。任何以「段數」定義的密度 gate 都混入此合併效應。
4. **Track I 實測（well_cap1，單變因 n: 3 → 8、密度 1897.5 → 940.0、F3/s42/3M/配方凍結、標籤對帳逐 bit PASS、新臂 27,352 段構造 0 違反）**：
   - **P-I-2 推翻且方向相反**：EARLY_STOP **75/75**（n=3 錨 72/75）——填了密度洞，破產迴路不但沒斷，還更糟。
   - P-I-3 推翻：best valid net **−231.16**/day（預測帶 [−100,−25]；錨臂 −406，改善 1.76×）。
   - econ gate **0/75**、train 段 −67.03；克隆 0.978（獨立基線 0.336，agreement 儀器**本次有鑑別力**，非 L-S6B-02 的退化 flat-0.98）。
   - **虧損通道 = 曝險時間而非換手成本**：`corr(net, flat_share)` **+0.615** 與 `corr(net, n_trades)` **+0.655** 同時為正；argmax 落第一顆 ckpt、±1 鄰點 −388.6 → **那個「best」是還沒學會積極交易的模型**，L-S2-04 (b) 不成立。
5. **好/壞觸發於進場點事前不可分**（L-S6B-01）：12/14 臂 AUC 0.50–0.59；G2' Part C 原本的可分性 0.69–0.80 在 κ×R 尺度自由度拿掉後消失 = 該可分性是 **vol-regime 捷徑**。**事後看得到、事前看不到。**
6. **6b 的 good/bad 從未按時段分層**（全 repo 無此讀數）。ws1 P3 量的是 **1-min 24h 窗的極值時刻**，不是 6b 教材段：極值出現時刻強烈非均勻（MFE UTC 峰 16h / 谷 5h、峰谷比 **2.30×**、amp 1.254 ≫ N1 p95 0.111 / N2 p95 0.367），**但 vol-matched 替身重現振幅 0.516、形狀相關 +0.712（71%）**；極值**幅度**於開盤時段不可預測（S 臂 mi −0.019 ≤ 自身 null、AUC 0.526；植入對照 S 臂 mi +0.152 / AUC 0.741 證儀器有力）。→ 本輪 P3 的正確 null 是 **vol-matched 替身**，不是均勻分佈。
7. **出場擇時 / 極值時點軸已收口，本輪不得重開**（L-TT01~03 + L-XO01）：τ* 統計面過雙 gate（partial 掉方向後仍 +0.085 ≈ 4× null）但**決策離散度缺失**（τ* p5–p95 = 1–60 vs τ̂ 僅 24–34；L2 回歸 span ratio 0.170 與序數版精確重合；predicted IQR p50 0.667 vs 邊際 0.700 = 條件分佈≈邊際分佈）；方向不可知的 τ_u 使 oracle 上界坍掉（single +3.81 vs dual +17.89）；oracle-exit 恆正 = `E[max] ~ σ√(2W/π)` 噪音選擇溢價，只能當 kill switch。
8. **既有基建（well_cap1 已建，本輪直接沿用、不重寫）**：`s5_costmult_labels.py` / `s6b_labels.py` 的 **ext 模式**（給 `--n-list` 即進 ext，讀寫 `*_ext_*`、輸出 `reports/stage6b_label_stats_ext.tsv`，既有 cache 與凍結 stats 不覆蓋）、`--kappas`、`s6b_make_demo.py --labels-path`；`s6b_labels.classify(R, e, s, mae, B, kappa)` 是唯一的 good/bad 判定點（`mae > kappa*R + 1e-12` 即 bad②）。

---

## Phase 與 STOP

**P0 — 對帳 gate（先於一切分析）**
沿 well_cap1 I0-b：新工具重算 `he` d1W60 × n∈{2,3,5,8} × κ∈{30,40,50} × F1–F4 × {train,valid}，與 `stage6b_label_stats.tsv` / `stage6b_label_stats_ext.tsv` **逐 bit** 對帳；構造 assert（`R ≥ B−1e-9`、`MAE ≤ κR+1e-12`、`len ≥ 9`）全量重驗。**不過 → 停工。** 另報：逐段時戳可得性（`Datas/s6b_labels_*` / `s6b_trigs_*` 欄位盤點）、1-min 對齊協定。→ report → **STOP**

**P1 —（a）共線結構 ＋（d）active-0 佔比【本輪主軸，優先度最高】**
同一份資料兩張表，一起做：
- **(a)** 逐 (n, κ)：`corr(good, R)`、`corr(good, MAE)`、`corr(good, MAE/R)`、`corr(good, vol_regime)`（vol regime 沿 `core/regime_features.py`），並報 good 段與 bad 段的 R 分佈（p10/p50/p90）與 KS 距離。
- **(d)** 逐 (n, κ)：**active-0 的 span 佔總 bar 比例** vs **±1 教材 span 佔比**（`build_demo_arm` / `s6b_make_demo` 的 span 定義沿 6b §2 凍結原文：he 族 span = `[s, s+W)`）；隨 n / κ 的走向。這是 well_cap1「曝險時間虧損通道」（corr(net, flat_share) +0.615）在**標籤層**的對應量。
→ report → **STOP**

**P2 —（b）`κR → κ'B` 分母變體重算（純標籤，零訓練）**
`s6b_labels.classify` 加 **flag-gated `--mae-ref {R,B}`**（預設 `R`，行為不變）；`B` 模式下判定改為 `MAE ≤ κ'·B`。校準 κ' 使 `he` d1W60 n=8 的密度 ≈ 940（對齊 Track I 已跑格點）。主讀數：
- good 集合對 κR 版的 **Jaccard 重疊率**；
- `corr(good, R)` 是否掉下來（= κ 與 n 是否真的解耦）；
- 三個 bad 分項與 density 的重排；
- **n∈{2,3,5} 的 `--mae-ref R` 路徑必須與既有 TSV 逐 bit 相同**（驗證新 flag 不污染預設路徑）。
→ report → **STOP**

**P3 —（c）good/bad 的時段分層【補全 repo 空白】**
用 `s6b_trigs_*` 的逐段時戳，把 good / bad②（及 P2 的 B 版）按 **UTC 與 America/New_York 雙時鐘** 分 24 bucket；null **必用 ws1 P3 的 vol-matched 替身**（iid 常態 × 各小時實測 1-min σ）而非均勻分佈，並報形狀相關係數。附 DST 錨定檢定（季節匹配 placebo，沿 L-WS1-01 方法學 (iii)）。
→ report → **STOP**

**P4 — 裁決表**
4.8× 落差的歸因分解（κ 側 vs active-0 側各佔多少）；是否構成「向用戶提請重開一個格點」的條件；若不構成，寫明潔淨度軸的收口語意。

---

## 預登記預測（凍結，report 須附對照表）

- **P-LH1-1**：κR 定義下 `corr(good, R) > 0.5`，且隨 n 單調上升 → **「good 教材」有一大半只是「大段」**。
- **P-LH1-2**：**active-0 的 span 佔比 ≫ ±1 教材 span 佔比**，且隨 n 單調上升（n=8 時 ±1 覆蓋率 `cover` 已降至 0.3）→ 標籤層對應 well_cap1 的曝險時間虧損通道。
- **P-LH1-3**：P2 的 κ'B 變體在同密度下 good 集合對 κR 版 **Jaccard < 0.7**，且 `corr(good, R)` 掉到 **< 0.3**（= 分母換掉確實解耦）。
- **P-LH1-4**：good 與 bad 的時段分佈差異 **≤ vol-matched 替身**（沿 L-S6B-01 / ws1 P3 同構）。
- **P-LH1-5（主要可證偽點）**：即便 P2 解耦成功，**κ 側不足以解釋 −45 → −231 的 4.8×；主因在 active-0 側**。若 P1 的 (d) 顯示 active-0 佔比平坦、而 (a) 顯示強共線，則此預測被推翻、Step 2 的價值上升。

---

## 紀律

單變因；code flag-gated 預設關（`--mae-ref` 預設 `R`）；commit 分 code / spec / report；每 Phase 寫 `reports/lh1_*.md` 與 `.tsv`、更新 `research_tree.md` 與 `lh1_results.tsv`（schema 依 `_common.md` §0.2）；任何時段宣稱必附 UTC + NY 雙報與**季節匹配 placebo**；任何重算須通過逐 bit 對帳 gate 才可採信；結案寫 `closure.md`（<3KB）+ `baseline.md` 新增 **L-LH1-01** 一行 + MEMORY 索引一行；worktree 合併需用戶裁決。
