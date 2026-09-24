# Autoresearch 共用規範

被 `program.md` / `data_program.md` / `debug_program.md` 共同引用。
**變動本檔等同變動所有協調器行為。**

> **2026-09-21 組織改版**：本檔是**研究執行者**的操作規範。角色無關的事實層在 [principles/](principles/00_index.md)
> （證據規則、成本模型、資料契約、平台版本），人格切換在 [roles/](roles/README.md)，代號在 [GLOSSARY.md](GLOSSARY.md)，
> 座標系在 [schemas/](schemas/)。HypothesisLead 與 Librarian **不讀本檔**。兩者衝突以 `principles/` 為準。

---

## ★ 研究北極星（Step 1 最先讀，設定 WHY）

> 這一節設定所有 campaign 的 **why**；下面所有 gate 與紀律設定 **how**。兩者不衝突——
> 北極星要求進取，gate 要求誠實，缺一不可。

**信念與目標**：**堅信能找到更好的模型、提升投報與 RL 量化交易指標。**
研究的目的是**持續擴充「互相獨立的 edge 來源」（找新井）**，不是證明沒有 edge。
把握現有 OHLCV + dataprocess 突破，必要時**新增 dataprocess 方法**。

**NoGo / 軸飽和的正確語意**：一個 `(dataprocess × label × horizon × 標的框架)` 格子的 NoGo，
是**那一個格子的邊界**，不是研究的終點。過去幾十筆 NoGo 共享同一隱藏假設——
**「單標的 × 報酬正負號 × 固定 horizon × 平均 IC」**。攻擊這個共同假設就是新井的來源。
> **飽和/early-abort（§10）觸發的正確動作＝生成新井候選，不是停下等人指方向。**

**目前三口出水但受限的井**（使命＝找更多互相獨立的井補彈性/容量，非只吃這三口）：

| 活井 | 打破了哪個假設 | 已知限制 |
|------|---------------|---------|
| 關係/配置（cross_asset_alloc, tilt Δ+0.129 OOS） | 「單標的」→ 關係/配置目標 | 彈性低 |
| 規則載體（crypto_universal, TSMOM 4H OOS +12.6%/yr） | 「單 horizon 平均 IC」→ 多尺度規則 | 訊號薄 |
| 校準+棄權（R-CT01 / R-DC01，唯一 mean 雙正部署冠軍） | 「預測方向」→ 校準+只在有把握時動 | 容量有限 |
| **收入載體（well_carry1 R-CR1-01 候選：現貨對沖 funding carry，dev +12.2%/yr、Sharpe 7.6、與 W1 相關 +0.07）** | 「方向必須被預測」→ 收別人付的錢（對手方＝槓桿多頭） | yield 非 alpha：報酬天花板＝費率水位、資本 ×2、regime 相依（2022–23 ≈ 0）；frozen 未讀；用戶 2026-09-15 裁決標記、暫不進 live |

**可自主展開的動作空間**（agent 可自主跑前 4 步、不必請示；第 5 步回報待人裁決）：

```
動作空間 = { dataprocess 方法 } × { label 定義 } × { 目標框架 } × { horizon 集合 }
```

1. **生成**：組出一個沒測過的新格子，或提出新 dataprocess 加進登記表
2. **離線打分**：跑 `tools/feature_diagnostics/run_all.py` 的 oracle-MI gate（便宜、無需 RL）
3. **排序**：過門檻者排序
4. **升格**：只有過 gate 的 Top-K 進 RL（守 §3.1 P-METHO-01 紀律）
5. **回報**：哪些過、哪些死、死在哪個假設——這份回報＝與使用者討論的桌面

> **紀律不降**：noise-floor（§5.3）、hold-out（§7）、P-METHO-01 gate（§3.1）全部保留。
> 進取只改變「NoGo 之後做什麼」（→ 生成新井），不改變「什麼算真訊號」。
> 舊 `oracle-MI ≪ 0.3` 只判過**舊特徵家族 × 方向 label**；genuinely 新家族
> （path signature / 橫斷面 rank / lead-lag network）**尚未過 gate＝還沒有「乾」的證據**；自監督對比/重建嵌入已測（L-SSL01，日線方向類標籤 null）、跨標的 attention 已測（L-XDA01）。

**新井生成優先方向**（各打破一個共同假設；**用戶裁決順序 2026-09-05：vol 狀態 label → 棄權 meta-label → path-signature → 多尺度一致**；表徵軸對方向類標籤已收口 L-XDA01/L-SSL01）：
- **關係型**：橫斷面 rank transform、lead-lag 網路特徵（單標的→關係，接上已出水的軸）
- **二階 / vol**：~~波動狀態 label~~（well_gen7 已測：vs5/rev 統計過 Go 但 W1 sizing/棄權 ≤ null，L-WG7-01；剩餘未測 = 以段損益符號為目標的 meta-label）
- **棄權 / meta-label**：~~一般化 R-CT01 的校準+棄權~~（well_gen8 段損益符號 L-WG8-01、well_gen9 止損柵欄 first-passage L-WG9-01 皆測：統計可預測但於 W1v2_full ≤ null；W1 段級第二模型三目標全收口）
- ~~**多尺度一致**~~：只在多 horizon 同號時算訊號（well_gen11 已測：五 horizon 投票對 W1v2_full 零增量、band 336∧720 孤立峰不立案，L-WG11-01）→ **生成清單 (a)–(d) 全部測畢，價格內模態窮盡；下一步依本節末段協定回報並議新 observation 模態**（**well_gen12 已測 2026-09-08**：五免費價格外模態 DVOL / COT / 穩定幣 / 鏈上 / Vision 簿深於 W1 段級全 ≤ null、慢頻模態負邊際 regime 代理、強平 snapshot 不可得，L-WG12-01 → 免費模態域於 1MIN 與 4h 段級皆關閉；剩餘 = 付費事件級模態（採購在用戶）或 live-forward）
- ~~**時鐘軸**~~（well_clock1 已測 2026-09-08：相位 / 執行延遲 / 事件時鐘全 null、Q_A 過 Go 為 onset 選擇機械效應，L-WC1-01）：打破「決策 = 觀測 = 執行同一 1-min 時鐘」——P1 W1 決策時刻分鐘級相位掃描（1-min 反應速度的經濟價值）、P2 oracle-conditional 三分解（事件內方向 / 去 vol 事件可辨識 / 稀釋比，重測 L-MO13 pooled 量法）、P3 vol / 成交額 / CUSUM 事件時鐘 vs 4h（T4 更新過程 null）；見 `well_clock1/design.md`
- **新編碼**：~~path/log-signature~~（well_gen10 已測：4h 橫斷面 / lead-lag 標籤三臂全 null，植入 Lévy-area 可解 = 編碼有力觀測無訊號，L-WG10-01）；~~自監督對比嵌入~~（L-SSL01 已測 null）→ 價格內編碼軸對方向類與關係型標籤皆收口

**RL 要給有解的問題**：不叫 RL 從零發現方向（必崩 always-hold）；
把**已校準訊號**餵給它，RL 只做 **sizing / 棄權 / 資金配置**——上游有真訊號，RL 才有梯度可爬。

---

## 0. 文件治理：四層職責分離（最重要）

> **背景**：歷史上 `summary.md`、`feedback_results.tsv`、`research_tree.md` 三者語意重疊（單 campaign
> 80 KB 不罕見），導致 agent 每次規劃 trial 都重讀整份噪音、核心 lesson 被淹沒。
> 本章節為**強制職責分離**——違反者退回 PR。

### 0.1 四層分工

| 檔案 | 職責 | 大小目標 | Agent 讀取時機 |
|---|---|---|---|
| `<type>_results.tsv` | **純數據**：trial_id, project_name, params_changed, metrics, decision（單詞）, report_link | < 2 KB / 15 trials | 每次 Step 1 |
| `research_tree.md` | **純決策骨架**：節點/邊/狀態，每 trial 壓 1 行 | < 5 KB / 15 trials | 每次 Step 1 |
| `reports/<prefix>_<NNN>.md` | **完整 trial 詳述**：曲線分析、診斷、對齊原則表、下一步候選 | 不限 | 只在回看該 trial |
| `closure.md`（取代 `summary.md`） | Campaign 終態：冠軍參數、飽和軸、open threads、新增 Lesson 的 baseline.md diff | < 3 KB | Campaign 啟動繼承時 |
| `baseline.md`（沿用） | 跨 campaign §A 冠軍 / §B 飽和軸 / §C Lesson | 持續成長 | 每次 Step 1 |

**禁止**新產生 `summary.md` / `final_report.md` / `summary_*.md`。Campaign 終態一律 `closure.md`。
歷史檔案保留審計但不再被 agent 讀取（屬後續清理動作）。

### 0.2 TSV 最終 schema（取代各 playbook 既有 schema）

固定欄位（所有研究類型共用）：

```
trial | project_name | sharpe | sortino | cagr | max_dd | win_rate | total_trades | decision | report_link
```

可變欄位（依 [§2 彈性規則](#2-tsv-欄位彈性規則) 追加）：

- 本次探索的 params——**只填改動相對 baseline** 的欄位，其餘 `-`
- TSV 不再保留 `diagnosis` 欄；詳細診斷搬至 `reports/<prefix>_<NNN>.md`「完整診斷」段

`decision` 限定單詞：`Keep` / `Noise` / `Refine` / `Saturate` / `Converge` / `Crash` / `GateFail`。
複合判定（如 `Keep+Saturate`）拆主決策 + report 內補述，TSV 只記主決策。

`report_link` 填 `reports/<prefix>_<NNN>.md`（相對路徑）。

### 0.3 research_tree.md 壓縮格式

每 trial 一行四欄：

```
├─{✓/✗/◐/⌛/⏸} T004 | RSI band 0.45/0.55 | ep_rew 首次轉正 +1.36；CAGR -0.50 (L-D10) | Keep → [report](reports/fb_004.md)
```

`Status | 假設一句話 | 結果一句話 + 引用 Lesson | Decision → report 連結`

完整觸發 / Action / Outcome / 廢棄理由全搬 `reports/`。研究樹只保留**因果骨架**。
詳細範本與圖示見 [research_tree_example.md](./research_tree_example.md)。

### 0.4 Agent 讀取協定

新 campaign 啟動或新 trial 規劃時，agent **只讀**：

1. `_common.md`（本檔）
2. `rl_design_principles.md`（RL 要領 gate；含 P-METHO 流程原則對齊表）
3. `baseline.md` §A 冠軍 + §B 飽和軸 + §C Lesson
4. 當前 campaign 的 `<type>_results.tsv` + `research_tree.md`
5. 對應 playbook（依研究類型 1 份）
6. `databackground.md`（規劃 total_timesteps 時）

**不讀**：
- `reports/trial_*.md`（除非需要回看特定 trial）
- 其他 campaign 的目錄（跨 campaign insight 已在 baseline.md）
- 歷史 `summary.md` / `summary_*.md`（已 archive）

---

## 1. 決策原則（所有研究類型適用）

- 選參數前先讀 TSV、Research Tree、Lesson 索引，明確說明推理依據
- 不向使用者請求許可，獨立執行直到被中斷或工作流程要求 STOP

> Debug 研究流程於 Step 4 後**強制 STOP** 等待人工確認；資料研究於首次 trial 與每 5 trial 強制 STOP。

### 1.1 單變因原則

**「每次只動 1 個變數」= 相對當前 baseline 只新增/改動 1 個探索變數，不是「命令列只能出現 1 個 flag」。**

- **參數繼承**：前序 trial 已驗證並採納（Keep）的最佳值，會保留在後續 trial 的命令列。它屬於 baseline 的一部分，**不計為新變因**。
- **跨 campaign 繼承**：PPO / Network / Feedback 各為獨立 campaign（見 `program.md` 分派規則）。新 campaign 的 baseline trial 應繼承 [baseline.md](./baseline.md)「§A 冠軍參數」對應維度的最佳值作為固定背景，再只探索自己的維度。

### 1.2 關聯變更例外（需論點支撐）

多個參數有**硬性約束**或**已驗證耦合**時，可單次同時調整、視為 1 個邏輯變更。報告須寫明論點：

| 類型 | 範例 | 論點來源 |
|------|------|---------|
| 硬性約束 | `hidden_dim` 與 `num_heads` 必須整除 | 程式直接報錯 |
| 已驗證耦合 | `lr↑` 必須配 `batch↓`（維持 effective step） | research_tree Lesson |
| 對稱參數對 | RSI `oversold` + `overbought` 對稱放寬 | 構成單一邏輯維度（band 寬度） |

無論點支撐的多參數同調**不允許**——會破壞 Research Tree 的因果歸因。

> 真正的多維聯合搜尋改用 `main.py --mode tune`（Optuna），不屬本框架。

---

## 2. TSV 欄位彈性規則

本次 trial 探索的參數若不在 TSV 現有欄位，可直接在標頭末尾（`decision` 之前）新增該欄位，並對舊有 trial 該欄位填 `-`。無需事先定義，探索到即新增。

所有指標取自 eval Sharpe 最高的訓練步（Best model），由 `read_metrics.py` 讀取。

---

## 3. RL 設計要領 Gate（強制檢查）

任何 trial 若改動以下維度，**Step 1 規劃推理段必須附「對齊原則表」**
（格式與 10 條原則見 [rl_design_principles.md](./rl_design_principles.md)）。
報告 Section 3「推理」必含此表。

| 改動類型 | 強制對齊 |
|---|---|
| reward shaping（`feedback.*`、`combined_v2_*`、`risk_*`） | P-RL-01, P-RL-07, P-RL-08 |
| observation / 特徵（`data.*`、processor 版本） | P-RL-02 |
| 交易成本 / curriculum | P-RL-03 |
| `ent_coef` / clip / exploration | P-RL-04 |
| action space / env_mode | P-RL-05 |
| action mask（`action_masks.py`、`trading_rules.py`） | P-RL-06 |
| 預訓練 / imitation | P-RL-09 |
| 整體 campaign 立項 | P-RL-10（先論證 edge 存在） |
| 新 config / 新資料模態的**首個** campaign | **P-METHO-01**（硬 gate，見下 §3.1） |
| 一個 campaign 含 **≥3** 候選假說 / 參數軸 | **P-METHO-02**（先 pairwise 排序，只投 Top-K） |
| 引入**外部資料模態** | **P-METHO-03**（外部真實序列前置落地，禁 proxy 先跑） |
| 任何 **`Keep` 突破 / 結構性結論** | **P-METHO-03**（報告附對抗驗證段） |
| 任何**新提案（井 / 臂 / cell）**，尤其持有 W < 24h 的段內 / 短單載體 | **P-ECON-01**（預註冊先報 (μ, c, h, W) 過 W > 2c/(μ−h)，見 §3.2） |

不對齊**不阻止訓練**；但偏離原則的 trial 若為 Noise/Crash，`reports/` 完整診斷段必須明確引用偏離的原則 ID。
同一原則被連續 3 個 trial 偏離且皆失敗 → baseline.md §C 新增 Lesson，標 `principle: P-RL-NN`。

### 3.1 P-METHO-01 硬 gate（唯一會「阻止訓練」的 gate）

> 與其他軟性對齊不同，本 gate **未過則禁止進入任何 reward/network/sizing campaign**。
> 出處與完整論證見 [methodology_robin_comparison.md](./methodology_robin_comparison.md)（Robin assay-first 對照）。

**觸發**：新 config 或新資料模態的**第一個** campaign，且該 campaign 改動 observation / 資料來源。

**動作**：立項前先跑

```bash
uv run python tools/feature_diagnostics/run_all.py --config configs/<cfg>.yaml --data.processor_version <PV>
```

**判定**：離線 MI 未過門檻（btcusdt 1MIN ~0.1）→ 該前置 trial `decision=GateFail`，
**禁止**在同一資料模態上開 reward / network / sizing campaign（先換資料模態或補外部序列）。
通過則在 [baseline.md](./baseline.md) §B 標註「上游 edge gate 通過日期 + MI 值」，後續干預 campaign 引用為立項前置。

### 3.2 P-ECON-01 持有長度 break-even 篩子（預註冊必報；零訓練）

> **W\* 表的權威版本在 [principles/cost_model.md](./principles/cost_model.md) §1**（本節的表為同一份數字，逐格一致）。
> 依 [principles/00_index.md](./principles/00_index.md)「兩者衝突時以 `principles/` 為準」，兩邊不一致時一律以 principles 側為準。
> 待辦：ID `P-ECON-01` 與下方三條條款目前只存在於本檔，而 HypothesisLead（＝條款的執行對象）**不讀 `_common.md`**；
> 搬進 `principles/cost_model.md` 並把本節收斂成引用，由 **HH-43**（`[Librarian]` 治理歸位）處理。
>
> 出處：well_bcretest1 P3（2026-09-21；[closure](./well_bcretest1/closure.md)）。把 S6 / wsat1 / wts1 / wv1 / s6_maker1 五口短單井的死因寫成同一條事前不等式。
> 符號：μ = 持倉期間的**條件**漂移（bps/h，對提案的進場條件取條件均值）、c = 單邊執行成本（bps）、h = 持倉成本（bps/h：funding / 保證金利息）、W = 持有小時。

**不等式**：一筆交易淨正 ⇔ μ·W > 2c + h·W ⇔ **W > W\* = 2c / (μ − h)**（μ ≤ h ⇒ W\* = ∞，任何 W 皆不可行）。

**W\* 表（小時）**：

| μ (bps/h) | c = maker 2：h = 0 / 0.02 / 0.1 | c = taker 7：h = 0 / 0.02 / 0.1 |
|---|---|---|
| 0.3（弱年） | 13.3 / 14.3 / 20.0 | 46.7 / 50.0 / 70.0 |
| 0.7（dev 均值） | 5.7 / 5.9 / 6.7 | 20.0 / 20.6 / 23.3 |
| 1.5（順勢好年） | 2.7 / 2.7 / 2.9 | 9.3 / 9.5 / 10.0 |

**來源註記**：
- μ：W1 家族的 bps/day ÷ 24——W1v2 dev 85.8 %/yr ≈ 0.98 bps/h（日曆時；cov 0.78 ⇒ 在倉 ≈ 1.25）、frozen 20.9 %/yr ≈ 0.24 bps/h（`well_frozen1/reports/wf1_funding.tsv`）；rulelib P3 60–800h 高原 Sharpe 1.1–1.8 同量級。三檔 0.3 / 0.7 / 1.5 = 弱年 / dev 中值 / 順勢好年。
- h：0.02 ≈ wf1 funding 拖累 1.66 %/yr ÷ 8760；0.1 ≈ 基準費率 0.01 %/8h 全程付方（0.125）或保證金利息量級。**高費率 regime（0.1 %/8h ≈ 1.25 bps/h）> 任一 μ ⇒ W\* = ∞**——h 不是小修正項，是可以單獨判死的軸。
- c：L-S6M-01 maker 被動成交的逆選擇 4–8 bps 使有效成本 ≈ taker ⇒ **gate 一律以 taker 7 報、maker 2 併報**；短 TF 執行宣稱須用 1-min 穿越成交模擬，禁以費率常數替換。

**條款**：
1. 任何新提案（井 / 臂 / cell）在 `design.md` 預註冊時**先報 (μ, c, h, W) 並過不等式**；未報者不得進 P1。
2. μ 以 **placebo 配對的條件均值**報（對進場條件取均值、減去 placebo 同構臂），**不得以全樣本均值頂替**（L-WTS1-01：順勢子集 μ 未增大，Δ 全來自逆勢子集虧損）；μ 須報在**提案的 W 上**——μ(W) 不是常數（wts1：he_W60 +3～+4.5 bps/筆 → he_W300 −5～+2，μ 隨 W 衰減），短視窗高 μ 不可外推到長 W。
3. **先在 h > 0 之下探討可行性**（h = 0 只作對照）；避開 h 的方法（現貨對沖收 funding 腿 R-CR1-01、保證金最小化、只在費率為負時持倉）列為**獨立的「持倉成本結構」提案類別**，不與方向提案混列、不用來把方向提案的 h 歸零。

**事後對照（一行一井；皆 W < W\*，死因分兩型）**：

| 井 | W (h) | μ_cond (bps/h) ≈ gross/筆 ÷ W | c | h | W\* | 死因型 |
|---|---|---|---|---|---|---|
| S6 15min 反轉族（hammer，L-S6-01） | 1–5 | +6.5 bps/筆 ⇒ 1.3–6.5 | 7 | 0 | 2.2–11 | (i) μ > 0、W 太短：gross 4.7k < 腿 10.3k |
| S6 15min 趨勢 / 突破族（donch_N20） | 1–5 | < 0（whipsaw −30k） | 7 | 0 | ∞ | (ii) μ ≤ h |
| s6_maker1（L-S6M-01） | 1–5 | 同 S6 | 2 → 有效 7–10 | 0 | 同 S6 | (i)/(ii) 不變：maker 不改 c_eff |
| wsat1 PB+ / BO+（L-WSAT1-01） | 0.02–4 | PB+ excess −6～−10 bps/段 @≤30min；BO+ 2–4h +1.3～+3.2 純漂移 | 2 / 7 | 0.02 | ∞ / > W | (ii)：條件 μ 為負或 = 無條件漂移 |
| wts1 順勢 he_W60 cold（L-WTS1-01） | 1 | +3～+4.5 bps/筆 ⇒ 3–4.5 | 7（maker 2） | 0.02 | 3.1–4.7（0.9–1.3） | (i) taker：W = 1 < W\*；maker 兩平 = 逆選擇後死 |
| wts1 順勢 he_W300 | 5 | −5～+2 bps/筆 ⇒ ≤ 0.4 | 7 | 0.02 | ≥ 37 | (ii) μ 隨 W 衰減至 ≈ h |
| wv1 短 vol 反向 bracket（L-WV1-01） | 1–24 | gross ≈ 0（−3～−18 bps/筆全是成本） | 7 | 0.02 | ∞ | (ii) |

讀法：型 (i) 是「有 μ、W 不夠長」——拉長 W 才有機會，但 μ(W) 衰減會把它變成型 (ii)；型 (ii) 是「條件 μ 不存在」——任何 W 都不行。W1 家族（W ≈ 168h ≫ W\* 20–50）是目前唯一穩定落在不等式右側的載體；本篩子的用途是**在花算力之前排除型 (ii)、並要求型 (i) 提案證明 μ(W) 在目標 W 上仍 > h + 2c/W**。

---

## 4. 訓練監控迴圈

訓練以 background 模式啟動，每 30 分鐘呼叫 `tools/monitor_training.py` 檢查狀態。

```bash
TRAINING_DIR=$(ls -td runs/{PROJECT}/Training_* 2>/dev/null | head -1 | xargs basename)

uv run python tools/monitor_training.py \
  --run-dir runs/{PROJECT}/${TRAINING_DIR} \
  --total-timesteps {TOTAL_TIMESTEPS}
```

判斷監控輸出 JSON：
- `should_kill=false` → 排程 `ScheduleWakeup delaySeconds=1800`，下輪再檢查
- `should_kill=true` → 透過 BashOutput 的 `kill_shell` 終止；記錄 `decision=Crash`，diagnosis 寫入 reports/「完整診斷」段

> 30 分鐘間隔符合 Claude Code 每小時 wake-up 限制，且能讓 monitor 4 條件（連續 3 次 = 90 分鐘）的判斷邏輯運作。

---

## 5. 7-A 加權決策分數

### 5.1 標準化 Δ（避免單位不齊）

```
Δ̂(metric) = (metric_trial − metric_baseline) / max(|metric_baseline|, ε)
ε = 0.05
```

### 5.2 公式

```
improvement = 0.40×Δ̂Sharpe + 0.30×Δ̂Sortino + 0.20×(−Δ̂Drawdown) + 0.10×Δ̂WinRate
```

- Δ̂Drawdown 取負號：回撤縮小為正向改善
- Trial 數 < 3 時僅以 Δ̂Sharpe 決策
- 切 `sortino_ratio` 為 best metric 時，公式不變

**強制使用工具**（不可手算/目視判斷）：

```bash
uv run python tools/compare_runs.py \
  --baseline runs/{baseline_run}/Training_X \
  --candidate runs/{candidate_run}/Training_Y \
  --noise-floor {σ_seed_baseline}
```

工具輸出 markdown 表格 + decision 字串**原樣**貼入 reports/ Section 4。

### 5.3 Noise floor / seed-variance gate

單一 seed `improvement > 0` **不直接視為 Keep**。必須：

```
improvement > max(σ_seed_baseline, 0.05)
```

- `σ_seed_baseline` 預設 0.10（保守）
- 未過 noise floor 但 improvement > 0 → 強制改判 **Noise**
- 任何 Keep trial **必須補 1 個 seed sanity-check**（≤500K 短訓）；同向 → 保留 Keep；反向 → 回 Noise

### 5.4 決策分支

| improvement | 連續狀況 | 決策 | 行動 |
|---|---|---|---|
| > noise_floor 且 Δ̂Sharpe > 0 | — | **Keep** | 更新最佳參數；補 seed sanity；同向則執行合成輪 |
| > 0 但未過 noise_floor | — | **Noise** | 縮小步長繼續探索；no_improve_count +1 |
| > 0 但 Δ̂Sharpe ≤ 0 | — | **Noise** | 同上 |
| ≤ 0 | 累計 < 3 | **Refine** | 換同區段另一參數；no_improve_count +1 |
| ≤ 0 | 累計 ≥ 3 | **Saturate** | 標記區段飽和；移到下一區段；重置 no_improve_count |
| 所有區段飽和 | — | **Converge** | 執行 Hold-out 驗證後停止循環 |
| crash / 異常 | — | **Crash** | 回上一穩定參數；reports/ 完整診斷區分自然 crash 與 EarlyKill |

---

## 6. 合成輪（Synthesize Round）

決策為 **Keep** 且 improvement > 0.05 時，立刻追加一次合成試驗 AB：
- AB 參數 = 勝出 B 與前一最佳 A 的算術平均（取最近有效離散值）
- AB improvement > B → `Keep(synth)`，否則 `Keep(direct)`
- 合成輪不計入 no_improve_count；improvement ≤ 0.05 時跳過

---

## 7. Hold-out 驗證

**必須使用 test split**。Converge 宣告前未跑此步 = campaign 未完成。

```bash
python main.py --mode evaluate --model_path ./saved_models/best_model \
  --run.evaluate_data test
```

雙向 gate：

| `test_sharpe / valid_sharpe` | 判定 | 行動 |
|---|---|---|
| `[0.7, 1.3]` | **通過** | 寫 `closure.md`，停止循環 |
| `< 0.7` | **過擬合** | 清飽和標記，重新探索 |
| `> 1.3` | **異常** | 檢查 split / data leak |

### 7.1 Rolling walk-forward 驗證協定（intraday，`split_mode=walkforward`）

固定時間分割之外的可選協定：**僅在 pre-`train_end_date` 開發集上做 Rolling walk-forward；
test（≥`test_start_date`）完全不動，最終一次性 OOS**（`kline_freq ≥ 1Day` 因資料量不足自動
fallback 回 `fixed`）。每 fold `train:valid = train_valid_split_rate`，valid 窗不重疊鋪滿，
fold 內挖 `wf_purge_bars` 的 purge gap 防特徵跨界洩漏。彙總跨 fold 的 best valid metric
**median + IQR**（補單分割「無 CI」弱點）。winner 確認才用 `wf_final_on_test=True` 對 test 評一次。

**fold 幾何**：`V = L_dev/(K + r/(1-r))`、`T = (r/(1-r))·V`，`r=train_valid_split_rate`。

#### ⚠️ eval 成本警示（規劃 K / evaluation_interval 必讀）

walk-forward 下每次 eval **掃整個 fold-valid 窗（V bars，確定性 OOS）**，成本遠高於 fixed。
關鍵：**eval/train 步數比與 total_timesteps 無關**，只由下式決定：

```
eval/train 比 = V × n_eval_episodes / (evaluation_interval × n_steps)
n_evals/fold  = total_timesteps / (evaluation_interval × n_steps)
總成本 ≈ K × (train + eval)   （folds 順序執行，禁止並行）
```

實測（dev = BTC pre-2022 ≈ **2.29M bars**，n_steps=16384，n_eval_episodes=1）：

| | V（valid 窗） | ei=10 | **ei=20（預設）** | ei=40 |
|---|---|---|---|---|
| **K=3** | 429k | 2.6× | **1.3×** | 0.7× |
| **K=5** | 312k | 1.9× | **0.95×** | 0.5× |

（表為 eval÷train 步數比；evals/fold：ei=10→18、ei=20→9、ei=40→4.6）

**已內建的成本控制（預設）**：
- `n_eval_episodes` 固定為 1（deterministic eval，第二次純浪費）— 已砍半。
- `wf_evaluation_interval` 預設 **20**（取代 fixed 的 10）→ 約 9 evals/fold、eval≈1.3×train@K=3。

**調參指引**：K 控制 OOS 穩健度與成本（routine 3 / 結案 5）；`wf_evaluation_interval` 換取
「best-model 選擇解析度（~8–12 evals 夠用）」vs「eval 成本」。若仍嫌貴，降低 K 或提高 ei，
勿以隨機子窗取代整窗（會重新引入 valid 選窗噪音）。

---

## 8. Per-Config 設定

| 項目 | btcusdt_1min | tw_stock | tw_stock_swing | tw_stock_daytrading |
|------|--------------|----------|----------------|---------------------|
| Config | `configs/btcusdt_1min.yaml` | `configs/tw_stock.yaml` | `configs/tw_stock_swing.yaml` | `configs/tw_stock_daytrading.yaml` |
| 短訓 timesteps | 5e5 | 5e5 | 5e5 | 5e5 |
| 完整訓練 timesteps | 3e6 ~ 6e7 | 3e6 ~ 6e7 | 3e6 ~ 6e7 | 3e6 ~ 6e7 |
| `enable_earlystop` | true | true | true | true |
| `earlystop_warmup_rate` | 0.3（預設）；程式碼修改後 0.05~0.1 | 同左 | 同左 | 同左 |

### Per-Config 最佳參數來源

所有 config 的冠軍參數、飽和軸、Lesson 索引統一彙整於 [baseline.md](./baseline.md)——**唯一事實來源**。

- 新 campaign 的 baseline trial、`debug_program.md`、`data_program.md` Phase B 一律從 baseline.md「§A 冠軍參數」套用
- 規劃 trial 前必掃「§B 飽和軸」與「§C Lesson 索引」
- `Keep` 突破、軸飽和判定或新 Lesson 出現時，**同步更新 baseline.md** 對應區段
- 歷史 campaign 資料夾保留為審計存檔，僅作細節追溯

---

## 9. 優化指標

- **Primary**：sharpe_ratio
- **參考**：max_drawdown（不作決策依據；僅進入 §5 加權公式）

當 trial 設 `--run.metric_for_best_model sortino_ratio` 時，best model 選擇與 EarlyStop 改以 Sortino 為主；§5 公式不變。

---

## 10. Campaign-level early-abort

任何 campaign 若連續 ≥ 3 個 trial 對 primary objective 與 baseline 無顯著差異
（|Δ̂metric| < noise_floor），且**根因已在 baseline.md 結構性結論**——強制 STOP 當前 campaign。

**STOP 不等於空手停下等人指方向。** 依 §★ 研究北極星執行**新井生成協定**：
生成打破共同假設的候選格子 → 離線 oracle-MI gate 打分 → 排序 → 過門檻者升 RL →
把「哪些過/哪些死/死在哪個假設」整理成一輪回報，交使用者裁決該打哪一格。
只有連 oracle-MI gate 都無新家族可過時，才回報「當前模態已窮盡、建議注入新 observation 模態」。

例：BTC 1MIN 在 L-D12（direction-prediction collapse）未解前，方向式 feedback / weights 探索的 CAGR 必然 ≤ 0；
繼續跑同質 weight axis 只會產出同質 Lesson。正確轉場＝改攻**關係型 / 二階 vol / 棄權-meta / 新編碼**新井
（見 §★ 生成優先方向），或把 RL 重定位為「校準訊號上的 sizing/棄權」而非從零發現方向。

---

## 11. 程式碼修改的失效傳播

改動程式碼後，判斷哪些既有 campaign 結論失效、需要重訓哪些。

### 核心原則

> **一份 `closure.md` 只在「它當初最佳化所對應的 reward 訊號」不變時才有效。**

PPO 的 `lr / batch / gamma` 是針對當時的 reward 數值分布調出來的（reward scale 直接影響 value_loss、梯度量級）。判斷關鍵：**上游 campaign 當作固定背景的設定（如 feedback 的 FB_bg），它產生的 reward 有沒有被本次改動波及？**

> FB_bg = PPO/Network campaign 當時用的 feedback 設定。
> `combined` 走 `risk_adjusted` 路徑、`risk_adjusted` 走 `_BaseRiskAdjusted` 基類——改基類即波及 `combined`。

### 判斷樹

| 情況 | 改動波及上游背景的 reward？ | 重訓範圍 |
|------|---------------------------|---------|
| **A. 純重構** — reward 數值前後逐點相同 | 否 | 全部不用重訓 |
| **B. 改動鎖在背景用不到的路徑** | 否 | 只重跑受影響的下游 campaign |
| **C. 波及背景但幅度小**（< ~10%、無變號） | 是（輕微） | 重跑下游；上游 best 做 1 seed smoke test |
| **D. 波及背景且幅度大**（變號、新增 reward 項、改觸發時機） | 是（重大） | 全鏈重訓 |

### 落格判斷（便宜的檢查）

不用猜——取上游背景設定，在固定一段資料上用舊程式 vs 新程式各算一次 reward 序列：
逐點相同→A；背景路徑完全沒動到→B；有差但小→C；差大/變號/結構不同→D。
或：用上游 best 參數 + 新程式碼跑 500K smoke test，Sharpe 對得上舊 closure 即 B/C，明顯退步即 D。

### 全鏈重訓順序

依賴鏈 **PPO → Network → Feedback**，重訓必須由上游往下游。
重訓首個 trial 建議 `earlystop_warmup_rate=0.05~0.1`，讓破壞性改動提早觸發終止。

重訓產生新 closure.md 後，**同步更新 [baseline.md](./baseline.md)** 對應 config 的「§A 冠軍參數」與來源欄。

---

## 12. Git 治理（2026-09-21 改版：單 trunk、campaign 分支、PR 制）

> 舊的三層（`main ← autoresearch ← exp/*`）已於 2026-09-21 整併並封存為 `archive/*-20260921` tag。
> **不再有長期標的分支。** 研究產物與程式碼同一條 trunk，靠目錄與 `campaign.yaml` 區分，不靠分支。

### 12.1 分支結構

```
main                                  ← 唯一 trunk：平台 code + 研究文件；只收 PR
├── feat|fix/<簡述>                   ← 平台變更（modules/ configs/ tests/ 可重用 tools/），數天內合併
├── research/<campaign-id>            ← 一個 campaign 一條；結案（closure + campaign.yaml verdict）即合併、刪除
└── worktree/<phase>                  ← campaign 內的 phase 隔離（/worktree skill），合回 research/*
```

- campaign 目錄名沿用（`legacy_dir`），分支名用座標 id：`research/TWD-LBL-014`
- `main` 的平台版本由 `PLATFORM_VERSION` + `CHANGELOG.md` 追蹤（`principles/platform_version.md`）

### 12.2 Commit 分層（不變：實驗 / 程式碼 / 文件分開）

| 類型 | 訊息格式 | 內容 |
|---|---|---|
| 規格凍結 | `spec(<campaign>): ...` | design.md 凍結段；**必早於**第一筆 exp |
| 實驗記錄 | `exp(<campaign>): trial NNN <hypothesis> -- <decision> (<一句讀數>)` | reports/、TSV 一行、tree 更新、T0 |
| 儀器 / 平台 | `feat(<module>)` / `fix(<instrument>)` | 程式碼，flag-gated 預設關；`fix` 必附 CHANGELOG PATCH |
| 文件 | `docs(<scope>)` | baseline / closure / campaign.yaml / lessons.yaml |
| campaign 一次性腳本 | 隨 `exp` 或 `tools(<campaign>)` | `autoresearch/<campaign>/tools/`（**不再 gitignore**） |

**禁止**：儀器修正與判準回改同一 commit；per-trial 雜訊與平台 code 同一 commit。

### 12.3 Campaign 生命週期

1. **開**：HypothesisLead 卡片批准（issue `todo`）→ `git switch -c research/<campaign-id> main` → 建目錄、`campaign.yaml`（`schemas/campaign.schema.yaml`）、TSV、`research_tree.md`、`closure.md` 骨架
2. **跑**：每 phase 一個 `/worktree`；長任務 detached + job card（內部營運文件，未公開）
3. **結案**：`closure.md`、`campaign.yaml` 的 `verdict` / `lessons`、T1 簡報 → issue `in_review` → `[ResearchReviewer]`
4. **合併**：Approve 後開 PR `research/<id>` → `main`；CodeReviewer 審其中的平台 code（campaign 腳本低門檻）；merge 後刪分支；Librarian 更新 `lessons.yaml` 與索引

### 12.4 Branch 命名

| 用途 | 命名 |
|---|---|
| Campaign | `research/<UNIVERSE>-<FAMILY>-<seq>` |
| 平台功能 / 修正 | `feat/<簡述>`、`fix/<簡述>` |
| Bug 調查 | `debug/<config>-bug-NNN` |
| Phase 隔離 | `worktree/<campaign>-<phase>` |
| 封存 | `archive/<name>-<YYYYMMDD>` tag（不是分支） |
