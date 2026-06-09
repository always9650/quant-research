# Robin 對照 — autoresearch 方法論改進備忘

> 來源：[Future-House/robin](https://github.com/Future-House/robin)（多智能體科學發現系統）。
> 用途：把 Robin 的三條可遷移流程原則對照 autoresearch 過去結案教訓，提出**具體 playbook 修改建議**。
> 狀態：**已併入 gate**（2026-06-09）。P-METHO-01/02/03 對齊表已進 `rl_design_principles.md` 強制對齊矩陣
> 與 `_common.md` §3；P-METHO-01 為 `_common.md` §3.1 硬 gate。本檔為三原則的完整定義與出處。
> 撰寫日：2026-06-09。

---

## 0. Robin 核心流程（被借鑑的部分）

```
Assay Generation        # 先生成「可量測的偵測方法」假說（不是直接生成藥）
  → Literature Validation  # 每個 assay 進實驗前先用外部文獻接地
  → Pairwise Ranking       # assay 之間兩兩比較排序，廉價篩選
  → Therapeutic Generation # 只在排序勝出的 assay 上才投入昂貴干預設計
  → Iterative Refinement    # 實驗數據結構化回饋下一輪假說
```

可遷移原則只有三條，分別對應 autoresearch 三個**已被歷史結案實證過的系統性疏忽**。

---

## P-METHO-01 — Assay-first：先證「訊號可量測」，再投「干預設計」

**Robin**：先生成 assay（量測層），確認機制可被偵測，**才**生成 therapeutic（干預層）。

**本專案對照（疏忽）**：P0+V2 / v2.5.1 / longShort / combined_v2 等多個子專案，都是**先做干預**
（reward shaping / 表徵 V2-V3 / sizing），跑到結案才回頭發現**量測層沒方向 edge**：

- `project_mcts_oracle_phase2_closure`：「root cause = observation 缺訊號（oracle-MI≪0.3）；
  reward/aux/TF/sizing 皆表象；下個方向**先過離線 oracle-MI gate 再投 RL**」
- `project_exposure_cost_axes_exhausted` / OQ-34：spot（leverage=1、無清算）跑滿 3M 仍 CAGR<0、DA≈0.50
  → **根因 A（缺 edge）決定性確認**。

`rl_design_principles.md` 的 P-RL-10 已寫「edge 是否存在是 campaign 立項 gate」，
但它是**軟性建議**，且 Layer 1 診斷是踩坑多次後才補上的。Robin 把「量測 gate」放在 **day-1 硬性前置**。

### 具體 playbook 修改建議

1. **把 P-RL-10 從軟建議升級為硬 gate**：在 `_common.md` 規劃 Step 1 新增一條——
   > 任何新 config / 新資料模態的**第一個 campaign**，若改動 observation/資料來源，
   > **必須先跑 `tools/feature_diagnostics/run_all.py` 並通過離線 MI gate（btcusdt 1MIN 門檻 ~0.1）**，
   > 未過則 `decision=GateFail`，禁止進入任何 reward/network/sizing campaign。
2. 同一資料模態下，干預類 campaign（feedback/network/sizing）在 baseline.md §B 標註
   「上游 edge gate 通過日期 + MI 值」，作為立項前置欄位。

---

## P-METHO-02 — 假說 pairwise ranking 前置層（廉價先篩、昂貴後投）

**Robin**：assay 之間**兩兩比較**排序，只把昂貴步驟施加在勝出者上（資源漏斗）。

**本專案對照（疏忽）**：三條協調器多為**並列窮舉 + 逐 trial 短訓**。
`project_exposure_cost_axes_exhausted`（三軸窮盡）、`project_ohlcv_composite_ic_ceiling` 都是
**把整條軸跑完才結案**——缺一個「進昂貴 3M 訓練前，先讓候選假說彼此相對排序」的廉價篩選層。

> Robin 的洞見：LLM（或任何排序器）對**相對優劣**的判斷遠比**絕對打分**可靠。
> 本專案目前是對每個 trial 給絕對 metric，缺相對排序。

### 具體 playbook 修改建議

在 `program.md` Step 1 與昂貴訓練之間插入**「假說排序」中段**：

1. 一個 campaign 列出 N 個候選參數軸 / 假說後，先用**廉價代理信號**做 pairwise 排序：
   - feature 層假說 → Layer 1 IC/MI（已有工具，免訓練）
   - reward/exploration 假說 → 極短訓（≤ 20 update）的 ep_rew_mean 斜率 + DA，僅作**相對**排名
2. 只對排序 **Top-K**（建議 K=2~3）投入完整 3M 訓練。
3. research_tree.md 記錄被排序淘汰的候選（**避免日後重跑**），對齊 `_common.md` §0「no silent truncation」。

> 注意：短訓只用於**相對排序**，不可作絕對 baseline 評價（`feedback_short_training_pitfall`：
> 20 update 下 $1990 ≠ 50× ceiling）。排序層的輸出是「先跑誰」，不是「結論」。

---

## P-METHO-03 — 外部證據前置接地 + 結構化回饋閉環

**Robin**：(a) 每個假說進實驗前先用文獻接地；(b) Finch agent 把實驗數據結構化回饋下一輪。

**本專案對照（疏忽）**：

- **外部接地不足**：A7/A8 funding 結論「directional correctness needs **external real funding series**」
  ——先用了 proxy/合成訊號，跑完才發現需要真實外部序列。
- **回饋是人工搬運**：閉環依賴「每 30 分鐘人工監控 + 讀 trade_log/TB」（`feedback_training_monitor_cadence`），
  lessons 散落多個 project memory；`baseline.md` 是手動版的回饋彙整，非自動閉環。
- **確認偏誤**：`project_bclass_ic_mi_campaign`「audit『≡+1 死特徵』措辭實證有誤」、
  `project_btcusdt_50x_liquidation`「先前 42.5× 物理上限結論修正」——
  皆**先下結論、後被推翻**，缺獨立對抗驗證視角（debug_program 偏 code bug，不偏「結論是否被過早接受」）。

### 具體 playbook 修改建議

1. **外部資料模態立項前置**（對齊 P-RL-02 / P-METHO-01）：
   任何引入新資料模態（funding/OI/basis/外部序列）的 campaign，
   Step 1 必須先確認「**外部真實序列可取得且已落地 `Datas/`**」，禁止用 proxy 先跑 RL 才回頭補。
2. **結構化回饋**：每個 campaign `closure.md` 強制新增一段「**回饋進下一輪的約束**」
   （哪些軸封死、哪個 gate 必過、下個 campaign 繼承哪些固定背景），由 baseline.md §B/§C 索引。
3. **獨立對抗驗證**：對任何 `Keep` 級突破或「結構性結論」（如「軸永久封死」「物理上限」），
   報告 Section 必附一段**對抗驗證**（一個獨立視角嘗試 refute 此結論），
   降低「先下結論後被推翻」的確認偏誤。可由 debug_program 擴充職責或新增 reviewer 角色。

---

## 對齊矩陣（建議併入 rl_design_principles.md 強制對齊表）

| 改動類型 | 強制對齊 |
|---|---|
| 新 config / 新資料模態的首個 campaign | **P-METHO-01**（先過離線 MI gate） |
| 一個 campaign 含 ≥3 候選假說 / 參數軸 | **P-METHO-02**（先 pairwise 排序，只投 Top-K） |
| 引入外部資料模態 | **P-METHO-03(1)**（外部真實序列前置落地） |
| 任何 `Keep` 突破 / 結構性結論 | **P-METHO-03(3)**（附對抗驗證段） |

---

## 一句話總結

Robin 的可遷移核心 = **「先確認可量測訊號存在（assay-first）→ 外部證據接地 → pairwise 廉價排序 → 才投昂貴干預」**。
autoresearch 最大系統性疏忽是**順序反了**：多個子專案先做 reward/表徵/sizing 干預，結案才發現量測層沒 edge。
oracle-MI gate 與 Layer 1 診斷方向正確，但本該是**所有 campaign 的 day-1 硬性前置**，而非逐次踩坑後補上。
