# Research Plan — btcusdt_1min FOMC × macro

> **Status: PLANNING（未起跑，2026-06-09）**。本檔為立項設計文件，Phase 0 啟動時派生
> `research_tree.md` + `fomc_results.tsv`。
> **核心定位：assay-first。** 先用 event study + edge-vs-cost gate 證明「FOMC 前後 BTC 有
> 可交易方向 edge > 成本」，**過了才**投 RL（Phase 2）。比照 [[mcts_v5_bigwindow]] closure 的
> sequence-joint gate 精神：probe 為 RL 上界，gate 不過則不投 RL。

---

## 0. 立項背景與銜接

前序 `btcusdt_1min_mcts_v5_bigwindow` 結案（結構性 GateFail）：**OHLCV 衍生方向 edge 真實但
~數 bps，結構性 < 7bps/side 成本**，橫跨 per-bar/序列、固定/walk-forward、1min/15min/1h、
D=30–300、全信心門檻。closure 明寫唯一前進方向＝**引入非 OHLCV 新資料模態**（Tier 1：order book /
on-chain / **cross-asset/macro**）攻 edge 強度。

FOMC 利率決議屬 cross-asset/macro 外生資訊，不可由 K 線推導 → **方向正確**。本 campaign 測試假設：
**FOMC 事件前後，BTC 存在系統性、可交易（> 成本）的方向移動。**

### 與使用者原始假設的關係
使用者原假設「FOMC 利率決定 → BTC 當避險走勢」。經驗上 2020 後 BTC 多為 risk-on（鷹派 FOMC → 跌），
「避險」框架方向可能相反——**但這不是 kill criterion**。本 campaign 測的是「有沒有可交易方向 edge」，
方向（long/short）由資料決定，策略對稱。真正的 kill criterion 是 **edge 是否 > 7bps 成本**。

---

## 1. 假設精確化（三個必須先攔下的點）

1. **「避險」框架可能方向相反，但不影響可交易性。** 測 edge 存在性，不預設方向。
2. **訊號的真正來源是「利率意外(surprise)」，不是「日曆」。** 市場已把預期利率 price 進 Fed funds
   futures；決議 == 預期 → BTC 不動。只有 actual vs market-implied surprise 才驅動行情。
   → **本 campaign 決策：Phase 0 先只用「日曆 + 決議（升/降/持平）」**，不算 surprise。若 Phase 0
   event study 顯示**完全無系統性移動**，才回頭評估是否值得投入取得 surprise 資料源（見 §6 open thread）。
3. **樣本數是存亡風險。** BTC 資料 2017-08 → 2025-05（~7.7 年）→ FOMC 排程會議 **~60–65 次**（+少數
   緊急決議）。~60 事件意味：
   - **無法訓練 1min RL policy**（必過擬合）→ 產出形態是 event-study + 規則 overlay，非學習式 1min 策略。
   - 統計宣稱必須用 **event-date permutation / block bootstrap**，t-stat 不可信。
   - BTC macro 相關性非穩態（2017 脫鉤、2021–22 高相關、2023+ 混合）→ 60 事件橫跨多 regime，
     **walk-forward / regime 分層必要**。

---

## 2. Scope（已拍板）

**FOMC 為主、連續 macro 為輔。**

- **主體**：~60 個 FOMC 事件的 event study + edge-vs-cost gate。
- **輔助/對照**：DXY / 美債殖利率 / funding rate 等「每根 bar 都有」的連續 cross-asset 訊號，
  作為 (a) FOMC 反應的 context/control（剔除「BTC 只是跟 risk asset 走」的混淆），
  (b) 若 FOMC 離散事件統計力不足，連續 macro 是 fallback 的 edge 來源。
- **連續 macro 留待 Phase 0 結果決定投入深度**——避免一開始攤太大。

---

## 3. 資料計畫

### 3.1 主資料（Phase 0 需要，P-METHO-03(1) 硬性前置）
> **引入外部資料模態 → 外部真實序列須先落地 `Datas/`，禁 proxy 先跑。**

| 項目 | 內容 | 來源（Phase 0 範圍，免費） |
|---|---|---|
| FOMC 事件表 | date、announcement timestamp（2pm ET → 對齊 BTC UTC）、決議（hike/cut/hold）、target/prior rate | FRED `DFEDTARU`/`DFEDTARL`（目標區間）+ 官方 FOMC 行事曆 |
| BTC 1min | 已有 `Datas/BTCUSDT_1min_raw.npy`（2017-08-17 → 2025-05-02） | 已落地 |

- announcement 時間對齊：FOMC 聲明固定美東 14:00（夏令/冬令時區轉換需處理）→ 轉 UTC 對齊 BTC bar。
- 緊急決議（如 2020-03-03、2020-03-15）單獨標記，event study 可選擇納入/排除做 robustness。

### 3.2 輔助資料（Phase 1+ 視需要）
DXY、UST 2Y/10Y 殖利率、（如可得）BTC perp funding。皆需真實序列落地，不用 proxy。

### 3.3 surprise 資料（延後，見 §6）
Fed funds futures / OIS implied / CME FedWatch / 學界 FOMC surprise 資料集——**Phase 0 不取得**。

---

## 4. 分階段 Gate 設計（assay-first，沿用 v5 工具與 kill criteria）

### Phase 0 — Event Study（最便宜、零 RL、零成本）
**目的**：回答「BTC 在 FOMC 前後到底有沒有系統性移動」。
- 建 FOMC 事件表 + 對齊 BTC。
- 計算每事件的 abnormal return / 累積異常報酬（CAR），窗：
  - 日級 −5d ~ +5d（pre-FOMC drift / post-drift）。
  - intraday −60min ~ +120min（圍繞 14:00 ET 反應）。
- 分組：全體 / 依決議（hike/cut/hold）/ 依 regime（年份或 macro-corr 高低）。
- 產出：CAR 曲線 + permutation 信賴帶（隨機抽非-FOMC 日期建 null 分布）。
- **Kill criteria**：所有分組 CAR 在 permutation 信賴帶內（無系統性移動）→ `GateFail`，
  並評估是否需 surprise 資料（§6）才有訊號。

### Phase 1 — Edge vs Cost Gate（專案硬 gate，沿用 v5 net Sharpe / confidence 概念）
**目的**：系統性移動是否**扣 7bps/side 成本後仍 > 0 且統計穩健**。
- 三組規則式子策略，各自回測：
  - (a) 無條件固定窗 long/short（事件日進、N 日後出）。
  - (b) 條件於決議方向（cut→long / hike→short，或資料顯示的方向）。
  - (c) **pre-FOMC drift**（announcement 前建倉、不需預測 surprise）。
- 每策略報 gross / **net Sharpe**（net = exposure·(sign·r − cost·legs)，注意 v5 已證
  **net Sharpe leverage-invariant**，降 leverage 不解）+ 勝率 + 平均每筆 bps。
- 小 N 嚴謹度：**event-date block bootstrap / permutation** 取代 t-stat；剔除 cross-asset 混淆
  （對照 DXY/SPX beta，看 BTC 是否有**增量**可預測性，而非只是 risk-on beta）。
- **Kill criteria**：無任一子策略 net 穩健 > 0（比照 v5 gate 002/003）→ `GateFail`，**不投 RL**。

### Phase 2 — RL 特徵整合（**只有 Phase 1 過了才做**）
- 把 FOMC-proximity（距下次/上次 FOMC 的 bar 數）+ 決議方向 + （若 §6 補了）surprise
  當特徵加入 observation。
- 此時才走標準 `program.md` / `data_program.md` 流程（Phase B 訓練）。
- 進場前仍須過 Layer 1 `feature_diagnostics`（P-METHO-01）證新特徵 MI 增量。

---

## 5. 方法論對齊（_common.md §3 強制 gate）

| 改動類型 | 對齊原則 | 本計畫落實 |
|---|---|---|
| 新資料模態的首個 campaign | **P-METHO-01**（assay-first 硬 gate） | Phase 0/1 即 assay；未過禁投 RL |
| 引入外部資料模態 | **P-METHO-03(1)**（真實序列前置落地，禁 proxy） | §3.1 FOMC 表先落地 `Datas/` |
| campaign 含 ≥3 候選假說 | **P-METHO-02**（pairwise 排序，只投 Top-K） | Phase 1 三子策略先廉價排序 |
| observation/特徵改動 | **P-RL-02** | Phase 2 進場前過 Layer 1 |
| 任何結構性結論（如「FOMC 無 edge」） | **P-METHO-03(3)**（附對抗驗證段） | Phase 0/1 GateFail report 必附 refute 視角 |
| campaign 立項 | **P-RL-10**（先論證 edge 存在） | 本 campaign 本體即在論證 edge |

---

## 6. Open threads / 決策待補

- **surprise 資料源（延後決策）**：Phase 0 若顯示日曆+決議無訊號，需評估取得 market-implied
  expectation（Fed funds futures / CME FedWatch / 學界 surprise 資料集）來算 actual−expected。
  這是 edge 的真正來源，但取得成本與對齊複雜度較高，故延後到 Phase 0 結果出來再拍板。
- **事後反應 vs 事前 positioning**：announcement 後 BTC 反應在秒～分鐘內完成，1min + 7bps 下 bps
  可能已跑掉（執行/延遲主導）。Phase 0 intraday CAR 會直接顯示反應的時間尺度與幅度，據此判斷
  「事後反應」是否在 1min 粒度可交易，或只有「pre-FOMC drift」這條可行。
- **連續 macro 投入深度**：依 Phase 0 FOMC 離散統計力決定是否擴大為連續 macro campaign。

---

## 7. 可重用資產

- v5 工具：`tools/mcts_oracle/{sequence_joint_probe,sequence_joint_probe_wf,confidence_gate_probe}.py`
  （Phase 1 edge-vs-cost gate 可直接套，把「事件窗」當條件子集）。
- Layer 1：`tools/feature_diagnostics/run_all.py`（Phase 2 進場前 MI gate）。
- BTC 1min raw：`Datas/BTCUSDT_1min_raw.npy`（已落地）。

---

## 8. 下一步（待使用者確認後執行）

1. **Phase 0 落地**：抓 FOMC 行事曆 + FRED 目標利率 → 建 `Datas/FOMC_events.csv`（P-METHO-03(1)）。
2. 寫 `tools/fomc/event_study.py`：對齊 BTC、算 CAR + permutation 信賴帶。
3. 產出 `reports/phase0_event_study.md`，據結果決定是否進 Phase 1 / 是否補 surprise（§6）。

> 註：Phase 0 為純分析腳本 + 文件，依 `feedback_worktree_scope` 不走 /worktree；Phase 2 RL 訓練
> （程式碼變更）時才開 `exp/btc1m-fomc_macro` 分支（_common.md §12）。
