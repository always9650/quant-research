# RL 量化交易設計要領（強制對齊清單）

> 由 `_common.md` 引用為**規劃 Step 1 強制 gate**。
> 任何 trial 若改動 reward / observation / action space / exploration / curriculum / mask / pretrain，
> 報告 Section 3 推理段必須附「對齊原則表」（見 [report_example.md](./report_example.md)）。

---

## 核心命題

RL 量化交易中，模型不開倉通常是因為：
- 不交易 reward = 0
- 隨機交易 reward < 0（fee / slippage）

因此模型容易學到「空手最優」。

**核心目標**：讓模型學到「某些時候進場的期望 reward > 0」。

---

## 10 條設計要領

### P-RL-01 — Reward Shaping（最重要）

不要只用 realized PnL。建議：

```
reward = equity_delta - fee - risk_penalty
        ↑ 或
reward = delta_unrealized_pnl + realized_pnl
```

讓**持倉期間持續收到 reward**，否則開倉信號太稀疏無法學。

對齊本專案：`feedback.combined_v2_*`、`risk_*_weight`、`risk_drawdown_weight`、`risk_lock_in_bonus`。

---

### P-RL-02 — Observation 必須完整

observation 至少包含：
- `current_position`
- `unrealized_pnl`
- `entry_price`
- `holding_duration`

否則模型不知道自己是否持倉，無法做平倉決策。

對齊本專案：`data.*`、processor V2/V3、`TradingEnvironment` observation 組裝邏輯。
規劃 Step 1 若改動 observation 維度（新增/移除特徵、切 processor 版本），須驗證上述四欄存在。

---

### P-RL-03 — Early Training 降低交易成本

curriculum learning：

```
初期：fee = 0、無 slippage
後期：逐步加入真實成本
```

理由：訓練初期 reward < 0 會讓 PPO 立刻收斂到 hold。先讓 agent 學會「進場有 edge」，再加成本驗證 edge 是否真的存在。

對齊本專案：`trade.trading_cost`、curriculum schedule（目前未實作—屬未來工具）。

---

### P-RL-04 — 強化 Exploration

提高 `ent_coef`，避免 PPO collapse 成 `hold probability → 99%`。

建議：
- early entropy high（鼓勵探索開倉）
- late entropy low（收斂執行）

對齊本專案：`ppo.ent_coef`、`ppo.clip_range`、PPO playbook 區段 D。
規劃 Step 1 若調 `ent_coef`，須說明屬於 early-stage 探索或 late-stage 收斂。

---

### P-RL-05 — Action Space 設計

避免：`[hold, buy, sell]` 離散三選一（容易學成全 hold）。

建議：`target_position ∈ [-1, 1]`
```
-1 = short
 0 = flat
+1 = long
```

對齊本專案：`network.env_mode`、現行 `MultiDiscrete([3])` / `MultiDiscrete([3, N_lev])` 屬離散方案。
若立 campaign 切連續 target_position，須先評估 `MaskablePPO` → `SAC/TD3` 的算法切換成本。

---

### P-RL-06 — Invalid Action Mask

已有 long 時禁止再次 open long，避免污染 policy。

對齊本專案：`action_masks.py`、Rule A / Rule C、`trading_rules.py` 雙層防線。
規劃 Step 1 若改 mask 規則，須同步檢查 `trading_rules.is_trade_allowed()` 一致性（不一致代表第二道防線會頻繁觸發 → action_type 與 predict_action 出現大量不符）。

---

### P-RL-07 — Dense Reward 優於 Sparse Reward

不要只在平倉時給 reward，否則開倉行為難以學習。

對齊本專案：`enable_risk_reward_only_on_close`、`risk_lock_in_bonus`、`combined_v2` 的四桶（w_open/w_hold_pos/w_hold_flat/w_close）。
`enable_risk_reward_only_on_close=True` 屬於違反此原則的設定——僅在 sortino lock-in 等特殊需求下使用，且需 P-RL-08 補強。

---

### P-RL-08 — Entry Quality Bonus

若開倉後 favorable excursion 高，可給額外 reward，鼓勵抓趨勢進場。

對齊本專案：`feedback.combined_v2_w_open`、`shadow_realized_*`（kline feedback）、未來 reward shaping 可加 MFE-based bonus。

---

### P-RL-09 — Pretrain / Imitation Learning

可先用 supervised 學：
- breakout
- MA crossover
- momentum

再 RL fine-tune，避開冷啟動「全 hold」陷阱。

對齊本專案：目前未實作；屬未來工具。立 imitation pretrain campaign 時須引用此原則。

---

### P-RL-10 — 真正核心：edge 是否存在

RL 是否會開倉，**本質取決於資料中是否存在可學 edge**。
若市場接近 random walk，最佳策略可能真的是不交易。

對齊本專案：**新 campaign 立項 gate**。立 campaign 前若連續 N 個前置 trial 顯示 CAGR ≤ 0、ep_rew_mean 無正向、特徵 IC ≈ 0，應先用 `tools/feature_diagnostics/` 驗證 edge 存在（Layer 1 IC / regime split），再決定是否值得跑 reward / network campaign。

對齊本專案：`tools/feature_diagnostics/ic_analyzer.py`、`autoresearch/baseline.md` §B 飽和軸（若所有 reward 軸皆飽和且 CAGR 仍負 → 強烈暗示無 edge）。

---

## 強制對齊矩陣

規劃 Step 1 推理段若涉及以下改動類型，**必須引用對應原則 ID**：

| 改動類型 | 強制對齊 |
|---|---|
| reward shaping（`feedback.*`、`combined_v2_*`、`risk_*`） | P-RL-01, P-RL-07, P-RL-08 |
| observation / 特徵（`data.*`、processor 版本） | P-RL-02 |
| 交易成本 / curriculum（`trade.trading_cost`、schedule） | P-RL-03 |
| `ent_coef` / clip / exploration | P-RL-04 |
| action space / env_mode | P-RL-05 |
| action mask（`action_masks.py`、`trading_rules.py`） | P-RL-06 |
| 預訓練 / imitation | P-RL-09 |
| 整體 campaign 立項 | P-RL-10（先論證 edge 存在） |
| 新 config / 新資料模態的**首個** campaign | **P-METHO-01**（先過離線 MI gate，未過 → `GateFail`） |
| 一個 campaign 含 **≥3** 候選假說 / 參數軸 | **P-METHO-02**（先 pairwise 排序，只投 Top-K） |
| 引入**外部資料模態**（funding/OI/basis/外部序列） | **P-METHO-03**（外部真實序列前置落地，禁 proxy 先跑） |
| 任何 **`Keep` 突破 / 結構性結論**（軸封死、物理上限） | **P-METHO-03**（報告附對抗驗證段） |

> P-METHO-01/02/03 為 Robin 架構對照導出的**流程原則**，完整定義與出處見
> [methodology_robin_comparison.md](./methodology_robin_comparison.md)。
> 與 P-RL-10 的關係：P-RL-10 論「edge 是否存在」，P-METHO-01 把它升級為
> **day-1 硬性前置 gate**（先量測、後干預）。

---

## 報告對齊原則表（必附格式）

| 原則 ID | 是否對齊 | 證據 / 偏離理由 |
|---|---|---|
| P-RL-01 | ✓ | combined_v2 四桶 dense reward 完整覆蓋 open/hold/close |
| P-RL-07 | ✓ | gate=False，hold-streak EMA 提供持倉中 reward |
| P-RL-08 | ◐ | w_open=0.6 提供 entry weight，但無 MFE-based bonus |

`◐` 表部分對齊；`✗` 表偏離（需在「偏離理由」欄補論點）。

---

## 偏離原則的 trial 處理

不對齊**不阻止訓練**，但：

- Trial 結果為 **Noise / Crash** 時，TSV 的 `decision` 為主決策，
  reports/ 的「診斷」段必須**明確引用偏離的原則 ID**（例：`P-RL-04 偏離：ent_coef=0.005 < 建議下限，policy collapse 已預料`）
- 同一原則被連續 3 個 trial 偏離且皆失敗 → baseline.md §C 新增 Lesson，標 `principle: P-RL-NN`，避免後續 campaign 再犯
