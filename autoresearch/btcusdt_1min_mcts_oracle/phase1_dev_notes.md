# Phase 1 Dev Notes

> 對應 [design.md §4](./design.md)。記錄 DP solver 實作決策、smoke test 結果、
> 待用戶確認的設計分歧，作為 full-scale run + report 前的 checkpoint。

## 實作摘要

| 檔案 | 行數 | 角色 |
|---|---:|---|
| `tools/mcts_oracle/dp_solver.py` | ~80 | 向量化 Bellman backward induction |
| `tools/mcts_oracle/smoke_test.py` | ~85 | 10k-bar 健檢 + 全量 runtime 推估 |
| `tools/mcts_oracle/__init__.py` | 0 | package marker |

### 演算法等價形式

design.md §4.1 是「每 start bar t 跑一條 D 步 backward sweep」的視角，
實作改寫為「**對所有 t 同時做 D 次迭代**」（等價，但效率高一階）：

```
V_d[τ, pos] = max_target step_pnl(τ, pos, target) + V_{d-1}[τ+1, target]
V_0[τ, pos] = -legs(pos, FLAT) · cost              # 強制平倉
迭代 d = 1, 2, ..., D
最終 V_D[τ, pos] 即「從 τ 啟始 D 步 lookahead 的 V*」
```

時間複雜度 O(D · N · 9)；全部用 numpy broadcast。

### 倉位 / 成本參數（對齊 [baseline.md §A](../baseline.md)）

| 參數 | 值 | 來源 |
|---|---|---|
| `leverage` | 50.0 | `configs/btcusdt_1min.yaml` |
| `position_ratio` | 0.85 | `params.py` default |
| `cost_per_side` | 0.0007 | `trading_cost 0.0005 + slippage 0.0002` |
| `exposure` | `lev × pos_ratio = 42.5` | derived |
| `cost_per_leg` | `cost_per_side × exposure = 0.02975` | derived |
| `γ` | 1.0 | design.md §4.1（finite horizon, no discount） |
| transition legs | LONG↔SHORT = 2，其餘 1 | design.md §1.3 |

## Smoke Test 結果（last 10k of train，D=30）

```
DP runtime: 0.018s for N=10000, D=30
valid bars (with lookahead): 9970 / 10000

V*[FLAT]   mean=+0.4561  std=0.4975
V*[LONG]   mean=+0.4550  std=0.4962
V*[SHORT]  mean=+0.4572  std=0.4999

entry decision dist (current=FLAT):
  SHORT: 25.33%
  FLAT:  52.55%
  LONG:  22.13%

extrapolated runtime for full train (N=1.6M, D=240): ~23s
```

### 解讀

- V* 量級在 +45% 區間 = oracle 看到 future direction，30 bar 內滿曝險 42.5× 的最佳 path 平均累積 45% fractional return。Std ≈ mean 表示 regime 差異大。
- **Entry 決策 53% FLAT** = oracle 多數時刻判定「無倉位最優」。這是好現象——若 oracle 在 noisy 區段傾向 FLAT，imitation 訊號就不會強迫 RL overtrade。
- LONG / SHORT 比例 ≈ 22% : 25%，輕微偏 SHORT。10k bars 區間是 2020-09，BTC 在那段震盪，偏空合理。Full-scale 應重新檢視。
- Runtime 0.018s / 10k bars → full train (1.6M, D=240) ~23s 級。所有 12 個 (D, split) 組合估 5–10 分鐘可跑完。

## 待用戶確認 / 設計分歧

### Q1. 中間 bar liquidation 是否要 model？

當前 DP **不模擬 margin call**。在 leverage 50 下，oracle 可能規劃出「實際會爆倉但 DP 結論為高 V*」的路徑，使 V* 上限被高估。

| 選項 | 優缺 |
|---|---|
| (a) **保持不模 liquidation** | 簡單；V* 視為「無爆倉約束的理論上限」；要求 Phase 1 報告明確標註 | 
| (b) 加 intra-bar liquidation check | 需 High/Low 欄；DP 狀態需含 entry_price → 狀態空間爆炸 |
| (c) 在 step_pnl 內檢查 累積回撤 > margin_ratio 時懲罰 | 折衷；可在 Phase 1 跑兩版做敏感度 |

> **建議 (a)**：Phase 1 上限驗證的目的就是「理論最佳」，把 liquidation 留到 Phase 2 整合時用實際 PPO env 跑。報告會明確說 V* = 無爆倉上限。

### Q2. close price 用 mid 還是 high/low？

當前 reward 用 close-to-close return；實際 broker 滑點已含在 cost。要不要用 HLC3 typical price？

> **建議**：保持 close-to-close（與 baseline env reward 對齊；HLC3 是 V3 feature 通道用途，不是 broker fill price）。

### Q3. 終端強制 FLAT 的時點

當前實作 V_0[τ, pos] = -legs(pos, FLAT)·cost，意指「在 bar τ 結束時強制平倉，不再持有」。
若改為「在 bar τ+1 開盤強制平倉」會有不同 cost 時序，但對 D=30+ 量級影響可忽略。

> **建議**：保持當前實作。

### Q4. 報告 §1「Oracle 自身上限」如何定義？

Phase 1 報告 §1 要算 oracle 策略自身的 CAGR / Sharpe。方法：
1. 模擬 oracle 從第一個有 lookahead 的 bar 開始，按 best_target 順序下單
2. 套用實際 broker（含 cost）計算 PV 軌跡
3. 出 CAGR / Sharpe / MaxDD

> 細節待 Q1 確認後再寫 `oracle_strategy_eval.py`。

## 下一步

待用戶 review smoke test 結果與上述 Q1–Q4 後，撰寫：
1. `tools/mcts_oracle/run_full_scale.py` — D ∈ {30, 60, 120, 240} × {train, valid, test} = 12 parquet
2. `tools/mcts_oracle/oracle_analyzer.py` — features-MI、決策類別分解、regime breakdown
3. `tools/mcts_oracle/oracle_strategy_eval.py` — oracle 策略自身績效（§1 上限）
4. `reports/phase1_oracle_ceiling.md` — 7 章報告 + Go/NoGo
