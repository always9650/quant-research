# MCTS Oracle 子專案 — Design Document

> Branch: `autoresearch_mcts_oracle`（從 `autoresearch` 切出）
> 啟動日期: 2026-05-30
> 對接協調器: `autoresearch/debug_program.md`（離線分析框架）
> 必讀: [_common.md](../_common.md) / [baseline.md](../baseline.md) §「btcusdt_1min」結構性結論 / [databackground.md](../databackground.md)

---

## §0 緣起

過去 8 個 campaign 一致顯示 BTC 1MIN 上 `CAGR > 0` 不可達；baseline.md 將根因歸於
**direction-prediction collapse**（Win Rate ≈ 0.36 < random 0.50）。Layer 1 + RSI
multi-timeframe 診斷進一步揭示 1MIN 上單 feature |IC| 上限 ≈ 0.058、最佳 RSI
hit_rate ≈ 56%——**訊號層 prior 客觀薄弱**。

本子專案探索新方向：用 **lookahead-D bounded forward search（離線 DP 求 V*）**
產生「未來最佳決策」ground truth，作為 RL 的監督訊號補強。

### 與 AlphaGo Zero 的本質差異（必讀）

| | AlphaGo Zero | 本專案（trading on historical data） |
|---|---|---|
| 環境動態 | 隨機（對手回應） | **完全決定論**（K 線已固定） |
| 分支來自 | 對手 + 自己 | **僅自己的 action** |
| 為何需要 MCTS | 隨機 opponent + 大分支因子 | 不需要；改用 **Bellman DP** 精準求解 |
| Self-play 產生 dynamics | 是 | 否（歷史價格已給定） |

> **命名澄清**：本專案沿用「MCTS Oracle」命名是因為概念脈絡來自 AlphaGo Zero，
> 但實作核心是 **deterministic bounded-depth DP**，不是 stochastic tree search。
> 決定論環境下 UCB exploration 沒意義——能算 expectation 就應算，不抽樣。

---

## §1 核心概念

### 1.1 V* / V_θ 分層（避免混淆）

| 量 | 層級 | 訓練中可變 | 估的對象 | 用途 |
|---|---|:---:|---|---|
| `V*(s)` | **離線常數函數** | 否 | V^*（optimal value） | reward shaping potential / aux head target |
| `V_θ(s)` | **PPO learned head** | 是 | V^π（current policy value） | PPO advantage 估計 |

**重要**：V* 不可餵進 PPO 的 value head 當 target（會讓 advantage 變 biased）。
須用**獨立 aux head** 學 V*，與 PPO 的 V_θ 共享 backbone 但 head 分開。

### 1.2 Leakage 紅線

| 類別 | 內容 | 推論時可重現 | 是否 leakage |
|---|---|:---:|:---:|
| **Observation leakage** | future-derived 量進入 `o_t` | ✗ | **是，致命** |
| **Label/Reward leakage** | future-derived 量只進 loss 答案端 | 不需重現 | **否，這是 supervised 正常用法** |

合法做法：
```
訓練時：
  oracle (有 future 視野) → V*(s)、best_target(s)
  observation o_t          = 與當前 env 一致，只用過去 features
  loss = supervised(aux_head(o_t), V*(s_t)) 或 shaping(reward by V*)

推論時：
  observation o_t = 一樣只用過去 features 算
  policy(o_t) → action   ← oracle 完全不參與
```

> 紅線：任何把 `V*(s_t)` 或 `best_target(s_t)` 直接放進 observation 的設計，
> 即使「只在訓練時加」也禁止——distribution shift 必崩。

### 1.3 Target-state 語義

新增 `TargetStateWrapper` 包覆現有 `TradingEnvironment`，**不改底層**：

```python
class TargetStateWrapper:
    """target ∈ {LONG, FLAT, SHORT}（內部表示 {+1, 0, -1}）"""
    TRANSITIONS = {
        (FLAT,  LONG):  [BUY],          # 1-leg
        (FLAT,  SHORT): [SELL],         # 1-leg
        (LONG,  FLAT):  [SELL],         # 1-leg
        (LONG,  SHORT): [SELL, SELL],   # 2-leg flip
        (SHORT, FLAT):  [BUY],          # 1-leg
        (SHORT, LONG):  [BUY, BUY],     # 2-leg flip
        # (X, X): []  no-op
    }
```

對 MCTS / DP 好處：
- 分支因子恆為 3（無 mask）
- 節點唯一識別 = (bar_idx, position)
- `hold` 歧義消失（target=current 自動處理）

對 PPO 影響：**無**。Phase 1 純離線不用 wrapper；Phase 4+ 才考慮接入。

### 1.4 reward 組合規則（V* 啟用時）

`expert_feedback.kline` 與 `risk_adjusted` 本質上是「V* 的手工近似」。
啟用 V* shaping/aux 時，避免「真值 + 近似值」雙重訊號打架：

| V* 模式 | base reward | shaping | kline/risk_adjusted |
|---|---|---|---|
| OFF（現狀） | raw PnL | – | 維持 | 
| **aux head only** | raw PnL | – | **關閉** shaping 分量；只留 raw PnL | 
| **shaping only** | raw PnL | `γV*(s') − V*(s)` | **關閉** |
| **aux + shaping** | raw PnL | `γV*(s') − V*(s)` | **關閉** |

> 這條規則強制：V* 啟用 → kline/risk_adjusted **不可同時 enable**。
> 違反此規則的 trial 結果**不計入**子專案 §A baseline 採納。

---

## §2 階段路線圖

> 每階段嚴守「**單一變因**」（_common.md §11）。每階段結束須出 report + Go/NoGo。

| Phase | 目標 | 變更層 | 預計時程 | 結束物 |
|---|---|---|---|---|
| **1** | DP 求 V*，oracle 上限驗證 | 純離線分析，不動程式碼 | 3–5 天 | `reports/phase1_oracle_ceiling.md` |
| **2** | aux value-prediction head | PPO loss 加項 | 5–7 天 | `reports/phase2_aux_head.md` |
| **3** | potential-based reward shaping | env reward 包裝 | 5 天 | `reports/phase3_shaping.md` |
| **4** | TargetStateWrapper + BC pretrain | env wrapper + train loop | 7–10 天 | `reports/phase4_target_state_bc.md` |
| **5**（暫定） | feedback func 拆 entry/hold/exit 分量 | feedback module 結構 | 5 天 | `reports/phase5_feedback_split.md`（待 Phase 1 §7 觸發） |

### 階段間依賴

```
Phase 1 ──Go──> Phase 2 ──Go──> Phase 3
                   │
                   └─Phase 1 §7 證據觸發──> Phase 5
                
Phase 3 ──NoGo──> Phase 4（結構性升級）
```

---

## §3 reward / data / param 繼承

從 [baseline.md](../baseline.md) §A 冠軍參數繼承為固定背景：
- PPO: lr=3e-4, n_steps=16384, batch_size=2048, n_epochs=6
- Network: Network3 baseline
- Data: V2 cache（fix_data Trial 002）
- Feedback: **Phase 1 用 raw PnL**（避開 reward shaping 混淆）；Phase 2+ 依 §1.4 規則

trade.leverage **不動**（用戶 memory: leverage_off_limits）。

---

## §4 Phase 1 oracle 上限驗證實驗設計

### 4.1 演算法

```
狀態 s = (bar_idx, position ∈ {LONG, FLAT, SHORT})
終止 bar T = bar_idx + D

V*(T, pos) = 平倉清算 PV（含 transaction cost）
V*(t, pos) = max over target ∈ {LONG, FLAT, SHORT}:
                step_reward(t, pos, target) + γ · V*(t+1, new_pos)

# step_reward = raw PnL（含 transaction cost），不含 shaping
# γ = 1.0（finite horizon，無折現）
```

### 4.2 參數網格

| 參數 | 值 | 備註 |
|---|---|---|
| `D`（lookahead bars） | {30, 60, 120, 240} | 30min ~ 4h 視野；參數化便於後續擴展 |
| `symbols` | `BTCUSDT` only | 先單標的驗證可行性；多標的留 Phase 4 |
| `split` | train / valid / test 三段都跑 | 對齊 databackground.md |
| `transaction_cost` | baseline yaml 值 | raw PnL 含 cost |
| `leverage` | baseline yaml 值 | 不調整 |

### 4.3 算量估計

- BTC 1MIN train = 1.6M bar
- 狀態空間 = bar × 3 position = 4.8M
- 每狀態 3 action × 算 reward + lookup next V* ≈ O(1)
- 總計 ~1.4M × 3 ≈ 4M operations × 4 個 D = **~16M ops**
- numpy 向量化 CPU 一晚跑完；可在 worktree 並行執行

### 4.4 輸出

```
autoresearch/btcusdt_1min_mcts_oracle/oracle_signals/
  BTCUSDT_1min_D30_train.parquet
    columns: bar_idx, ts, V_flat, V_long, V_short, best_target, certainty
  BTCUSDT_1min_D30_valid.parquet
  BTCUSDT_1min_D30_test.parquet
  BTCUSDT_1min_D60_*.parquet
  ...
```

### 4.5 報告章節（`reports/phase1_oracle_ceiling.md`）

| 章節 | 內容 | Go/NoGo 條件 |
|---|---|---|
| §1 Oracle 自身上限 | oracle 策略本身的 CAGR / Sharpe / MaxDD（每 D 一行） | **Sharpe > 2** = 教練可信 |
| §2 D vs 績效 | D=30/60/120/240 績效曲線 | 找最佳 D |
| §3 features-MI 分析 | best_target 與 Layer 1 strong_test features 的互資訊 | **MI > 0.3** = features 可 reconstruct |
| §4 Hit-rate 對比 | oracle 開倉時機 vs RSI_HLC3_100 開倉時機 對齊度 | 顯示替代 RSI 的訊號上限 |
| §5 Regime breakdown | per Regime_Quadrant 的 oracle win_rate | 找 oracle 也救不了的 regime |
| §6 Cost 敏感度 | transaction_cost = {0, baseline, 2×baseline} 對 oracle 上限影響 | 評估 cost 是否吃掉 edge |
| **§7 決策類別訊號質量分解** | per 決策類別（entry/hold/exit/flip）的 features-MI、決策頻率 | **指認哪層最弱** → 是否觸發 Phase 5 |

### 4.6 Go/NoGo

| 條件 | 後果 |
|---|---|
| Oracle Sharpe < 1.0（最佳 D） | **NoGo**：教練自己都打不贏，整個方向重議；可能需切換到更高 TF 或換資料源 |
| Oracle Sharpe ≥ 1.0 但 features-MI < 0.1 | **NoGo**：features 無法 reconstruct oracle 訊號 → 證實 prior 不在現有 features 裡，先換資料源（funding rate / OI / order book） |
| Oracle Sharpe ≥ 2.0 且 features-MI ≥ 0.3 | **Go Phase 2**：可行，開始 aux head 整合 |
| 中間區（Sharpe 1–2 或 MI 0.1–0.3） | **條件 Go**：報告中標註不確定性；Phase 2 設較保守的 success criteria |

---

## §5 Open Questions / 待驗證假設

| ID | 問題 | 觸發時機 |
|---|---|---|
| OQ-01 | D 多大時 oracle 訊號退化為「未來 leak」而非「lookahead prior」？ | Phase 1 §2 D 對比 |
| OQ-02 | 多標的（BTC + ETH）對 Phase 4 BC overfitting 防範實質效果？ | Phase 4 啟動前 |
| OQ-03 | aux head λ 權重對 PPO 主任務干擾的臨界值？ | Phase 2 |
| OQ-04 | shaping 與 aux head 同時開的協同效應 vs 抵銷？ | Phase 3 |
| OQ-05 | feedback func entry/hold/exit 拆分後，原 kline 規則是否仍有 marginal 貢獻？ | Phase 5（若觸發） |

---

## §6 風險與紅線

| 風險 | 對策 |
|---|---|
| oracle 過擬合 lookahead window | Phase 1 §6 對 D 做敏感度；valid/test 分別評估 |
| aux head 主導 backbone 喪失 policy 適應性 | Phase 2 跑 λ_aux ∈ {0.01, 0.1, 1.0} ablation |
| shaping telescoping cancel 失效 | 嚴格 potential-based（Φ 只依 state，不依 action） |
| code 改動破壞 baseline backwards-compat | 所有改動 **flag-gated 預設關**（與 debug_program.md 規範一致） |
| `V*(s)` 進入 observation | **絕對禁止**——design.md §1.2 紅線；CI 檢查 / code review 必查 |

---

## §7 commit 與升級規範

對齊 [memory: autoresearch_commit_hygiene](../../memory/feedback_autoresearch_commit_hygiene.md)：

- **可升級 main 的 code**：拆獨立 commit，flag-gated 預設關
- **per-trial 報告 / 配置 / 雜訊**：另拆 commit，標 `[wip]` 或 `[report]`
- main 升級時用 `git cherry-pick` 精準挑 code commit

對齊 [memory: debug_commit_layering](../../memory/feedback_debug_commit_layering.md)：
- code / config / report 三類分層 commit

---

## §8 與其他協調器的關係

| 協調器 | 關係 |
|---|---|
| `program.md` | 不衝突。本專案產出的 V* 訊號可作為新「reward generator」加入 program.md 的探索維度 |
| `data_program.md` | 不衝突。Phase 4 若引入多標的，可借用 data_program 的 cache pipeline |
| `debug_program.md` | **主要對接**。Phase 1 走 debug 「離線分析」框架；Phase 2+ 若 PPO 訓練異常，走 debug 「短訓 + trade_log」流程 |

---

## §9 變更日誌

| 日期 | 變更 | 觸發 |
|---|---|---|
| 2026-05-30 | 初版建立 | 本次討論 Q1–Q5 結論 |
