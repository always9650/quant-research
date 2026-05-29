# Playbook：Reward Shaping 參數搜尋

> 由 `autoresearch/program.md` 引用。共用規則見 [_common.md](../_common.md)；曲線分析原則 1-5 見 [_curve_analysis.md](_curve_analysis.md)。

## 固定參數

- `--run.seed 42`、`--ppo.total_timesteps`、earlystop 設定見 [_common.md §1, §8](../_common.md)
- 本 campaign **不探索** `--ppo.*` 與 `--network.*`：固定為前序 campaign `closure.md` / [baseline.md](../baseline.md) §A 對應維度的最佳值（無則 `configs/{CONFIG}.yaml` 預設），全 campaign 所有 trial 一致。

## 可探索參數

**參數目錄、預設值、語意說明以 `modules/params.py` 的 `FeedbackConfig` 為唯一事實來源。**
下表只記錄**研究層**資訊——本子專案的探索範圍與已驗證結論；不重複 `params.py` 的預設值與欄位說明。

### 全變體共用

| 參數 | 探索範圍 | 研究備註 |
|------|---------|---------|
| `feedback_type` | kline / risk_adjusted / combined / risk_adjusted_sortino / combined_sortino | kline 無 portfolio 意識；combined 需搭配早停；`*_sortino` 系列僅懲罰下行波動 |
| `risk_return_scale` | 跨資產校準，非搜尋網格 | tanh 正規化 scale；BTC 50× 用 0.05、TSMC 1× 用 0.005（見 `params.py` metadata）。**w1/w2 之前必先校準** |
| `risk_drawdown_weight` | 0.1 ~ 0.7 | 所有 risk_adjusted 變體共用（w2，unrealized PnL 權重）；0.3 最佳、0.5 過保守 |
| `bankruptcy_penalty` | -5 ~ -50 | 破產一次性懲罰；先固定 -10 再調 |
| `liquidation_penalty` | -5 ~ -0.5 | isolated 模式單次強平懲罰（episode 不終止，較 bankruptcy 輕） |
| `enable_risk_reward_only_on_close` | False / True | **模式 gate**：True → realized 只在平倉計；同時決定 sortino 走 lock-in bonus 還是 hold-streak EMA（見下方說明） |
| `combined_alpha` | 0 ~ 1 | 僅 combined / combined_sortino；kline vs risk 混合比例 |

### Sharpe 變體（feedback_type = risk_adjusted / combined）

| 參數 | 探索範圍 | 研究備註 |
|------|---------|---------|
| `risk_sharpe_weight` | 0.3 ~ 1.0 | per-step return 獎勵權重（w1） |
| `risk_{daily,weekly,monthly}_sharpe_weight` | 0 / 0.1 / 0.3 / 0.5 / 1.0 | 週期 Sharpe 獎勵；0 = 停用 |
| `risk_sharpe_min_periods` | 3 / 5 / 10 / 20 | 計算週期 Sharpe 所需最少點數 |

### Sortino 變體（feedback_type = risk_adjusted_sortino / combined_sortino）

| 參數 | 探索範圍 | 研究備註 |
|------|---------|---------|
| `risk_sortino_weight` | 0.3 ~ 1.0 | per-step return 獎勵權重（w1，鏡射 risk_sharpe_weight） |
| `risk_{daily,weekly,monthly}_sortino_weight` | 0 / 0.1 / 0.3 / 0.5 / 1.0 | 週期 Sortino 獎勵；0 = 停用 |
| `risk_sortino_min_periods` | 3 / 5 / 10 / 20 | |
| `risk_hold_decay` | 0.5 ~ 0.99 | hold-streak EMA 衰減 r1；**僅 gate=False 時生效**。r1↓ 短線 profit-taking、r1↑ 趨勢跟隨 |
| `risk_lock_in_bonus` | 0 ~ 0.5 | 平倉獲利加成；**僅 gate=True 時生效**。0 = 停用 |

### 跨參數行為說明（params.py 看不到的互動）

- **Sharpe / Sortino 系列獨立**：切到 sortino 變體時 sharpe 系列權重不生效，反之亦然（`_load_weights()` 各讀各的）。`risk_drawdown_weight`（w2）由所有 risk_adjusted 變體共用。
- **`enable_risk_reward_only_on_close` 決定 sortino 的 return reward path**（`risk_adjusted_sortino.py:95-122`）：
  - **gate=False**：持倉中非開倉非平倉的 step 走 **hold-streak EMA**（由 `risk_hold_decay` 控制）；開倉/平倉/無倉走 per-step path。`risk_lock_in_bonus` 不生效。
  - **gate=True**：return reward 只在 `is_complete_trade` 時計 realized return，獲利時加 `risk_lock_in_bonus`；EMA 與 `risk_hold_decay` 不生效。
- **best metric 配對**：切 sortino feedback 時 `--run.metric_for_best_model sortino_ratio` 必須同步切，否則 best_model 與 reward 信號不一致。

## 訓練指令範本

```bash
uv run python main.py \
  --config configs/{CONFIG}.yaml \
  --run.seed 42 \
  --ppo.total_timesteps {TOTAL_TIMESTEPS} \
  --run.project_name {project_name} \
  --feedback.feedback_type {feedback_type} \
  {本次探索的 feedback 參數}
```

> 只需列出本次探索與已採納的 feedback 參數；其餘保留 `params.py` / yaml 預設。`feedback_type` 不為 sortino 變體時 sortino flags 不影響 reward，反之亦然。

## 預設探索順序（每 trial 只動 1 個變數）

1. **feedback_type** — 先定變體
2. **risk_return_scale** — tanh 校準（必須先對，否則 w1/w2 無意義）
3. **w1 / w2** — `risk_sharpe_weight` 或 `risk_sortino_weight`、`risk_drawdown_weight`
4. **enable_risk_reward_only_on_close** — gate 模式
5. **gate 相依參數** — gate=True 調 `risk_lock_in_bonus`；gate=False 調 `risk_hold_decay`
6. **週期性獎勵** — `risk_{daily,weekly,monthly}_*_weight`
7. **懲罰細調** — `bankruptcy_penalty` / `liquidation_penalty`

## 參數區段（飽和判定用）

| 區段 A | 區段 B | 區段 C |
|--------|--------|--------|
| `feedback_type` | `reward weights`（w1/w2/scale/週期權重） | `penalties`（bankruptcy/liquidation/gate 相依） |

## 結果記錄（feedback_results.tsv）

固定欄位見 [_common.md §0.2](../_common.md)；本 playbook 起始可變欄位（探索到新參數時依 §2 彈性新增）：

```
trial | project_name | sharpe | sortino | cagr | max_dd | win_rate | total_trades | \
  feedback_type | risk_return_scale | \
  risk_sharpe_w | risk_drawdown_w | bankruptcy_penalty | liquidation_penalty | \
  daily_sharpe_w | weekly_sharpe_w | monthly_sharpe_w | sharpe_min_periods | \
  risk_sortino_w | daily_sortino_w | weekly_sortino_w | monthly_sortino_w | sortino_min_periods | \
  gate_on_close | risk_hold_decay | risk_lock_in_bonus | combined_alpha | \
  decision | report_link
```

> **無 `diagnosis` 欄**——詳細診斷搬至 `reports/fb_{TRIAL_ID}.md`「完整診斷」段。
> 用 `metric_for_best_model=sortino_ratio` 時，sharpe 欄仍記錄該 best step 對應 Sharpe。

## 對齊 RL 設計要領

Feedback 是 reward shaping 主戰場，強制對齊（[rl_design_principles.md](../rl_design_principles.md)）：

| 改動 | 強制對齊 |
|---|---|
| `risk_*_weight`、`combined_v2_w_*`、`risk_drawdown_weight` | P-RL-01（reward shaping）、P-RL-07（dense reward）|
| `risk_lock_in_bonus`、`combined_v2_w_open` | P-RL-08（entry quality bonus）|
| `enable_risk_reward_only_on_close=True` | **偏離 P-RL-07**——須在報告偏離理由欄補論點 |

報告 Section 3 需附對齊原則表。

## Feedback 特有原則

**原則 6 — `risk_return_scale` 是基礎校準，不是搜尋網格**
- scale 代表「一筆正常好交易的 PV 報酬率」；對錯了 tanh 會飽和或無感，w1/w2 全部失準
- 跨資產固定（BTC 50× → 0.05、TSMC 1× → 0.005），校準後其他參數才可跨資產沿用
- 探索其他 feedback 參數前，先確認 scale 與當前 config 的槓桿/資產相符

**原則 7 — `risk_drawdown_weight`（w2）回撤權重**
- w2 控制 unrealized PnL 項；過高 → 模型過保守、交易頻率下降
- 與 w1 搭配時注意總 reward 量級，避免 return 訊號被回撤項蓋過

**原則 8 — `bankruptcy_penalty` / `liquidation_penalty` 次要探索**
- 先固定 `bankruptcy_penalty=-10` 確認 w1/w2 最佳值後再調
- -50 → 極度保守、交易頻率下降；-5 → 不在意破產、過度冒險
- `liquidation_penalty` 僅 isolated 模式生效，較 bankruptcy 輕

**原則 9 — `feedback_type` 切換的前置條件**
- 切換 type 須同時重新確認對應系列的 `risk_*_weight`（敏感度不同）
- combined / combined_sortino 需額外設定 `combined_alpha`
- `risk_adjusted` → `risk_adjusted_sortino` 是「保留 reward 結構、僅換 metric」的最小切換；先固定其他參數僅調 type 觀察單變數效果

**原則 10 — Sortino vs Sharpe 對照**
- Sharpe 用整體 std 懲罰所有波動；Sortino 僅懲罰下行波動（returns < 0）
- 正報酬但 std 偏高（高夏普被「成功的上行波動」拖累）→ 切 Sortino 有機會解放 reward 信號
- 全為負向偏態（多虧少賺）→ Sortino downside_std ≈ Sharpe std → 切換無顯著差異
- 切換動機判定：先看當前 best trial 的 `down_dev / total_dev`，比例 < 0.7 才有切換動機
