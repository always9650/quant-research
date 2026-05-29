# Playbook：程式碼漏洞偵測

> 由 `autoresearch/debug_program.md` 引用。共用規則見 [_common.md](../_common.md)。

## 訓練固定值

- `--ppo.total_timesteps 500000`（最小有效步數，加速 debug 迭代）
- `--run.enable_earlystop false`（禁用早停；啟用時若首次驗證即保存 uninitialised 模型，模型沒學到東西）

## 最佳參數來源

啟動時讀取 [baseline.md](../baseline.md) 對應 config「§A 冠軍參數」抽 PPO + Network + Feedback 設定。
（歷史 campaign `closure.md` 為審計用，非主來源。）

## 對齊 RL 設計要領

Debug 修 bug 時若改動到下列模組，須引用對應原則：

| 模組改動 | 對齊 |
|---|---|
| `action_masks.py` / `trading_rules.py` | P-RL-06 |
| `feedback/risk_adjusted.py` 基類（reward 數值結構）| P-RL-01, P-RL-07 |
| observation / state 組裝 | P-RL-02 |

Bug 報告 Step 4-C 模板的「修正方向」段必含對齊原則表。

## 異常類別定義（Step 4-A 量化基準）

| Key | 判斷條件 | 意義 |
|-----|---------|------|
| `defense_triggered` | `predict_action != action_type` | 第二道防線（`trading_rules.py`）觸發 |
| `reward_outliers` | `|reward| > 10` | reward 大幅跳躍 |
| `float_noise` | `reward != 0` 且 `|reward| < 1e-10` | 浮點精度殘餘 |
| `trade_inconsistency` | `trade_success=True` 且 `trade_amount=0` | Trade 狀態不一致 |
| `hold_no_pos_positive_reward` | `action_type=2` 且 `current_position=0` 且 `reward > 0` | rolling Sharpe 老化誤給正向 reward |

量化優先順序：**異常計數由高到低**決定本次調查目標。

## Bug 類型 → 閱讀模組對應

| Bug 類型 | 需閱讀的模組 |
|---------|------------|
| `defense_triggered`（第二道防線頻繁觸發） | `modules/action_masks.py`、`modules/trading_rules.py`、`modules/broker.py` |
| `reward_outliers`（Reward 初始化 / 年化因子） | `modules/feedback/risk_adjusted.py`（`_BaseRiskAdjusted.calculate_reward`；sortino 變體共用同基類） |
| `hold_no_pos_positive_reward` | `modules/feedback/risk_adjusted.py`（`_handle_period_boundary` 與 `_metric()`；sortino 變體於 `risk_adjusted_sortino.py`） |
| `float_noise` | `modules/trading_environment.py`（`step()` 的 clamp 邏輯） |
| `trade_inconsistency` | `modules/broker.py`、`modules/account.py` |
| mask 規則錯誤 | `modules/action_masks.py`（Rule A / Rule C `get_forbidden_actions`） |

## 分析工具

```bash
uv run python tools/analyze_trade_log.py \
  --log-file logs/bug_{CONFIG}_{BUG_ID}/trade_log_*.csv
```

輸出：(1) JSON 異常統計（各 key 計數）；(2) 前 50 筆 trade_log 表格（眼球檢查用）。

## Bug 報告模板（reports/bug_{BUG_ID}.md）

```markdown
# Bug {BUG_ID} — {一行主題}

**Config**：{CONFIG}
**Training Run**：{TRAINING_DIR}
**Trade Log**：`logs/bug_{CONFIG}_{BUG_ID}/trade_log_*.csv`

## 異常統計

| 類別 | 計數 |
|------|------|
| defense_triggered | N |
| ... | ... |

## 現象

（trade_log 中觀察到的具體數據，含代表性 row 列舉）

## 根源假設

（程式碼位置與邏輯錯誤，含具體行數）

## 修正方向

（建議的程式碼修改，含 diff 草稿）

## 驗證方式

（修正後如何確認 bug 已修復，預期 anomaly_count 降至多少）

---

## 修正紀錄

（Step 5 完成後填寫）

**Commit**：{commit_hash}
**修改摘要**：...
**驗證結果**：anomaly_count {before} → {after}
```
