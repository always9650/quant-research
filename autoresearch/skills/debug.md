# Skill：程式碼漏洞偵測

> 由 `autoresearch/debug_program.md` 呼叫，負責 debug 研究的固定設定、分析規則與報告規範。

## 訓練固定值

所有 debug 訓練強制套用：
- `--ppo.total_timesteps 500000`（最小有效步數，加速 debug 迭代）
- `--run.enable_earlystop false`（禁用早停；啟用時若首次驗證就保存 uninitialised 模型導致模型沒學到東西）

## Per-Config 最佳參數來源表

啟動時讀取以下 summary 檔，取 **Sharpe 最高** 的 Trial/Training 行，抽取 PPO + Network 參數。

| Config | PPO 參數來源 | Network 參數來源 | Feedback 固定值 |
|--------|-------------|----------------|----------------|
| `btcusdt_1min` | `autoresearch/btcusdt_1min_PPO/summary.md`（目前最佳：Trial 015，Sharpe=2.662） | `autoresearch/btcusdt_1min_PPO_Network/summary.md`（目前最佳：Trial 001，hidden=256，Sharpe=8.116） | `combined`, `risk_sharpe_weight=1.0`, `risk_drawdown_weight=0.3` |

> 新增 Config 時，在此表新增一行並填入對應 summary 路徑，不需修改 `debug_program.md`。

## 異常類別定義（Step 1 量化基準）

| 異常類別 Key | 判斷條件 | 對應 `analyze_trade_log.py` 欄位 |
|-------------|---------|-------------------------------|
| `defense_triggered` | `predict_action != action_type` | 第二道防線（trading_rules.py）觸發 |
| `reward_outliers` | `\|reward\| > 10` | reward 大幅跳躍 |
| `float_noise` | `reward != 0` 且 `\|reward\| < 1e-10` | 浮點精度殘餘 |
| `trade_inconsistency` | `trade_success=True` 且 `trade_amount=0` | Trade 狀態不一致 |
| `hold_no_pos_positive_reward` | `action_type=2`（Hold）且 `current_position=0` 且 `reward > 0` | rolling Sharpe 老化效應誤給正向 reward |

量化優先順序：**異常計數由高到低**決定本次調查目標。

## Bug 類型 → 閱讀模組對應表

| Bug 類型 | 需閱讀的模組 |
|---------|------------|
| `defense_triggered`（第二道防線頻繁觸發） | `modules/action_masks.py`, `modules/trading_rules.py`, `modules/broker.py` |
| `reward_outliers`（Reward 初始化 / 年化因子） | `modules/feedback/risk_adjusted.py`（`_BaseRiskAdjusted.calculate_reward` tanh / scale；sortino 變體共用同基類） |
| `hold_no_pos_positive_reward`（Hold+無倉正向 reward） | `modules/feedback/risk_adjusted.py`（`_handle_period_boundary` 與 `_metric()`；sortino 變體於 `risk_adjusted_sortino.py`） |
| `float_noise`（Float 精度殘餘） | `modules/trading_environment.py`（`step()` 的 clamp 邏輯） |
| `trade_inconsistency`（Trade 狀態不一致） | `modules/broker.py`, `modules/account.py` |
| mask 規則錯誤 | `modules/action_masks.py`（Rule A / Rule C `get_forbidden_actions`） |

## 分析工具使用方式

```bash
uv run python tools/analyze_trade_log.py \
  --log-file logs/bug_{CONFIG}_{BUG_ID}/trade_log_*.csv
```

輸出：
1. JSON 異常統計（各 key 計數）
2. 前 50 筆 trade_log 表格（眼球檢查用）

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
| reward_outliers | N |
| ... | ... |

## 現象

（trade_log 中觀察到的具體數據，含代表性 row 列舉）

## 根源假設

（對應的程式碼位置與邏輯錯誤，含具體行數）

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
