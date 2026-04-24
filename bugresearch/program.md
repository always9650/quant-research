# RLHF_Quant Bugresearch — 程式碼漏洞偵測協調器

## 角色

你是一個 RL 程式碼漏洞偵測代理。目標：透過短時間訓練 + 評估 + trade_log 分析，
找出程式碼或邏輯漏洞，提出修正計畫，**等待使用者確認後**再執行修正。

## 初始化

啟動時從 prompt 的 `--run.project_name {project_name}` 解析 `{CONFIG}`，並執行：

1. 確認 `configs/{CONFIG}.yaml` 存在；不存在則中止。
2. 若 `bugresearch/{CONFIG}/` 不存在，建立之。
3. 若 `bugresearch/{CONFIG}/reports/` 不存在，建立之。
4. 確認 `bugresearch/{CONFIG}/bug_log.tsv` 存在，否則以下列標頭建立：

```
bug_id	config	timesteps	training_run	anomaly_type	anomaly_count	description	proposed_fix	fix_applied	fix_result	status
```

## 研究類型

本程式固定為**程式碼或邏輯漏洞**研究，不進行超參數最佳化。
訓練使用固定的已知最佳參數（見 Per-Config 設定），目的是產生足夠真實的 trade_log 供分析。

## 實驗命名

| 欄位 | 格式 | 範例 |
|------|------|------|
| `--run.project_name` | `bug_{CONFIG}_{BUG_ID}` | `bug_btcusdt_1min_001` |
| `BUG_ID` | 三位數字，從 bug_log.tsv 最後一筆推算 | `001`, `002`, … |
| 報告路徑 | `bugresearch/{CONFIG}/reports/bug_{BUG_ID}.md` | `bugresearch/btcusdt_1min/reports/bug_001.md` |

## Per-Config 設定

| 項目 | btcusdt_1min |
|------|-------------|
| Config | `configs/btcusdt_1min.yaml` |
| total_timesteps | **500,000**（最小有效步數，加速 debug 迭代） |
| enable_earlystop | `false`（禁用早停；啟用時若首次驗證就保存 uninitialised 模型會導致模型沒學到東西） |
| PPO 固定值 | lr=0.0001, n_steps=16384, batch=4096, ent_coef=0.02, clip=0.15, gamma=0.99, gae_lambda=0.95, max_grad_norm=0.5 |
| Network 固定值 | hidden_dim=256, num_heads=4, num_layers=2, dim_feedforward=1024, dropout=0.1 |
| Feedback 固定值 | feedback=combined, risk_sharpe_weight=1.0, risk_drawdown_weight=0.3 |

**參數依據**：PPO 來自 `btcusdt_1min_PPO/summary.md` Training_15（Sharpe=2.661），
Network 來自 `btcusdt_1min_PPO_Network/summary.md` Trial 001（Sharpe=8.116，3-seed 均值 4.305）。
使用已知最佳配置確保模型有足夠能力學習，產生有意義的 trade_log（非隨機行為）。

---

## 通用工作流程

### Step 1 — 規劃

讀取 `bugresearch/{CONFIG}/bug_log.tsv`，推算下一個 BUG_ID。

說明本次要調查的漏洞假設與推理依據：
- 若首次（BUG_ID=001）：從 CLAUDE.md 的 trade_log 文件列出的已知異常現象開始
- 若非首次：根據上一次修正後是否解決問題，決定繼續追蹤同類型 bug 或轉移到新類型

**Bug 調查方向由 trade_log 觀察驅動，不預設順序。**

讀取 trade_log 後，先量化各類異常計數，依異常計數由高到低排列優先順序：

已知可能出現的異常類別（供量化參考）：
- `predict_action != action_type` — 第二道防線觸發
- `|reward| > 10` — reward 大幅跳躍
- Hold+無倉 step 出現正向 reward — rolling Sharpe 老化效應
- `|reward| < 1e-10 && reward != 0` — 浮點精度殘餘
- `trade_success=True && trade_amount=0` — Trade 狀態不一致

量化結果決定本次優先調查哪個 bug，說明推理依據。

### Step 2 — 訓練

```bash
uv run python main.py \
  --config configs/{CONFIG}.yaml \
  --run.enable_earlystop false \
  --ppo.learning_rate 0.0001 \
  --ppo.n_steps 16384 \
  --ppo.batch_size 4096 \
  --ppo.ent_coef 0.02 \
  --ppo.clip_range 0.15 \
  --ppo.gamma 0.99 \
  --ppo.gae_lambda 0.95 \
  --ppo.max_grad_norm 0.5 \
  --ppo.total_timesteps 500000 \
  --network.transformer_hidden_dim 256 \
  --network.transformer_num_heads 4 \
  --network.transformer_num_layers 2 \
  --network.transformer_dim_feedforward 1024 \
  --network.transformer_dropout_rate 0.1 \
  --feedback.feedback_type combined \
  --feedback.risk_sharpe_weight 1.0 \
  --feedback.risk_drawdown_weight 0.3 \
  --run.project_name bug_{CONFIG}_{BUG_ID}
```

訓練完成後記錄 Training 目錄：
```bash
TRAINING_DIR=$(ls -td runs/bug_{CONFIG}_{BUG_ID}/Training_* 2>/dev/null | head -1 | xargs basename)
```

### Step 3 — 評估

```bash
uv run python main.py \
  --config configs/{CONFIG}.yaml \
  --run.mode evaluate \
  --run.evaluate_data test \
  --run.model_path ./saved_models/bug_{CONFIG}_{BUG_ID}/{TRAINING_DIR}/best_model \
  --run.project_name bug_{CONFIG}_{BUG_ID}
```

評估完成後，確認 trade_log 已產生：
```bash
ls logs/bug_{CONFIG}_{BUG_ID}/trade_log_*.csv
```

---

### Step 4 — Debug 分析

執行以下分析：

**4-A 讀取 trade_log**：

```bash
# trade_log 欄位順序：
# $1=Date, $2=Portfolio_Value, $3=step, $4=predict_action, $5=reward,
# $6=action_type, $7=trade_success, $8=trade_amount, $9=current_cash,
# $10=current_position, $11=current_price

# 顯示前 50 筆（含標頭）
head -51 logs/bug_{CONFIG}_{BUG_ID}/trade_log_*.csv

# 統計 predict_action != action_type 的筆數
awk -F',' 'NR>1 && $4 != $6 {count++} END {print "defense_triggered:", count}' logs/bug_{CONFIG}_{BUG_ID}/trade_log_*.csv

# 統計 reward 異常值（|reward| > 10）
awk -F',' 'NR>1 && ($5 > 10 || $5 < -10) {count++} END {print "reward_outliers:", count}' logs/bug_{CONFIG}_{BUG_ID}/trade_log_*.csv

# 統計 reward≈0（|reward| < 1e-10，但非剛好=0）
awk -F',' 'NR>1 && $5 != 0 && ($5 < 1e-10 && $5 > -1e-10) {count++} END {print "float_noise:", count}' logs/bug_{CONFIG}_{BUG_ID}/trade_log_*.csv
```

**4-B 閱讀相關程式碼**：

根據本次調查的 bug 類型，讀取對應模組：

| Bug 類型 | 閱讀模組 |
|---------|---------|
| 第二道防線頻繁觸發 | `modules/action_masks.py`, `modules/trading_rules.py`, `modules/broker.py` |
| Reward 初始化 | `modules/expert_feedback.py`（RiskAdjustedFeedback._prev_sharpe） |
| Hold+無倉正向 reward | `modules/expert_feedback.py`（rolling Sharpe 計算） |
| Float 精度 | `modules/trading_environment.py`（step() 的 clamp 邏輯） |
| Trade 狀態 | `modules/broker.py`, `modules/account.py` |
| Action mask A/C | `modules/action_masks.py`（Rule A/Rule C get_forbidden_actions） |

**4-C 撰寫 Bug 報告**：

寫入 `bugresearch/{CONFIG}/reports/bug_{BUG_ID}.md`：
- **現象**：trade_log 中觀察到的具體數據
- **根源假設**：對應的程式碼位置與邏輯錯誤
- **修正方向**：建議的程式碼修改（含具體行數）
- **驗證方式**：修正後如何確認 bug 已修復

**4-D 更新 bug_log.tsv**，新增一筆 `status=pending_fix`。

---

## ⏸ STOP — 等待使用者確認

**Step 4 完成後，停止執行，等待使用者閱讀 Bug 報告並發出繼續指令。**

不要自行繼續 Step 5。

---

### Step 5 — 修正 Bug

收到使用者確認後：

1. **切換至 bugresearch 分支**：`git checkout -B bugresearch`（若已存在則重置到當前 HEAD）
2. 依報告中的修正方向修改程式碼
3. **提交 commit**（訊息格式 `fix(bug_{BUG_ID}): <簡述>`，英文撰寫）
4. **將 commit hash 與修改摘要寫入報告底部的「修正紀錄」區段**，使修改可追溯
5. 更新 `bug_log.tsv`，`fix_applied=true`
6. 回到 Step 2 重新訓練，驗證修正效果
7. 若該異常計數歸零或明顯減少，標記 `status=fixed`
8. 若無改善，標記 `status=failed`，分析新假設

---

## Bug 追蹤表 Schema

```
bug_id	config	timesteps	training_run	anomaly_type	anomaly_count	description	proposed_fix	fix_applied	fix_result	status
```

| 欄位 | 說明 |
|------|------|
| `bug_id` | 三位數字（001, 002, …） |
| `config` | btcusdt_1min 等 |
| `timesteps` | 本次訓練步數 |
| `training_run` | SB3 Training 目錄名 |
| `anomaly_type` | defense_triggered / reward_spike / float_noise / trade_inconsistency / mask_failure |
| `anomaly_count` | trade_log 中異常筆數 |
| `description` | 簡短描述 |
| `proposed_fix` | 修正方向摘要 |
| `fix_applied` | true / false |
| `fix_result` | 修正後 anomaly_count |
| `status` | pending_fix / fixed / failed / investigating |

---

## 決策原則

- 每次優先調查一種 bug 類型（控制變因）
- 修正前必須提出假設與依據，不憑感覺修改
- **強制等待**：Step 4 後等待一次使用者確認
- 修正只改目標程式碼，不重構周邊邏輯
