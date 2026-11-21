# Summary — btcusdt_1min Bug Research

本資料夾為 `configs/btcusdt_1min.yaml` 之 RL 程式碼漏洞調查紀錄。所有修正已 commit 於 `debug/btcusdt_1min` branch。

## Reports 一覽

| 檔案 | 類別 | 主題 | 狀態 |
|------|------|------|------|
| [bug_001.md](bug_001.md) | Bug | RiskAdjustedFeedback 1MIN 頻率下 `ANNUALIZE_FACTOR=725` 放大 reward 量級至 O(100)，PPO 無法學習 | **fixed** (`def42b7`) |
| [bug_002.md](bug_002.md) | Bug | `delta(rolling Sharpe)` 在劇烈虧損時方向反轉（std 漲幅 > mean 漲幅 → |Sharpe|↓ → 負 Sharpe 變不那麼負 → reward>0），sell 後 pv↓ 反獲正獎 | **fixed** (`f1efc40`) |
| （無獨立報告；見 `bug_log.tsv`） | Bug | bug_003：50x 槓桿下 per-step return 被 round-trip fee 淹沒 → always-hold collapse；`reset()` 未清 `_peak`／`_entry_pv` 跨 episode 污染 | **fix_unverified**（`e8502ac` 已套用修正：`reset()` 呼叫 `expert_feedback_module.reset()`、`enable_risk_reward_only_on_close=true`；驗證訓練未執行、`fix_result` 空白，依 `debug_program.md` 規則 7 不標 fixed）|
| [analysis_risk_adjusted_learnability.md](analysis_risk_adjusted_learnability.md) | 分析 | 為何 risk_adjusted only 在當前 (500k timesteps + 50x leverage + bankruptcy_threshold 0.2) 設定下學不到（Training_4/5 valid Sharpe=0.000）；提出三條修正方向 (A/C/D) | 設計議題（非單一 bug）|

## 修正歷程

```
Training_1  ─►  bug_001 確認（ANNUALIZE_FACTOR=725）
                │
                ▼ commit def42b7（移除年化因子）
Training_3  ─►  bug_001 驗證 fixed（valid Sharpe 0→1.249）
                │
                ▼ feedback_type=risk_adjusted 對照
Training_4  ─►  bug_002 確認（sell+r>0+pv↓ 共 12 筆，重建 Δsharpe=+0.315）
                │
                ▼ commit f1efc40（per-step return 取代 delta_sharpe）
Training_5  ─►  bug_002 驗證 fixed（sell+r>0+pv↓ 0 筆，sign consistency 100%）
                │
                ▼ analysis_risk_adjusted_learnability：診斷 risk-only 仍 Sharpe=0.000 的結構性原因
                │
                ▼ commit a0b99da（feat: enable_risk_reward_only_on_close 開關）
                  Training_6（待執行）→ 驗證新開關效果
```

## 設計取向關鍵決策

| 主題 | 結論 |
|------|------|
| step-wise reward 是否需要年化 | **否**。年化僅對人類閱讀評估指標（performance_metrics）有意義，對 PPO advantage scale 有害 |
| 是否使用 Sharpe 作為 step reward | **否**。Sharpe = mean/std 的方差正規化使「劇烈虧損反獎」可逆向 firing；改用 per-step return |
| reward signal 設計哲學 | per-step return + drawdown 為 dense outcome signal；kline 為 dense state-based shaping；combined 是兩者綜合 |
| risk_adjusted only 在當前預算下能否學到 | **不能**。500k timesteps 連 1 epoch 都跑不完；50x 槓桿 + bankruptcy 0.2 episode 約 178 步即終止；signal density 不足 |
| 解決方向 | (A) 提升 total_timesteps 至 5M~10M；(C) 放大 risk_sharpe_weight 1→100；(D) reward shaping（如本次新增之 close-only gating）|

## ⏭ 下一步（待執行的驗證實驗）

新功能 commit `a0b99da` (`feat(feedback): add enable_risk_reward_only_on_close flag`) 已實作，**尚未透過訓練/評估驗證**。

### Experiment A — 預設值回歸測試

確認 `flag=False` 時行為與 Training_5 完全一致（防回歸）。

```bash
uv run python main.py \
  --config configs/btcusdt_1min.yaml \
  --run.enable_earlystop false \
  --ppo.learning_rate 0.0001 --ppo.n_steps 16384 --ppo.batch_size 4096 \
  --ppo.ent_coef 0.02 --ppo.clip_range 0.15 --ppo.gamma 0.99 --ppo.gae_lambda 0.95 \
  --ppo.max_grad_norm 0.5 --ppo.total_timesteps 500000 \
  --network.transformer_hidden_dim 256 --network.transformer_num_heads 4 \
  --network.transformer_num_layers 2 --network.transformer_dim_feedforward 1024 \
  --network.transformer_dropout_rate 0.1 \
  --feedback.feedback_type risk_adjusted \
  --feedback.risk_sharpe_weight 1.0 --feedback.risk_drawdown_weight 0.3 \
  --run.project_name bug_btcusdt_1min_001
```

驗收：trade_log 與 Training_5 reward 序列、valid Sharpe 應一致。

### Experiment B — flag=True 行為驗證（risk_adjusted only）

啟用開關，觀察 reward 稀疏化是否如設計觸發。

```bash
# 同 A，加 --feedback.enable_risk_reward_only_on_close true
```

trade_log 量化檢查：

| 檢查項 | 預期結果 |
|--------|---------|
| 非平倉 step 的 risk_return 部分 | 全部 0（僅 drawdown 貢獻 reward）|
| `is_complete_trade=True` step 的 reward 量級 | ≈ w1 × trade ROI + w2 × Δdd |
| 進場後到平倉前持倉中的 drawdown_reward | 持續活躍非零 |
| Hold + 無倉 step | reward 嚴格 = 0 |
| 手動驗證 ROI = (close_pv − entry_pv) / entry_pv | 與 trade_log 中對應 reward 吻合 |

### Experiment C — combined mode 健全性

`flag=True` + `feedback_type=combined`：

- kline 部分仍每 step 觸發
- risk 部分稀疏（只在平倉觸發）
- 訓練無 NaN / runtime error
- valid Sharpe 與 Training_3（combined, gate=False）的 1.249 對比

### Experiment D — 邊界情境

- **bankruptcy 平倉**：`is_complete_trade` 是否在強平 step 正確 fire？`_entry_pv` 重置是否正確？
- **連續同方向加碼**（理論被 mask 擋掉，但若 race condition 發生）：`_entry_pv` 應只在 `prev_position==0 → curr_position!=0` 才更新；連續 buy 加碼維持原 entry，整筆交易 ROI 從原始進場算起

### Experiment E（後續）— 與其他改善疊加

若 B/C 結果顯示 gate 改善方向正確但學習仍不足，下一步候選：

1. 啟用 `SubprocVecEnv` (n_envs=4~8) 加速 rollout
2. `total_timesteps` 提升至 5M
3. 搭配 `risk_sharpe_weight` 放大（1→10 或 100）
4. 探索 reward shaping 疊加（tanh 飽和、churn penalty 等）

詳見 [analysis_risk_adjusted_learnability.md](analysis_risk_adjusted_learnability.md) 中的 (A)、(C)、(D) 修正方向。
