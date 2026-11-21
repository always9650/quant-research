# 超參數結構、Feedback 與調優流程

> 文中以反引號標示的路徑一律以 repo 根為基準。總覽見 [`../README.md`](../README.md)。

## 超參數結構（`modules/params.py`）

各區段的 dataclass 自 1.14.2 起分在 `modules/params_data.py`（`DataConfig`）、`modules/params_trade.py`（`TradeConfig`／`NetworkConfig`／`PPOConfig`）、`modules/params_run.py`（`FeedbackConfig`／`RunConfig`）；`modules/params.py` 組合成 `Hyperparameters` 並 re-export 這些名字。

`Hyperparameters` 為巢狀 dataclass，下表只列各區段的**關鍵欄位，不是完整清單**；全部欄位與預設值見 `uv run python main.py --help`（不需要訓練套件）：

| 區段          | 關鍵欄位                                                                                                                                                          |
| ------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `hp.data`     | `symbols`、`data_from`（`SQL`/`npy`）、`train_end_date`、`test_start_date`、`slide_window`、`window_sizes`、`normalize_method`、`enable_data_augmentation`、`kline_freq`（`1DAY`/`1MIN`，台股 dataset 選擇依據）         |
| `hp.trade`    | `asset_type`、`trading_direction`、`leverage`、`leverage_levels`、`position_ratio`、`trading_cost`、`initial_balance`、`allow_day_trading`、`allow_short_selling`  |
| `hp.network`  | `env_mode`、`m_target`、`nn_model_type`（`Transformer`/`LSTM`）、transformer/LSTM 架構參數                                                                        |
| `hp.ppo`      | `learning_rate`、`n_steps`、`batch_size`、`n_epochs`、`gamma`、`gae_lambda`、`clip_range`、`ent_coef`、`total_timesteps`                                           |
| `hp.feedback` | `feedback_type`（`kline`/`risk_adjusted`/`combined`）、獎勵權重、`expert_rules_json_path`                                                                         |
| `hp.run`      | `mode`、`seed`、`evaluate_data`、`fit_model`、`metric_for_best_model`、`model_path`、`model_dir`、`log_dir`                                                        |

舊版扁平存取方式（如 `hp.leverage`）透過 `__getattr__` 向後相容仍可使用；自 1.14.7 起扁平**寫入**（`hp.learning_rate = x`）也由對稱的 `__setattr__` 寫進唯一擁有該欄位的區段（`hp.ppo.learning_rate`）。不屬於任何區段、或同時屬於多個區段的名稱直接 raise，不會在 `Hyperparameters` 上長出影子屬性（`modules/params.py` 的 `field_section()`）。

## Expert Feedback 類型

- `"kline"` — `ExpertFeedback`：規則式（RSI 訊號、MACD 交叉、K 線型態、獲利因子、持倉激勵、完整交易）
- `"risk_adjusted"` — `RiskAdjustedFeedback`：Sharpe/回撤加權獎勵
- `"combined"` — `CombinedFeedback`：透過 `combined_alpha` 加權混合 kline + risk_adjusted

## 超參數調優流程

- **tune 模式**：Optuna `MedianPruner` 執行約 50 個 trial → 將前 N 名（N=5）**已完成**的 trial 依分數排序，儲存至 `logs/tuning/best_params.json`
- **retrain 模式**：每個候選組合以 M 個 seed 重新訓練（預設 10，`RETRAIN_N_SEEDS`）→ 結果存於 `logs/tuning/retrain_results.json`

### 分數與失敗的規則

1. **分數就是驗證集上的最佳指標**：trial 與每個 seed 的分數都是 `EvalContext.best_metric`——`hp.metric_for_best_model`
   在驗證評估中的最高值，也就是 `SaveBestModelCallback` 挑模型用的同一個數。沒有任何一次評估完成（`best_metric` 不是有限值）＝沒有分數
2. **崩潰不給分數**：tune 的 trial 例外時記下 traceback（`trial.user_attrs["error"]`）後重新拋出，
   `study.optimize(catch=(Exception,))` 把它標成 `FAIL`、搜尋繼續；沒有分數的 trial 同樣標 `FAIL`。
   不回傳哨兵分數——舊版回傳 `-1.0`，在指標可為負的 Sharpe 下，崩潰的 trial 會排在正常 trial 前面
3. **前 N 名只從 `COMPLETE` 的 trial 取**：`study.best_trials` 是 Pareto 前緣，單目標時只有一個 trial，不能當前 N 名。
   一個 `COMPLETE` 都沒有（例如 50 個全部崩潰）時 `run_tune` raise `RuntimeError`，列出各狀態的 trial 數與第一個 `FAIL` 的 error 摘要，不寫 `best_params.json`
4. **retrain 的失敗 seed 記為 `null`**，不計入 `mean_score`／`std_dev`；每組保留 `n_ok`、`n_failed` 與各 seed 的 `errors`（traceback）
5. **retrain 排序**：所有 seed 都完成的組合優先，其次是部分失敗，最後是全部失敗；同組內 `mean_score` 高者在前。
   部分失敗的組合不會因為丟掉崩潰的 seed 而排到完整組合前面（避免倖存者偏差）。
   輸出格式：`{"metric": <metric_for_best_model>, "n_seeds": M, "results": [...]}`
6. **tune 與 retrain 讀同一個值**：`best_params.json` 的 key 是 Optuna 存的裸欄位名（`learning_rate`、`expert_reward_weight_profit_factor`），也接受 `section.field`。retrain 由 `_params_to_namespace` 依欄位反查唯一的區段（`learning_rate` → `ppo__learning_rate`），對不到欄位的 key 直接 raise，不靜默略過；每個 seed 寫進 `run.seed`（`_build_model` 讀的那一個）。
   1.14.6（含）以前這一步是壞的：裸名稱變成 `from_args` 不讀的 dest、seed 寫到不存在的 `ppo__seed`，retrain 的每組候選、每個 seed 都是預設參數＋`seed=42`。受影響的輸出見 `CHANGELOG.md` 1.14.7

### 搜尋空間

`modules/tuning.py` 搜尋 PPO 的 `learning_rate`（1e-6～1e-5，log）、`gamma`、`gae_lambda`、`ent_coef`、`clip_range`，以及 `kline` feedback 的六個 `expert_reward_weight_*`。

- `learning_rate` 上限 1e-5 遠低於預設 3e-4，**是刻意縮的，但理由已過時**：2026-01-06 依當時的 tune 結果由 1e-5～1e-3 縮到 1e-6～1e-5（commit `93bad69`），那時的網路與環境早已改版；之後 `autoresearch/baseline.md` 記錄 BTC 1 分鐘的 Network3 在 5e-5 就訓練癱瘓。兩者沒有重新對齊過——要用 tune 做結論前，先為當前設定重新決定這個範圍，不要沿用
- trial 只訓練 `total_timesteps / 20`，所以 tune 的分數是短訓排名；retrain 以完整步數重訓才是穩健性檢驗

## 模型設定預設值

`modules/Fit_Model.yaml` 包含各資產的 `drop_column` 設定：
- `Tw_Daily` — 台股日線（不移除任何欄位）
- `BTCUSDT` — 加密貨幣（針對指定視窗移除 BB_Width、Autocorr_State、Autocorr_20_Stability）
