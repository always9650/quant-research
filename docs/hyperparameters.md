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
7. **每個 trial 至少要評估得到一次，否則 tune 在載入資料前就 raise `ValueError`**（`main.py` 在建立 `DataLoader` 前檢查，`run_tune` 開頭再檢查一次）：trial 交給 `learn()` 的步數是
   `total_timesteps // 20`，PPO 以整個 rollout 推進，實際跑到進位後的 `n_steps × n_envs` 倍數；第一次評估在
   `evaluation_interval × n_steps × n_envs`（`MaskableEvalCallback._on_step`）。前者小於後者時，訊息附上剛好評估得到的
   `--ppo.total_timesteps` 與 `--run.evaluation_interval`。1.14.8（含）以前沒有這道檢查：500,000 步的 profile
   （`btcusdt_1day` 等）每個 trial 都 `no finite best_metric`，跑完 50 個才報錯
8. **剪枝暖機以 trial 的步數為基準**：`MedianPruner(n_warmup_steps = 0.3 × trial 步數, interval_steps = 其 10 %、至少 1)`。
   1.14.8（含）以前用 `0.3 × total_timesteps`，而 trial 只跑 `0.05 × total_timesteps`，剪枝永遠不會發生
9. **未知 `feedback_type` 是錯誤**：`make_expert_feedback` raise `ValueError` 並列出支援的名稱；1.14.8（含）以前靜默退回 `kline`
10. **trial 的搜尋值只在 trial 期間寫進共用的 `trainer.hp`，結束（含崩潰、剪枝）後還原**。不用副本，是因為環境的
    reward 模組每一步讀它建立時拿到的那個 hp 物件——副本上的權重到不了環境

### 搜尋空間

`modules/tuning.py` 搜尋 PPO 的 `learning_rate`（`run.tune_learning_rate_min`～`max`，預設 1e-4～1e-3，log）、`gamma`、`gae_lambda`、`ent_coef`、`clip_range`，以及六個 `expert_reward_weight_*`——後者只在 `feedback_type` 是 `kline`、`combined`、`combined_sortino`（會讀這些權重的類型，`modules/feedback` 的 `KLINE_WEIGHT_FEEDBACK_TYPES`）時搜尋，其他類型只搜前 5 維。

- `learning_rate` 範圍與試驗數是 config 欄位（1.14.10 起；之前寫死 1e-6～1e-5 與 50）：`run.tune_learning_rate_min`／`max`（預設 1e-4～1e-3）、`run.tune_n_trials`（預設 50）。預設依 `autoresearch/baseline.md` A-1：冠軍 3e-4（範圍幾何中點約 3.2e-4）、Network3 T012 在 5e-5 訓練癱瘓（在下限之外）。舊範圍是 2026-01-06 依當時 tune 結果縮的（commit `93bad69`），網路與環境之後已改版。別的資產或網路先用 `--run.tune_learning_rate_min／max` 重新決定範圍；不合法（min ≤ 0、min ≥ max、試驗數 < 1）在載入資料前就報錯
- trial 只訓練 `total_timesteps / 20`，所以 tune 的分數是短訓排名；retrain 以完整步數重訓才是穩健性檢驗

## 模型設定預設值

`modules/Fit_Model.yaml` 包含各資產的 `drop_column` 設定：
- `Tw_Daily` — 台股日線（不移除任何欄位）
- `BTCUSDT` — 加密貨幣（針對指定視窗移除 BB_Width、Autocorr_State、Autocorr_20_Stability）
