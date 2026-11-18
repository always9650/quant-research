# 超參數結構、Feedback 與調優流程

> 文中以反引號標示的路徑一律以 repo 根為基準。總覽見 [`../README.md`](../README.md)。

## 超參數結構（`modules/params.py`）

各區段的 dataclass 自 1.14.2 起分在 `modules/params_data.py`（`DataConfig`）、`modules/params_trade.py`（`TradeConfig`／`NetworkConfig`／`PPOConfig`）、`modules/params_run.py`（`FeedbackConfig`／`RunConfig`）；`modules/params.py` 組合成 `Hyperparameters` 並 re-export 這些名字。

`Hyperparameters` 為巢狀 dataclass，各區段說明如下：

| 區段          | 關鍵欄位                                                                                                                                                          |
| ------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `hp.data`     | `symbols`、`data_from`（`SQL`/`npy`）、`train_end_date`、`test_start_date`、`slide_window`、`window_sizes`、`normalize_method`、`enable_data_augmentation`、`kline_freq`（`1DAY`/`1MIN`，台股 dataset 選擇依據）         |
| `hp.trade`    | `asset_type`、`trading_direction`、`leverage`、`leverage_levels`、`position_ratio`、`trading_cost`、`initial_balance`、`allow_day_trading`、`allow_short_selling`  |
| `hp.network`  | `env_mode`、`m_target`、`nn_model_type`（`Transformer`/`LSTM`）、transformer/LSTM 架構參數                                                                        |
| `hp.ppo`      | `learning_rate`、`n_steps`、`batch_size`、`n_epochs`、`gamma`、`gae_lambda`、`clip_range`、`ent_coef`、`total_timesteps`                                           |
| `hp.feedback` | `feedback_type`（`kline`/`risk_adjusted`/`combined`）、獎勵權重、`expert_rules_json_path`                                                                         |
| `hp.run`      | `mode`、`seed`、`evaluate_data`、`fit_model`、`metric_for_best_model`、`model_path`、`model_dir`、`log_dir`                                                        |

舊版扁平存取方式（如 `hp.leverage`）透過 `__getattr__` 向後相容仍可使用。

## Expert Feedback 類型

- `"kline"` — `ExpertFeedback`：規則式（RSI 訊號、MACD 交叉、K 線型態、獲利因子、持倉激勵、完整交易）
- `"risk_adjusted"` — `RiskAdjustedFeedback`：Sharpe/回撤加權獎勵
- `"combined"` — `CombinedFeedback`：透過 `combined_alpha` 加權混合 kline + risk_adjusted

## 超參數調優流程

- **tune 模式**：Optuna `MedianPruner` 執行約 50 個 trial → 將前 N 名結果儲存至 `logs/tuning/best_params.json`
- **retrain 模式**：每個候選組合以 M 個 seed 重新訓練（預設 10）→ 結果存於 `logs/tuning/retrain_results.json`

## 模型設定預設值

`modules/Fit_Model.yaml` 包含各資產的 `drop_column` 設定：
- `Tw_Daily` — 台股日線（不移除任何欄位）
- `BTCUSDT` — 加密貨幣（針對指定視窗移除 BB_Width、Autocorr_State、Autocorr_20_Stability）
