import argparse
from modules.params import Hyperparameters
from dataclasses import fields 

def parse_args():
    """
    解析命令行參數。
    參數的預設值和說明來自 modules/params.py 中的 Hyperparameters 類。
    """
    parser = argparse.ArgumentParser(description="AlphaZero 量化交易系統的訓練和評估參數。")

    # 載入 Hyperparameters 的預設值
    hp = Hyperparameters()

    # 建立一個字典來儲存所有欄位的 metadata
    hp_metadata = {f.name: f.metadata for f in fields(Hyperparameters) if f.metadata}

    parser.add_argument('--seed', type=int, default=hp.seed,
                        help=hp_metadata["seed"]["說明"] + f" (預設: {hp.seed})")

    parser.add_argument('--enable_tqdm', action='store_true',
                        help="啟用tqdm。")

    # 神經網路訓練參數
    parser.add_argument('--learning_rate', type=float, default=hp.learning_rate,
                        help=hp_metadata["learning_rate"]["說明"] + f" (預設: {hp.learning_rate})")
    parser.add_argument('--lr_decay_step', type=int, default=hp.lr_decay_step,
                        help=hp_metadata["lr_decay_step"]["說明"] + f" (預設: {hp.lr_decay_step})")
    parser.add_argument('--lr_decay_gamma', type=float, default=hp.lr_decay_gamma,
                        help=hp_metadata["lr_decay_gamma"]["說明"] + f" (預設: {hp.lr_decay_gamma})")
    parser.add_argument('--optimizer', type=str, default=hp.optimizer, choices=["Adam", "SGD"],
                        help=hp_metadata["optimizer"]["說明"] + f" (預設: {hp.optimizer})")
    parser.add_argument('--batch_size', type=int, default=hp.batch_size,
                        help=hp_metadata["batch_size"]["說明"] + f" (預設: {hp.batch_size})")
    parser.add_argument('--training_epochs', type=int, default=hp.training_epochs,
                        help=hp_metadata["training_epochs"]["說明"] + f" (預設: {hp.training_epochs})")
    parser.add_argument('--l2_regularization_coefficient', type=float, default=hp.l2_regularization_coefficient,
                        help=hp_metadata["l2_regularization_coefficient"]["說明"] + f" (預設: {hp.l2_regularization_coefficient})")
    parser.add_argument('--nn_layers', type=int, default=hp.nn_layers,
                        help=hp_metadata["nn_layers"]["說明"] + f" (預設: {hp.nn_layers})")
    parser.add_argument('--nn_hidden_units', type=int, default=hp.nn_hidden_units,
                        help=hp_metadata["nn_hidden_units"]["說明"] + f" (預設: {hp.nn_hidden_units})")
    parser.add_argument('--nn_model_type', type=str, default=hp.nn_model_type, choices=["Transformer", "LSTM"],
                        help=hp_metadata["nn_model_type"]["說明"] + f" (預設: {hp.nn_model_type})")
    
    # Transformer 參數
    parser.add_argument('--transformer_hidden_dim', type=int, default=hp.transformer_hidden_dim,
                        help=hp_metadata["transformer_hidden_dim"]["說明"] + f" (預設: {hp.transformer_hidden_dim})")
    parser.add_argument('--transformer_num_heads', type=int, default=hp.transformer_num_heads,
                        help=hp_metadata["transformer_num_heads"]["說明"] + f" (預設: {hp.transformer_num_heads})")
    parser.add_argument('--transformer_num_layers', type=int, default=hp.transformer_num_layers,
                        help=hp_metadata["transformer_num_layers"]["說明"] + f" (預設: {hp.transformer_num_layers})")
    parser.add_argument('--transformer_dim_feedforward', type=int, default=hp.transformer_dim_feedforward,
                        help=hp_metadata["transformer_dim_feedforward"]["說明"] + f" (預設: {hp.transformer_dim_feedforward})")
    parser.add_argument('--transformer_dropout_rate', type=float, default=hp.transformer_dropout_rate,
                        help=hp_metadata["transformer_dropout_rate"]["說明"] + f" (預設: {hp.transformer_dropout_rate})")

    # LSTM 參數
    parser.add_argument('--lstm_hidden_size', type=int, default=hp.lstm_hidden_size,
                        help=hp_metadata["lstm_hidden_size"]["說明"] + f" (預設: {hp.lstm_hidden_size})")
    parser.add_argument('--lstm_num_layers', type=int, default=hp.lstm_num_layers,
                        help=hp_metadata["lstm_num_layers"]["說明"] + f" (預設: {hp.lstm_num_layers})")
    parser.add_argument('--lstm_dropout_rate', type=float, default=hp.lstm_dropout_rate,
                        help=hp_metadata["lstm_dropout_rate"]["說明"] + f" (預設: {hp.lstm_dropout_rate})")

    # PPO 參數
    parser.add_argument('--ppo_clip_epsilon', type=float, default=hp.ppo_clip_epsilon,
                        help=hp_metadata["ppo_clip_epsilon"]["說明"] + f" (預設: {hp.ppo_clip_epsilon})")
    parser.add_argument('--ppo_gamma', type=float, default=hp.ppo_gamma,
                        help=hp_metadata["ppo_gamma"]["說明"] + f" (預設: {hp.ppo_gamma})")
    parser.add_argument('--ppo_gae_lambda', type=float, default=hp.ppo_gae_lambda,
                        help=hp_metadata["ppo_gae_lambda"]["說明"] + f" (預設: {hp.ppo_gae_lambda})")
    parser.add_argument('--ppo_epochs', type=int, default=hp.ppo_epochs,
                        help=hp_metadata["ppo_epochs"]["說明"] + f" (預設: {hp.ppo_epochs})")
    parser.add_argument('--ppo_mini_batch_size', type=int, default=hp.ppo_mini_batch_size,
                        help=hp_metadata["ppo_mini_batch_size"]["說明"] + f" (預設: {hp.ppo_mini_batch_size})")
    parser.add_argument('--ppo_value_loss_coef', type=float, default=hp.ppo_value_loss_coef,
                        help=hp_metadata["ppo_value_loss_coef"]["說明"] + f" (預設: {hp.ppo_value_loss_coef})")
    parser.add_argument('--ppo_entropy_coef', type=float, default=hp.ppo_entropy_coef,
                        help=hp_metadata["ppo_entropy_coef"]["說明"] + f" (預設: {hp.ppo_entropy_coef})")
    parser.add_argument('--sampling_temperature', type=float, default=hp.sampling_temperature,
                        help=hp_metadata["sampling_temperature"]["說明"] + f" (預設: {hp.sampling_temperature})")

    # 訓練日誌與保存參數
    parser.add_argument('--experiment_name', type=str, default=hp.experiment_name,
                        help=hp_metadata["experiment_name"]["說明"] + f" (預設: {hp.experiment_name})")
    parser.add_argument('--evaluation_interval', type=int, default=hp.evaluation_interval,
                        help=hp_metadata["evaluation_interval"]["說明"] + f" (預設: {hp.evaluation_interval})")
    parser.add_argument('--num_episodes', type=int, default=hp.num_episodes,
                        help=hp_metadata["num_episodes"]["說明"] + f" (預設: {hp.num_episodes})")
    parser.add_argument('--rollout_length', type=int, default=hp.rollout_length,
                        help=hp_metadata["rollout_length"]["說明"] + f" (預設: {hp.rollout_length})")
    parser.add_argument('--save_interval', type=int, default=hp.save_interval,
                        help=hp_metadata["save_interval"]["說明"] + f" (預設: {hp.save_interval})")
    parser.add_argument('--log_dir', type=str, default=hp.log_dir,
                        help=hp_metadata["log_dir"]["說明"] + f" (預設: {hp.log_dir})")
    parser.add_argument('--tensorboard_log_dir', type=str, default=hp.tensorboard_log_dir,
                        help=hp_metadata["tensorboard_log_dir"]["說明"] + f" (預設: {hp.tensorboard_log_dir})")
    parser.add_argument('--max_grad_norm', type=float, default=hp.max_grad_norm,
                        help=hp_metadata["max_grad_norm"]["說明"] + f" (預設: {hp.max_grad_norm})")

    # 交易環境參數
    parser.add_argument('--trading_cost', type=float, default=hp.trading_cost,
                        help=hp_metadata["trading_cost"]["說明"] + f" (預設: {hp.trading_cost})")
    parser.add_argument('--slippage_rate', type=float, default=hp.slippage_rate,
                        help=hp_metadata["slippage_rate"]["說明"] + f" (預設: {hp.slippage_rate})")
    parser.add_argument('--n_step_features', type=int, default=hp.n_step_features,
                        help=hp_metadata["n_step_features"]["說明"] + f" (預設: {hp.n_step_features})")
    parser.add_argument('--look_back_window', type=int, default=hp.look_back_window,
                        help=hp_metadata["look_back_window"]["說明"] + f" (預設: {hp.look_back_window})")
    parser.add_argument('--complete_trade_type', type=str, default=hp.complete_trade_type,
                        choices=["buy_then_sell", "buy_sell_or_sell_buy"],
                        help=hp_metadata["complete_trade_type"]["說明"] + f" (預設: {hp.complete_trade_type})")
    parser.add_argument('--n_step', type=int, default=hp.n_step,
                        help=hp_metadata["n_step"]["說明"] + f" (預設: {hp.n_step})")
    parser.add_argument('--num_action_space', nargs='+', type=int, default=hp.num_action_space,
                        choices=['2', '3'],
                        help=hp_metadata["num_action_space"]["說明"] + f" (預設: {hp.num_action_space})")
    parser.add_argument('--min_trade_size', type=float, default=hp.min_trade_size,
                        help=hp_metadata["min_trade_size"]["說明"] + f" (預設: {hp.min_trade_size})")
    parser.add_argument('--verbose', type=bool, default=hp.verbose,
                        help=hp_metadata["verbose"]["說明"] + f" (預設: {hp.verbose})")
    parser.add_argument('--crypto_freq', type=str, default=hp.crypto_freq,
                        choices=["1MIN", "5MIN", "15MIN", "1HOUR", "1DAY", "1WEEK"],
                        help=hp_metadata["crypto_freq"]["說明"] + f" (預設: {hp.crypto_freq})")
    parser.add_argument('--window_sizes', nargs='+', type=int, default=hp.window_sizes,
                        help=hp_metadata["window_sizes"]["說明"] + f" (預設: {hp.window_sizes})")
    parser.add_argument('--normalize_method', type=str, default=hp.normalize_method,
                        choices=hp_metadata["normalize_method"]["選項"],
                        help=hp_metadata["normalize_method"]["說明"] + f" (預設: {hp.normalize_method})")
    parser.add_argument('--slide_window', type=int, default=hp.slide_window,
                        help=hp_metadata["slide_window"]["說明"] + f" (預設: {hp.slide_window})")
    parser.add_argument('--has_hour_minute_features', action='store_true', default=hp.has_hour_minute_features,
                        help=hp_metadata["has_hour_minute_features"]["說明"] + f" (預設: {hp.has_hour_minute_features})")
    parser.add_argument('--no_has_hour_minute_features', action='store_false', dest='has_hour_minute_features',
                        help="不包含小時和分鐘特徵。")
    parser.add_argument('--has_second_features', action='store_true', default=hp.has_second_features,
                        help=hp_metadata["has_second_features"]["說明"] + f" (預設: {hp.has_second_features})")
    parser.add_argument('--no_has_second_features', action='store_false', dest='has_second_features',
                        help="不包含秒特徵。")

    # TradingRules 模式參數
    parser.add_argument('--allow_day_trading', action='store_true', default=hp.allow_day_trading,
                        help=hp_metadata["allow_day_trading"]["說明"] + f" (預設: {hp.allow_day_trading})")
    parser.add_argument('--no_allow_day_trading', action='store_false', dest='allow_day_trading',
                        help="不允許當日沖銷交易。")
    parser.add_argument('--allow_overnight_trading', action='store_true', default=hp.allow_overnight_trading,
                        help=hp_metadata["allow_overnight_trading"]["說明"] + f" (預設: {hp.allow_overnight_trading})")
    parser.add_argument('--no_allow_overnight_trading', action='store_false', dest='allow_overnight_trading',
                        help="不允許隔日沖銷交易。")
    parser.add_argument('--allow_funding_rate', type=bool, default=hp.allow_funding_rate,
                        help=hp_metadata["allow_funding_rate"]["說明"] + f" (預設: {hp.allow_funding_rate})")
    parser.add_argument('--allow_short_selling', type=bool, default=hp.allow_short_selling,
                        help=hp_metadata["allow_short_selling"]["說明"] + f" (預設: {hp.allow_short_selling})")
    parser.add_argument('--settlement_times', nargs='+', type=str, default=hp.settlement_times,
                        help=hp_metadata["settlement_times"]["說明"] + f" (預設: {hp.settlement_times})")
    parser.add_argument('--margin_ratio', type=float, default=hp.margin_ratio,
                        help=hp_metadata["margin_ratio"]["說明"] + f" (預設: {hp.margin_ratio})")
    parser.add_argument('--annual_risk_free_rate', type=float, default=hp.annual_risk_free_rate,
                        help=hp_metadata["annual_risk_free_rate"]["說明"] + f" (預設: {hp.annual_risk_free_rate})")
    parser.add_argument('--enable_checkpoint', action='store_true',
                        help="啟用訓練過程中的模型檢查點保存和載入功能。")
    
    parser.add_argument('--use_data_augmentation', action='store_true', default=hp.use_data_augmentation,
                        help=hp_metadata["use_data_augmentation"]["說明"] + f" (預設: {hp.use_data_augmentation})")
    parser.add_argument('--no_use_data_augmentation', action='store_false', dest='use_data_augmentation',
                        help="禁用數據增生。")

    # 專家回饋參數
    parser.add_argument('--expert_reward_weight_profit_factor', type=float, default=hp.expert_reward_weight_profit_factor,
                        help=hp_metadata["expert_reward_weight_profit_factor"]["說明"] + f" (預設: {hp.expert_reward_weight_profit_factor})")
    parser.add_argument('--expert_reward_weight_rsi_signal', type=float, default=hp.expert_reward_weight_rsi_signal,
                        help=hp_metadata["expert_reward_weight_rsi_signal"]["說明"] + f" (預設: {hp.expert_reward_weight_rsi_signal})")
    parser.add_argument('--expert_reward_weight_macd_cross_signal', type=float, default=hp.expert_reward_weight_macd_cross_signal,
                        help=hp_metadata["expert_reward_weight_macd_cross_signal"]["說明"] + f" (預設: {hp.expert_reward_weight_macd_cross_signal})")
    parser.add_argument('--expert_rules_json_path', type=str, default=hp.expert_rules_json_path,
                        help=hp_metadata["expert_rules_json_path"]["說明"] + f" (預設: {hp.expert_rules_json_path})")
    parser.add_argument('--expert_reward_weight_trade_profit', type=float, default=hp.expert_reward_weight_trade_profit,
                        help=hp_metadata["expert_reward_weight_trade_profit"]["說明"] + f" (預設: {hp.expert_reward_weight_trade_profit})")
    parser.add_argument('--expert_reward_hold_incentive', type=float, default=hp.expert_reward_hold_incentive,
                        help=hp_metadata["expert_reward_hold_incentive"]["說明"] + f" (預設: {hp.expert_reward_hold_incentive})")
    parser.add_argument('--expert_reward_hold_volatility_threshold', type=float, default=hp.expert_reward_hold_volatility_threshold,
                        help=hp_metadata["expert_reward_hold_volatility_threshold"]["說明"] + f" (預設: {hp.expert_reward_hold_volatility_threshold})")
    parser.add_argument('--expert_reward_hold_upperbound', type=int, default=hp.expert_reward_hold_upperbound,
                        help=hp_metadata["expert_reward_hold_upperbound"]["說明"] + f" (預設: {hp.expert_reward_hold_upperbound})")
    parser.add_argument('--expert_reward_complete_trade', type=int, default=hp.expert_reward_complete_trade,
                        help=hp_metadata["expert_reward_complete_trade"]["說明"] + f" (預設: {hp.expert_reward_complete_trade})")
    parser.add_argument('--log_expert_rewards', action='store_true', dest='no_log_expert_rewards',
                        help="啟用在 TensorBoard 中記錄每個專家規則的詳細獎勵。")
    parser.add_argument('--no_log_expert_rewards', action='store_false',
                        help="禁用在 TensorBoard 中記錄每個專家規則的詳細獎勵。")

    # 新增的參數，用於指定訓練或評估模式
    parser.add_argument('--mode', type=str, default=hp.mode, choices=["train", "evaluate"],
                        help=hp_metadata["mode"]["說明"] + f" (預設: {hp.mode})")
    parser.add_argument('--evaluate_data', type=str, default=hp.evaluate_data, choices=['train', 'validate', 'test'],
                        help=hp_metadata["evaluate_data"]["說明"] + f" (預設: {hp.evaluate_data})")
    parser.add_argument('--train_end_date', type=str, default=hp.train_end_date,
                        help=hp_metadata["train_end_date"]["說明"] + f" (預設: {hp.train_end_date})")
    parser.add_argument('--test_start_date', type=str, default=hp.test_start_date,
                        help=hp_metadata["test_start_date"]["說明"] + f" (預設: {hp.test_start_date})")
    parser.add_argument('--train_valid_split_rate', type=float, default=hp.train_valid_split_rate,
                        help=hp_metadata["train_valid_split_rate"]["說明"] + f" (預設: {hp.train_valid_split_rate})")
    parser.add_argument('--symbols', nargs='+', type=str, default=hp.symbols,
                        help=hp_metadata["symbols"]["說明"] + f" (預設: {hp.symbols})")
    parser.add_argument('--train_single_stock', action='store_true', default=hp.train_single_stock,
                        help=hp_metadata["train_single_stock"]["說明"] + f" (預設: {hp.train_single_stock})")
    parser.add_argument('--no_train_single_stock', action='store_false', dest='train_single_stock',
                        help="禁用單股票訓練/評估模式。")
    parser.add_argument('--initial_balance', type=float, default=hp.initial_balance,
                        help=hp_metadata["initial_balance"]["說明"] + f" (預設: {hp.initial_balance})")
    parser.add_argument('--leverage', type=float, default=hp.leverage,
                        help=hp_metadata["leverage"]["說明"] + f" (預設: {hp.leverage})")
    parser.add_argument('--model_path', type=str, default=hp.model_path,
                        help="載入的模型路徑。")
    parser.add_argument('--model_dir', type=str, default='saved_models/best_model_iter_10_reward_0.00.pth',
                        help="訓練模式儲存最佳模型資料夾。 (預設: saved_models/best_model_iter_10_reward_0.00.pth)")
    parser.add_argument('--checkpoint_dir', type=str, default='saved_models/checkpoints/',
                        help="訓練模式定期儲存模型資料夾。 (預設: saved_models/checkpoints/)")
    parser.add_argument('--checkpoint_interval', type=str, default=50,
                        help="每隔多少個劇集保存一次檢查點。 (預設: 50)")
    parser.add_argument('--eval_num_episodes', type=int, default=1,
                        help="評估模式下運行的回合數。 (預設: 1)")
    parser.add_argument('--metric_for_best_model', type=str, default=hp.metric_for_best_model,
                        choices=hp_metadata["metric_for_best_model"]["選項"],
                        help=hp_metadata["metric_for_best_model"]["說明"] + f" (預設: {hp.metric_for_best_model})")


    args = parser.parse_args()




    return args

if __name__ == "__main__":
    args = parse_args()
    print("解析的參數:")
    for arg in vars(args):
        print(f"  {arg}: {getattr(args, arg)}")
    print(f"  window_sizes: {args.window_sizes}")
    print(f"  normalize_method: {args.normalize_method}")
    print(f"  slide_window: {args.slide_window}")
    print(f"  sampling_temperature: {args.sampling_temperature}")
