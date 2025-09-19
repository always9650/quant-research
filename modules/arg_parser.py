import argparse
from modules.params import Hyperparameters
from typing import List, Literal
from dataclasses import fields # 導入 fields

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


    # 神經網路訓練參數
    parser.add_argument('--learning_rate', type=float, default=hp.learning_rate,
                        help=hp_metadata["learning_rate"]["說明"] + f" (預設: {hp.learning_rate})")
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
    parser.add_argument('--nn_model_type', type=str, default=hp.nn_model_type, choices=["ResNet", "Transformer"],
                        help=hp_metadata["nn_model_type"]["說明"] + f" (預設: {hp.nn_model_type})")
    parser.add_argument('--transformer_num_encoder_layers', type=int, default=hp.transformer_num_encoder_layers,
                        help=hp_metadata["transformer_num_encoder_layers"]["說明"] + f" (預設: {hp.transformer_num_encoder_layers})")
    parser.add_argument('--transformer_d_model', type=int, default=hp.transformer_d_model,
                        help=hp_metadata["transformer_d_model"]["說明"] + f" (預設: {hp.transformer_d_model})")
    parser.add_argument('--transformer_nhead', type=int, default=hp.transformer_nhead,
                        help=hp_metadata["transformer_nhead"]["說明"] + f" (預設: {hp.transformer_nhead})")
    parser.add_argument('--transformer_dim_feedforward', type=int, default=hp.transformer_dim_feedforward,
                        help=hp_metadata["transformer_dim_feedforward"]["說明"] + f" (預設: {hp.transformer_dim_feedforward})")
    parser.add_argument('--transformer_dropout_rate', type=float, default=hp.transformer_dropout_rate,
                        help=hp_metadata["transformer_dropout_rate"]["說明"] + f" (預設: {hp.transformer_dropout_rate})")


    # 訓練日誌與保存參數
    parser.add_argument('--experiment_name', type=str, default=hp.experiment_name,
                        help=hp_metadata["experiment_name"]["說明"] + f" (預設: {hp.experiment_name})")
    parser.add_argument('--evaluation_interval', type=int, default=hp.evaluation_interval,
                        help=hp_metadata["evaluation_interval"]["說明"] + f" (預設: {hp.evaluation_interval})")

    # 交易環境參數
    parser.add_argument('--trading_cost', type=float, default=hp.trading_cost,
                        help=hp_metadata["trading_cost"]["說明"] + f" (預設: {hp.trading_cost})")
    parser.add_argument('--slippage_rate', type=float, default=hp.slippage_rate,
                        help=hp_metadata["slippage_rate"]["說明"] + f" (預設: {hp.slippage_rate})")
    parser.add_argument('--n_step_features', type=int, default=hp.n_step_features,
                        help=hp_metadata["n_step_features"]["說明"] + f" (預設: {hp.n_step_features})")
    parser.add_argument('--complete_trade_type', type=str, default=hp.complete_trade_type,
                        choices=["buy_then_sell", "buy_sell_or_sell_buy"],
                        help=hp_metadata["complete_trade_type"]["說明"] + f" (預設: {hp.complete_trade_type})")
    parser.add_argument('--action_space', nargs='+', type=str, default=hp.action_space,
                        choices=['sell', 'buy', 'hold'],
                        help=hp_metadata["action_space"]["說明"] + f" (預設: {hp.action_space})")
    parser.add_argument('--min_trade_size', type=float, default=hp.min_trade_size,
                        help=hp_metadata["min_trade_size"]["說明"] + f" (預設: {hp.min_trade_size})")
    parser.add_argument('--verbose', type=bool, default=hp.verbose,
                        help=hp_metadata["verbose"]["說明"] + f" (預設: {hp.verbose})")
    parser.add_argument('--crypto_freq', type=str, default=hp.crypto_freq,
                        choices=["1MIN", "5MIN", "15MIN", "1HOUR", "1DAY", "1WEEK"],
                        help=hp_metadata["crypto_freq"]["說明"] + f" (預設: {hp.crypto_freq})")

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
    parser.add_argument('--settlement_times', nargs='+', type=str, default=hp.settlement_times,
                        help=hp_metadata["settlement_times"]["說明"] + f" (預設: {hp.settlement_times})")
    
    parser.add_argument('--enable_checkpoint', action='store_true',
                        help="啟用訓練過程中的模型檢查點保存和載入功能。")
    parser.add_argument('--disable_checkpoint', action='store_false', dest='enable_checkpoint',
                        help="禁用訓練過程中的模型檢查點保存和載入功能。")

    # 專家回饋參數
    parser.add_argument('--expert_reward_weight_profit_factor', type=float, default=hp.expert_reward_weight_profit_factor,
                        help=hp_metadata["expert_reward_weight_profit_factor"]["說明"] + f" (預設: {hp.expert_reward_weight_profit_factor})")
    parser.add_argument('--expert_reward_weight_rsi_signal', type=float, default=hp.expert_reward_weight_rsi_signal,
                        help=hp_metadata["expert_reward_weight_rsi_signal"]["說明"] + f" (預設: {hp.expert_reward_weight_rsi_signal})")
    parser.add_argument('--expert_reward_weight_macd_cross_signal', type=float, default=hp.expert_reward_weight_macd_cross_signal,
                        help=hp_metadata["expert_reward_weight_macd_cross_signal"]["說明"] + f" (預設: {hp.expert_reward_weight_macd_cross_signal})")
    parser.add_argument('--expert_rules_json_path', type=str, default=hp.expert_rules_json_path,
                        help=hp_metadata["expert_rules_json_path"]["說明"] + f" (預設: {hp.expert_rules_json_path})")

    # 新增的參數，用於指定訓練或評估模式
    parser.add_argument('--symbols', nargs='+', type=str, default=['2330.TW'],
                        help="要載入的股票代碼列表。 (預設: ['2330.TW'])")
    parser.add_argument('--train_single_stock', type=bool, default=True,
                        help="是否單股票訓練/評估模式。 (預設: True)")
    parser.add_argument('--initial_cash', type=float, default=10000.0,
                        help="初始現金金額。 (預設: 10000.0)")
    parser.add_argument('--model_path', type=str, default='saved_models/best_model_iter_10_reward_0.00.pth',
                        help="評估模式下要載入的模型路徑。 (預設: saved_models/best_model_iter_10_reward_0.00.pth)")
    parser.add_argument('--eval_num_episodes', type=int, default=1,
                        help="評估模式下運行的回合數。 (預設: 1)")
    parser.add_argument('--train_end_date', type=str, default='2022-01-01',
                        help="訓練數據的結束日期 (格式: YYYY-MM-DD)。 (預設: 2022-01-01)")
    parser.add_argument('--test_start_date', type=str, default='2022-01-01',
                        help="測試數據的開始日期 (格式: YYYY-MM-DD)。 (預設: 2022-01-01)")
    parser.add_argument('--train_valid_split_rate', type=float, default=0.7,
                        help="訓練數據中用於訓練和驗證的分割比例。 (預設: 0.7)")


    args = parser.parse_args()

    # 處理 SelfPlay_tqdm 參數的邏輯
    # 如果 enable_self_play_tqdm 被設置，則使用其值
    # 否則，使用 Hyperparameters 中的預設值
    if 'enable_self_play_tqdm' in args and args.enable_self_play_tqdm is not None:
        args.SelfPlay_tqdm = args.enable_self_play_tqdm
    else:
        args.SelfPlay_tqdm = hp.SelfPlay_tqdm # 使用 Hyperparameters 的預設值

    # 處理 evaluate_tqdm 參數的邏輯
    if 'enable_evaluate_tqdm' in args and args.enable_evaluate_tqdm is not None:
        args.evaluate_tqdm = args.enable_evaluate_tqdm
    else:
        args.evaluate_tqdm = hp.evaluate_tqdm # 使用 Hyperparameters 的預設值

    # 檢查 mcts_simulations 是否大於 action_space 的長度加 1
    if args.mcts_simulations <= len(args.action_space) + 1:
        raise ValueError(
            f"mcts_simulations ({args.mcts_simulations}) 必須大於 action_space 的長度加 1 "
            f"({len(args.action_space)} + 1 = {len(args.action_space) + 1})，"
            "以避免 MCTS 模擬中出現相等機率值。"
        )


    return args

if __name__ == "__main__":
    args = parse_args()
    print("解析的參數:")
    for arg in vars(args):
        print(f"  {arg}: {getattr(args, arg)}")
