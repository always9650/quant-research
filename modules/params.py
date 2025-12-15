import argparse
from dataclasses import dataclass, field
from typing import Optional, Literal, List
import os 


@dataclass
class Hyperparameters:
    """
    儲存所有超參數的資料類別。
    """
    
    # 系統運行模式
    mode: Literal["train", "evaluate"] = field(default="train", metadata={"說明": "系統運行模式：'train' 或 'evaluate'。"})
    seed: Optional[int] = field(default=42, metadata={"說明": "設置隨機數種子以確保實驗的可重複性。"})
    evaluate_data: Literal['train', 'validate', 'test'] = field(default="train", metadata={
        "說明": "Evaluate 階段使用資料範圍：'train', 'validate', 'test'。"})
    # 訓練/評估數據參數
    train_end_date: str = field(default='2022-01-01', metadata={"說明": "訓練數據的結束日期 (格式: YYYY-MM-DD)。"})
    test_start_date: str = field(default='2022-01-01', metadata={"說明": "測試數據的開始日期 (格式: YYYY-MM-DD)。"})
    train_valid_split_rate: float = field(default=0.7, metadata={"說明": "訓練數據中用於訓練和驗證的分割比例。"})
    symbols: List[str] = field(default_factory=lambda: ['2330.TW'], metadata={"說明": "要載入的股票代碼列表。"})
    train_single_stock: bool = field(default=True, metadata={"說明": "是否單股票訓練/評估模式。"})

    enable_tqdm: bool = field(default=False, metadata={
        "說明": "是否啟用tqdm。"
    })

    # 神經網路訓練參數
    learning_rate: float = field(default=0.0003, metadata={
        "調整範圍": "[1e-5, 1e-2]",
        "說明": "神經網路訓練的初始學習率。"
    })
    lr_decay_step: int = field(default=100, metadata={
        "調整範圍": "[10, 500]",
        "說明": "學習率衰減的步長。"
    })
    lr_decay_gamma: float = field(default=0.9, metadata={
        "調整範圍": "[0.8, 0.99]",
        "說明": "學習率衰減的乘法因子。"
    })
    optimizer: Literal["Adam", "SGD"] = field(default="Adam", metadata={
        "調整範圍": "[Adam, SGD]",
        "說明": "神經網路訓練使用的優化器。"
    })
    batch_size: int = field(default=256, metadata={
        "調整範圍": "[64, 512]",
        "說明": "訓練神經網路時每次更新使用的樣本數。"
    })
    training_epochs: int = field(default=5, metadata={
        "調整範圍": "[3, 10]",
        "說明": "每次自我對弈後，神經網路訓練的迭代次數。"
    })
    l2_regularization_coefficient: float = field(default=1e-4, metadata={
        "調整範圍": "[1e-5, 1e-3]",
        "說明": "防止神經網路過擬合。"
    })
    nn_layers: int = field(default=10, metadata={
        "調整範圍": "[5, 20]",
        "說明": "共享骨幹網路（如 ResNet）的殘差塊數量。"
    })
    nn_hidden_units: int = field(default=256, metadata={
        "調整範圍": "[128, 512]",
        "說明": "神經網路隱藏層的單元數。"
    })
    nn_model_type: Literal["Transformer", "LSTM"] = field(default="Transformer", metadata={
        "說明": "神經網路模型類型：'Transformer' 或 'LSTM'。"
    })
    
    # Transformer 參數
    transformer_hidden_dim: int = field(default=128, metadata={
        "調整範圍": "[64, 512]",
        "說明": "Transformer 隱藏層的維度。"
    })
    transformer_num_heads: int = field(default=4, metadata={
        "調整範圍": "[1, 8]",
        "說明": "Transformer 多頭注意力機制中的頭數。"
    })
    transformer_num_layers: int = field(default=2, metadata={
        "調整範圍": "[1, 6]",
        "說明": "Transformer 編碼器層的數量。"
    })
    transformer_dim_feedforward: int = field(default=512, metadata={
        "調整範圍": "[256, 1024]",
        "說明": "Transformer 前饋網路的隱藏層維度。"
    })
    transformer_dropout_rate: float = field(default=0.1, metadata={
        "調整範圍": "[0.0, 0.5]",
        "說明": "Transformer 模型中 Dropout 層的丟棄機率。"
    })

    # LSTM 參數
    lstm_hidden_size: int = field(default=256, metadata={
        "調整範圍": "[128, 512]",
        "說明": "LSTM 隱藏層的大小。"
    })
    lstm_num_layers: int = field(default=2, metadata={
        "調整範圍": "[1, 4]",
        "說明": "LSTM 層的數量。"
    })
    lstm_dropout_rate: float = field(default=0.2, metadata={
        "調整範圍": "[0.0, 0.5]",
        "說明": "LSTM Dropout 層的丟棄機率。"
    })

    # PPO 參數
    ppo_clip_epsilon: float = field(default=0.2, metadata={
        "調整範圍": "[0.1, 0.3]",
        "說明": "PPO 裁剪參數，用於限制策略更新幅度。"
    })
    ppo_gamma: float = field(default=0.99, metadata={
        "調整範圍": "[0.9, 0.999]",
        "說明": "PPO 折扣因子，用於計算未來獎勵的現值。"
    })
    ppo_gae_lambda: float = field(default=0.95, metadata={
        "調整範圍": "[0.9, 0.99]",
        "說明": "PPO 廣義優勢估計 (GAE) 的 lambda 參數。"
    })
    ppo_epochs: int = field(default=10, metadata={
        "調整範圍": "[3, 20]",
        "說明": "每次收集數據後，PPO 演算法更新策略的次數。"
    })
    ppo_mini_batch_size: int = field(default=64, metadata={
        "調整範圍": "[32, 256]",
        "說明": "PPO 訓練時使用的 mini-batch 大小。"
    })
    ppo_value_loss_coef: float = field(default=0.5, metadata={
        "調整範圍": "[0.1, 1.0]",
        "說明": "PPO 價值損失的係數。"
    })
    ppo_entropy_coef: float = field(default=0.01, metadata={
        "調整範圍": "[0.0, 0.5]",
        "說明": "PPO 熵正則化的係數，鼓勵探索。較高的值會增加策略的隨機性。"
    })
    sampling_temperature: float = field(default=1.0, metadata={
        "調整範圍": "[0.1, 5.0]",
        "說明": "動作採樣的溫度參數。大於 1.0 會增加探索，小於 1.0 會減少探索。"
    })

    # 訓練日誌與保存參數
    experiment_name: str = field(default="training", metadata={
        "說明": "TensorBoard 日誌和模型保存的實驗名稱。"
    })
    evaluation_interval: int = field(default=10, metadata={
        "調整範圍": "[1, 100]",
        "說明": "每隔多少次自我對弈迭代進行一次模型評估和潛在的模型保存。"
    })
    num_episodes: int = field(default=1000, metadata={
        "調整範圍": "[100, 10000]",
        "說明": "訓練的總劇集數。"
    })

    # 檢查點與最佳模型保存參數
    model_path: Optional[str] = field(default=None, metadata={
        "說明": "載入模型。"
    })
    model_dir: str = field(default="./saved_models", metadata={
        "說明": "模型保存的根目錄。"
    })
    checkpoint_dir: str = field(default="./saved_models/checkpoints", metadata={
        "說明": "檢查點保存的目錄。"
    })
    checkpoint_interval: int = field(default=50, metadata={
        "調整範圍": "[10, 200]",
        "說明": "每隔多少個劇集保存一次檢查點。"
    })
    metric_for_best_model: Literal["total_assets", "sharpe_ratio", "profit_factor"] = field(
        default="total_assets", 
        metadata={"說明": "用於判斷最佳模型的指標。", "選項": ["total_assets", "sharpe_ratio", "profit_factor"]}
    )
    rollout_length: int = field(default=2048, metadata={
        "調整範圍": "[512, 4096]",
        "說明": "每次 PPO 更新前收集的步數。"
    })
    save_interval: int = field(default=100, metadata={
        "調整範圍": "[10, 500]",
        "說明": "模型保存的劇集間隔。"
    })
    log_dir: str = field(default="logs/train", metadata={
        "說明": "訓練日誌的目錄。"
    })
    tensorboard_log_dir: str = field(default="runs/train", metadata={
        "說明": "TensorBoard 日誌的目錄。"
    })
    max_grad_norm: float = field(default=0.5, metadata={
        "調整範圍": "[0.1, 1.0]",
        "說明": "梯度裁剪的最大範數。"
    })

    # 交易環境參數
    margin_ratio: float = field(default=0.0, metadata={
        "說明": "交易保證金比例。"
    })
    annual_risk_free_rate: float = field(default=0.005, metadata={
        "說明": "年化無風險利率。"
    })
    trading_cost: float = field(default=0.0005, metadata={
        "調整範圍": "[0.0001, 0.001]",
        "說明": "每次交易的成本百分比（例如佣金、手續費）。"
    })
    slippage_rate: float = field(default=0.0002, metadata={
        "調整範圍": "[0.0001, 0.0005]",
        "說明": "模擬交易中的滑點百分比。"
    })
    n_step_features: int = field(default=7, metadata={
        "調整範圍": "[1, 60]",
        "說明": "在 get_state 函數中，用於狀態特徵的歷史步數。"
    })
    look_back_window: int = field(default=30, metadata={
        "調整範圍": "[1, 120]",
        "說明": "回溯窗口大小，用於觀察歷史數據。"
    })
    complete_trade_type: Literal["buy_then_sell", "buy_sell_or_sell_buy"] = field(default="buy_then_sell", metadata={
        "說明": "完成交易的類型：'buy_then_sell' 表示必須先買後賣，'buy_sell_or_sell_buy' 表示買賣順序不限。"
    })
    n_step: int = field(default=7, metadata={
        "調整範圍": "[1, 60]",
        "說明": "Transformer 模型輸入的時間步長 (序列長度)。"
    })
    has_hour_minute_features: bool = field(default=False, metadata={
        "說明": "是否包含小時和分鐘特徵。"
    })
    has_second_features: bool = field(default=False, metadata={
        "說明": "是否包含秒特徵。"
    })
    slide_window: int = field(default=20, metadata={
        "調整範圍": "[1, 120]",
        "說明": "用於計算技術指標的滑動窗口大小。"
    })
    window_sizes: List[int] = field(default_factory=lambda: [20, 50, 100], metadata={
        "說明": "用於計算技術指標的窗口大小列表。"
    })
    normalize_method: Literal["zscore", "minmax", "tanh"] = field(default="zscore", metadata={
        "說明": "數據標準化方法。", "選項": ["zscore", "minmax", "tanh"]
    })
    num_action_space: int = field(default=3, metadata={
        "說明": "交易環境支持的動作空間數量，可為 2: ['sell', 'buy'] 或 3 :['sell', 'hold', 'buy']。"
    })
    min_trade_size: float = field(default=0.001, metadata={
        "調整範圍": "[0.0001, 0.01]",
        "說明": "最小交易量，用於避免極小量交易。"
    })
    verbose: bool = field(default=False, metadata={
        "說明": "是否啟用詳細輸出。"
    })
    crypto_freq: Literal["1MIN", "5MIN", "15MIN", "1HOUR", "1DAY", "1WEEK"] = field(default="1DAY", metadata={
        "說明": "加密貨幣 K 線數據的頻率。"
    })
    allow_day_trading: bool = field(default=False, metadata={
        "說明": "是否允許當日沖銷交易。"
    })
    allow_overnight_trading: bool = field(default=True, metadata={
        "說明": "是否允許隔日沖銷交易。"
    })
    allow_funding_rate: bool = field(default=False, metadata={
        "說明": "是否考慮金費率。"
    })
    allow_short_selling: bool = field(default=False, metadata={
        "說明": "是否做空。"
    })
    settlement_times: Optional[List[str]] = field(default=None, metadata={
        "說明": "特定結算時間列表，格式為 HH:MM，例如 ['15:00', '23:00']。"
    })
    enable_checkpoint: bool = field(default=False, metadata={
        "說明": "是否啟用訓練過程中的模型檢查點保存和載入功能。"
    })

    # 帳戶參數
    initial_balance: float = field(default=10000.0, metadata={
        "調整範圍": "[10000.0, 1000000.0]",
        "說明": "交易帳戶的初始資金。"
    })
    leverage: float = field(default=1.0, metadata={
        "調整範圍": "[1.0, 100.0]",
        "說明": "交易帳戶的槓桿倍數。"
    })

    # 資料增生參數
    use_data_augmentation: bool = field(default=True, metadata={
        "說明": "是否啟用資料增生。"
    })
    data_augmentation_config: dict = field(default_factory=lambda: {
        "enable_random_noise": True,
        "random_noise_level": 0.01,
        "enable_time_shift": False,
        "time_shift_range": 5, # 單位為分鐘或數據點數
        "enable_price_flip": False,
        "price_flip_probability": 0.1,
        "enable_random_scale": True,
        "random_scale_range": (0.9, 1.1),
        "enable_time_series_warp": False,
        "time_series_warp_sigma": 0.1 # 扭曲強度
    }, metadata={
        "說明": "資料增生方法的配置字典。"
    })

    # 專家回饋參數
    expert_reward_weight_profit_factor: float = field(default=0.6, metadata={
        "調整範圍": "[0.0, 1.0]",
        "說明": "專家回饋中盈虧因子的獎勵權重。"
    })
    expert_reward_weight_rsi_signal: float = field(default=0.4, metadata={
        "調整範圍": "[0.0, 1.0]",
        "說明": "專家回饋中 RSI 信號的獎勵權重。"
    })
    expert_reward_weight_macd_cross_signal: float = field(default=0.4, metadata={
        "調整範圍": "[0.0, 1.0]",
        "說明": "專家回饋中 MACD 交叉信號的獎勵權重。"
    })
    expert_rules_json_path: Optional[str] = field(default=None, metadata={
        "說明": "外部專家規則 JSON 檔案的路徑。如果提供，將覆蓋預設規則。"
    })
    expert_reward_weight_trade_profit: float = field(default=1.0, metadata={
        "調整範圍": "[0.1, 5.0]",
        "說明": "專家回饋中交易盈虧因子的獎勵權重。"
    })
    expert_reward_hold_incentive: float = field(default=0.01, metadata={
        "調整範圍": "[0.0, 0.1]",
        "說明": "持有獎勵的值。"
    })
    expert_reward_hold_volatility_threshold: float = field(default=0.02, metadata={
        "調整範圍": "[0.01, 0.05]",
        "說明": "觸發持有獎勵的波動率閾值 (基於 ATR)。"
    })
    expert_reward_hold_upperbound: int = field(default=15, metadata={
        "調整範圍": "[1, 60]",
        "說明": "連續持有獎勵的次數上限。"
    })
    expert_reward_complete_trade: int = field(default=0.1, metadata={
        "調整範圍": "[0.01, 1.0]",
        "說明": "完成整交易獎勵。"
    })

    log_expert_rewards: bool = field(default=False, metadata={
        "說明": "禁用在 TensorBoard 中記錄每個專家規則的詳細獎勵。"
    })

    @classmethod
    def from_args(cls, args: argparse.Namespace):
        """
        從 argparse.Namespace 物件創建 Hyperparameters 實例。
        """
        return cls(
            seed=args.seed,
            enable_tqdm = args.enable_tqdm,
            learning_rate=args.learning_rate,
            optimizer=args.optimizer,
            batch_size=args.batch_size,
            training_epochs=args.training_epochs,
            l2_regularization_coefficient=args.l2_regularization_coefficient,
            nn_layers=args.nn_layers,
            nn_hidden_units=args.nn_hidden_units,
            nn_model_type=args.nn_model_type,
            transformer_hidden_dim=args.transformer_hidden_dim,
            transformer_num_heads=args.transformer_num_heads,
            transformer_num_layers=args.transformer_num_layers,
            lstm_hidden_size=args.lstm_hidden_size,
            lstm_num_layers=args.lstm_num_layers,
            lstm_dropout_rate=args.lstm_dropout_rate,
            lr_decay_step=args.lr_decay_step,
            lr_decay_gamma=args.lr_decay_gamma,
            ppo_clip_epsilon=args.ppo_clip_epsilon,
            ppo_gamma=args.ppo_gamma,
            ppo_gae_lambda=args.ppo_gae_lambda,
            ppo_epochs=args.ppo_epochs,
            ppo_mini_batch_size=args.ppo_mini_batch_size,
            ppo_value_loss_coef=args.ppo_value_loss_coef,
            ppo_entropy_coef=args.ppo_entropy_coef,
            num_episodes=args.num_episodes,
            rollout_length=args.rollout_length,
            save_interval=args.save_interval,
            log_dir=args.log_dir,
            tensorboard_log_dir=args.tensorboard_log_dir,
            max_grad_norm=args.max_grad_norm,
            experiment_name=args.experiment_name,
            evaluation_interval=args.evaluation_interval,
            trading_cost=args.trading_cost,
            slippage_rate=args.slippage_rate,
            n_step_features=args.n_step_features,
            look_back_window=args.look_back_window,
            complete_trade_type=args.complete_trade_type,
            num_action_space=args.num_action_space,
            min_trade_size=args.min_trade_size,
            verbose=args.verbose, # 新增 verbose
            crypto_freq=args.crypto_freq, # 新增 crypto_freq
            allow_day_trading=args.allow_day_trading,
            allow_overnight_trading=args.allow_overnight_trading,
            allow_funding_rate=args.allow_funding_rate,
            allow_short_selling=args.allow_short_selling,
            settlement_times=args.settlement_times,
            transformer_dropout_rate=args.transformer_dropout_rate,
            enable_checkpoint=args.enable_checkpoint,
            # 專家回饋參數
            expert_reward_weight_profit_factor=args.expert_reward_weight_profit_factor,
            expert_reward_weight_rsi_signal=args.expert_reward_weight_rsi_signal,
            expert_reward_weight_macd_cross_signal=args.expert_reward_weight_macd_cross_signal,
            expert_rules_json_path=args.expert_rules_json_path,
            expert_reward_weight_trade_profit=args.expert_reward_weight_trade_profit,
            expert_reward_hold_incentive=args.expert_reward_hold_incentive,
            expert_reward_hold_volatility_threshold=args.expert_reward_hold_volatility_threshold,
            expert_reward_hold_upperbound=args.expert_reward_hold_upperbound,
            expert_reward_complete_trade=args.expert_reward_complete_trade,
            log_expert_rewards=args.no_log_expert_rewards,
            # 帳戶參數
            initial_balance=args.initial_balance,
            leverage=args.leverage,
            metric_for_best_model=args.metric_for_best_model,
            # 檢查點與最佳模型保存參數
            model_path=args.model_path,
            checkpoint_dir=args.checkpoint_dir,
            checkpoint_interval=args.checkpoint_interval,
            # Transformer 輸入參數
            n_step=args.n_step,
            # 新增參數
            mode=args.mode,
            evaluate_data=args.evaluate_data,
            train_end_date=args.train_end_date,
            test_start_date=args.test_start_date,
            train_valid_split_rate=args.train_valid_split_rate,
            symbols=args.symbols,
            train_single_stock=args.train_single_stock,
            margin_ratio=args.margin_ratio,
            use_data_augmentation=args.use_data_augmentation,
            annual_risk_free_rate=args.annual_risk_free_rate,
            window_sizes=args.window_sizes,
            normalize_method=args.normalize_method,
            slide_window=args.slide_window, # 新增 slide_window
            has_hour_minute_features=args.has_hour_minute_features,
            has_second_features=args.has_second_features,
            sampling_temperature=args.sampling_temperature, # 新增 sampling_temperature
        )

    def __post_init__(self):
        """
        初始化後驗證參數。
        """
        if self.mode not in ["train", "evaluate"]:
            raise ValueError("模式必須是 'train' 或 'evaluate'。")
        if not (0.0 < self.train_valid_split_rate < 1.0):
            raise ValueError("訓練/驗證分割比例必須在 0.0 到 1.0 之間。")
        if not self.symbols:
            raise ValueError("股票代碼列表不能為空。")
        if not (1 <= self.evaluation_interval <= 100):
            raise ValueError("評估間隔必須在 1 到 100 之間。")
        if not (1e-4 <= self.learning_rate <= 1e-2):
            raise ValueError("學習率必須在 1e-4 到 1e-2 之間。")
        if not (10 <= self.lr_decay_step <= 500):
            raise ValueError("學習率衰減步長必須在 10 到 500 之間。")
        if not (0.8 <= self.lr_decay_gamma <= 0.99):
            raise ValueError("學習率衰減乘法因子必須在 0.8 到 0.99 之間。")
        if self.optimizer not in ["Adam", "SGD"]:
            raise ValueError("優化器必須是 'Adam' 或 'SGD'。")
        if not (64 <= self.batch_size <= 512):
            raise ValueError("批次大小必須在 64 到 512 之間。")
        if not (3 <= self.training_epochs <= 100):
            raise ValueError("訓練輪次必須在 3 到 100 之間。")
        if not (1e-5 <= self.l2_regularization_coefficient <= 1e-3):
            raise ValueError("L2 正則化係數必須在 1e-5 到 1e-3 之間。")
        if not (5 <= self.nn_layers <= 20):
            raise ValueError("神經網路層數必須在 5 到 20 之間。")
        if not (128 <= self.nn_hidden_units <= 512):
            raise ValueError("神經網路隱藏單元數必須在 128 到 512 之間。")
        if self.nn_model_type not in ["Transformer", "LSTM"]:
            raise ValueError("神經網路模型類型必須是 'Transformer' 或 'LSTM'。")
        if not (64 <= self.transformer_hidden_dim <= 512):
            raise ValueError("Transformer 隱藏層維度必須在 64 到 512 之間。")
        if not (1 <= self.transformer_num_heads <= 8):
            raise ValueError("Transformer 注意力頭數必須在 1 到 8 之間。")
        if not (1 <= self.transformer_num_layers <= 6):
            raise ValueError("Transformer 編碼器層數必須在 1 到 6 之間。")
        if not (256 <= self.transformer_dim_feedforward <= 1024):
            raise ValueError("Transformer 前饋網路隱藏層維度必須在 256 到 1024 之間。")
        if not (0.0 <= self.transformer_dropout_rate <= 0.5):
            raise ValueError("Transformer Dropout 率必須在 0.0 到 0.5 之間。")
        if not (128 <= self.lstm_hidden_size <= 512):
            raise ValueError("LSTM 隱藏層大小必須在 128 到 512 之間。")
        if not (1 <= self.lstm_num_layers <= 4):
            raise ValueError("LSTM 層數必須在 1 到 4 之間。")
        if not (0.0 <= self.lstm_dropout_rate <= 0.5):
            raise ValueError("LSTM Dropout 率必須在 0.0 到 0.5 之間。")
        if not (0.1 <= self.ppo_clip_epsilon <= 0.3):
            raise ValueError("PPO 裁剪參數必須在 0.1 到 0.3 之間。")
        if not (0.9 <= self.ppo_gamma <= 0.999):
            raise ValueError("PPO 折扣因子必須在 0.9 到 0.999 之間。")
        if not (0.9 <= self.ppo_gae_lambda <= 0.99):
            raise ValueError("PPO GAE lambda 參數必須在 0.9 到 0.99 之間。")
        if not (3 <= self.ppo_epochs <= 20):
            raise ValueError("PPO 訓練輪次必須在 3 到 20 之間。")
        if not (32 <= self.ppo_mini_batch_size <= 256):
            raise ValueError("PPO mini-batch 大小必須在 32 到 256 之間。")
        if not (0.1 <= self.ppo_value_loss_coef <= 1.0):
            raise ValueError("PPO 價值損失係數必須在 0.1 到 1.0 之間。")
        if not (0.0 <= self.ppo_entropy_coef <= 0.5):
            raise ValueError("PPO 熵正則化係數必須在 0.0 到 0.5 之間。")
        if not (0.1 <= self.sampling_temperature <= 5.0):
            raise ValueError("採樣溫度 (sampling_temperature) 必須在 0.1 到 5.0 之間。")
        if not (100 <= self.num_episodes <= 10000):
            raise ValueError("訓練劇集數必須在 100 到 10000 之間。")
        if not (512 <= self.rollout_length <= 4096):
            raise ValueError("Rollout 長度必須在 512 到 4096 之間。")
        if not (10 <= self.save_interval <= 500):
            raise ValueError("模型保存間隔必須在 10 到 500 之間。")
        if not (0.1 <= self.max_grad_norm <= 1.0):
            raise ValueError("梯度裁剪最大範數必須在 0.1 到 1.0 之間。")
        if not (10 <= self.checkpoint_interval <= 200):
            raise ValueError("檢查點保存間隔必須在 10 到 200 之間。")
        if self.metric_for_best_model not in ["total_assets", "sharpe_ratio", "profit_factor"]:
            raise ValueError("用於判斷最佳模型的指標必須是 'total_assets', 'sharpe_ratio' 或 'profit_factor'。")
        if not (0.0001 <= self.trading_cost <= 0.001):
            raise ValueError("交易成本必須在 0.0001 到 0.001 之間。")
        if not (0.0001 <= self.slippage_rate <= 0.0005):
            raise ValueError("滑點率必須在 0.0001 到 0.0005 之間。")
        if not (1 <= self.n_step_features <= 60):
            raise ValueError("歷史步數必須在 1 到 60 之間。")
        if not (1 <= self.look_back_window <= 120):
            raise ValueError("回溯窗口大小必須在 1 到 120 之間。")
        if self.crypto_freq not in ["1MIN", "5MIN", "15MIN", "1HOUR", "1DAY", "1WEEK"]:
            raise ValueError("加密貨幣 K 線頻率必須是 '1MIN', '5MIN', '15MIN', '1HOUR', '1DAY' 或 '1WEEK'。")
        if self.settlement_times is not None:
            for time_str in self.settlement_times:
                try:
                    # 嘗試解析時間，如果格式不正確會拋出 ValueError
                    import datetime
                    datetime.datetime.strptime(time_str, "%H:%M")
                except ValueError:
                    raise ValueError(f"結算時間 '{time_str}' 格式不正確，應為 HH:MM。")
        # 專家回饋參數驗證
        if not (0.0 <= self.expert_reward_weight_profit_factor <= 1.0):
            raise ValueError("盈虧因子獎勵權重必須在 0.0 到 1.0 之間。")
        if not (0.0 <= self.expert_reward_weight_rsi_signal <= 1.0):
            raise ValueError("RSI 信號獎勵權重必須在 0.0 到 1.0 之間。")
        if not (0.0 <= self.expert_reward_weight_macd_cross_signal <= 1.0):
            raise ValueError("MACD 交叉信號獎勵權重必須在 0.0 到 1.0 之間。")
        if self.expert_rules_json_path is not None and not os.path.exists(self.expert_rules_json_path):
            raise ValueError(f"專家規則 JSON 檔案 '{self.expert_rules_json_path}' 不存在。")
        if not (0.1 <= self.expert_reward_weight_trade_profit <= 5.0):
            raise ValueError("交易盈虧因子獎勵權重必須在 0.1 到 5.0 之間。")
        if not (0.0 <= self.expert_reward_hold_incentive <= 0.1):
            raise ValueError("持有獎勵的值必須在 0.0 到 0.1 之間。")
        if not (0.01 <= self.expert_reward_hold_volatility_threshold <= 0.05):
            raise ValueError("觸發持有獎勵的波動率閾值必須在 0.01 到 0.05 之間。")
        if not (1 <= self.expert_reward_hold_upperbound <= 100):
            raise ValueError("連續持有獎勵的次數上限必須在 1 到 100 之間。")
        if not (0.01 <= self.expert_reward_complete_trade <= 1):
            raise ValueError("連續持有獎勵的次數上限必須在 0.01 到 1 之間。")
        # 帳戶參數驗證
        if not (10000.0 <= self.initial_balance <= 1000000.0):
            raise ValueError("初始資金必須在 10000.0 到 1000000.0 之間。")
        if not (1.0 <= self.leverage <= 100.0):
            raise ValueError("槓桿倍數必須在 1.0 到 100.0 之間。")
        # 新增 n_step 和 feature_dim 的驗證
        if not (1 <= self.n_step <= 60):
            raise ValueError("時間步長 (n_step) 必須在 1 到 60 之間。")
        if not (0.0 <= self.margin_ratio <= 1.0):
            raise ValueError("保證金比例 (margin_ratio) 必須在 0.0 到 1.0 之間。")
        if not (self.annual_risk_free_rate >= 0.0):
            raise ValueError("年化無風險利率 (annual_risk_free_rate) 必須大於或等於 0。")
        if not (1 <= self.slide_window <= 120):
            raise ValueError("滑動窗口大小 (slide_window) 必須在 1 到 120 之間。")
        if not all(1 <= ws <= 120 for ws in self.window_sizes): # 假設 window_sizes 的合理範圍
            raise ValueError("窗口大小 (window_sizes) 列表中的每個值必須在 1 到 120 之間。")
        if self.normalize_method not in ["zscore", "minmax", "tanh"]:
            raise ValueError("標準化方法 (normalize_method) 必須是 'zscore', 'minmax' 或 'tanh'。")

# 範例使用
if __name__ == "__main__":
    try:
        # 模擬 argparse.Namespace
        class MockArgs:
            seed = 42
            learning_rate = 0.0002
            optimizer = "Adam"
            batch_size = 128
            training_epochs = 7
            l2_regularization_coefficient = 1e-4
            nn_layers = 8
            nn_hidden_units = 256
            experiment_name = "test_experiment"
            evaluation_interval = 5
            trading_cost = 0.0003
            slippage_rate = 0.0001
            n_step_features = 10
            complete_trade_type = "buy_then_sell"
            num_action_space = 2
            min_trade_size = 0.0005
            crypto_freq = "1DAY" # 新增預設值
            allow_day_trading = False
            allow_overnight_trading = True
            allow_funding_rate = False
            settlement_times = None # 新增預設值
            nn_model_type = "Transformer" # 新增預設值
            transformer_hidden_dim = 256 # 使用 transformer_hidden_dim
            transformer_num_heads = 8 # 使用 transformer_num_heads
            transformer_num_layers = 4 # 使用 transformer_num_layers
            transformer_dim_feedforward = 512 # 新增預設值
            transformer_dropout_rate = 0.1 # 新增預設值
            initial_balance = 100000.0 # 新增預設值
            leverage = 1.0 # 新增預設值
            # 評估參數
            test_start_date = "2022-01-01"
            test_end_date = "2022-12-31"
            metric_for_best_model = "total_assets"
            eval_interval = 10
            # 檢查點與最佳模型保存參數
            model_path = "./saved_models"
            checkpoint_dir = "./saved_models/checkpoints"
            checkpoint_interval = 50
            # 新增 n_step
            n_step = 7
            # 新增參數
            mode = "train"
            train_end_date = "2022-01-01"
            train_valid_split_rate = 0.7
            symbols = ['2330.TW']
            train_single_stock = True
            # PPO 參數
            ppo_clip_epsilon = 0.2
            ppo_gamma = 0.99
            ppo_gae_lambda = 0.95
            ppo_epochs = 10
            ppo_mini_batch_size = 64
            ppo_value_loss_coef = 0.5
            ppo_entropy_coef = 0.01
            # 訓練日誌與保存參數
            num_episodes = 1000
            rollout_length = 2048
            save_interval = 100
            log_dir = "logs"
            tensorboard_log_dir = "runs"
            max_grad_norm = 0.5
            verbose = False
            # 專家回饋參數
            expert_reward_weight_profit_factor = 0.6
            expert_reward_weight_rsi_signal = 0.4
            expert_reward_weight_macd_cross_signal = 0.4
            expert_rules_json_path = None
            expert_reward_weight_trade_profit = 1.0
            expert_reward_hold_incentive = 0.01
            expert_reward_hold_volatility_threshold = 0.02
            look_back_window = 30
            # 新增參數
            margin_ratio = 0.0
            use_data_augmentation = True
            annual_risk_free_rate = 0.005
            window_sizes = [20, 50, 100] # 新增預設值
            normalize_method = "zscore" # 新增預設值
            slide_window = 20 # 新增預設值


        args = MockArgs()
        params = Hyperparameters.from_args(args)
        print("超參數載入成功：")
        print(f"模式: {params.mode}")
        print(f"訓練結束日期: {params.train_end_date}")
        print(f"測試開始日期: {params.test_start_date}")
        print(f"訓練/驗證分割比例: {params.train_valid_split_rate}")
        print(f"股票代碼: {params.symbols}")
        print(f"單股票訓練: {params.train_single_stock}")
        print(f"學習率: {params.learning_rate}")
        print(f"交易成本: {params.trading_cost}")
        print(f"加密貨幣 K 線頻率: {params.crypto_freq}")
        print(f"允許當日沖銷: {params.allow_day_trading}")
        print(f"允許隔日沖銷: {params.allow_overnight_trading}")
        print(f"允許金費率: {params.allow_funding_rate}")
        print(f"結算時間: {params.settlement_times}")
        print(f"神經網路模型類型: {params.nn_model_type}")
        print(f"Transformer 隱藏層維度: {params.transformer_hidden_dim}")
        print(f"Transformer 注意力頭數: {params.transformer_num_heads}")
        print(f"Transformer 編碼器層數: {params.transformer_num_layers}")
        print(f"Transformer 前饋網路維度: {params.transformer_dim_feedforward}")
        print(f"Transformer Dropout 率: {params.transformer_dropout_rate}")
        print(f"初始資金: {params.initial_balance}")
        print(f"槓桿倍數: {params.leverage}")
        print(f"測試開始日期: {params.test_start_date}")
        print(f"測試結束日期: {params.test_end_date}")
        print(f"最佳模型指標: {params.metric_for_best_model}")
        print(f"評估間隔: {params.eval_interval}")
        print(f"模型保存路徑: {params.model_path}")
        print(f"檢查點目錄: {params.checkpoint_dir}")
        print(f"檢查點保存間隔: {params.checkpoint_interval}")
        print(f"時間步長 (n_step): {params.n_step}")
        print(f"保證金比例: {params.margin_ratio}")
        print(f"使用資料增生: {params.use_data_augmentation}")
        print(f"年化無風險利率: {params.annual_risk_free_rate}")
        print(f"窗口大小: {params.window_sizes}")
        print(f"標準化方法: {params.normalize_method}")
        print(f"滑動窗口大小: {params.slide_window}") # 新增 slide_window
        print(f"採樣溫度: {params.sampling_temperature}") # 新增 sampling_temperature
        
    except ValueError as e:
        print(f"參數錯誤: {e}")
