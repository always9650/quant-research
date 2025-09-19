import argparse
from dataclasses import dataclass, field
from typing import Optional, Literal, List

@dataclass
class Hyperparameters:
    """
    儲存所有超參數的資料類別。
    """
    
    # 神經網路訓練參數
    learning_rate: float = field(default=0.001, metadata={
        "調整範圍": "[1e-4, 1e-2]",
        "說明": "神經網路訓練的初始學習率。"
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
    nn_model_type: Literal["ResNet", "Transformer"] = field(default="Transformer", metadata={
        "說明": "神經網路模型類型：'ResNet' 或 'Transformer'。"
    })
    transformer_num_encoder_layers: int = field(default=6, metadata={
        "調整範圍": "[2, 12]",
        "說明": "Transformer 編碼器層的數量。"
    })
    transformer_d_model: int = field(default=256, metadata={
        "調整範圍": "[128, 512]",
        "說明": "Transformer 模型中的特徵維度 (d_model)。"
    })
    transformer_nhead: int = field(default=8, metadata={
        "調整範圍": "[4, 16]",
        "說明": "Transformer 多頭注意力機制中的頭數。"
    })
    transformer_dim_feedforward: int = field(default=512, metadata={
        "調整範圍": "[256, 1024]",
        "說明": "Transformer 前饋網路的隱藏層維度。"
    })
    transformer_dropout_rate: float = field(default=0.1, metadata={
        "調整範圍": "[0.0, 0.5]",
        "說明": "Transformer 模型中 Dropout 層的丟棄機率。"
    })

    # 訓練日誌與保存參數
    experiment_name: str = field(default="alphazero_training", metadata={
        "說明": "TensorBoard 日誌和模型保存的實驗名稱。"
    })
    evaluation_interval: int = field(default=10, metadata={
        "調整範圍": "[1, 100]",
        "說明": "每隔多少次自我對弈迭代進行一次模型評估和潛在的模型保存。"
    })

    # 交易環境參數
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
    complete_trade_type: Literal["buy_then_sell", "buy_sell_or_sell_buy"] = field(default="buy_then_sell", metadata={
        "說明": "完成交易的類型：'buy_then_sell' 表示必須先買後賣，'buy_sell_or_sell_buy' 表示買賣順序不限。"
    })
    action_space: List[Literal['sell', 'buy', 'hold']] = field(default_factory=lambda: ['sell', 'buy'], metadata={
        "說明": "交易環境支持的動作空間，可為 ['sell', 'buy'] 或 ['sell', 'hold', 'buy']。"
    })
    min_trade_size: float = field(default=0.001, metadata={
        "調整範圍": "[0.0001, 0.01]",
        "說明": "最小交易量，用於避免極小量交易。"
    })
    action_mask: bool = field(default=False, metadata={
        "說明": "是否啟用動作遮罩，當啟用時，會根據交易類型限制連續的買賣操作。"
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
    settlement_times: Optional[List[str]] = field(default=None, metadata={
        "說明": "特定結算時間列表，格式為 HH:MM，例如 ['15:00', '23:00']。"
    })
    enable_checkpoint: bool = field(default=False, metadata={
        "說明": "是否啟用訓練過程中的模型檢查點保存和載入功能。"
    })

    # 資料增生參數
    data_augmentation_config: dict = field(default_factory=lambda: {
        "enable_random_noise": False,
        "random_noise_level": 0.01,
        "enable_time_shift": False,
        "time_shift_range": 5, # 單位為分鐘或數據點數
        "enable_price_flip": False,
        "price_flip_probability": 0.1,
        "enable_random_scale": False,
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

    @classmethod
    def from_args(cls, args: argparse.Namespace):
        """
        從 argparse.Namespace 物件創建 Hyperparameters 實例。
        """
        return cls(
            learning_rate=args.learning_rate,
            optimizer=args.optimizer,
            batch_size=args.batch_size,
            training_epochs=args.training_epochs,
            l2_regularization_coefficient=args.l2_regularization_coefficient,
            nn_layers=args.nn_layers,
            nn_hidden_units=args.nn_hidden_units,
            self_play_iterations=args.self_play_iterations,
            experience_replay_buffer_size=args.experience_replay_buffer_size,
            experiment_name=args.experiment_name,
            evaluation_interval=args.evaluation_interval,
            trading_cost=args.trading_cost,
            slippage_rate=args.slippage_rate,
            n_step_features=args.n_step_features,
            complete_trade_type=args.complete_trade_type,
            action_space=args.action_space,
            min_trade_size=args.min_trade_size,
            verbose=args.verbose, # 新增 verbose
            crypto_freq=args.crypto_freq, # 新增 crypto_freq
            allow_day_trading=args.allow_day_trading,
            allow_overnight_trading=args.allow_overnight_trading,
            allow_funding_rate=args.allow_funding_rate,
            settlement_times=args.settlement_times,
            transformer_dropout_rate=args.transformer_dropout_rate,
            enable_checkpoint=args.enable_checkpoint,
            discount_factor=args.discount_factor, # 新增
            annual_risk_free_rate=args.annual_risk_free_rate,
            max_negative_hold_threshold=args.max_negative_hold_threshold,
            max_positive_hold_threshold=args.max_positive_hold_threshold,
            # 專家回饋參數
            expert_reward_weight_profit_factor=args.expert_reward_weight_profit_factor,
            expert_reward_weight_rsi_signal=args.expert_reward_weight_rsi_signal,
            expert_reward_weight_macd_cross_signal=args.expert_reward_weight_macd_cross_signal,
            expert_rules_json_path=args.expert_rules_json_path
        )

    def __post_init__(self):
        """
        初始化後驗證參數。
        """
        if not (4 <= self.mcts_simulations <= 1600): # 修正了這裡的範圍，之前是 160
            raise ValueError("MCTS 模擬次數必須在 400 到 1600 之間。")
        if not (1 <= self.evaluation_interval <= 100):
            raise ValueError("評估間隔必須在 1 到 100 之間。")
        if not (0.5 <= self.mcts_c_puct <= 2.0):
            raise ValueError("MCTS 探索常數必須在 0.5 到 2.0 之間。")
        if not (0.5 <= self.temperature_parameter <= 2.0):
            raise ValueError("溫度參數必須在 0.5 到 2.0 之間。")
        if not (0.9 <= self.discount_factor <= 0.999):
            raise ValueError("折現因子必須在 0.9 到 0.999 之間。")
        if not (0.0 <= self.annual_risk_free_rate <= 0.1):
            raise ValueError("年化無風險利率必須在 0.0 到 0.1 之間。")
        if not (1 <= self.max_negative_hold_threshold <= 10):
            raise ValueError("Hold 閾值 1 必須在 1 到 10 之間。")
        if not (1 <= self.max_positive_hold_threshold <= 20):
            raise ValueError("Hold 閾值 2 必須在 1 到 20 之間。")
        if not (1e-4 <= self.learning_rate <= 1e-2):
            raise ValueError("學習率必須在 1e-4 到 1e-2 之間。")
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
        if self.nn_model_type not in ["ResNet", "Transformer"]:
            raise ValueError("神經網路模型類型必須是 'ResNet' 或 'Transformer'。")
        if not (2 <= self.transformer_num_encoder_layers <= 12):
            raise ValueError("Transformer 編碼器層數必須在 2 到 12 之間。")
        if not (128 <= self.transformer_d_model <= 512):
            raise ValueError("Transformer 模型維度 (d_model) 必須在 128 到 512 之間。")
        if not (4 <= self.transformer_nhead <= 16):
            raise ValueError("Transformer 注意力頭數必須在 4 到 16 之間。")
        if not (256 <= self.transformer_dim_feedforward <= 1024):
            raise ValueError("Transformer 前饋網路隱藏層維度必須在 256 到 1024 之間。")
        if not (0.0 <= self.transformer_dropout_rate <= 0.5):
            raise ValueError("Transformer Dropout 率必須在 0.0 到 0.5 之間。")
        if not (500 <= self.self_play_iterations <= 5000):
            raise ValueError("自我對弈迭代次數必須在 500 到 5000 之間。")
        if not (10000 <= self.experience_replay_buffer_size <= 100000):
            raise ValueError("經驗回放緩衝區大小必須在 10000 到 100000 之間。")
        if not (0.0001 <= self.trading_cost <= 0.001):
            raise ValueError("交易成本必須在 0.0001 到 0.001 之間。")
        if not (0.0001 <= self.slippage_rate <= 0.0005):
            raise ValueError("滑點率必須在 0.0001 到 0.0005 之間。")
        if not (1 <= self.n_step_features <= 60):
            raise ValueError("歷史步數必須在 1 到 60 之間。")
        if not (1.0 <= self.value_normalization_factor <= 1000.0):
            raise ValueError("價值歸一化因子必須在 1.0 到 1000.0 之間。")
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

# 範例使用
if __name__ == "__main__":
    try:
        # 模擬 argparse.Namespace
        class MockArgs:
            mcts_simulations = 100
            mcts_c_puct = 1.5
            temperature_parameter = 1.2
            mcts_tqdm = True
            Epoch_tqdm = False
            SelfPlay_tqdm = True
            evaluate_tqdm = False # 新增 evaluate_tqdm
            learning_rate = 0.0002
            optimizer = "Adam"
            batch_size = 128
            training_epochs = 7
            l2_regularization_coefficient = 1e-4
            nn_layers = 8
            nn_hidden_units = 256
            self_play_iterations = 1500
            experience_replay_buffer_size = 60000
            experiment_name = "test_experiment"
            evaluation_interval = 5
            trading_cost = 0.0003
            slippage_rate = 0.0001
            n_step_features = 10
            complete_trade_type = "buy_then_sell"
            action_space = ['sell', 'buy']
            min_trade_size = 0.0005
            value_normalization_factor = 10.0 # 新增預設值
            crypto_freq = "1DAY" # 新增預設值
            allow_day_trading = False
            allow_overnight_trading = True
            allow_funding_rate = False
            settlement_times = None # 新增預設值
            nn_model_type = "Transformer" # 新增預設值
            transformer_num_encoder_layers = 4 # 新增預設值
            transformer_d_model = 256 # 新增預設值
            transformer_nhead = 8 # 新增預設值
            transformer_dim_feedforward = 512 # 新增預設值
            transformer_dropout_rate = 0.1 # 新增預設值

        args = MockArgs()
        params = Hyperparameters.from_args(args)
        print("超參數載入成功：")
        print(f"MCTS 模擬次數: {params.mcts_simulations}")
        print(f"學習率: {params.learning_rate}")
        print(f"交易成本: {params.trading_cost}")
        print(f"使用 tqdm: {params.mcts_tqdm}")
        print(f"價值歸一化因子: {params.value_normalization_factor}")
        print(f"加密貨幣 K 線頻率: {params.crypto_freq}")
        print(f"允許當日沖銷: {params.allow_day_trading}")
        print(f"允許隔日沖銷: {params.allow_overnight_trading}")
        print(f"允許金費率: {params.allow_funding_rate}")
        print(f"結算時間: {params.settlement_times}")
        print(f"神經網路模型類型: {params.nn_model_type}")
        print(f"Transformer 編碼器層數: {params.transformer_num_encoder_layers}")
        print(f"Transformer 模型維度: {params.transformer_d_model}")
        print(f"Transformer 注意力頭數: {params.transformer_nhead}")
        print(f"Transformer 前饋網路維度: {params.transformer_dim_feedforward}")
        print(f"Transformer Dropout 率: {params.transformer_dropout_rate}")

        # 測試無效參數
        # invalid_args = MockArgs()
        # invalid_args.mcts_simulations = 300 # 這是有效範圍內的，不會觸發錯誤
        # invalid_args.mcts_simulations = 30 # 這是無效範圍，會觸發錯誤
        # invalid_params = Hyperparameters.from_args(invalid_args)
    except ValueError as e:
        print(f"參數錯誤: {e}")
