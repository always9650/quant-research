import argparse
from dataclasses import dataclass, field, fields
from typing import Optional, Literal, List
import os 


@dataclass
class Hyperparameters:
    """
    儲存所有超參數的資料類別。
    """
    
    # 系統運行模式
    mode: Literal["train", "evaluate", "tune", "retrain"] = field(default="train", metadata={"說明": "系統運行模式：'train','evaluate', 'tune', 'retrain'。"})
    seed: Optional[int] = field(default=42, metadata={"說明": "設置隨機數種子以確保實驗的可重複性。"})
    evaluate_data: Literal['train', 'validate', 'test'] = field(default="test", metadata={
        "說明": "Evaluate 階段使用資料範圍：'train', 'validate', 'test'。"})
    fit_model: Literal["Tw_Daily", "BTCUSDT" ] = field(default="Tw_Daily", metadata={"說明": "載入額外模型參數： Tw_Daily, BTCUSDT。"})
    # 訓練/評估數據參數
    train_end_date: str = field(default='2022-01-01', metadata={"說明": "訓練數據的結束日期 (格式: YYYY-MM-DD)。"})
    test_start_date: str = field(default='2022-01-01', metadata={"說明": "測試數據的開始日期 (格式: YYYY-MM-DD)。"})
    train_valid_split_rate: float = field(default=0.7, metadata={"說明": "訓練數據中用於訓練和驗證的分割比例。"})
    symbols: List[str] = field(default_factory=lambda: ['2330.TW'], metadata={"說明": "要載入的股票代碼列表。"})
    data_from: Literal['SQL','npy'] = field(default="SQL", metadata={"說明": "資料載入渠道：'SQL','npy'。"})
    datapath: str = field(default="Datas/", metadata={"說明": "資料檔案路徑。"})
    train_single_stock: bool = field(default=True, metadata={"說明": "是否單股票訓練/評估模式。"})

    enable_tqdm: bool = field(default=False, metadata={
        "說明": "是否啟用tqdm。"
    })

    # 神經網路訓練參數
    learning_rate: float = field(default=0.0003, metadata={
        "調整範圍": "[1e-8, 1e-2]",
        "說明": "神經網路訓練的初始學習率。"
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

    # PPO 參數 (stable-baselines3)
    n_steps: int = field(default=2048, metadata={
        "調整範圍": "[512, 16384]",
        "說明": "每次 PPO 更新前收集的步數 (同 rollout_length)。"
    })
    batch_size: int = field(default=64, metadata={
        "調整範圍": "[32, 1024]",
        "說明": "PPO 訓練時使用的 mini-batch 大小。"
    })
    n_epochs: int = field(default=10, metadata={
        "調整範圍": "[3, 20]",
        "說明": "每次收集數據後，PPO 演算法更新策略的次數。"
    })
    gamma: float = field(default=0.99, metadata={
        "調整範圍": "[0.9, 0.999]",
        "說明": "PPO 折扣因子，用於計算未來獎勵的現值。"
    })
    gae_lambda: float = field(default=0.95, metadata={
        "調整範圍": "[0.9, 0.99]",
        "說明": "PPO 廣義優勢估計 (GAE) 的 lambda 參數。"
    })
    clip_range: float = field(default=0.2, metadata={
        "調整範圍": "[0.1, 0.3]",
        "說明": "PPO 裁剪參數，用於限制策略更新幅度。"
    })
    ent_coef: float = field(default=0.01, metadata={
        "調整範圍": "[0.0, 0.5]",
        "說明": "PPO 熵正則化的係數，鼓勵探索。"
    })
    vf_coef: float = field(default=0.5, metadata={
        "調整範圍": "[0.1, 1.0]",
        "說明": "PPO 價值損失的係數。"
    })
    max_grad_norm: float = field(default=0.5, metadata={
        "調整範圍": "[0.1, 1.0]",
        "說明": "梯度裁剪的最大範數。"
    })
    # 訓練日誌與保存參數
    experiment_name: str = field(default="training", metadata={
        "說明": "TensorBoard 日誌和模型保存的實驗名稱。"
    })
    evaluation_interval: int = field(default=10, metadata={
        "調整範圍": "[1, 100]",
        "說明": "每隔多少次自我對弈迭代進行一次模型評估和潛在的模型保存。"
    })
    total_timesteps: float = field(default=3e6, metadata={
        "調整範圍": "[1e4, 1e7]",
        "說明": "訓練的總時間步數。"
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
    checkpoint_interval: int = field(default=1e4, metadata={
        "調整範圍": "[10, 100000]",
        "說明": "每隔多少個 timesteps 保存一次檢查點。"
    })
    metric_for_best_model: Literal["total_assets", "sharpe_ratio", "profit_factor"] = field(
        default="sharpe_ratio", 
        metadata={"說明": "用於判斷最佳模型的指標。", "選項": ["total_assets", "sharpe_ratio", "profit_factor"]}
    )
    log_dir: str = field(default="logs/train", metadata={
        "說明": "訓練日誌的目錄。"
    })
    tensorboard_log_dir: str = field(default="runs/train", metadata={
        "說明": "TensorBoard 日誌的目錄。"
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
    complete_trade_type: Literal["buy_then_sell", "buy_sell_or_sell_buy"] = field(default="buy_then_sell", metadata={
        "說明": "完成交易的類型：'buy_then_sell' 表示必須先買後賣，'buy_sell_or_sell_buy' 表示買賣順序不限。"
    })
    enable_hour_minute_features: bool = field(default=False, metadata={
        "說明": "是否包含小時和分鐘特徵。"
    })
    enable_second_feature: bool = field(default=False, metadata={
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
    max_trade_volume: int = field(default=1e8, metadata={
        "調整範圍": "[1, 1.8e9]",
        "說明": "最大交易量，用於限制計名義價值交易上限。"
    })
    verbose: int = field(default=0, metadata={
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
    settlement_times: List[str] = field(default_factory=lambda: ['00:00', '08:00', '16:00'], metadata={
        "說明": "特定結算時間列表，格式為 HH:MM，例如 ['15:00', '23:00']。"
    })
    enable_checkpoint: bool = field(default=False, metadata={
        "說明": "是否啟用訓練過程中的模型檢查點保存和載入功能。"
    })
    enable_eval_on_train_set: bool = field(default=False, metadata={
        "說明": "是否在每個評估週期中也在訓練集上運行評估。"
    })

    enable_earlystop: bool = field(default=True, metadata={
        "說明": "是否啟用 Early Stopping 功能。"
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

    position_ratio: float = field(default=0.85, metadata={
        "調整範圍": "[0.1, 1.0]",
        "說明": "開倉時使用的倉位比例，代表開倉名義價值佔總資產的比例。"
    })

    # 資料處理
    enable_data_process: bool = field(default=True, metadata={
        "說明": "是否啟用資料處理。"
    })

    # 資料增生參數
    enable_data_augmentation: bool = field(default=True, metadata={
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
    expert_reward_weight_profit_factor: float = field(default=1.0, metadata={
        "調整範圍": "[0.0, 5.0]",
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
    expert_reward_weight_candlestick_pattern: float = field(default=0.3, metadata={
        "調整範圍": "[0.0, 1.0]",
        "說明": "專家回饋中 K 線型態的獎勵權重。"
    })
    expert_rules_json_path: Optional[str] = field(default=None, metadata={
        "說明": "外部專家規則 JSON 檔案的路徑。如果提供，將覆蓋預設規則。"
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
        "調整範圍": "[1, 60000]",
        "說明": "連續持有獎勵的次數上限。"
    })
    expert_reward_complete_trade: float = field(default=0.1, metadata={
        "調整範圍": "[0.01, 1.0]",
        "說明": "完成整交易獎勵。"
    })
    expert_reward_weight_complete_trade: float = field(default=0.2, metadata={
        "調整範圍": "[0.0, 1.0]",
        "說明": "專家回饋中完成交易的獎勵權重。"
    })
    expert_reward_weight_hold_incentive: float = field(default=0.1, metadata={
        "調整範圍": "[0.0, 1.0]",
        "說明": "專家回饋中持有激勵的獎勵權重。"
    })

    trade_profit_factor_method: str = field(
        default='open_price',
        metadata={"說明": "計算交易利潤因子獎勵時使用的分母方法。", "選項": ["open_price", "volatility"]}
    )
    profit_factor_volatility_window: int = field(
        default=60,
        metadata={"說明": "當 trade_profit_factor_method 為 'volatility' 時，用來計算最大價差的滑動窗口天數。"}
    )

    enable_log_expert_rewards: bool = field(default=False, metadata={
        "說明": "禁用在 TensorBoard 中記錄每個專家規則的詳細獎勵。"
    })

    @classmethod
    def from_args(cls, args: argparse.Namespace):
        """
        從 argparse.Namespace 物件創建 Hyperparameters 實例。
        """
        # 提取 Hyperparameters dataclass 中定義的所有欄位名稱
        hp_fields = {f.name for f in fields(cls)}
        
        # 從 args 中過濾出存在於 Hyperparameters 中的參數
        kwargs = {k: v for k, v in vars(args).items() if k in hp_fields}
        
        return cls(**kwargs)

    def __post_init__(self):
        """
        初始化後驗證參數。
        """
        if self.mode not in ["train", "evaluate", "tune", "retrain"]:
            raise ValueError("模式必須是 'train', 'evaluate', 'tune', 'retrain'。")
        if not (0.0 < self.train_valid_split_rate < 1.0):
            raise ValueError("訓練/驗證分割比例必須在 0.0 到 1.0 之間。")
        if not self.symbols:
            raise ValueError("股票代碼列表不能為空。")
        if not (1 <= self.evaluation_interval <= 100):
            raise ValueError("評估間隔必須在 1 到 100 之間。")
        if not (1e-8 <= self.learning_rate <= 1e-2):
            raise ValueError("學習率必須在 1e-8 到 1e-2 之間。")
        if not (32 <= self.batch_size <= 1024):
            raise ValueError("批次大小必須在 32 到 1024 之間。")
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
        # PPO 參數 (stable-baselines3) 驗證
        if not (512 <= self.n_steps <= 16384):
            raise ValueError("每次更新前收集的步數 (n_steps) 必須在 512 到 16384 之間。")
        if not (3 <= self.n_epochs <= 20):
            raise ValueError("PPO 更新策略的次數 (n_epochs) 必須在 3 到 20 之間。")
        if not (0.9 <= self.gamma <= 0.999):
            raise ValueError("折扣因子 (gamma) 必須在 0.9 到 0.999 之間。")
        if not (0.9 <= self.gae_lambda <= 0.99):
            raise ValueError("GAE lambda 參數必須在 0.9 到 0.99 之間。")
        if not (0.1 <= self.clip_range <= 0.3):
            raise ValueError("裁剪參數 (clip_range) 必須在 0.1 到 0.3 之間。")
        if not (0.0 <= self.ent_coef <= 0.5):
            raise ValueError("熵正則化係數 (ent_coef) 必須在 0.0 到 0.5 之間。")
        if not (0.1 <= self.vf_coef <= 1.0):
            raise ValueError("價值損失係數 (vf_coef) 必須在 0.1 到 1.0 之間。")
        if not (1e4 <= self.total_timesteps <= 1e7):
            raise ValueError("總時間步數 (total_timesteps) 必須在 1e4 到 1e7 之間。")
        if not (0.1 <= self.max_grad_norm <= 1.0):
            raise ValueError("梯度裁剪最大範數必須在 0.1 到 1.0 之間。")
        if not (10 <= self.checkpoint_interval <= 100000):
            raise ValueError("檢查點保存間隔必須在 10 到 100000 之間。")
        if self.metric_for_best_model not in ["total_assets", "sharpe_ratio", "profit_factor"]:
            raise ValueError("用於判斷最佳模型的指標必須是 'total_assets', 'sharpe_ratio' 或 'profit_factor'。")
        if not (0.0001 <= self.trading_cost <= 0.001):
            raise ValueError("交易成本必須在 0.0001 到 0.001 之間。")
        if not (0.0001 <= self.slippage_rate <= 0.0005):
            raise ValueError("滑點率必須在 0.0001 到 0.0005 之間。")
        if not (1 <= self.max_trade_volume <= 1.8e9):
            raise ValueError("名義價值必須在 1 到 1.8e9 之間。")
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
        if not (0.0 <= self.expert_reward_weight_profit_factor <= 5.0):
            raise ValueError("盈虧因子獎勵權重必須在 0.0 到 5.0 之間。")
        if not (0.0 <= self.expert_reward_weight_rsi_signal <= 1.0):
            raise ValueError("RSI 信號獎勵權重必須在 0.0 到 1.0 之間。")
        if not (0.0 <= self.expert_reward_weight_macd_cross_signal <= 1.0):
            raise ValueError("MACD 交叉信號獎勵權重必須在 0.0 到 1.0 之間。")
        if not (0.0 <= self.expert_reward_weight_candlestick_pattern <= 1.0):
            raise ValueError("K 線型態獎勵權重必須在 0.0 到 1.0 之間。")
        if self.expert_rules_json_path is not None and not os.path.exists(self.expert_rules_json_path):
            raise ValueError(f"專家規則 JSON 檔案 '{self.expert_rules_json_path}' 不存在。")
        if not (0.0 <= self.expert_reward_hold_incentive <= 0.1):
            raise ValueError("持有獎勵的值必須在 0.0 到 0.1 之間。")
        if not (0.01 <= self.expert_reward_hold_volatility_threshold <= 0.05):
            raise ValueError("觸發持有獎勵的波動率閾值必須在 0.01 到 0.05 之間。")
        if not (1 <= self.expert_reward_hold_upperbound <= 60000):
            raise ValueError("連續持有獎勵的次數上限必須在 1 到 60000 之間。")
        if not (0.01 <= self.expert_reward_complete_trade <= 1.0):
            raise ValueError("完成交易獎勵必須在 0.01 到 1.0 之間。")
        if not (0.0 <= self.expert_reward_weight_complete_trade <= 1.0):
            raise ValueError("完成交易獎勵權重必須在 0.0 到 1.0 之間。")
        if not (0.0 <= self.expert_reward_weight_hold_incentive <= 1.0):
            raise ValueError("持有激勵獎勵權重必須在 0.0 到 1.0 之間。")
        if self.trade_profit_factor_method not in ["open_price", "volatility"]:
            raise ValueError("交易利潤因子計算方法 (trade_profit_factor_method) 必須是 'open_price' 或 'volatility'。")
        if not (1 <= self.profit_factor_volatility_window <= 120): # 假設波動率窗口的合理範圍
            raise ValueError("利潤因子波動率窗口 (profit_factor_volatility_window) 必須在 1 到 120 之間。")

        # 帳戶參數驗證
        if not (10000.0 <= self.initial_balance <= 1000000.0):
            raise ValueError("初始資金必須在 10000.0 到 1000000.0 之間。")
        if not (1.0 <= self.leverage <= 100.0):
            raise ValueError("槓桿倍數必須在 1.0 到 100.0 之間。")
        # 新增 n_step 和 feature_dim 的驗證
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
    pass
