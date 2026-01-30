import yaml
from typing import Any, Callable, Dict, Optional

import pandas as pd
import gymnasium as gym
from sb3_contrib.common.wrappers import ActionMasker
from stable_baselines3.common.monitor import Monitor

from modules.account import AccountManager
from modules.broker import Broker
from modules.data_augmentation import DataAugmentation
from modules.dataprocess import DataProcessor
from modules.trading_rules import TradingRules
from modules.trading_environment import TradingEnvironment
from modules.expert_feedback import ExpertFeedback
from modules.params import Hyperparameters
from modules.recoder import Recoder


# 創建環境工廠函數
def make_env(datas: Dict[str, pd.DataFrame], 
             mode: str, 
             hp: Hyperparameters,
            #  total_feature_dim: int,
             trainer: Any, # Add trainer instance
             Sell: int = 0,
             Buy: int = 1, 
             Hold: int =2,
             Fail: int = 0,
             Success: int = 1,
             render_mode: Optional[str] = None,
             ) -> Callable[[], gym.Env]:
    def _init():
        data_processor = DataProcessor(hp)
        data_augmentation = DataAugmentation(hp)
        
        # 載入模型設定檔
        with open('modules/Fit_Model.yaml', 'r') as f:
            fit_model_config = yaml.safe_load(f)
            
        # 根據 hp.fit_model 找到對應的設定
        config = next((item for item in fit_model_config['fit_model'] if item['Design_for'] == hp.fit_model), None)
        if config is None:
            raise ValueError(f"Fit_Model.yaml 中找不到 {hp.fit_model} 的設定")
            
        drop_column = config.get('drop_column', [])

        feature_dim = data_processor.num_columns # num_columns 為 process 生成的欄位，不包含 'Date', 'Open', 'High', 'Low', 'Close'
        time_feature_dim = 1 # dayofweek
        if hp.enable_hour_minute_features:
            time_feature_dim += 2 # hour, minute
        if hp.enable_second_feature:
            time_feature_dim += 1 # second
        total_feature_dim = feature_dim + time_feature_dim - len(drop_column)

        env_account_manager = AccountManager(
            initial_cash=hp.initial_balance,
            leverage=hp.leverage,
            margin_ratio=hp.margin_ratio,
            verbose=hp.verbose
        )
        env_trading_rules = TradingRules(hyperparameters=hp)
        env_broker = Broker(
            account=env_account_manager,
            trading_rules=env_trading_rules,
            hyperparameters=hp,
            datetime_series=pd.Series([], dtype='datetime64[ns]'),
            Sell=Sell, Buy=Buy, Hold=Hold, Fail=Fail, Success=Success,
        )
        env_expert_feedback = ExpertFeedback(hp)
        recoder = Recoder(hp)
        env = TradingEnvironment(
            account_module=env_account_manager,
            broker_module=env_broker,
            trading_rules_module=env_trading_rules,
            expert_feedback_module=env_expert_feedback,
            total_feature_dim=total_feature_dim,
            enable_hour_minute_features = hp.enable_hour_minute_features,
            enable_second_feature = hp.enable_second_feature,
            initial_balance=hp.initial_balance,
            slide_window=hp.slide_window,
            mode=mode,
            buy=Buy, 
            sell=Sell,
            hold=Hold, 
            hp=hp,
            datas=datas,
            data_processor=data_processor,
            data_augmentation=data_augmentation,
            recoder=recoder,
            drop_column=drop_column,
            render_mode=render_mode
        )
        env.trainer = trainer # Attach trainer to the environment instance
        env = ActionMasker(env, action_mask_fn=lambda env: env.action_masks())
        # 將環境包裝在 Monitor 中以記錄訓練日誌
        return Monitor(env, hp.log_dir)
    return _init
