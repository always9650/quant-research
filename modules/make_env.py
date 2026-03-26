from typing import Any, Callable, Dict, Optional

import pandas as pd
import gymnasium as gym
from sb3_contrib.common.wrappers import ActionMasker
from stable_baselines3.common.monitor import Monitor

from modules.account import AccountManager
from modules.broker import Broker
from modules.data_augmentation import DataAugmentation
from modules.processors.realtime_dataprocessor import RealTimeDataProcessor as DataProcessor
from modules.trading_rules import TradingRules
from modules.trading_environment import SingleTargetEnv, MultiTargetEnv
from modules.expert_feedback import make_expert_feedback
from modules.params import Hyperparameters
from modules.recoder import Recoder

# PPO 模式（無 mask）：multi_long / multi_long_leverage
_PPO_MODES = {'multi_long', 'multi_long_leverage'}


def make_env(
    datas: Dict[str, pd.DataFrame],
    mode: str,
    hp: Hyperparameters,
    trainer: Any,
    config=None,
    Sell: int = 0,
    Buy: int = 1,
    Hold: int = 2,
    Fail: int = 0,
    Success: int = 1,
    render_mode: Optional[str] = None,
) -> Callable[[], gym.Env]:

    def _init():
        data_processor = DataProcessor(hp)
        data_augmentation = DataAugmentation(hp)

        drop_column = config.get('drop_column', []) if config else []
        feature_dim = data_processor.num_columns
        total_feature_dim = feature_dim - len(drop_column)

        env_account = AccountManager(
            initial_cash=hp.initial_balance,
            leverage=hp.leverage,
            margin_ratio=hp.margin_ratio,
            trading_cost_rate=hp.trading_cost,
            verbose=hp.verbose,
        )
        env_trading_rules = TradingRules(hyperparameters=hp)
        env_broker = Broker(
            account=env_account,
            trading_rules=env_trading_rules,
            hyperparameters=hp,
            datetime_series=pd.Series([], dtype='datetime64[ns]'),
            Sell=Sell, Buy=Buy, Hold=Hold, Fail=Fail, Success=Success,
        )
        env_expert_feedback = make_expert_feedback(hp)
        recoder = Recoder(hp)

        # 選擇 env class
        env_mode = hp.network.env_mode if hasattr(hp, 'network') else 'single_long'
        EnvClass = MultiTargetEnv if env_mode.startswith('multi') else SingleTargetEnv

        env = EnvClass(
            account_module=env_account,
            broker_module=env_broker,
            trading_rules_module=env_trading_rules,
            expert_feedback_module=env_expert_feedback,
            total_feature_dim=total_feature_dim,
            initial_balance=hp.initial_balance,
            slide_window=hp.slide_window,
            mode=mode,
            buy=Buy,
            sell=Sell,
            hold=Hold,
            hp=hp,
            datas=datas if not env_mode.startswith('multi') else None,
            data_processor=data_processor,
            data_augmentation=data_augmentation,
            recoder=recoder,
            drop_column=drop_column,
            render_mode=render_mode,
        )
        env.trainer = trainer

        # MaskablePPO 模式需要 ActionMasker；PPO 模式不需要
        if env_mode not in _PPO_MODES:
            env = ActionMasker(env, action_mask_fn=lambda e: e.action_masks())

        return Monitor(env, hp.log_dir)

    return _init
