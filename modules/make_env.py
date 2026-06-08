from typing import Any, Callable, Dict, List, Optional

import numpy as np
import pandas as pd
import gymnasium as gym
from sb3_contrib.common.wrappers import ActionMasker
from stable_baselines3.common.monitor import Monitor

from modules.account import AccountManager
from modules.broker import Broker
from modules.data_augmentation import DataAugmentation
from modules.processors.realtime_dataprocessor import RealTimeDataProcessor
from modules.processors.realtime_dataprocessor_v2 import RealTimeDataProcessorV2
from modules.processors.realtime_dataprocessor_v3 import RealTimeDataProcessorV3
from modules.processors.realtime_dataprocessor_v3_mtf import RealTimeDataProcessorV3MTF
from modules.processors.realtime_dataprocessor_v4 import RealTimeDataProcessorV4
from modules.processors.realtime_dataprocessor_v5 import RealTimeDataProcessorV5
from modules.trading_rules import TradingRules
from modules.action_masks import ActionMasks
from modules.env import SingleTargetEnv, MultiTargetEnv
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
    npy_array: Optional[np.ndarray] = None,
    symbols: Optional[List[str]] = None,
) -> Callable[[], gym.Env]:

    def _init():
        processor_version = getattr(hp.data, "processor_version", "v1")
        if processor_version == "v5":
            data_processor = RealTimeDataProcessorV5(hp)
        elif processor_version == "v4":
            data_processor = RealTimeDataProcessorV4(hp)
        elif processor_version == "v3_mtf":
            data_processor = RealTimeDataProcessorV3MTF(hp)
        elif processor_version == "v3":
            data_processor = RealTimeDataProcessorV3(hp)
        elif processor_version == "v2":
            data_processor = RealTimeDataProcessorV2(hp)
        else:
            data_processor = RealTimeDataProcessor(hp)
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
        env_action_masks = ActionMasks(
            buy_idx=Buy,
            sell_idx=Sell,
            hold_idx=Hold,
            trading_direction=hp.trade.trading_direction,
            funding_rate_settlement_times=env_trading_rules.funding_rate_settlement_times,
            funding_rate_window_minutes=env_trading_rules.funding_rate_window_minutes,
            allow_day_trading=env_trading_rules.allow_day_trading,
            min_holding_period=getattr(hp.trade, 'min_holding_period', 0),
            force_close_window_minutes=getattr(hp.trade, 'force_close_window_minutes', 1),
        )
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
        is_multi = env_mode.startswith('multi')
        EnvClass = MultiTargetEnv if is_multi else SingleTargetEnv

        common_kwargs = dict(
            account=env_account,
            broker_module=env_broker,
            expert_feedback_module=env_expert_feedback,
            total_feature_dim=total_feature_dim,
            initial_balance=hp.initial_balance,
            slide_window=hp.slide_window,
            mode=mode,
            buy=Buy,
            sell=Sell,
            hold=Hold,
            hp=hp,
            data_processor=data_processor,
            data_augmentation=data_augmentation,
            recoder=recoder,
            drop_column=drop_column,
            render_mode=render_mode,
            action_masks=env_action_masks,
        )

        if is_multi:
            if npy_array is None or symbols is None:
                raise ValueError(
                    "make_env: multi-target 模式需要傳入 npy_array 與 symbols，"
                    "請確認 DataLoader.prepare_all_data() 已正確載入資料。"
                )
            env = EnvClass(**common_kwargs, npy_array=npy_array, symbols=symbols)
        else:
            env = EnvClass(**common_kwargs, datas=datas)
        env.trainer = trainer

        # MaskablePPO 模式需要 ActionMasker；PPO 模式不需要
        if env_mode not in _PPO_MODES:
            env = ActionMasker(env, action_mask_fn=lambda e: e.action_masks())

        return Monitor(env, hp.log_dir)

    return _init
