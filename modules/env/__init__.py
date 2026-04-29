from modules.env.base_trading_env import BaseTradingEnv
from modules.env.single_target_env import SingleTargetEnv
from modules.env.multi_target_env import MultiTargetEnv

# backward-compat aliases
TradingEnvironment = SingleTargetEnv
USDT_Env = SingleTargetEnv

__all__ = [
    "BaseTradingEnv",
    "SingleTargetEnv",
    "MultiTargetEnv",
    "TradingEnvironment",
    "USDT_Env",
]
