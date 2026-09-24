"""multi_target_env.py

MultiTargetEnv — 多標的物環境。

支援模式：multi_long / multi_longShort / multi_long_leverage / multi_longShort_leverage

每個 episode reset() 隨機抽 m 支標的，
每步 _get_observation() 重新打亂順序，防止 overfitting。
使用單一 AccountManager（一次只持有一個標的的倉位）。

npy_array 與 symbols 由外部（make_env.py via DataLoader）傳入，
環境內不執行任何 I/O。
"""

import random
import numpy as np
from typing import List, Optional, Tuple

import gymnasium as gym
from gymnasium import spaces

from modules.env.base_trading_env import BaseTradingEnv, _LOG_KEYS


# ══════════════════════════════════════════════════════════════════════════════
# MultiTargetEnv
# ══════════════════════════════════════════════════════════════════════════════

class MultiTargetEnv(BaseTradingEnv):
    """多標的物環境，支援 multi_long / multi_longShort / *_leverage 模式。"""

    def __init__(self, *args, npy_array: np.ndarray, symbols: List[str], **kwargs):
        super().__init__(*args, **kwargs)
        # Trial 008: MultiTargetEnv 不引入 portfolio state obs（多倉語義複雜，留待後續）
        self._POSITION_STATE_DIMS = 0
        m = self.m_target
        n_lev = len(self.leverage_levels)
        mode = self.env_mode

        if mode == 'multi_long':
            self.action_space = spaces.MultiDiscrete([m])
        elif mode == 'multi_longShort':
            self.action_space = spaces.MultiDiscrete([m, 3])
        elif mode == 'multi_long_leverage':
            self.action_space = spaces.MultiDiscrete([m, n_lev])
        elif mode == 'multi_longShort_leverage':
            self.action_space = spaces.MultiDiscrete([m, 3, n_lev])
        else:
            raise ValueError(f"MultiTargetEnv 不支援 env_mode={mode}")

        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf,
            shape=(m, self.slide_window, self.total_feature_dim),
            dtype=np.float32,
        )

        self._npy_array = npy_array.astype(np.float32)   # (N, T, F)
        self.all_symbols = symbols
        self.symbol_to_idx = {s: i for i, s in enumerate(symbols)}

        if len(self.all_symbols) < self.m_target:
            raise ValueError(
                f"npy 中只有 {len(self.all_symbols)} 支標的，"
                f"但 m_target={self.m_target}。"
            )

        self.episode_symbols: List[str] = []
        self.episode_indices: List[int] = []
        self.current_order: List[str] = []
        self.prev_symbol: Optional[str] = None

    # ── reset / obs ───────────────────────────────────────────────────────────

    def reset(self, seed=None, options=None):
        gym.Env.reset(self, seed=seed)

        # 本類別不走 BaseTradingEnv.reset()，random_episode_start 在此無實作；
        # 靜默無效會讓「已開隨機起點」的宣稱不成立，故明確擋下。
        if getattr(self.hp.run, "random_episode_start", False):
            raise NotImplementedError(
                "random_episode_start 目前只支援 single_* env_mode（SingleTargetEnv）；"
                f"當前 env_mode={self.hp.network.env_mode} 走 MultiTargetEnv.reset()，"
                "不會套用隨機起點。請關閉該旗標或改用 single_* env_mode。"
            )

        self.episode_symbols = random.sample(self.all_symbols, self.m_target)
        self.episode_indices = [self.symbol_to_idx[s] for s in self.episode_symbols]
        self.current_order = []
        self.prev_symbol = None
        self.current_step = self.slide_window

        self.account.reset()
        self.done = False
        self.trade_log = []
        self.portfolio_value_history = []

        obs = self._get_multi_observation()
        return obs, {"episode_symbols": self.episode_symbols}

    def _get_multi_observation(self) -> np.ndarray:
        """每步打亂 m 支標的順序 → obs shape (M, T, F)。"""
        shuffled_idx = list(range(self.m_target))
        random.shuffle(shuffled_idx)
        self.current_order = [self.episode_symbols[i] for i in shuffled_idx]

        step = self.current_step
        t = self.slide_window
        obs = self._npy_array[
            [self.episode_indices[i] for i in shuffled_idx],
            max(0, step - t):step,
            :,
        ]
        return obs.astype(np.float32)

    # ── step ─────────────────────────────────────────────────────────────────

    def step(self, action) -> Tuple[np.ndarray, float, bool, bool, dict]:
        if self.done:
            return self._get_multi_observation(), 0.0, True, False, {}

        target_idx, action_idx, leverage_idx = self._parse_action(action)
        current_symbol = self.current_order[target_idx]

        if self.prev_symbol is not None:
            prev_idx_in_current = self.current_order.index(self.prev_symbol)
            same_target = (target_idx == prev_idx_in_current)
        else:
            same_target = False

        curr_sym_idx = self.symbol_to_idx[current_symbol]
        current_price = float(self._npy_array[curr_sym_idx, self.current_step, -1])

        trade_success, trade_amount, actual_action_type = self._execute_multi_action(
            action_idx=action_idx,
            current_symbol=current_symbol,
            current_price=current_price,
            same_target=same_target,
            leverage_idx=leverage_idx,
        )

        self.prev_symbol = current_symbol
        obs = self._get_multi_observation()

        multi_acc = self.broker_module.account_state(current_price)
        portfolio_value = multi_acc['portfolio_value']
        self.portfolio_value_history.append(portfolio_value)

        account_info = {
            'cash': multi_acc['cash'],
            'total_pnl': multi_acc['total_pnl'],
            'portfolio_history': self.portfolio_value_history,
            'current_dt': self.datetime.iloc[self.current_step],
        }
        reward, expert_rewards = self.expert_feedback_module.calculate_reward(
            current_state=None,
            action=action_idx,
            account_info=account_info,
        )

        episode_terminated = multi_acc['is_bankrupt'] or multi_acc['is_unable_to_trade']
        if episode_terminated:
            proportional_loss = (portfolio_value - self.account.initial_cash) / self.account.initial_cash
            bankruptcy_penalty_value = self.hp.feedback.bankruptcy_penalty + proportional_loss
            reward += bankruptcy_penalty_value
            expert_rewards['bankruptcy_penalty'] = float(bankruptcy_penalty_value)

        next_step = self.current_step + 1
        terminated = episode_terminated
        truncated = next_step >= self._npy_array.shape[1]
        self.done = terminated or truncated

        step_data = {
            "step": self.current_step,
            "Date": self.current_step,
            "predict_action": action_idx,
            "reward": reward,
            "action_type": actual_action_type,
            "trade_success": trade_success,
            "trade_amount": trade_amount,
            "current_cash": multi_acc['cash'],
            "current_position": multi_acc['position'],
            "current_price": current_price,
            # Multi env 暫不支援 isolated 強平 / funding fee
            "liquidation_triggered": False,
            "funding_fee": 0.0,
        }
        log_row = {k: step_data[k] for k in _LOG_KEYS}
        if getattr(self.hp.feedback, 'save_expert_rewards_csv', False) and expert_rewards:
            log_row.update(expert_rewards)
        self.trade_log.append(log_row)

        self.current_step = next_step

        info = {
            "current_step": self.current_step,
            "current_symbol": current_symbol,
            "same_target": same_target,
            "trade_success": trade_success,
            "total_assets": portfolio_value,
            "expert_rewards": expert_rewards,
        }

        if self.done:
            info["final_portfolio_value_history"] = self.portfolio_value_history
            info["final_trade_log"] = self.trade_log

        return obs, reward, terminated, truncated, info

    # ── action 解析 ───────────────────────────────────────────────────────────

    def _parse_action(self, action) -> Tuple[int, int, int]:
        """解析 multi 系列 action array → (target_idx, action_idx, leverage_idx)。"""
        mode = self.env_mode
        action = np.atleast_1d(action)
        target_idx = int(action[0])
        action_idx = self.hold
        leverage_idx = 0
        if mode == 'multi_longShort':
            action_idx = int(action[1])
        elif mode == 'multi_long_leverage':
            leverage_idx = int(action[1])
        elif mode == 'multi_longShort_leverage':
            action_idx = int(action[1])
            leverage_idx = int(action[2])
        return target_idx, action_idx, leverage_idx

    def _execute_multi_action(
        self, action_idx: int, current_symbol: str, current_price: float,
        same_target: bool, leverage_idx: int
    ) -> Tuple[bool, float, int]:
        """根據 env_mode 執行多標的物交易邏輯。"""
        if 'leverage' in self.env_mode:
            self.account.leverage = float(self.leverage_levels[leverage_idx])

        broker = self.broker_module
        is_long_short = 'longShort' in self.env_mode

        if not is_long_short:
            if same_target:
                return True, 0.0, self.hold
            if self.account.position != 0:
                broker._close(True, current_price)
            return broker._open(True, current_price)

        if action_idx == self.hold:
            return True, 0.0, self.hold
        if not same_target and self.account.position != 0:
            broker._close(self.account.position > 0, current_price)
        if action_idx == self.buy:
            return broker._open(True, current_price)
        return broker._open(False, current_price)

    # ── action masks（multi 系列）────────────────────────────────────────────

    def action_masks(self) -> List[bool]:
        mode = self.env_mode
        m = self.m_target
        pos = self.account.position

        if mode in ('multi_long', 'multi_long_leverage'):
            return [True] * int(np.prod(self.action_space.nvec))

        mask = [True] * m

        if self.prev_symbol is not None and self.current_order:
            try:
                prev_idx = self.current_order.index(self.prev_symbol)
            except ValueError:
                prev_idx = -1
        else:
            prev_idx = -1

        if prev_idx == -1:
            action_mask = [True, True, True]
        else:
            if pos > 0:
                action_mask = [True, False, True]
            elif pos < 0:
                action_mask = [False, True, True]
            else:
                action_mask = [True, True, False]
        mask.extend(action_mask)

        if mode == 'multi_longShort_leverage':
            mask.extend([True] * len(self.leverage_levels))

        return mask
