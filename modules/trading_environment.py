"""trading_environment.py

BaseTradingEnv   — 共用邏輯（obs_buffer 優化、reset skeleton、save_result）
SingleTargetEnv  — single_long / single_longShort / single_long_leverage / single_longShort_leverage
MultiTargetEnv   — multi_long / multi_longShort / multi_long_leverage / multi_longShort_leverage

向下相容別名：
  TradingEnvironment = SingleTargetEnv  (tw_stock, SQL)
  USDT_Env           = SingleTargetEnv  (crypto_forex, npy)
"""

import random
import numpy as np
import pandas as pd
from typing import Dict, Any, Optional, List, Tuple

import gymnasium as gym
from gymnasium import spaces



# log 寫入 trade_log 的欄位子集（不含 expert_rewards 細項）
_LOG_KEYS = (
    "step", "Date", "predict_action", "reward",
    "action_type", "trade_success", "trade_amount",
    "current_cash", "current_position", "current_price",
)


# ══════════════════════════════════════════════════════════════════════════════
# BaseTradingEnv
# ══════════════════════════════════════════════════════════════════════════════

class BaseTradingEnv(gym.Env):
    """共用邏輯：_select_data, obs_buffer 優化, save_result, reset skeleton。"""

    _PRICE_COLS = ['Date', 'Open', 'High', 'Low', 'Close']

    def __init__(
        self,
        account,
        broker_module,
        expert_feedback_module,
        total_feature_dim: int,
        buy: int,
        sell: int,
        hold: int,
        hp,
        initial_balance: float = 100000,
        slide_window: int = 1,
        mode: str = "train",
        datas: Optional[Dict[str, pd.DataFrame]] = None,
        data_processor=None,
        data_augmentation=None,
        recoder=None,
        drop_column: Optional[List[str]] = None,
        render_mode: Optional[str] = None,
        action_masks=None,
    ):
        super().__init__()
        self.render_mode = render_mode
        self.account = account
        self.broker_module = broker_module
        self.expert_feedback_module = expert_feedback_module
        self.total_feature_dim = total_feature_dim
        self.slide_window = slide_window
        self.initial_balance = initial_balance
        self.mode = mode
        self.buy = buy
        self.sell = sell
        self.hold = hold
        self.hp = hp
        self.data_processor = data_processor
        self.data_augmentation = data_augmentation
        self.recoder = recoder
        self.drop_column = drop_column if drop_column is not None else []

        # env_mode から決まる属性
        self.env_mode: str = getattr(hp.network, 'env_mode', 'single_long') if hasattr(hp, 'network') else 'single_long'
        self.trading_direction: str = getattr(hp.trade, 'trading_direction', 'long') if hasattr(hp, 'trade') else 'long'
        self.leverage_levels: tuple = getattr(hp.trade, 'leverage_levels', (1,)) if hasattr(hp, 'trade') else (1,)
        self.m_target: int = getattr(hp.network, 'm_target', 1) if hasattr(hp, 'network') else 1

        # 運行時狀態
        self.current_data: Optional[pd.DataFrame] = None
        self.datetime: Optional[pd.Series] = None
        self._active_key: Optional[str] = None
        self.current_step = 0
        self.done = False
        self.trade_log: List[Dict[str, Any]] = []
        self.portfolio_value_history: List[float] = []
        self._processed_data_cache: Dict[str, pd.DataFrame] = {}

        # numpy 加速用（reset() 時填充）
        self._data_array: Optional[np.ndarray] = None   # (N_steps, F)
        self._obs_buffer: Optional[np.ndarray] = None   # (slide_window, F)

        # observation / action space 由子類別定義
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf,
            shape=(slide_window, total_feature_dim),
            dtype=np.float32,
        )
        # 預設 action_space（子類別會覆寫）
        self.action_space = spaces.MultiDiscrete([3])

        if datas is not None:
            self.set_datas(datas)

        self._action_masks = action_masks

    # ── 資料管理 ──────────────────────────────────────────────────────────────

    def set_datas(self, datas: Dict[str, pd.DataFrame]):
        if not datas:
            raise ValueError("數據字典不能為空。")
        self.datas = {k: v.copy() for k, v in datas.items()}

    def set_active_data(self, symbol: str):
        if not hasattr(self, 'datas') or self.datas is None or symbol not in self.datas:
            raise ValueError(f"指定的鍵 '{symbol}' 不在數據字典中。")
        self._active_key = symbol

    def _select_data(self) -> Tuple[pd.DataFrame, str]:
        """由子類別實作資料選取邏輯。"""
        raise NotImplementedError

    # ── 觀測生成（numpy buffer 優化）─────────────────────────────────────────

    def _apply_drop_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        """移除 drop_column 中存在於 df 的欄位。"""
        if self.drop_column:
            cols = [c for c in self.drop_column if c in df.columns]
            df = df.drop(columns=cols)
        return df

    def _build_feature_array(self, df: pd.DataFrame) -> np.ndarray:
        """DataFrame → numpy feature array（排除 OHLC/Date 及 drop_column）。"""
        price_cols = [c for c in self._PRICE_COLS if c in df.columns]
        df = df.drop(columns=price_cols)
        df = self._apply_drop_columns(df)
        return df.to_numpy(dtype=np.float32)

    def _initialize_obs_buffer(self):
        """reset() 時預分配 obs_buffer 並填充前 slide_window 步。"""
        feature_dim = self._data_array.shape[1]
        self._obs_buffer = np.zeros((self.slide_window, feature_dim), dtype=np.float32)
        for i in range(min(self.slide_window, len(self._data_array))):
            self._obs_buffer[i] = self._data_array[i]

    def _get_observation(self) -> np.ndarray:
        """inplace roll + 加入當前步的特徵（比 deque+list+array 快 ~10×）。"""
        if self._data_array is not None and self.current_step < len(self._data_array):
            self._obs_buffer[:-1] = self._obs_buffer[1:]
            self._obs_buffer[-1] = self._data_array[self.current_step]
        return self._obs_buffer

    # ── reset / step ──────────────────────────────────────────────────────────

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        if not hasattr(self, 'datas') or not self.datas:
            raise ValueError("數據字典未設置或為空。")

        self.current_data, symbol = self._select_data()

        if len(self.current_data) < self.slide_window:
            raise ValueError(
                f"數據長度 ({len(self.current_data)}) < 滑動窗口 ({self.slide_window})。"
            )

        # 更新 datetime 序列
        if isinstance(self.current_data.index, pd.DatetimeIndex):
            self.datetime = self.current_data.index
        elif 'Date' in self.current_data.columns:
            self.datetime = self.current_data['Date']
        else:
            raise ValueError("數據中必須包含 DatetimeIndex 或 'Date' 欄。")
        self.broker_module.set_datetime_series(self.datetime)

        # 預建 feature array（一次轉換，之後全用 np indexing）
        self._data_array = self._build_feature_array(self.current_data)
        self._initialize_obs_buffer()
        self.current_step = self.slide_window

        # 重置帳戶與日誌
        self.account.reset()
        self.expert_feedback_module.reset()
        self.done = False
        self.trade_log = []
        self.portfolio_value_history = []

        obs = self._obs_buffer.copy()
        return obs, {"active_data_symbol": symbol}

    def step(self, action) -> Tuple[np.ndarray, float, bool, bool, dict]:
        if self.done:
            obs = self._get_observation().copy()
            return obs, 0.0, True, False, {"message": "已結束，請呼叫 reset()。"}

        if self.current_data is None:
            raise ValueError("current_data 為空，請先呼叫 reset()。")

        current_state = self.current_data.iloc[self.current_step]
        prev_state = self.current_data.iloc[self.current_step - 1] if self.current_step > 0 else None
        prev_prev_state = self.current_data.iloc[self.current_step - 2] if self.current_step > 1 else None

        prev_realized_pnl = self.account.realized_pnl
        prev_position = self.account.position

        # 從 action 陣列解析 action_idx
        action_idx, leverage_idx = self._parse_action(action)
        if 'leverage' in self.env_mode:
            leverage = float(self.leverage_levels[leverage_idx])
        else:
            leverage = float(self.hp.leverage)

        # 執行交易
        trade_success, trade_amount, action_type = self.broker_module.execute(
            action_idx=action_idx,
            current_price=current_state['Close'],
            current_step=self.current_step,
            leverage=leverage,
        )

        acc = self.broker_module.account_state(current_state['Close'])
        current_position = acc['position']

        step_realized_pnl = self.account.realized_pnl - prev_realized_pnl
        is_complete_trade = (prev_position != 0 and current_position == 0)
        per_unit_pnl = step_realized_pnl / abs(prev_position) if is_complete_trade and prev_position != 0 else 0.0

        # hl_window 供 ExpertFeedback 計算 volatility method 的 pnl_denominator
        vol_window = getattr(self.hp, 'profit_factor_volatility_window', 60)
        start = max(0, self.current_step - vol_window)
        hl_window = (
            self.current_data.iloc[start:self.current_step]['High'] -
            self.current_data.iloc[start:self.current_step]['Low']
        )

        # 先 append 當前 portfolio value，讓 reward 計算看到本步驟的結果
        total_assets = acc['portfolio_value']
        self.portfolio_value_history.append(total_assets)

        account_info = {
            'cash': self.account.cash,
            'initial_balance': self.account.initial_cash,
            'total_pnl': acc['total_pnl'],
            'per_unit_pnl': per_unit_pnl,
            'is_complete_trade': is_complete_trade,
            'previous_position': prev_position,
            'current_position': current_position,
            'hl_window': hl_window,
            'portfolio_history': self.portfolio_value_history,
            'current_dt': self.datetime.iloc[self.current_step],
        }

        reward, expert_rewards = 0.0, {}
        if trade_success:
            reward, expert_rewards = self.expert_feedback_module.calculate_reward(
                current_state=current_state,
                action=action_idx,
                account_info=account_info,
                previous_state=prev_state,
                previous_previous_state=prev_prev_state,
            )
            # hold 且無倉時覆寫 reward 為 0，消除無交易期累積干擾
            # 仍呼叫 calculate_reward 以保持 drawdown 內部狀態同步
            if action_idx == self.hold and current_position == 0.0:
                reward, expert_rewards = 0.0, {}

        # ── 破產 / 無法交易 → 一次性終止懲罰 ────────────────────────────────
        episode_terminated = acc['is_bankrupt'] or acc['is_unable_to_trade']
        if episode_terminated:
            pv = acc['portfolio_value']
            proportional_loss = (pv - self.account.initial_cash) / self.account.initial_cash
            reward += self.hp.feedback.bankruptcy_penalty + proportional_loss

        if abs(reward) < 1e-10:
            reward = 0.0

        self.current_step += 1
        terminated = episode_terminated
        truncated = self.current_step >= len(self.current_data)
        self.done = terminated or truncated

        new_obs = self._get_observation().copy()

        # 統一建構 step_data；log 取 _LOG_KEYS 子集，info 取全部
        step_data = {
            "step": self.current_step,
            "Date": current_state['Date'],
            "predict_action": action_idx,
            "reward": reward,
            "action_type": action_type,
            "trade_success": trade_success,
            "trade_amount": trade_amount,
            "current_cash": acc['cash'],
            "current_position": acc['position'],
            "current_price": current_state['Close'],
            "total_pnl": acc['total_pnl'],
            "total_assets": total_assets,
        }
        self.trade_log.append({k: step_data[k] for k in _LOG_KEYS})

        info = {**step_data, "expert_rewards": expert_rewards}
        if self.mode == 'evaluate':
            info["valid_actions"] = self.get_valid_actions()

        if self.done:
            if self.hp.mode == 'evaluate':
                self.save_result()
            info["final_trade_log"] = self.trade_log
            info["final_portfolio_value_history"] = self.portfolio_value_history
            info["final_dates"] = self.datetime

        return new_obs, reward, terminated, truncated, info

    def _parse_action(self, action) -> Tuple[int, int]:
        """從 MultiDiscrete action array 解析 (action_idx, leverage_idx)。
        子類別依需求覆寫。
        """
        if hasattr(action, '__len__'):
            return int(action[0]), 0
        return int(action), 0

    # ── Action mask ───────────────────────────────────────────────────────────

    def _get_mask_datetime(self):
        """action_masks() 用：取得當前 step 的 datetime。"""
        if self.datetime is None:
            return None
        try:
            return self.datetime.iloc[self.current_step]
        except (IndexError, KeyError):
            return None

    def get_valid_actions(self) -> List[int]:
        pos = self.account.position
        valid = [self.hold]
        td = self.trading_direction

        # position-based 規則
        if td == "long":
            if pos == 0:
                valid.append(self.buy)
            elif pos > 0:
                valid.append(self.sell)
        else:  # long_short
            if pos == 0:
                valid.extend([self.buy, self.sell])
            elif pos > 0:
                valid.append(self.sell)
            elif pos < 0:
                valid.append(self.buy)

        # 時間型規則（ActionMasks）
        if self._action_masks is not None:
            current_dt = self._get_mask_datetime()
            entry_dt = getattr(self.broker_module, '_entry_datetime', None)
            if current_dt is not None:
                forbidden = self._action_masks.get_forbidden_actions(
                    current_dt=current_dt,
                    entry_dt=entry_dt,
                    position=pos,
                )
                valid = [a for a in valid if a not in forbidden]

        return list(set(valid)) or [self.hold]

    def action_masks(self) -> List[bool]:
        valid = self.get_valid_actions()
        return self._build_flat_mask(valid)

    def _build_flat_mask(self, valid_actions: List[int]) -> List[bool]:
        """MultiDiscrete 的 flat mask 建構。子類別可覆寫。"""
        mask = [False, False, False]  # [sell, buy, hold]
        for a in valid_actions:
            if 0 <= a < 3:
                mask[a] = True
        # leverage 維度全開
        if hasattr(self.action_space, 'nvec') and len(self.action_space.nvec) > 1:
            for dim_size in self.action_space.nvec[1:]:
                mask.extend([True] * int(dim_size))
        return mask

    # ── 工具 ──────────────────────────────────────────────────────────────────

    def get_datetime_series(self) -> pd.Series:
        if self.datetime is None:
            raise ValueError("請先呼叫 reset()。")
        return self.datetime

    def save_result(self):
        trade_df = pd.DataFrame(self.trade_log)
        start = self.slide_window
        end = start + len(self.portfolio_value_history)
        portfolio_df = pd.DataFrame({
            'Date': self.datetime[start:end],
            'Portfolio_Value': self.portfolio_value_history,
        })
        if 'Date' in trade_df.columns:
            trade_df['Date'] = pd.to_datetime(trade_df['Date'])
            portfolio_df['Date'] = pd.to_datetime(portfolio_df['Date'])
            merged_df = pd.merge(portfolio_df, trade_df, on='Date', how='left')
        else:
            merged_df = portfolio_df
        symbol_name = self._active_key or "result"
        self.recoder.log_dataframe(merged_df, name=symbol_name)

    def render(self):
        pass

    def close(self):
        pass


# ══════════════════════════════════════════════════════════════════════════════
# SingleTargetEnv
# ══════════════════════════════════════════════════════════════════════════════

class SingleTargetEnv(BaseTradingEnv):
    """單標的物環境，支援 single_long / single_longShort / *_leverage 模式。

    asset_type = "tw_stock"    → SQL + DataProcessor + DataAugmentation（訓練時）
    asset_type = "crypto_forex" → npy 直接讀取（事先 processing）
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        # 根據 env_mode 決定 action_space
        has_leverage = 'leverage' in self.env_mode
        if has_leverage:
            n_lev = len(self.leverage_levels)
            self.action_space = spaces.MultiDiscrete([3, n_lev])
        else:
            self.action_space = spaces.MultiDiscrete([3])

    # ── 資料選取 ──────────────────────────────────────────────────────────────

    def _select_data(self) -> Tuple[pd.DataFrame, str]:
        asset_type = getattr(self.hp.trade, 'asset_type', 'tw_stock') if hasattr(self.hp, 'trade') else 'tw_stock'

        if self._active_key:
            symbol = self._active_key
        else:
            symbol = self.np_random.choice(list(self.datas.keys()))

        if asset_type == "tw_stock":
            return self._select_tw_stock(symbol)
        else:
            return self._select_crypto_forex(symbol)

    def _select_tw_stock(self, symbol: str) -> Tuple[pd.DataFrame, str]:
        """tw_stock：訓練時增強+處理，評估時只處理（快取）。"""
        if self.mode == "train" and self.hp.enable_data_augmentation:
            df = self.data_augmentation.augment_data(self.datas[symbol])
            df = self.data_processor.process(df)
        elif not self.hp.enable_data_process:
            df = self.datas[symbol].copy()
            df.reset_index(drop=True, inplace=True)
        else:
            if symbol in self._processed_data_cache:
                df = self._processed_data_cache[symbol]
            else:
                df = self.data_processor.process(self.datas[symbol])
                self._processed_data_cache[symbol] = df

        return self._apply_drop_columns(df), symbol

    def _select_crypto_forex(self, symbol: str) -> Tuple[pd.DataFrame, str]:
        """crypto_forex：直接讀取（事先 processing），train/valid 可依 ratio 隨機切段。"""
        df = self.datas[symbol].copy()
        df.reset_index(drop=True, inplace=True)

        if self.mode == "valid":
            ratio = getattr(self.hp.data, 'valid_segment_ratio', 1/12)
        elif self.mode == "train":
            ratio = getattr(self.hp.data, 'train_segment_ratio', 1.0)
        else:
            return self._apply_drop_columns(df), symbol

        if ratio < 1.0:
            total = len(df)
            seg = int(total * ratio)
            if seg < self.slide_window:
                raise ValueError(f"數據片段長度 ({seg}) < 滑動窗口 ({self.slide_window})。")
            max_start = total - seg
            start = np.random.randint(0, max_start + 1)
            df = df.iloc[start:start + seg].reset_index(drop=True)

        return self._apply_drop_columns(df), symbol

    # ── action 解析 ──────────────────────────────────────────────────────────

    def _parse_action(self, action) -> Tuple[int, int]:
        if hasattr(action, '__len__') and len(action) >= 2:
            return int(action[0]), int(action[1])
        return int(action[0]) if hasattr(action, '__len__') else int(action), 0


# ══════════════════════════════════════════════════════════════════════════════
# MultiTargetEnv
# ══════════════════════════════════════════════════════════════════════════════

class MultiTargetEnv(BaseTradingEnv):
    """多標的物環境，支援 multi_long / multi_longShort / *_leverage 模式。

    每個 episode reset() 隨機抽 m 支標的，
    每步 _get_observation() 重新打亂順序，防止 overfitting。
    使用單一 AccountManager（一次只持有一個標的的倉位）。

    npy_array 與 symbols 由外部（make_env.py via DataLoader）傳入，
    環境內不執行任何 I/O。
    """

    def __init__(self, *args, npy_array: np.ndarray, symbols: List[str], **kwargs):
        super().__init__(*args, **kwargs)
        m = self.m_target
        n_lev = len(self.leverage_levels)
        mode = self.env_mode

        # action_space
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

        # observation_space: (M, T, F)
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

        # 隨機抽 m 支標的（此 episode 固定）
        self.episode_symbols = random.sample(self.all_symbols, self.m_target)
        self.episode_indices = [self.symbol_to_idx[s] for s in self.episode_symbols]
        self.current_order = []
        self.prev_symbol = None
        self.current_step = self.slide_window

        # 重置帳戶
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
            [self.episode_indices[i] for i in shuffled_idx],  # (M,)
            max(0, step - t):step,                             # (T,)
            :,                                                 # (F,)
        ]
        return obs.astype(np.float32)

    # ── step ─────────────────────────────────────────────────────────────────

    def step(self, action) -> Tuple[np.ndarray, float, bool, bool, dict]:
        if self.done:
            return self._get_multi_observation(), 0.0, True, False, {}

        target_idx, action_idx, leverage_idx = self._parse_multi_action(action)
        current_symbol = self.current_order[target_idx]

        # 判斷是否與上步同一標的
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
        self.current_step += 1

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

        # ── 破產 / 無法交易 → 一次性終止懲罰 ────────────────────────────────
        episode_terminated = multi_acc['is_bankrupt'] or multi_acc['is_unable_to_trade']
        if episode_terminated:
            proportional_loss = (portfolio_value - self.account.initial_cash) / self.account.initial_cash
            reward += self.hp.feedback.bankruptcy_penalty + proportional_loss

        terminated = episode_terminated
        truncated = self.current_step >= self._npy_array.shape[1]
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
        }
        self.trade_log.append({k: step_data[k] for k in _LOG_KEYS})

        obs = self._get_multi_observation()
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

    def _parse_multi_action(self, action) -> Tuple[int, int, int]:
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
            # PPO 模式：全 True（此方法不應被呼叫，但做安全返回）
            return [True] * int(np.prod(self.action_space.nvec))

        # multi_longShort / multi_longShort_leverage
        # target 維度：全 True
        mask = [True] * m

        # 判斷 same_target
        if self.prev_symbol is not None and self.current_order:
            try:
                prev_idx = self.current_order.index(self.prev_symbol)
            except ValueError:
                prev_idx = -1
        else:
            prev_idx = -1

        # action 維度：conditional mask
        # [sell=0, buy=1, hold=2]
        if prev_idx == -1:
            # episode 第一步，allow all
            action_mask = [True, True, True]
        else:
            if pos > 0:
                action_mask = [True, False, True]   # 不能再買
            elif pos < 0:
                action_mask = [False, True, True]   # 不能再賣
            else:
                action_mask = [True, True, False]   # 無倉不能 hold（切換強制執行）
        mask.extend(action_mask)

        # leverage 維度：全 True
        if mode == 'multi_longShort_leverage':
            mask.extend([True] * len(self.leverage_levels))

        return mask


# ══════════════════════════════════════════════════════════════════════════════
# 向下相容別名
# ══════════════════════════════════════════════════════════════════════════════

TradingEnvironment = SingleTargetEnv
USDT_Env = SingleTargetEnv
