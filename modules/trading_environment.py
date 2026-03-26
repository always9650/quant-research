"""trading_environment.py

BaseTradingEnv   — 共用邏輯（obs_buffer 優化、reset skeleton、save_result）
SingleTargetEnv  — single_long / single_longShort / single_long_leverage / single_longShort_leverage
MultiTargetEnv   — multi_long / multi_longShort / multi_long_leverage / multi_longShort_leverage

向下相容別名：
  TradingEnvironment = SingleTargetEnv  (tw_stock, SQL)
  USDT_Env           = SingleTargetEnv  (crypto_forex, npy)
"""

import os
import random
import numpy as np
import pandas as pd
from typing import Dict, Any, Optional, List, Tuple

import gymnasium as gym
from gymnasium import spaces


# ══════════════════════════════════════════════════════════════════════════════
# BaseTradingEnv
# ══════════════════════════════════════════════════════════════════════════════

class BaseTradingEnv(gym.Env):
    """共用邏輯：_select_data, obs_buffer 優化, save_result, reset skeleton。"""

    Date, Open, High, Low, Close, other = range(6)   # 欄位索引常數（legacy）

    _PRICE_COLS = ['Date', 'Open', 'High', 'Low', 'Close']

    def __init__(
        self,
        account_module,
        broker_module,
        trading_rules_module,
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
    ):
        super().__init__()
        self.render_mode = render_mode
        self.account_module = account_module
        self.broker_module = broker_module
        self.trading_rules_module = trading_rules_module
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

    def _build_feature_array(self, df: pd.DataFrame) -> np.ndarray:
        """DataFrame → numpy feature array（排除 OHLC/Date）。"""
        cols_to_drop = [c for c in self._PRICE_COLS if c in df.columns]
        if self.drop_column:
            extra = [c for c in self.drop_column if c in df.columns]
            cols_to_drop.extend(extra)
        return df.drop(columns=cols_to_drop).to_numpy(dtype=np.float32)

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
        self.account_module.reset()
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

        prev_realized_pnl = self.account_module.realized_pnl
        prev_position = self.account_module.current_position

        # 從 action 陣列解析 action_idx
        action_idx, leverage_idx = self._parse_action(action)

        # 執行交易
        trade_success, trade_amount, action_type = self.broker_module.execute_trade(
            action_idx=action_idx,
            current_price=current_state['Close'],
            current_step=self.current_step,
        )

        current_account_state = self.account_module.get_current_account_state(current_state['Close'])
        current_position = self.account_module.current_position

        step_realized_pnl = self.account_module.realized_pnl - prev_realized_pnl
        is_complete_trade = (prev_position != 0 and current_position == 0)
        per_unit_pnl = step_realized_pnl / abs(prev_position) if is_complete_trade and prev_position != 0 else 0.0

        # pnl 分母
        pnl_denominator = self._calc_pnl_denominator(current_state)

        account_info = {
            'cash': self.account_module.current_cash,
            'initial_balance': self.account_module.initial_cash,
            'total_pnl': current_account_state['total_pnl'],
            'per_unit_pnl': per_unit_pnl,
            'is_complete_trade': is_complete_trade,
            'pnl_denominator': pnl_denominator,
            'portfolio_history': self.portfolio_value_history,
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

        self.current_step += 1
        terminated = self.account_module.is_bankrupt(current_state['Close'])
        truncated = self.current_step >= len(self.current_data)
        self.done = terminated or truncated

        new_obs = self._get_observation().copy()

        info = {
            "current_step": self.current_step,
            "date": current_state['Date'],
            "current_cash": current_account_state['cash'],
            "total_pnl": current_account_state['total_pnl'],
            "position": current_account_state['position'],
            "trade_success": trade_success,
            "trade_amount": trade_amount,
            "action_type": action_type,
            "total_assets": self.account_module.calculate_portfolio_value(current_state['Close']),
            "valid_actions": self.get_valid_actions(),
            "expert_rewards": expert_rewards,
        }

        log_entry = {
            "step": self.current_step,
            "Date": current_state['Date'],
            "predict_action": action_idx,
            "reward": reward,
            "action_type": action_type,
            "trade_success": trade_success,
            "trade_amount": trade_amount,
            "current_cash": current_account_state['cash'],
            "current_position": current_account_state['position'],
            "current_price": current_state['Close'],
        }
        if self.hp.enable_log_expert_rewards:
            log_entry.update(expert_rewards)
        self.trade_log.append(log_entry)
        self.portfolio_value_history.append(info["total_assets"])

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

    def _calc_pnl_denominator(self, current_state) -> float:
        method = getattr(self.hp, 'trade_profit_factor_method', 'open_price')
        if method == 'open_price':
            return max(current_state['Open'] * 0.20, 1.0)
        if method == 'volatility':
            window = getattr(self.hp, 'profit_factor_volatility_window', 60)
            start = max(0, self.current_step - window)
            if start < self.current_step:
                price_diff = self.current_data.iloc[start:self.current_step]['High'] - \
                             self.current_data.iloc[start:self.current_step]['Low']
                if not price_diff.empty:
                    return max(price_diff.max(), 1.0)
        return 1.0

    # ── Action mask ───────────────────────────────────────────────────────────

    def get_valid_actions(self) -> List[int]:
        pos = self.account_module.current_position
        valid = [self.hold]
        td = self.trading_direction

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

        return list(set(valid))

    def action_masks(self) -> List[bool]:
        valid = self.get_valid_actions()
        n = int(np.prod(self.action_space.nvec)) if hasattr(self.action_space, 'nvec') else self.action_space.n
        # For MultiDiscrete, build flat mask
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

        if self.drop_column:
            cols = [c for c in self.drop_column if c in df.columns]
            df = df.drop(columns=cols)
        return df, symbol

    def _select_crypto_forex(self, symbol: str) -> Tuple[pd.DataFrame, str]:
        """crypto_forex：直接讀取（事先 processing），valid 模式隨機切段。"""
        df = self.datas[symbol].copy()
        df.reset_index(drop=True, inplace=True)

        if self.mode == "valid":
            total = len(df)
            seg = total // 12
            if seg < self.slide_window:
                raise ValueError(f"數據片段長度 ({seg}) < 滑動窗口 ({self.slide_window})。")
            max_start = total - seg
            start = np.random.randint(0, max_start + 1)
            df = df.iloc[start:start + seg].reset_index(drop=True)

        if self.drop_column:
            cols = [c for c in self.drop_column if c in df.columns]
            df = df.drop(columns=cols)
        return df, symbol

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

    資料來源：
      asset_type = "tw_stock"    → Datas/tw_stocks.npy + Datas/tw_stocks_symbols.txt
      asset_type = "crypto_forex" → Datas/crypto_forex.npy + Datas/crypto_forex_symbols.txt
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        hp = self.hp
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

        # 載入 npy（一次性）
        self._load_npy_data()

        # per-episode 狀態
        self.episode_symbols: List[str] = []
        self.episode_indices: List[int] = []
        self.current_order: List[str] = []
        self.prev_symbol: Optional[str] = None

    def _load_npy_data(self):
        """__init__ 一次性載入整個 .npy，之後只做 indexing。"""
        hp = self.hp
        asset_type = getattr(hp.trade, 'asset_type', 'tw_stock') if hasattr(hp, 'trade') else 'tw_stock'
        datapath = getattr(hp.data, 'datapath', 'Datas/') if hasattr(hp, 'data') else 'Datas/'

        if asset_type == 'tw_stock':
            npy_path = os.path.join(datapath, 'tw_stocks.npy')
            sym_path = os.path.join(datapath, 'tw_stocks_symbols.txt')
        else:
            npy_path = os.path.join(datapath, 'crypto_forex.npy')
            sym_path = os.path.join(datapath, 'crypto_forex_symbols.txt')

        if not os.path.exists(npy_path):
            raise FileNotFoundError(
                f"MultiTargetEnv 需要預先處理好的 .npy 檔案，"
                f"但找不到 {npy_path}。請先執行資料前處理。"
            )
        if not os.path.exists(sym_path):
            raise FileNotFoundError(f"找不到 symbol 列表檔 {sym_path}。")

        self._npy_array = np.load(npy_path).astype(np.float32)   # (N, T, F)
        self.all_symbols = open(sym_path).read().splitlines()
        self.symbol_to_idx = {s: i for i, s in enumerate(self.all_symbols)}

        if len(self.all_symbols) < self.m_target:
            raise ValueError(
                f"npy 中只有 {len(self.all_symbols)} 支標的，"
                f"但 m_target={self.m_target}。"
            )

    # ── reset / obs ───────────────────────────────────────────────────────────

    def reset(self, seed=None, options=None):
        gym.Env.reset(self, seed=seed)

        # 隨機抽 m 支標的（此 episode 固定）
        self.episode_symbols = random.sample(self.all_symbols, self.m_target)
        self.episode_indices = [self.symbol_to_idx[s] for s in self.episode_symbols]
        self.current_order = []
        self.prev_symbol = None

        # 起始 current_step（從 slide_window 開始）
        max_len = self._npy_array.shape[1]
        self.current_step = self.slide_window

        # 重置帳戶
        self.account_module.reset()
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

        # 取得當前價格
        npy_step = self.current_step
        curr_sym_idx = self.symbol_to_idx[current_symbol]
        # npy_array shape: (N, T_total, F); 第 F-1 欄為 Close（需與資料對齊，此處取最後欄位作為 proxy）
        # 注意：實際使用時需確認 npy 資料包含 Close 欄，此處以最後特徵欄位近似
        current_price = float(self._npy_array[curr_sym_idx, npy_step, -1])

        prev_position = self.account_module.current_position
        prev_realized_pnl = self.account_module.realized_pnl

        trade_success, trade_amount, actual_action_type = self._execute_multi_action(
            action_idx=action_idx,
            current_symbol=current_symbol,
            current_price=current_price,
            same_target=same_target,
            leverage_idx=leverage_idx,
        )

        self.prev_symbol = current_symbol
        self.current_step += 1

        terminated = self.account_module.is_bankrupt(current_price)
        truncated = self.current_step >= self._npy_array.shape[1]
        self.done = terminated or truncated

        portfolio_value = self.account_module.calculate_portfolio_value(current_price)
        self.portfolio_value_history.append(portfolio_value)

        obs = self._get_multi_observation()
        info = {
            "current_step": self.current_step,
            "current_symbol": current_symbol,
            "same_target": same_target,
            "trade_success": trade_success,
            "total_assets": portfolio_value,
        }

        if self.done:
            info["final_portfolio_value_history"] = self.portfolio_value_history

        # 簡化 reward（multi env 的 reward 在 Phase 4 完善）
        reward = 0.0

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
        mode = self.env_mode
        broker = self.broker_module
        account = self.account_module

        if mode == 'multi_long':
            if same_target:
                return True, 0.0, self.hold
            # 切換標的：先平舊倉，再開新倉
            if account.current_position != 0:
                broker._execute_close_long(current_price)
            ok, amt, at = broker._execute_open_long(current_price)
            return ok, amt, at

        elif mode == 'multi_long_leverage':
            leverage = self.leverage_levels[leverage_idx]
            if same_target:
                # 調整槓桿（透過 account 直接修改，後續交易生效）
                self.account_module.leverage = float(leverage)
                return True, 0.0, self.hold
            if account.current_position != 0:
                broker._execute_close_long(current_price)
            self.account_module.leverage = float(leverage)
            ok, amt, at = broker._execute_open_long(current_price)
            return ok, amt, at

        elif mode == 'multi_longShort':
            if action_idx == self.hold:
                return True, 0.0, self.hold
            if not same_target and account.current_position != 0:
                if account.current_position > 0:
                    broker._execute_close_long(current_price)
                else:
                    broker._execute_close_short(current_price)
            if action_idx == self.buy:
                return broker._execute_open_long(current_price)
            else:
                return broker._execute_open_short(current_price)

        elif mode == 'multi_longShort_leverage':
            leverage = self.leverage_levels[leverage_idx]
            if action_idx == self.hold:
                self.account_module.leverage = float(leverage)
                return True, 0.0, self.hold
            if not same_target and account.current_position != 0:
                if account.current_position > 0:
                    broker._execute_close_long(current_price)
                else:
                    broker._execute_close_short(current_price)
            self.account_module.leverage = float(leverage)
            if action_idx == self.buy:
                return broker._execute_open_long(current_price)
            else:
                return broker._execute_open_short(current_price)

        return True, 0.0, self.hold

    # ── action masks（multi 系列）────────────────────────────────────────────

    def action_masks(self) -> List[bool]:
        mode = self.env_mode
        m = self.m_target
        pos = self.account_module.current_position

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
