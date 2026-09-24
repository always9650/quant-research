"""base_trading_env.py

BaseTradingEnv — 共用基礎邏輯：obs_buffer 優化、reset skeleton、action mask、save_result。

子類別：
  SingleTargetEnv  — single_long / single_longShort / *_leverage（single_target_env.py）
  MultiTargetEnv   — multi_long / multi_longShort / *_leverage（multi_target_env.py）
"""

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
    "liquidation_triggered", "funding_fee",
)

# action_type 值：0/1/2 由子類別 buy/sell/hold 設定；3 為強平事件標記
LIQUIDATION_ACTION_TYPE = 3


# ══════════════════════════════════════════════════════════════════════════════
# BaseTradingEnv
# ══════════════════════════════════════════════════════════════════════════════

class BaseTradingEnv(gym.Env):
    """共用邏輯：_select_data, obs_buffer 優化, save_result, reset skeleton。"""

    _PRICE_COLS = ['Date', 'Open', 'High', 'Low', 'Close', 'Volume']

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

        self.env_mode: str = getattr(hp.network, 'env_mode', 'single_long') if hasattr(hp, 'network') else 'single_long'
        # reward_dist v2：target-state 動作語義 flag（預設 False = 事件式 sell/buy/hold）
        self.target_state: bool = getattr(hp.network, 'target_state_actions', False) if hasattr(hp, 'network') else False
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
        # Trial 008: obs 額外加入 [position_flag, unrealized_pnl_pct] 兩維（解決 level reward 非馬可夫問題）
        self._POSITION_STATE_DIMS = 2
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf,
            shape=(slide_window, total_feature_dim + self._POSITION_STATE_DIMS),
            dtype=np.float32,
        )

        # 持倉進場時的 portfolio value（用於計算 unrealized_pnl_pct）
        self._position_entry_pv: Optional[float] = None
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
        if self.drop_column:
            cols = [c for c in self.drop_column if c in df.columns]
            df = df.drop(columns=cols)
        return df

    def _build_feature_array(self, df: pd.DataFrame) -> np.ndarray:
        """DataFrame → numpy feature array（排除 OHLCV/Date 及 drop_column）。"""
        price_cols = [c for c in self._PRICE_COLS if c in df.columns]
        df = df.drop(columns=price_cols)
        df = self._apply_drop_columns(df)
        return df.to_numpy(dtype=np.float32)

    def _initialize_obs_buffer(self):
        """reset() 時預分配 obs_buffer 並填充前 slide_window 步。
        Trial 008: 額外保留 _POSITION_STATE_DIMS 維給 [position_flag, unrealized_pnl_pct]。
        warmup 期間（reset 後尚無持倉）position 維度全為 0。
        """
        feature_dim = self._data_array.shape[1]
        if feature_dim != self.total_feature_dim:
            raise ValueError(
                f"_data_array width ({feature_dim}) != total_feature_dim ({self.total_feature_dim}). "
                f"A raw column (e.g. Volume) may not have been stripped by _build_feature_array. "
                f"Check _PRICE_COLS and the processor's keep list."
            )
        total_dim = feature_dim + self._POSITION_STATE_DIMS
        self._obs_buffer = np.zeros((self.slide_window, total_dim), dtype=np.float32)
        for i in range(min(self.slide_window, len(self._data_array))):
            self._obs_buffer[i, :feature_dim] = self._data_array[i]
        # position 維度（最後 _POSITION_STATE_DIMS 欄）保持 0（warmup 期無持倉）

    def _fill_obs_buffer_from(self, t0: int):
        """obs buffer 改填 [t0 − slide_window, t0)（random_episode_start 用）。"""
        feature_dim = self._data_array.shape[1]
        self._obs_buffer[:] = 0.0
        self._obs_buffer[:, :feature_dim] = self._data_array[t0 - self.slide_window:t0]

    def _build_position_state(self) -> np.ndarray:
        """產生當前 [position_flag, unrealized_pnl_pct] 兩維 portfolio state。"""
        pos = self.account.position
        flag = float(np.sign(pos)) if pos != 0 else 0.0
        if (self._position_entry_pv is not None and self._position_entry_pv > 0
                and self.portfolio_value_history):
            curr_pv = self.portfolio_value_history[-1]
            pnl_pct = (curr_pv - self._position_entry_pv) / self._position_entry_pv
        else:
            pnl_pct = 0.0
        return np.array([flag, pnl_pct], dtype=np.float32)

    def _get_observation(self) -> np.ndarray:
        """inplace roll + 加入當前步的特徵（比 deque+list+array 快 ~10×）。
        Trial 008: 最後 _POSITION_STATE_DIMS 維填入即時 portfolio state。
        """
        if self._data_array is not None and self.current_step < len(self._data_array):
            feature_dim = self._data_array.shape[1]
            self._obs_buffer[:-1] = self._obs_buffer[1:]
            self._obs_buffer[-1, :feature_dim] = self._data_array[self.current_step]
            if self._POSITION_STATE_DIMS > 0:
                self._obs_buffer[-1, feature_dim:] = self._build_position_state()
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

        if isinstance(self.current_data.index, pd.DatetimeIndex):
            self.datetime = self.current_data.index
        elif 'Date' in self.current_data.columns:
            self.datetime = self.current_data['Date']
        else:
            raise ValueError("數據中必須包含 DatetimeIndex 或 'Date' 欄。")
        self.broker_module.set_datetime_series(self.datetime)

        self._data_array = self._build_feature_array(self.current_data)
        self._initialize_obs_buffer()
        self.current_step = self.slide_window
        # well_bcretest1 P2（flag-gated，預設 False = 逐 bit 不變）：train 模式下 episode
        # 起點 t0 ~ U[slide_window, N − max(min_episode_len, 1)]，obs buffer 以
        # [t0 − slide_window, t0) 填充；修 L-S6B-03「固定起點 → 起點記憶」的儀器缺口。
        self._episode_start = self.slide_window
        # 診斷用顯式起點：reset(options={"episode_start": t0})（任何 mode；不傳 = 既有行為）
        if options and options.get("episode_start") is not None:
            t0 = int(options["episode_start"])
            if not (self.slide_window <= t0 < len(self._data_array)):
                raise ValueError(f"episode_start {t0} 超出 [{self.slide_window}, {len(self._data_array)})")
            self._fill_obs_buffer_from(t0)
            self.current_step = t0
            self._episode_start = t0
        elif self.mode == "train" and getattr(self.hp.run, "random_episode_start", False):
            n = len(self._data_array)
            min_len = max(int(getattr(self.hp.run, "min_episode_len", 0) or 0), 1)
            hi = n - min_len
            # 靜默退回固定起點正是 L-S6B-03 要修掉的那個狀態：訓練照跑、報告照寫
            # 「已開隨機起點」，整輪讀數失效而無人察覺，故 fail-fast 而非降級。
            if hi <= self.slide_window:
                raise ValueError(
                    f"random_episode_start=True 但起點區間為空：資料長度 n={n}、"
                    f"slide_window={self.slide_window}、min_episode_len={min_len} → "
                    f"上界 hi={hi} <= slide_window。請把 min_episode_len 調到 "
                    f"< n − slide_window（={n - self.slide_window}），或加長 train 段。"
                )
            t0 = int(self.np_random.integers(self.slide_window, hi + 1))
            self._fill_obs_buffer_from(t0)
            self.current_step = t0
            self._episode_start = t0

        self.account.reset()
        self.expert_feedback_module.reset()
        self.done = False
        self.trade_log = []
        self.portfolio_value_history = []
        self._position_entry_pv = None  # Trial 008: 重置進場 PV 追蹤

        obs = self._obs_buffer.copy()
        return obs, {"active_data_symbol": symbol}

    def step(self, action) -> Tuple[np.ndarray, float, bool, bool, dict]:
        raise NotImplementedError

    def _parse_action(self, action) -> Tuple[int, int]:
        """從 MultiDiscrete action array 解析 (action_idx, leverage_idx)。子類別實作。"""
        raise NotImplementedError

    # ── Action mask ───────────────────────────────────────────────────────────

    def _get_mask_datetime(self):
        if self.datetime is None:
            return None
        try:
            return self.datetime.iloc[self.current_step]
        except (IndexError, KeyError):
            return None

    def get_valid_actions(self) -> List[int]:
        if self.target_state:
            return self._get_valid_targets()
        pos = self.account.position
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

    def _get_valid_targets(self) -> List[int]:
        """target-state 語義的合法 target 列表（{0:SHORT, 1:FLAT, 2:LONG}）。

        倉位類 mask 消失（重複選同 target = 合法零成本 hold）；僅剩結算窗規則
        （ActionMasks.get_forbidden_targets）與 trading_direction 的 SHORT 永久 mask。
        """
        from modules.action_masks import TARGET_SHORT, TARGET_FLAT, TARGET_LONG
        if self.trading_direction == "long_short":
            valid = [TARGET_SHORT, TARGET_FLAT, TARGET_LONG]
        else:
            valid = [TARGET_FLAT, TARGET_LONG]

        if self._action_masks is not None:
            current_dt = self._get_mask_datetime()
            entry_dt = getattr(self.broker_module, '_entry_datetime', None)
            if current_dt is not None:
                forbidden = self._action_masks.get_forbidden_targets(
                    current_dt=current_dt,
                    entry_dt=entry_dt,
                    position=self.account.position,
                )
                valid = [t for t in valid if t not in forbidden]

        return valid or [TARGET_FLAT]

    def action_masks(self) -> List[bool]:
        valid = self.get_valid_actions()
        return self._build_flat_mask(valid)

    def _build_flat_mask(self, valid_actions: List[int]) -> List[bool]:
        """MultiDiscrete 的 flat mask 建構。子類別可覆寫。"""
        mask = [False, False, False]  # [sell, buy, hold]
        for a in valid_actions:
            if 0 <= a < 3:
                mask[a] = True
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
        # expert_rewards 分量欄位於空 dict 步驟缺值 → 補 0.0（與 reward 語意一致）
        extra_cols = [c for c in trade_df.columns if c not in _LOG_KEYS]
        if extra_cols:
            trade_df[extra_cols] = trade_df[extra_cols].fillna(0.0)
        start = getattr(self, "_episode_start", self.slide_window)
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
