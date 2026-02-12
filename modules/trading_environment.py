import numpy as np
import pandas as pd
import collections
from typing import Dict, Any, Optional, List

import gymnasium as gym
from gymnasium import spaces

class TradingEnvironment(gym.Env):
    Date, Open, Higt, Low, Close, other = range(6)
    def __init__(self,
                 account_module: Any,     
                 broker_module: Any,      
                 trading_rules_module: Any, 
                 expert_feedback_module: Any,
                 total_feature_dim: int, # 從外部傳入 total_feature_dim
                 buy: int,
                 sell: int,
                 hold: int,
                 hp,
                 initial_balance: float = 100000,
                 slide_window: int = 1, 
                 mode: str = "train",
                 datas: Optional[Dict[str, pd.DataFrame]] = None,
                 data_processor: Any = None,
                 data_augmentation: Any = None,
                 recoder: Any = None,
                 drop_column: Optional[List[str]] = None,
                 render_mode: Optional[str] = None):
        """
        初始化交易環境。

        Args:
            account_module (Any): account.py 模組的實例，用於帳戶管理。
            broker_module (Any): broker.py 模組的實例，用於交易執行。
            trading_rules_module (Any): trading_rules.py 模組的實例，用於交易規則檢查。
            expert_feedback_module (Any): expert_feedback.py 模組的實例，用於計算專家獎勵。
            total_feature_dim (int): 特徵總維度。
            buy (int): 買入動作的整數表示。
            sell (int): 賣出動作的整數表示。
            hold (int): 持有動作的整數表示。
            hp (Any): 超參數對象。
            initial_balance (float): 初始帳戶餘額。
            enable_hour_minute_features (bool): 是否包含時/分特徵。
            enable_second_feature (bool): 是否包含秒特徵。
            slide_window (int): 滑動窗口大小。
            mode (str): 環境模式 ("train", "valid" 或 "evaluate")。
            datas (Optional[Dict[str, pd.DataFrame]]): 包含多個數據集的字典。
            data_processor (Any): DataProcessor 實例。
            data_augmentation (Any): DataAugmentation 實例。
            drop_column (Optional[List[str]]): 要移除的特徵欄位列表。
            render_mode (Optional[str]): 渲染模式。
        """
        super().__init__()
        self.render_mode = render_mode
        self.account_module = account_module
        self.broker_module = broker_module
        self.trading_rules_module = trading_rules_module
        self.expert_feedback_module = expert_feedback_module
        self.total_feature_dim = total_feature_dim 
        self.slide_window = slide_window 
        
        # 定義 observation_space
        # 觀測空間是一個 Box，形狀為 (slide_window, total_feature_dim)，數據類型為 float32
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, 
                                            shape=(self.slide_window, self.total_feature_dim), 
                                            dtype=np.float32)
        
        # 定義 action_space
        # 動作空間是一個 Discrete，大小為 3 (買入、賣出、持有)
        self.action_space = spaces.Discrete(3) # 假設動作為 0, 1, 2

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

        self.datas: Optional[Dict[str, pd.DataFrame]] = None
        self.current_data: Optional[pd.DataFrame] = None
        self.datetime: Optional[pd.Series] = None # 新增 datetime 屬性
        self._active_key: Optional[str] = None # 用於評估時指定數據

        self.current_step = 0
        self.state = None
        self.done = False
        self._state_cache: collections.deque = collections.deque(maxlen=self.slide_window) 
        self.trade_log: List[Dict[str, Any]] = [] # 新增交易日誌
        self.portfolio_value_history: List[float] = [] # 新增投資組合價值歷史
        self._processed_data_cache: Dict[str, pd.DataFrame] = {} # 用於緩存已處理的數據

        if datas is not None:
            self.set_datas(datas)

    def set_datas(self, datas: Dict[str, pd.DataFrame]):
        """
        設置環境的數據字典。

        Args:
            datas (Dict[str, pd.DataFrame]): 包含多個數據集的字典。
        """
        if not datas:
            raise ValueError("數據字典不能為空。")
        self.datas = {k: v.copy() for k, v in datas.items()}
    
    def set_active_data(self, symbol: str):
        """
        在 reset 前指定下一個要使用的數據鍵。
        """
        if self.datas is None or symbol not in self.datas:
            raise ValueError(f"指定的鍵 '{symbol}' 不在數據字典中。")
        self._active_key = symbol

    def _select_data(self, ) -> pd.DataFrame:
        """
        根據 mode 選擇並處理數據。
        """
        # 選擇數據集
        if self._active_key:
            symbol = self._active_key
            # self._active_key = None 
        else:
            symbol = self.np_random.choice(list(self.datas.keys()))

        # 如果在訓練模式下啟用數據增強，則每次都重新增強和處理數據
        if self.mode == "train" and self.hp.enable_data_augmentation:
            df = self.data_augmentation.augment_data(self.datas[symbol])
            df = self.data_processor.process(df)
        elif not self.hp.enable_data_process:
            df = self.datas[symbol]
            df.reset_index(drop=True, inplace=True)
        else:
            # 對於評估模式，或訓練模式下未啟用數據增強的情況，
            # 處理一次數據並快取結果以節省時間。
            if symbol in self._processed_data_cache:
                df = self._processed_data_cache[symbol]
            else:
                df = self.data_processor.process(self.datas[symbol])
                self._processed_data_cache[symbol] = df
        
        # 移除指定的特徵欄位
        if self.drop_column:
            # 確保要移除的欄位存在於 DataFrame 中
            cols_to_drop = [col for col in self.drop_column if col in df.columns]
            df = df.drop(columns=cols_to_drop)
            
        return df, symbol

    def _initialize_state_cache(self):
        """
        用真實數據初始化 _state_cache，填滿滑動窗口。
        """
        self._state_cache.clear()
        for i in range(self.slide_window):
            observation = self._get_observation_at_step(i)
            self._state_cache.append(observation)

    def reset(self, seed: Optional[int] = None, options: Optional[dict] = None) -> tuple[np.ndarray, dict]:
        """
        重置交易環境到初始狀態。
        會從數據字典中選擇一個數據集來開始新的 episode。
        """
        super().reset(seed=seed)

        if self.datas is None or not self.datas:
            raise ValueError("數據字典未設置或為空，無法重置環境。")
        
        self.current_data, symbol = self._select_data()

        if len(self.current_data) < self.slide_window:
            raise ValueError(f"數據長度 ({len(self.current_data)}) 小於滑動窗口 ({self.slide_window})。")
        
        # 更新 datetime 序列
        if isinstance(self.current_data.index, pd.DatetimeIndex):
            self.datetime = self.current_data.index
        elif 'Date' in self.current_data.columns and pd.api.types.is_datetime64_any_dtype(self.current_data['Date']):
            self.datetime = self.current_data['Date']
        else:
            raise ValueError("數據中必須包含 DatetimeIndex 或 'date' 列為 datetime 類型。")
        self.broker_module.set_datetime_series(self.datetime)

        # 重置環境狀態
        self.account_module.reset()
        self.done = False
        self.trade_log = []
        self.portfolio_value_history = []

        # 用初始數據填充 state_cache 並設置起始點
        self._initialize_state_cache()
        self.current_step = self.slide_window
        
        observation = np.array(list(self._state_cache), dtype=np.float32)
        info = {"active_data_symbol": symbol}

        return observation, info

    def _get_observation_at_step(self, step_idx: int) -> np.ndarray:
        """
        為指定的時間步生成觀測向量，不修改狀態。
        數據已經在 DataProcessor 中處理完畢。
        """
        # 獲取該時間步的所有數據
        features = self.current_data.iloc[step_idx]
        
        # 移除基礎價格欄位和日期欄位，剩下的就是特徵
        cols_to_drop = ['Date', 'Open', 'High', 'Low', 'Close']
        
        # 確保只 drop 存在的欄位
        features = features.drop(labels=[col for col in cols_to_drop if col in features.index])
        
        return features.values.astype(np.float32)

    def _get_observation(self) -> np.ndarray:
        """
        根據當前時間步生成並更新滑動窗口狀態。

        Returns:
            np.ndarray: 當前環境狀態 (滑動窗口)。
        """
        if self.current_data is None or self.current_data.empty:
            raise ValueError("current_data 為空，請檢查 reset() 是否正確執行。")

        # 如果數據已經用完，保持緩存中的最後狀態
        if self.current_step < len(self.current_data):
            # 獲取當前時間步的觀測
            current_step_observation = self._get_observation_at_step(self.current_step)
            # 將當前觀測添加到滑動窗口緩存中
            self._state_cache.append(current_step_observation)

        # 返回滑動窗口中的所有觀測，形成 (slide_window, total_features) 的 shape
        return np.array(list(self._state_cache), dtype=np.float32)

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        """
        執行一個時間步的交易動作。

        Args:
            action (int): 代理 (Agent) 選擇的動作。

        Returns:
            tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
                - np.ndarray: 新的環境狀態。
                - float: 獎勵。
                - bool: terminated (是否達到終端狀態)。
                - bool: truncated (是否因時間限制或數據用盡而截斷)。
                - Dict[str, Any]: 額外信息。
        """
        # 檢查環境是否已經終止或截斷（即 self.done 為 True）
        if self.done:
            # 如果環境已經結束，則不執行任何操作，直接返回當前狀態和結束標誌
            observation = self._get_observation()
            reward = 0.0
            # 保留之前的 terminated 和 truncated 狀態
            terminated = self.account_module.is_bankrupt(self.current_data.iloc[self.current_step-1]['Close'] if self.current_step > 0 else 0) if self.current_data is not None else False
            truncated = self.current_step >= len(self.current_data) if self.current_data is not None else False
            info = {"message": "Environment already terminated, call reset() to restart."}
            return observation, reward, terminated, truncated, info

        if self.current_data is None or self.current_data.empty:
            raise ValueError("數據為空，請檢查 reset() 是否正確執行。")

        # Get current state as pd.Series
        current_state_series = self.current_data.iloc[self.current_step]

        # Get previous states as pd.Series if available
        previous_state_series = None
        if self.current_step > 0:
            previous_state_series = self.current_data.iloc[self.current_step - 1]

        previous_previous_state_series = None
        if self.current_step > 1:
            previous_previous_state_series = self.current_data.iloc[self.current_step - 2]

        # 獲取執行交易前的 realized_pnl 和倉位
        previous_realized_pnl = self.account_module.realized_pnl
        previous_position = self.account_module.current_position

        # 執行交易
        trade_success, trade_amount, action_type = self.broker_module.execute_trade(
            action_idx=action,
            current_price=current_state_series['Close'], # Use 'Close' from current_state_series
            current_step = self.current_step
        )
        # Get current account state for total_pnl
        current_account_state = self.account_module.get_current_account_state(current_state_series['Close'])
        current_position = self.account_module.current_position

        # 計算單步已實現盈虧 (Step Realized PnL)
        current_realized_pnl = self.account_module.realized_pnl
        step_realized_pnl = current_realized_pnl - previous_realized_pnl
        
        # 檢查是否完成一筆完整交易
        is_complete_trade = self._is_complete_trade(previous_position, current_position)
        
        # 標準化單步已實現盈虧 (per-unit PnL)
        per_unit_pnl = 0.0
        if is_complete_trade:
            per_unit_pnl = step_realized_pnl / abs(previous_position)
    
        # 獲取總 PnL
        current_total_pnl = current_account_state['total_pnl']

        # 計算 pnl 分母
        pnl_denominator = 1.0  # 預設為 1.0 以防止除以零
        if self.hp.trade_profit_factor_method == 'open_price':
            pnl_denominator = current_state_series['Open'] * 0.20
        elif self.hp.trade_profit_factor_method == 'volatility':
            window = self.hp.profit_factor_volatility_window
            start_idx = max(0, self.current_step - window)
            if start_idx < self.current_step:
                volatility_data = self.current_data.iloc[start_idx:self.current_step]
                price_diff = volatility_data['High'] - volatility_data['Low']
                if not price_diff.empty:
                    pnl_denominator = price_diff.max()
        
        # 避免分母為零
        if pnl_denominator == 0:
            pnl_denominator = 1.0

        # Construct account_info dictionary
        account_info_dict = {
            'cash': self.account_module.current_cash,
            'initial_balance': self.account_module.initial_cash,
            'total_pnl': current_total_pnl, 
            'per_unit_pnl': per_unit_pnl, 
            'is_complete_trade': is_complete_trade,
            'pnl_denominator': pnl_denominator
        }
        reward = 0.0 # 初始化獎勵
        expert_rewards = {} # 初始化專家獎勵字典

        if trade_success:
            # 計算獎勵
            reward, expert_rewards = self.expert_feedback_module.calculate_reward(
                current_state=current_state_series,
                action=action,
                account_info=account_info_dict,
                previous_state=previous_state_series,
                previous_previous_state=previous_previous_state_series
            )
        # 由於已經實施了動作遮罩，理論上 trade_success 不會為 False。
        # 為安全起見，保留 else 區塊但將懲罰設為 0 或一個較小的值，
        # 以便在發生意外錯誤時不會對模型產生劇烈影響。
        else:
            reward = 0.0 # 交易失敗，不給予懲罰
            # 交易失敗不更新帳戶狀態，因為沒有實際交易發生

        # 推進時間步
        self.current_step += 1

        # 判斷 terminated 和 truncated
        terminated = self.account_module.is_bankrupt(current_state_series['Close'])
        truncated = self.current_step >= len(self.current_data)
        
        # 更新 self.done (如果仍有內部邏輯依賴它)
        self.done = terminated or truncated

        # 生成新的狀態
        new_state = self._get_observation()

        info = {
            "current_step": self.current_step,
            "date": current_state_series['Date'],
            "current_cash": current_account_state['cash'], 
            "total_pnl": current_account_state['total_pnl'], 
            "position": current_account_state['position'], 
            "trade_success": trade_success,
            "trade_amount": trade_amount,
            "action_type": action_type,
            "total_assets": self.account_module.calculate_portfolio_value(current_state_series['Close']),
            "valid_actions": self.get_valid_actions(),
            "expert_rewards": expert_rewards
        }

        step_trade_log = {
            "step": self.current_step,
            "Date": current_state_series['Date'],
            "predict_action": action,
            "reward": reward, 
            "action_type": action_type,
            "trade_success": trade_success,
            "trade_amount": trade_amount,
            "current_cash": current_account_state['cash'],
            "current_position": current_account_state['position'],
            "current_price": current_state_series['Close']
        }
        if self.hp.enable_log_expert_rewards:
            step_trade_log.update({**expert_rewards})

        # 記錄交易日誌
        self.trade_log.append(step_trade_log)
        
        # 記錄投資組合價值歷史
        self.portfolio_value_history.append(info["total_assets"])

        # 當 episode 結束時，將最終日誌添加到 info 字典中
        if terminated or truncated:
            if self.hp.mode == 'evaluate':
                self.save_result()
            
            info["final_trade_log"] = self.trade_log
            info["final_portfolio_value_history"] = self.portfolio_value_history
            info["final_dates"] = self.datetime

        return new_state, reward, terminated, truncated, info

    def _is_complete_trade(self, previous_position: float, current_position: float) -> bool:
        """
        判斷是否完成一筆完整交易 (倉位從非零回到零)。

        Args:
            previous_position (float): 交易前的倉位。
            current_position (float): 交易後的倉位。

        Returns:
            int: 如果完成了一筆完整交易，返回 True，否則返回 False。
        """
        if previous_position != 0 and current_position == 0:
            return True
        return False

    def get_valid_actions(self) -> List[int]:
        """
        根據當前帳戶狀態和交易類型返回一個包含合法動作的列表。
        動作: 0 (持有), 1 (買入), 2 (賣出)
        """
        valid_actions = [self.hold]  # "持有" 動作始終是合法的

        # 根據 complete_trade_type 決定合法動作
        if self.hp.complete_trade_type == "buy_then_sell":
            # 只能進行多頭交易 (先買後賣)
            if self.account_module.current_position == 0:
                # 沒有持倉，可以買入
                valid_actions.append(self.buy)
            elif self.account_module.current_position > 0:
                # 持有多頭倉位，可以賣出
                valid_actions.append(self.sell)
        
        elif self.hp.complete_trade_type == "buy_sell_or_sell_buy":
            # 可以進行多頭或空頭交易
            if self.account_module.current_position == 0:
                # 沒有持倉，可以買入 (開多) 或賣出 (開空)
                valid_actions.append(self.buy)
                valid_actions.append(self.sell)
            elif self.account_module.current_position > 0:
                # 持有多頭倉位，可以賣出 (平多)
                valid_actions.append(self.sell)
            elif self.account_module.current_position < 0:
                # 持有空頭倉位，可以買入 (平空)
                valid_actions.append(self.buy)

        return list(set(valid_actions))

    def action_masks(self) -> List[bool]:
        """
        返回一個布林列表，表示每個動作是否合法。
        用於 sb3-contrib 的 ActionMasker 包裝器。
        """
        valid_actions = self.get_valid_actions()
        mask = [False] * self.action_space.n  # 預設所有動作不合法
        for action in valid_actions:
            mask[action] = True
        return mask

    def get_datetime_series(self) -> pd.Series:
        """
        返回環境的 datetime 序列。
        用於更新 broker_module 的 datetime_series。
        """
        if self.datetime is None:
            raise ValueError("datetime 屬性為空，請先調用 reset() 方法來初始化數據。")
        return self.datetime

    def save_result(self):
        trade_df = pd.DataFrame(self.trade_log)
        
        # Correctly slice the datetime series to match the length of portfolio_value_history
        # The history starts from self.slide_window, so the dates should too.
        start_index = self.slide_window
        end_index = self.slide_window + len(self.portfolio_value_history)
        dates_for_portfolio = self.datetime[start_index:end_index]

        portfolio_df = pd.DataFrame({
            'Date': dates_for_portfolio,
            'Portfolio_Value': self.portfolio_value_history
        })

        if 'Date' in trade_df.columns:
            trade_df['Date'] = pd.to_datetime(trade_df['Date'])
            portfolio_df['Date'] = pd.to_datetime(portfolio_df['Date'])
            merged_df = pd.merge(portfolio_df, trade_df, on='Date', how='left')
        
        symbol_name = self._active_key
        file_name_suffix = f"{symbol_name}"
        self.recoder.log_dataframe(merged_df, name=file_name_suffix)

    def render(self):
        pass

    def close(self):
        """
        關閉環境 (如果需要釋放資源)。
        """
        pass

class USDT_Env(TradingEnvironment):
    def _select_data(self, ) -> pd.DataFrame:
        """
        根據 mode 選擇並處理數據。
        """
        # 選擇數據集
        if self._active_key:
            symbol = self._active_key
            # self._active_key = None 
        else:
            symbol = self.np_random.choice(list(self.datas.keys()))
        
        df = self.datas[symbol]
        df.reset_index(drop=True, inplace=True)

        if self.mode == "valid":
            total_length = df.shape[0]
            segment_length = total_length // 12

            # 確保數據片段的長度至少是 slide_window 的大小
            if segment_length < self.slide_window:
                raise ValueError(
                    f"計算出的數據片段長度 ({segment_length}) 小於滑動窗口大小 ({self.slide_window})。"
                    "請考慮使用更長的數據集或減小滑動窗口。"
                )

            # 確保 end_point 不會超過 df 的總長度
            max_start_point = total_length - segment_length
            start_point = np.random.randint(0, max_start_point + 1)
            end_point = start_point + segment_length
            
            # 根據計算出的起點和終點來切割 DataFrame
            df = df.iloc[start_point:end_point].reset_index(drop=True)

        # 移除指定的特徵欄位
        if self.drop_column:
            # 確保要移除的欄位存在於 DataFrame 中
            cols_to_drop = [col for col in self.drop_column if col in df.columns]
            df = df.drop(columns=cols_to_drop)
            
        return df, symbol
