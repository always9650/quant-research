import os
import json
from abc import ABC, abstractmethod
from typing import Dict, Any, Optional, List
import pandas as pd
import numpy as np
from modules.params import Hyperparameters


# ── ExpertFeedbackBase ────────────────────────────────────────────────────────

class ExpertFeedbackBase(ABC):
    @abstractmethod
    def calculate_reward(
        self,
        current_state,
        action: int,
        account_info,
        previous_state=None,
        previous_previous_state=None,
    ) -> tuple:
        """返回 (total_reward: float, detail_dict: dict)。"""
        ...

    @abstractmethod
    def reset(self):
        ...


class ExpertFeedback(ExpertFeedbackBase):
    """
    根據預設的專家策略規則計算強化學習模型的獎勵。
    這些規則基於 K 線型態學和技術分析機制。
    """
    def __init__(self, hyperparameters: Hyperparameters):
        """
        初始化 ExpertFeedback 模組。
        載入並配置專家規則。

        Args:
            hyperparameters (Hyperparameters): 包含專家規則配置的超參數實例。
        """
        self.hyperparameters = hyperparameters
        self.expert_config = {
            'reward_weights': {
                'profit_factor': self.hyperparameters.expert_reward_weight_profit_factor,
                'rsi_signal': self.hyperparameters.expert_reward_weight_rsi_signal,
                'macd_cross_signal': self.hyperparameters.expert_reward_weight_macd_cross_signal,
                'candlestick_pattern': self.hyperparameters.expert_reward_weight_candlestick_pattern,
                'hold_incentive': self.hyperparameters.expert_reward_weight_hold_incentive,
                'complete_trade': self.hyperparameters.expert_reward_weight_complete_trade
            },
            'rules': [
                {'type': 'rsi_signal', 'oversold_threshold': 30, 'overbought_threshold': 70, 'buy_reward': 0.1, 'oversold_sell_penalty': 0.05, 'sell_reward': 0.1, 'overbought_buy_penalty': 0.05},
                {'type': 'macd_cross_signal', 'buy_reward': 0.15, 'buy_cross_sell_penalty': 0.07, 'sell_reward': 0.15, 'sell_cross_buy_penalty': 0.07},
                {'type': 'trade_profit_factor', 'weight': 1.0, 'penalty_weight': 1.0},
                {'type': 'hold_incentive', 'hold_reward': 0.01, 'volatility_threshold': 0.02},
                {'type': 'candlestick_pattern', 'pattern_type': 'hammer', 'reward_on_action': 1, 'penalty_on_action': 2, 'reward_value': 0.2, 'penalty_value': 0.1},
                {'type': 'candlestick_pattern', 'pattern_type': 'bullish_engulfing', 'reward_on_action': 1, 'penalty_on_action': 2, 'reward_value': 0.3, 'penalty_value': 0.15},
                {'type': 'candlestick_pattern', 'pattern_type': 'bearish_engulfing', 'reward_on_action': 2, 'penalty_on_action': 1, 'reward_value': 0.3, 'penalty_value': 0.15},
                {'type': 'candlestick_pattern', 'pattern_type': 'doji', 'doji_reward_on_action': 0, 'doji_penalty_on_action': 1, 'doji_reward_value': 0.05, 'doji_penalty_value': 0.05},
                {'type': 'candlestick_pattern', 'pattern_type': 'morning_star', 'reward_on_action': 1, 'penalty_on_action': 2, 'reward_value': 0.4, 'penalty_value': 0.2},
                {'type': 'candlestick_pattern', 'pattern_type': 'evening_star', 'reward_on_action': 2, 'penalty_on_action': 1, 'reward_value': 0.4, 'penalty_value': 0.2},
                {'type': 'candlestick_pattern', 'pattern_type': 'inverted_hammer', 'reward_on_action': 1, 'penalty_on_action': 2, 'reward_value': 0.2, 'penalty_value': 0.1},
                {'type': 'candlestick_pattern', 'pattern_type': 'piercing_pattern', 'reward_on_action': 1, 'penalty_on_action': 2, 'reward_value': 0.3, 'penalty_value': 0.15},
                {'type': 'candlestick_pattern', 'pattern_type': 'dark_cloud_cover', 'reward_on_action': 2, 'penalty_on_action': 1, 'reward_value': 0.3, 'penalty_value': 0.15},
                {'type': 'complete_trade_incentive', 'reward': self.hyperparameters.expert_reward_complete_trade}
            ]
        }
        self._config_from_hyperparameters()
        self.reward_weights = self.expert_config['reward_weights']
        self.rules = self.expert_config['rules']
        self.consecutive_holds = 0  # 新增：追蹤連續持有次數
        self.rule_evaluators = {
            'rsi_signal': self._evaluate_rsi_signal,
            'macd_cross_signal': self._evaluate_macd_cross_signal,
            'candlestick_pattern': self._evaluate_candlestick_pattern,
            'trade_profit_factor': self._evaluate_trade_profit_factor,
            'hold_incentive': self._evaluate_hold_incentive,
            'complete_trade_incentive': self._evaluate_complete_trade_incentive
        }

    def reset(self):
        self.consecutive_holds = 0

    def _config_from_hyperparameters(self):
        
        # 從 hyperparameters 載入外部規則檔案
        if self.hyperparameters.expert_rules_json_path:
            rules_path = self.hyperparameters.expert_rules_json_path
            if os.path.exists(rules_path):
                with open(rules_path, 'r', encoding='utf-8') as f:
                    external_rules = json.load(f)
                self.expert_config['rules'] = external_rules
            else:
                print(f"警告: 找不到專家規則檔案: {rules_path}，將使用預設規則。")

    def _evaluate_rule(self, rule: Dict[str, Any], current_state: pd.Series, action: int, account_info: Dict[str, Any],
                        previous_state: Optional[pd.Series] = None, previous_previous_state: Optional[pd.Series] = None) -> float:
        rule_type = rule.get('type')

        evaluator = self.rule_evaluators.get(rule_type)
        if evaluator:
            return evaluator(rule, current_state, action, account_info, previous_state, previous_previous_state)

        return 0.0

    def _evaluate_rsi_signal(self, rule: Dict[str, Any], current_state: pd.Series, action: int, account_info: Dict[str, Any],
                              previous_state: Optional[pd.Series] = None, previous_previous_state: Optional[pd.Series] = None) -> float:
        reward = 0.0
        rsi_oversold_threshold = rule.get('oversold_threshold', 30)
        rsi_overbought_threshold = rule.get('overbought_threshold', 70)
        if 'RSI_20' in current_state: # 使用 RSI_20
            if current_state['RSI_20'] < rsi_oversold_threshold / 100 and action == 1: # RSI 超賣買入 (RSI 已標準化到 [0,1])
                reward += rule.get('buy_reward', 0.1)
            elif current_state['RSI_20'] < rsi_oversold_threshold / 100 and action == 2: # RSI 超賣賣出 (懲罰)
                reward -= rule.get('oversold_sell_penalty', 0.05)
            elif current_state['RSI_20'] > rsi_overbought_threshold / 100 and action == 2: # RSI 超買賣出
                reward += rule.get('sell_reward', 0.1)
            elif current_state['RSI_20'] > rsi_overbought_threshold / 100 and action == 1: # RSI 超買買入 (懲罰)
                reward -= rule.get('overbought_buy_penalty', 0.05)
        return reward * self.hyperparameters.expert_reward_weight_rsi_signal

    def _evaluate_macd_cross_signal(self, rule: Dict[str, Any], current_state: pd.Series, action: int, account_info: Dict[str, Any],
                                    previous_state: Optional[pd.Series] = None, previous_previous_state: Optional[pd.Series] = None) -> float:
        reward = 0.0
        # 使用 RSI_Momentum_20 替代 MACD_Hist
        if 'RSI_Momentum_20' in current_state and previous_state is not None and 'RSI_Momentum_20' in previous_state:
            current_momentum = current_state['RSI_Momentum_20']
            prev_momentum = previous_state['RSI_Momentum_20']

            # 動量金叉 (由負轉正)
            if current_momentum > 0 and prev_momentum <= 0:
                if action == 1: # 買入
                    reward += rule.get('buy_reward', 0.15)
                elif action == 2: # 賣出 (懲罰)
                    reward -= rule.get('buy_cross_sell_penalty', 0.07)
            # 動量死叉 (由正轉負)
            elif current_momentum < 0 and prev_momentum >= 0:
                if action == 2: # 賣出
                    reward += rule.get('sell_reward', 0.15)
                elif action == 1: # 買入 (懲罰)
                    reward -= rule.get('sell_cross_buy_penalty', 0.07)
        return reward * self.hyperparameters.expert_reward_weight_macd_cross_signal

    def _evaluate_candlestick_pattern(self, rule: Dict[str, Any], current_state: pd.Series, action: int, account_info: Dict[str, Any],
                                      previous_state: Optional[pd.Series] = None, previous_previous_state: Optional[pd.Series] = None) -> float:
        reward = 0.0
        if previous_state is not None:
            pattern = self._identify_candlestick_pattern(current_state, previous_state, previous_previous_state)
            if pattern is not None:
                expected_pattern = rule.get('pattern_type')
                reward_action = rule.get('reward_on_action')
                penalty_action = rule.get('penalty_on_action')
                reward_value = rule.get('reward_value', 0.0)
                penalty_value = rule.get('penalty_value', 0.0)

                if pattern == expected_pattern:
                    if action == reward_action:
                        reward += reward_value
                    elif action == penalty_action:
                        reward -= penalty_value
                elif pattern == 'doji':
                    doji_reward_action = rule.get('doji_reward_on_action')
                    doji_penalty_action = rule.get('doji_penalty_on_action')
                    doji_reward_value = rule.get('doji_reward_value', 0.0)
                    doji_penalty_value = rule.get('doji_penalty_value', 0.0)

                    if action == doji_reward_action:
                        reward += doji_reward_value
                    elif action == doji_penalty_action:
                        reward -= doji_penalty_value
        return reward * self.hyperparameters.expert_reward_weight_candlestick_pattern

    def _calc_pnl_denominator(self, current_state: pd.Series, account_info: Dict[str, Any]) -> float:
        """計算 PnL 標準化分母。原屬 BaseTradingEnv，移至此處集中 reward 相關邏輯。"""
        method = getattr(self.hyperparameters, 'trade_profit_factor_method', 'open_price')
        if method == 'open_price':
            return max(current_state.get('Open', 1.0) * 0.20, 1.0)
        if method == 'volatility':
            hl_window = account_info.get('hl_window')
            if hl_window is not None and not hl_window.empty:
                return max(hl_window.max(), 1.0)
        return 1.0

    def _evaluate_trade_profit_factor(self, rule: Dict[str, Any], current_state: pd.Series, action: int, account_info: Dict[str, Any],
                                     previous_state: Optional[pd.Series] = None, previous_previous_state: Optional[pd.Series] = None) -> float:
        per_unit_pnl = account_info.get('per_unit_pnl', 0.0)
        if per_unit_pnl == 0:
            return 0.0
        pnl_denominator = self._calc_pnl_denominator(current_state, account_info)
        if pnl_denominator <= 0:
            return 0.0
        normalized_pnl = per_unit_pnl / pnl_denominator
        return np.tanh(normalized_pnl) * self.hyperparameters.expert_reward_weight_profit_factor

    def _evaluate_hold_incentive(self, rule: Dict[str, Any], current_state: pd.Series, action: int, account_info: Dict[str, Any],
                                 previous_state: Optional[pd.Series] = None, previous_previous_state: Optional[pd.Series] = None) -> float:
        """
        在市場趨勢不明朗時，對「持有」動作給予正面獎勵。
        """
        reward = 0.0
        if action == 0:  # 持有
            self.consecutive_holds += 1
            upperbound = self.hyperparameters.expert_reward_hold_upperbound

            if self.consecutive_holds <= upperbound:
                volatility_threshold = self.hyperparameters.expert_reward_hold_volatility_threshold
                hold_reward = self.hyperparameters.expert_reward_hold_incentive
                # 使用 BB_Width_20 作為波動率指標
                if 'BB_Width_20' in current_state and current_state['BB_Width_20'] < volatility_threshold:
                    # 當波動率低於閾值，代表市場可能處於盤整，持有是合理策略
                    reward += hold_reward
        else:  # 非持有動作，重置計數器
            self.consecutive_holds = 0
            
        return reward * self.hyperparameters.expert_reward_weight_hold_incentive

    def _evaluate_complete_trade_incentive(self, rule: Dict[str, Any], current_state: pd.Series, action: int, account_info: Dict[str, Any],
                                           previous_state: Optional[pd.Series] = None, previous_previous_state: Optional[pd.Series] = None) -> float:
        """
        當完成一筆完整交易時，給予獎勵以鼓勵交易。
        """
        reward = 0.0
        if account_info.get('is_complete_trade'):
            reward += rule.get('reward', 0.1)
        return reward * self.hyperparameters.expert_reward_weight_complete_trade

    def calculate_reward(self,
                         current_state: pd.Series,
                         action: int,
                         account_info: Dict[str, Any],
                         previous_state: Optional[pd.Series] = None,
                         previous_previous_state: Optional[pd.Series] = None) -> tuple[float, Dict[str, float]]:
        """
        根據專家規則計算總獎勵和每個規則的詳細獎勵。

        Args:
            current_state (pd.Series): 當前的市場狀態特徵 (由 dataprocess.py 提供)。
            action (int): 模型採取的交易動作 (例如：0=持有, 1=買入, 2=賣出)。
            account_info (Dict[str, Any]): 當前的帳戶資訊 (例如：現金、持倉、損益)。
            previous_state (Optional[pd.Series]): 前一個時間步的市場狀態特徵。
            previous_previous_state (Optional[pd.Series]): 前兩個時間步的市場狀態特徵。

        Returns:
            tuple[float, Dict[str, float]]: 一個元組，包含總獎勵和一個記錄每個規則獎勵的字典。
        """
        total_expert_reward = 0.0
        rule_rewards = {}

        for rule in self.rules:
            rule_reward = self._evaluate_rule(rule, current_state, action, account_info, previous_state, previous_previous_state)
            rule_type = rule.get('type')
            
            # 對於 candlestick_pattern，使用 pattern_type 創建唯一的鍵
            if rule_type == 'candlestick_pattern':
                pattern_type = rule.get('pattern_type')
                rule_name = f"{rule_type}_{pattern_type}"
            else:
                rule_name = rule_type

            if rule_name in rule_rewards:
                rule_rewards[rule_name] += rule_reward
            else:
                rule_rewards[rule_name] = rule_reward
            
            total_expert_reward += rule_reward

        return total_expert_reward, rule_rewards

    def _get_ohlc(self, state: pd.Series) -> Dict[str, float]:
        return {
            'Open': state.get('Open'),
            'High': state.get('High'),
            'Low': state.get('Low'),
            'Close': state.get('Close')
        }

    def _is_doji(self, ohlc: Dict[str, float], tolerance: float = 0.001) -> bool:
        if None in ohlc.values(): return False
        return abs(ohlc['Open'] - ohlc['Close']) <= (ohlc['High'] - ohlc['Low']) * tolerance

    def _is_hammer(self, ohlc: Dict[str, float]) -> bool:
        if None in ohlc.values(): return False
        body = abs(ohlc['Open'] - ohlc['Close'])
        lower_shadow = min(ohlc['Open'], ohlc['Close']) - ohlc['Low']
        upper_shadow = ohlc['High'] - max(ohlc['Open'], ohlc['Close'])
        return body < (ohlc['High'] - ohlc['Low']) * 0.2 and \
               lower_shadow >= 2 * body and \
               upper_shadow < body

    def _is_inverted_hammer(self, ohlc: Dict[str, float]) -> bool:
        if None in ohlc.values(): return False
        body = abs(ohlc['Open'] - ohlc['Close'])
        lower_shadow = min(ohlc['Open'], ohlc['Close']) - ohlc['Low']
        upper_shadow = ohlc['High'] - max(ohlc['Open'], ohlc['Close'])
        return body < (ohlc['High'] - ohlc['Low']) * 0.2 and \
               upper_shadow >= 2 * body and \
               lower_shadow < body

    def _is_bullish_engulfing(self, prev_ohlc: Dict[str, float], curr_ohlc: Dict[str, float]) -> bool:
        if None in prev_ohlc.values() or None in curr_ohlc.values(): return False
        return prev_ohlc['Close'] < prev_ohlc['Open'] and \
               curr_ohlc['Close'] > curr_ohlc['Open'] and \
               curr_ohlc['Open'] < prev_ohlc['Close'] and \
               curr_ohlc['Close'] > prev_ohlc['Open']

    def _is_bearish_engulfing(self, prev_ohlc: Dict[str, float], curr_ohlc: Dict[str, float]) -> bool:
        if None in prev_ohlc.values() or None in curr_ohlc.values(): return False
        return prev_ohlc['Close'] > prev_ohlc['Open'] and \
               curr_ohlc['Close'] < curr_ohlc['Open'] and \
               curr_ohlc['Open'] > prev_ohlc['Close'] and \
               curr_ohlc['Close'] < prev_ohlc['Open']

    def _is_piercing_pattern(self, prev_ohlc: Dict[str, float], curr_ohlc: Dict[str, float]) -> bool:
        if None in prev_ohlc.values() or None in curr_ohlc.values(): return False
        return prev_ohlc['Close'] < prev_ohlc['Open'] and \
               curr_ohlc['Close'] > curr_ohlc['Open'] and \
               curr_ohlc['Open'] < prev_ohlc['Low'] and \
               curr_ohlc['Close'] > (prev_ohlc['Open'] + prev_ohlc['Close']) / 2 and \
               curr_ohlc['Close'] < prev_ohlc['Open']

    def _is_dark_cloud_cover(self, prev_ohlc: Dict[str, float], curr_ohlc: Dict[str, float]) -> bool:
        if None in prev_ohlc.values() or None in curr_ohlc.values(): return False
        return prev_ohlc['Close'] > prev_ohlc['Open'] and \
               curr_ohlc['Close'] < curr_ohlc['Open'] and \
               curr_ohlc['Open'] > prev_ohlc['High'] and \
               curr_ohlc['Close'] < (prev_ohlc['Open'] + prev_ohlc['Close']) / 2 and \
               curr_ohlc['Close'] > prev_ohlc['Open']

    def _is_morning_star(self, ohlc1: Dict[str, float], ohlc2: Dict[str, float], ohlc3: Dict[str, float]) -> bool:
        if None in ohlc1.values() or None in ohlc2.values() or None in ohlc3.values(): return False
        is_first_bearish = ohlc1['Close'] < ohlc1['Open'] and abs(ohlc1['Open'] - ohlc1['Close']) > (ohlc1['High'] - ohlc1['Low']) * 0.6
        is_second_small_body = abs(ohlc2['Open'] - ohlc2['Close']) < (ohlc2['High'] - ohlc2['Low']) * 0.3
        is_second_gap_down = ohlc2['Open'] < ohlc1['Close'] and ohlc2['Close'] < ohlc1['Close']
        is_third_bullish = ohlc3['Close'] > ohlc3['Open'] and abs(ohlc3['Open'] - ohlc3['Close']) > (ohlc3['High'] - ohlc3['Low']) * 0.6
        is_third_penetrate = ohlc3['Close'] > (ohlc1['Open'] + ohlc1['Close']) / 2
        return is_first_bearish and is_second_small_body and is_second_gap_down and is_third_bullish and is_third_penetrate

    def _is_evening_star(self, ohlc1: Dict[str, float], ohlc2: Dict[str, float], ohlc3: Dict[str, float]) -> bool:
        if None in ohlc1.values() or None in ohlc2.values() or None in ohlc3.values(): return False
        is_first_bullish = ohlc1['Close'] > ohlc1['Open'] and abs(ohlc1['Open'] - ohlc1['Close']) > (ohlc1['High'] - ohlc1['Low']) * 0.6
        is_second_small_body = abs(ohlc2['Open'] - ohlc2['Close']) < (ohlc2['High'] - ohlc2['Low']) * 0.3
        is_second_gap_up = ohlc2['Open'] > ohlc1['Close'] and ohlc2['Close'] > ohlc1['Close']
        is_third_bearish = ohlc3['Close'] < ohlc3['Open'] and abs(ohlc3['Open'] - ohlc3['Close']) > (ohlc3['High'] - ohlc3['Low']) * 0.6
        is_third_penetrate = ohlc3['Close'] < (ohlc1['Open'] + ohlc1['Close']) / 2
        return is_first_bullish and is_second_small_body and is_second_gap_up and is_third_bearish and is_third_penetrate

    def _identify_candlestick_pattern(self, current_state: pd.Series, previous_state: Optional[pd.Series] = None, previous_previous_state: Optional[pd.Series] = None) -> Optional[str]:
        curr_ohlc = self._get_ohlc(current_state)
        if None in curr_ohlc.values():
            return None

        if self._is_doji(curr_ohlc):
            return 'doji'
        if self._is_hammer(curr_ohlc):
            return 'hammer'
        if self._is_inverted_hammer(curr_ohlc):
            return 'inverted_hammer'

        if previous_state is not None:
            prev_ohlc = self._get_ohlc(previous_state)
            if None in prev_ohlc.values():
                return None

            if self._is_bullish_engulfing(prev_ohlc, curr_ohlc):
                return 'bullish_engulfing'
            if self._is_bearish_engulfing(prev_ohlc, curr_ohlc):
                return 'bearish_engulfing'
            if self._is_piercing_pattern(prev_ohlc, curr_ohlc):
                return 'piercing_pattern'
            if self._is_dark_cloud_cover(prev_ohlc, curr_ohlc):
                return 'dark_cloud_cover'

            if previous_previous_state is not None:
                prev_prev_ohlc = self._get_ohlc(previous_previous_state)
                if None in prev_prev_ohlc.values():
                    return None

                if self._is_morning_star(prev_prev_ohlc, prev_ohlc, curr_ohlc):
                    return 'morning_star'
                if self._is_evening_star(prev_prev_ohlc, prev_ohlc, curr_ohlc):
                    return 'evening_star'

        return None

# ══════════════════════════════════════════════════════════════════════════════
# RiskAdjustedFeedback
# ══════════════════════════════════════════════════════════════════════════════

class RiskAdjustedFeedback(ExpertFeedbackBase):
    """
    基於風險調整指標的回饋：per-step return + delta drawdown。
    reward = w1 * per_step_return + w2 * (-delta_drawdown_ratio)
              + daily_sharpe_reward + weekly_sharpe_reward + monthly_sharpe_reward

    週期性 Sharpe（可選）：
      - 每日：以當日所有 step returns 計算 intraday Sharpe，在換日時給予獎勵。
      - 每週：以本週每日報酬計算 Sharpe，在換週時給予獎勵。
      - 每月：以本月每日報酬計算 Sharpe，在換月時給予獎勵。
    三個 weight 預設皆為 0.0（停用），需透過 hp.feedback 啟用。
    """

    def __init__(self, hyperparameters: Hyperparameters):
        self.hp = hyperparameters
        self.w1 = hyperparameters.risk_sharpe_weight if hasattr(hyperparameters, 'risk_sharpe_weight') else 0.5
        self.w2 = hyperparameters.risk_drawdown_weight if hasattr(hyperparameters, 'risk_drawdown_weight') else 0.5
        self._gate_on_close: bool = getattr(hyperparameters, 'enable_risk_reward_only_on_close', False)
        self._risk_return_scale: float = getattr(hyperparameters, 'risk_return_scale', 0.05)
        self._portfolio_history: List[float] = []
        self._entry_pv: Optional[float] = None

        # 週期性 Sharpe 參數
        self._w_daily: float = getattr(hyperparameters, 'risk_daily_sharpe_weight', 0.0)
        self._w_weekly: float = getattr(hyperparameters, 'risk_weekly_sharpe_weight', 0.0)
        self._w_monthly: float = getattr(hyperparameters, 'risk_monthly_sharpe_weight', 0.0)
        self._min_periods: int = getattr(hyperparameters, 'risk_sharpe_min_periods', 5)

        # 週期狀態
        self._step_returns_today: List[float] = []
        self._daily_returns_this_week: List[float] = []
        self._daily_returns_this_month: List[float] = []
        self._last_date = None
        self._last_week: Optional[tuple] = None
        self._last_month: Optional[tuple] = None
        self._day_start_pv: Optional[float] = None

    def reset(self):
        self._portfolio_history = []
        self._entry_pv = None

        self._step_returns_today = []
        self._daily_returns_this_week = []
        self._daily_returns_this_month = []
        self._last_date = None
        self._last_week = None
        self._last_month = None
        self._day_start_pv = None

    def _sharpe(self, returns: List[float]) -> float:
        if len(returns) < self._min_periods:
            return 0.0
        arr = np.array(returns, dtype=float)
        std = float(np.std(arr))
        if std < 1e-8:
            return 0.0
        return float(np.mean(arr) / std)

    def _handle_period_boundary(self, curr_pv: float, current_dt) -> tuple:
        """偵測日/週/月邊界，計算對應 Sharpe，返回 (extra_reward, detail_dict)。"""
        if current_dt is None or not hasattr(current_dt, 'date'):
            return 0.0, {}

        current_date = current_dt.date()
        iso = current_dt.isocalendar()
        current_week = (int(iso[0]), int(iso[1]))
        current_month = (current_dt.year, current_dt.month)

        # 第一步初始化
        if self._last_date is None:
            self._last_date = current_date
            self._last_week = current_week
            self._last_month = current_month
            self._day_start_pv = curr_pv
            return 0.0, {}

        extra_reward = 0.0
        detail: Dict[str, float] = {}

        is_new_day = (current_date != self._last_date)
        if is_new_day:
            # 當日 intraday Sharpe
            daily_r = self._w_daily * self._sharpe(self._step_returns_today)
            if daily_r != 0.0:
                extra_reward += daily_r
                detail['periodic_daily_sharpe'] = daily_r

            # 計算昨日日報酬，推入週/月緩衝
            day_return = (
                (curr_pv - self._day_start_pv) / self._day_start_pv
                if self._day_start_pv and self._day_start_pv != 0 else 0.0
            )
            self._daily_returns_this_week.append(day_return)
            self._daily_returns_this_month.append(day_return)

            # 重置日緩衝
            self._step_returns_today = []
            self._day_start_pv = curr_pv
            self._last_date = current_date

        if current_week != self._last_week:
            weekly_r = self._w_weekly * self._sharpe(self._daily_returns_this_week)
            if weekly_r != 0.0:
                extra_reward += weekly_r
                detail['periodic_weekly_sharpe'] = weekly_r
            self._daily_returns_this_week = []
            self._last_week = current_week

        if current_month != self._last_month:
            monthly_r = self._w_monthly * self._sharpe(self._daily_returns_this_month)
            if monthly_r != 0.0:
                extra_reward += monthly_r
                detail['periodic_monthly_sharpe'] = monthly_r
            self._daily_returns_this_month = []
            self._last_month = current_month

        return extra_reward, detail

    def calculate_reward(
        self,
        current_state,
        action: int,
        account_info: Dict[str, Any],
        previous_state=None,
        previous_previous_state=None,
    ) -> tuple:
        portfolio_history = list(account_info.get('portfolio_history', []))
        current_value = account_info.get('cash', 0.0) + account_info.get('total_pnl', 0.0)

        if portfolio_history:
            self._portfolio_history = portfolio_history
        elif current_value > 0:
            self._portfolio_history.append(current_value)

        if len(self._portfolio_history) < 2:
            return 0.0, {'risk_return': 0.0, 'risk_drawdown': 0.0}

        prev_pv = self._portfolio_history[-2]
        curr_pv = self._portfolio_history[-1]

        if self._gate_on_close:
            prev_position = account_info.get('previous_position', 0.0)
            curr_position = account_info.get('current_position', 0.0)
            is_complete_trade = account_info.get('is_complete_trade', False)

            if prev_position == 0 and curr_position != 0:
                self._entry_pv = curr_pv

            if is_complete_trade:
                if self._entry_pv is not None and self._entry_pv != 0:
                    raw_return = (curr_pv - self._entry_pv) / self._entry_pv
                else:
                    raw_return = (curr_pv - prev_pv) / prev_pv if prev_pv != 0 else 0.0
                ret_reward = float(np.tanh(raw_return / self._risk_return_scale))
                self._entry_pv = None
            else:
                ret_reward = 0.0
        else:
            raw_return = (curr_pv - prev_pv) / prev_pv if prev_pv != 0 else 0.0
            ret_reward = float(np.tanh(raw_return / self._risk_return_scale))

        # level form + tanh：持倉期間每步給「累積未實現損益」的 tanh 正規化信號。
        # Trial 008 修正：回到 level form（Trial 006 已驗證 value func 可學，EV +0.51），
        # 改用 tanh 解決 Trial 006 的無界累積問題；
        # 非馬可夫問題透過將 [position_flag, unrealized_pnl_pct] 加入 obs 解決。
        # Trial 007 delta form 失敗：每步 reward = 市場雜訊，value func 全程無法學習。
        if self._entry_pv is not None and self._entry_pv > 0:
            raw_unrealized = (curr_pv - self._entry_pv) / self._entry_pv
            drawdown_reward = float(np.tanh(raw_unrealized / self._risk_return_scale))
        else:
            drawdown_reward = 0.0

        reward = self.w1 * ret_reward + self.w2 * drawdown_reward
        detail = {'risk_return': float(self.w1 * ret_reward), 'risk_drawdown': float(self.w2 * drawdown_reward)}

        # 週期性 Sharpe 獎勵（僅在任一 weight > 0 時執行）
        # 先偵測邊界（使用前一日的 step returns 計算 Sharpe），再累積當前 step return，
        # 確保跨夜報酬不污染前一日的 intraday Sharpe 計算。
        if self._w_daily != 0.0 or self._w_weekly != 0.0 or self._w_monthly != 0.0:
            current_dt = account_info.get('current_dt')
            extra, extra_detail = self._handle_period_boundary(curr_pv, current_dt)
            if prev_pv != 0:
                self._step_returns_today.append((curr_pv - prev_pv) / prev_pv)
            reward += extra
            detail.update(extra_detail)

        return float(reward), detail


# ══════════════════════════════════════════════════════════════════════════════
# CombinedFeedback
# ══════════════════════════════════════════════════════════════════════════════

class CombinedFeedback(ExpertFeedbackBase):
    """
    alpha * kline_reward + (1-alpha) * risk_reward
    """

    def __init__(self, hyperparameters: Hyperparameters):
        self.alpha = hyperparameters.combined_alpha if hasattr(hyperparameters, 'combined_alpha') else 0.5
        self._kline = ExpertFeedback(hyperparameters)
        self._risk = RiskAdjustedFeedback(hyperparameters)

    def reset(self):
        self._kline.reset()
        self._risk.reset()

    def calculate_reward(
        self,
        current_state,
        action: int,
        account_info,
        previous_state=None,
        previous_previous_state=None,
    ) -> tuple:
        kline_r, kline_detail = self._kline.calculate_reward(
            current_state, action, account_info, previous_state, previous_previous_state
        )
        risk_r, risk_detail = self._risk.calculate_reward(
            current_state, action, account_info, previous_state, previous_previous_state
        )
        total = self.alpha * kline_r + (1.0 - self.alpha) * risk_r
        detail = {**kline_detail, **risk_detail, 'combined_total': float(total)}
        return float(total), detail


# ══════════════════════════════════════════════════════════════════════════════
# Factory
# ══════════════════════════════════════════════════════════════════════════════

def make_expert_feedback(hp: Hyperparameters) -> ExpertFeedbackBase:
    """
    根據 hp.feedback.feedback_type 建立對應的 ExpertFeedback 實例。
    feedback_type: "kline" | "risk_adjusted" | "combined"
    """
    feedback_type = getattr(hp, 'feedback_type', 'kline')
    if feedback_type == 'risk_adjusted':
        return RiskAdjustedFeedback(hp)
    if feedback_type == 'combined':
        return CombinedFeedback(hp)
    return ExpertFeedback(hp)


# 範例使用
if __name__ == "__main__":
    from modules.params import Hyperparameters # 導入 Hyperparameters
    hp = Hyperparameters()
    expert_feedback = ExpertFeedback(hyperparameters=hp)

    # 模擬市場狀態和帳戶資訊
    mock_account_1 = {'cash': 10000, 'total_pnl': 50, 'step_pnl_change': 10}
    action_buy = 1
    action_sell = 2
    action_hold = 0

    print("\n--- 技術指標測試 ---")
    # 測試 RSI 超賣買入
    mock_state_rsi_oversold = pd.Series({'RSI_20': 0.25, 'BB_Width_20': 0.01, 'Close': 100})
    reward_rsi_oversold_buy = expert_feedback.calculate_reward(mock_state_rsi_oversold, action_buy, mock_account_1)
    print(f"在狀態 (RSI 超賣) 執行買入動作的獎勵: {reward_rsi_oversold_buy:.4f}")

    # 測試 RSI 超買賣出
    mock_state_rsi_overbought = pd.Series({'RSI_20': 0.75, 'BB_Width_20': 0.03, 'Close': 105})
    reward_rsi_overbought_sell = expert_feedback.calculate_reward(mock_state_rsi_overbought, action_sell, mock_account_1)
    print(f"在狀態 (RSI 超買) 執行賣出動作的獎勵: {reward_rsi_overbought_sell:.4f}")

    # 測試動量金叉買入
    mock_prev_state_mom_golden_cross = pd.Series({'RSI_Momentum_20': -0.1, 'Close': 102})
    mock_curr_state_mom_golden_cross = pd.Series({'RSI_Momentum_20': 0.1, 'Close': 103})
    reward_mom_golden_cross_buy = expert_feedback.calculate_reward(mock_curr_state_mom_golden_cross, action_buy, mock_account_1, previous_state=mock_prev_state_mom_golden_cross)
    print(f"在狀態 (動量金叉) 執行買入動作的獎勵: {reward_mom_golden_cross_buy:.4f}")

    # 測試動量死叉賣出
    mock_prev_state_mom_death_cross = pd.Series({'RSI_Momentum_20': 0.1, 'Close': 104})
    mock_curr_state_mom_death_cross = pd.Series({'RSI_Momentum_20': -0.1, 'Close': 103})
    reward_mom_death_cross_sell = expert_feedback.calculate_reward(mock_curr_state_mom_death_cross, action_sell, mock_account_1, previous_state=mock_prev_state_mom_death_cross)
    print(f"在狀態 (動量死叉) 執行賣出動作的獎勵: {reward_mom_death_cross_sell:.4f}")

    # 測試 RSI 超賣時賣出 (懲罰)
    reward_rsi_oversold_sell_penalty = expert_feedback.calculate_reward(mock_state_rsi_oversold, action_sell, mock_account_1)
    print(f"在狀態 (RSI 超賣) 執行賣出動作的懲罰: {reward_rsi_oversold_sell_penalty:.4f}")

    # 測試 RSI 超買時買入 (懲罰)
    reward_rsi_overbought_buy_penalty = expert_feedback.calculate_reward(mock_state_rsi_overbought, action_buy, mock_account_1)
    print(f"在狀態 (RSI 超買) 執行買入動作的懲罰: {reward_rsi_overbought_buy_penalty:.4f}")

    # 測試動量金叉時賣出 (懲罰)
    reward_mom_golden_cross_sell_penalty = expert_feedback.calculate_reward(mock_curr_state_mom_golden_cross, action_sell, mock_account_1, previous_state=mock_prev_state_mom_golden_cross)
    print(f"在狀態 (動量金叉) 執行賣出動作的懲罰: {reward_mom_golden_cross_sell_penalty:.4f}")

    # 測試動量死叉時買入 (懲罰)
    reward_mom_death_cross_buy_penalty = expert_feedback.calculate_reward(mock_curr_state_mom_death_cross, action_buy, mock_account_1, previous_state=mock_prev_state_mom_death_cross)
    print(f"在狀態 (動量死叉) 執行買入動作的懲罰: {reward_mom_death_cross_buy_penalty:.4f}")

    # 測試低波動持有獎勵
    mock_state_low_vol = pd.Series({'RSI_20': 0.5, 'BB_Width_20': 0.01, 'Close': 100})
    reward_hold_incentive = expert_feedback.calculate_reward(mock_state_low_vol, action_hold, mock_account_1)
    print(f"在狀態 (低波動) 執行持有動作的獎勵: {reward_hold_incentive:.4f}")

    mock_account_2 = {'cash': 10050, 'total_pnl': -20}
    mock_account_3 = {'cash': 10020, 'total_pnl': 0}

    # 模擬 K 線型態測試
    print("\n--- K 線型態測試 ---")

    # 錘子線 (Hammer) - 預期買入獎勵
    mock_prev_state_hammer = pd.Series({'Open': 105, 'High': 106, 'Low': 98, 'Close': 100})
    mock_curr_state_hammer = pd.Series({'Open': 99, 'High': 100, 'Low': 95, 'Close': 99.5})
    reward_hammer_buy = expert_feedback.calculate_reward(mock_curr_state_hammer, action_buy, mock_account_1, previous_state=mock_prev_state_hammer)
    print(f"錘子線出現時執行買入動作的獎勵: {reward_hammer_buy:.4f}")
    reward_hammer_sell = expert_feedback.calculate_reward(mock_curr_state_hammer, action_sell, mock_account_1, previous_state=mock_prev_state_hammer)
    print(f"錘子線出現時執行賣出動作的獎勵: {reward_hammer_sell:.4f}")

    # 看漲吞噬 (Bullish Engulfing) - 預期買入獎勵
    mock_prev_state_be = pd.Series({'Open': 100, 'High': 102, 'Low': 98, 'Close': 98})
    mock_curr_state_be = pd.Series({'Open': 97, 'High': 103, 'Low': 97, 'Close': 102})
    reward_be_buy = expert_feedback.calculate_reward(mock_curr_state_be, action_buy, mock_account_1, previous_state=mock_prev_state_be)
    print(f"看漲吞噬出現時執行買入動作的獎勵: {reward_be_buy:.4f}")

    # 看跌吞噬 (Bearish Engulfing) - 預期賣出獎勵
    mock_prev_state_beng = pd.Series({'Open': 100, 'High': 102, 'Low': 98, 'Close': 102})
    mock_curr_state_beng = pd.Series({'Open': 103, 'High': 103, 'Low': 97, 'Close': 98})
    reward_beng_sell = expert_feedback.calculate_reward(mock_curr_state_beng, action_sell, mock_account_1, previous_state=mock_prev_state_beng)
    print(f"看跌吞噬出現時執行賣出動作的獎勵: {reward_beng_sell:.4f}")

    # 十字星 (Doji) - 預期持有獎勵，買入懲罰
    mock_prev_state_doji = pd.Series({'Open': 100, 'High': 101, 'Low': 99, 'Close': 100.5})
    mock_curr_state_doji = pd.Series({'Open': 100, 'High': 101, 'Low': 99, 'Close': 100.0005})
    reward_doji_hold = expert_feedback.calculate_reward(mock_curr_state_doji, action_hold, mock_account_1, previous_state=mock_prev_state_doji)
    print(f"十字星出現時執行持有動作的獎勵: {reward_doji_hold:.4f}")
    reward_doji_buy = expert_feedback.calculate_reward(mock_curr_state_doji, action_buy, mock_account_1, previous_state=mock_prev_state_doji)
    print(f"十字星出現時執行買入動作的獎勵: {reward_doji_buy:.4f}")

    # 晨星 (Morning Star) - 預期買入獎勵
    mock_prev_prev_state_ms = pd.Series({'Open': 105, 'High': 106, 'Low': 98, 'Close': 99})
    mock_prev_state_ms = pd.Series({'Open': 98, 'High': 99, 'Low': 97, 'Close': 98.5})
    mock_curr_state_ms = pd.Series({'Open': 99, 'High': 104, 'Low': 99, 'Close': 103})
    reward_ms_buy = expert_feedback.calculate_reward(mock_curr_state_ms, action_buy, mock_account_1, previous_state=mock_prev_state_ms, previous_previous_state=mock_prev_prev_state_ms)
    print(f"晨星出現時執行買入動作的獎勵: {reward_ms_buy:.4f}")

    # 黃昏星 (Evening Star) - 預期賣出獎勵
    mock_prev_prev_state_es = pd.Series({'Open': 99, 'High': 106, 'Low': 98, 'Close': 105})
    mock_prev_state_es = pd.Series({'Open': 106, 'High': 107, 'Low': 105, 'Close': 105.5})
    mock_curr_state_es = pd.Series({'Open': 105, 'High': 105, 'Low': 100, 'Close': 101})
    reward_es_sell = expert_feedback.calculate_reward(mock_curr_state_es, action_sell, mock_account_1, previous_state=mock_prev_state_es, previous_previous_state=mock_prev_prev_state_es)
    print(f"黃昏星出現時執行賣出動作的獎勵: {reward_es_sell:.4f}")
