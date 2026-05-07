"""kline.py

ExpertFeedback — K 線型態學 + 技術分析規則式 reward shaping。

規則涵蓋：
  - RSI 超買/超賣訊號
  - RSI Momentum 金叉/死叉
  - K 線型態（hammer / engulfing / star / piercing / dark cloud / doji）
  - 利潤因子（per-unit PnL 標準化 tanh）
  - 持倉激勵（低波動盤整時）
  - 完整交易激勵
"""

import os
import json
from typing import Dict, Any, Optional

import pandas as pd
import numpy as np

from modules.params import Hyperparameters
from modules.feedback.base import ExpertFeedbackBase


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
        self.consecutive_holds = 0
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
        if 'RSI_20' in current_state:
            if current_state['RSI_20'] < rsi_oversold_threshold / 100 and action == 1:
                reward += rule.get('buy_reward', 0.1)
            elif current_state['RSI_20'] < rsi_oversold_threshold / 100 and action == 2:
                reward -= rule.get('oversold_sell_penalty', 0.05)
            elif current_state['RSI_20'] > rsi_overbought_threshold / 100 and action == 2:
                reward += rule.get('sell_reward', 0.1)
            elif current_state['RSI_20'] > rsi_overbought_threshold / 100 and action == 1:
                reward -= rule.get('overbought_buy_penalty', 0.05)
        return reward * self.hyperparameters.expert_reward_weight_rsi_signal

    def _evaluate_macd_cross_signal(self, rule: Dict[str, Any], current_state: pd.Series, action: int, account_info: Dict[str, Any],
                                    previous_state: Optional[pd.Series] = None, previous_previous_state: Optional[pd.Series] = None) -> float:
        reward = 0.0
        if 'RSI_Momentum_20' in current_state and previous_state is not None and 'RSI_Momentum_20' in previous_state:
            current_momentum = current_state['RSI_Momentum_20']
            prev_momentum = previous_state['RSI_Momentum_20']
            if current_momentum > 0 and prev_momentum <= 0:
                if action == 1:
                    reward += rule.get('buy_reward', 0.15)
                elif action == 2:
                    reward -= rule.get('buy_cross_sell_penalty', 0.07)
            elif current_momentum < 0 and prev_momentum >= 0:
                if action == 2:
                    reward += rule.get('sell_reward', 0.15)
                elif action == 1:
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
        reward = 0.0
        if action == 0:
            self.consecutive_holds += 1
            upperbound = self.hyperparameters.expert_reward_hold_upperbound
            if self.consecutive_holds <= upperbound:
                volatility_threshold = self.hyperparameters.expert_reward_hold_volatility_threshold
                hold_reward = self.hyperparameters.expert_reward_hold_incentive
                if 'BB_Width_20' in current_state and current_state['BB_Width_20'] < volatility_threshold:
                    reward += hold_reward
        else:
            self.consecutive_holds = 0
        return reward * self.hyperparameters.expert_reward_weight_hold_incentive

    def _evaluate_complete_trade_incentive(self, rule: Dict[str, Any], current_state: pd.Series, action: int, account_info: Dict[str, Any],
                                           previous_state: Optional[pd.Series] = None, previous_previous_state: Optional[pd.Series] = None) -> float:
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
        """根據專家規則計算總獎勵和每個規則的詳細獎勵。"""
        total_expert_reward = 0.0
        rule_rewards: Dict[str, float] = {}

        for rule in self.rules:
            rule_reward = self._evaluate_rule(rule, current_state, action, account_info, previous_state, previous_previous_state)
            rule_type = rule.get('type')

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

    # ── K 線型態識別 ────────────────────────────────────────────────────────────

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
