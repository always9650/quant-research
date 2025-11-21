import os 
import json 
from typing import Dict, Any, Optional
import pandas as pd
import numpy as np
from modules.params import Hyperparameters

class ExpertFeedback:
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
                'macd_cross_signal': self.hyperparameters.expert_reward_weight_macd_cross_signal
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
                {'type': 'candlestick_pattern', 'pattern_type': 'dark_cloud_cover', 'reward_on_action': 2, 'penalty_on_action': 1, 'reward_value': 0.3, 'penalty_value': 0.15}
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
            'hold_incentive': self._evaluate_hold_incentive
        }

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
        if 'RSI_14' in current_state: # 假設 RSI 特徵名稱為 RSI_14
            if current_state['RSI_14'] < rsi_oversold_threshold / 100 and action == 1: # RSI 超賣買入 (RSI 已標準化到 [0,1])
                reward += rule.get('buy_reward', 0.1)
            elif current_state['RSI_14'] < rsi_oversold_threshold / 100 and action == 2: # RSI 超賣賣出 (懲罰)
                reward -= rule.get('oversold_sell_penalty', 0.05)
            elif current_state['RSI_14'] > rsi_overbought_threshold / 100 and action == 2: # RSI 超買賣出
                reward += rule.get('sell_reward', 0.1)
            elif current_state['RSI_14'] > rsi_overbought_threshold / 100 and action == 1: # RSI 超買買入 (懲罰)
                reward -= rule.get('overbought_buy_penalty', 0.05)
        return reward

    def _evaluate_macd_cross_signal(self, rule: Dict[str, Any], current_state: pd.Series, action: int, account_info: Dict[str, Any],
                                    previous_state: Optional[pd.Series] = None, previous_previous_state: Optional[pd.Series] = None) -> float:
        reward = 0.0
        if 'MACD_Hist' in current_state and previous_state is not None: # 假設 MACD_Hist 是布林帶歸一化後的
            prev_macd_hist = previous_state.get('MACD_Hist')

            if prev_macd_hist is not None:
                # MACD 金叉 (MACD_Hist 從負值變為正值，或從接近0的負值變為正值)
                if current_state['MACD_Hist'] > 0.5 and prev_macd_hist <= 0.5 and action == 1: # 假設 0.5 為中線
                    reward += rule.get('buy_reward', 0.15)
                elif current_state['MACD_Hist'] > 0.5 and prev_macd_hist <= 0.5 and action == 2:
                    reward -= rule.get('buy_cross_sell_penalty', 0.07)
                # MACD 死叉 (MACD_Hist 從正值變為負值，或從接近0的正值變為負值)
                elif current_state['MACD_Hist'] < 0.5 and prev_macd_hist >= 0.5 and action == 2:
                    reward += rule.get('sell_reward', 0.15)
                elif current_state['MACD_Hist'] < 0.5 and prev_macd_hist >= 0.5 and action == 1:
                    reward -= rule.get('sell_cross_buy_penalty', 0.07)
            elif prev_macd_hist is None: # 如果沒有 previous_state，則簡化為當前狀態判斷
                if current_state['MACD_Hist'] > 0.5 and action == 1:
                    reward += rule.get('buy_reward', 0.15)
                elif current_state['MACD_Hist'] < 0.5 and action == 1:
                    reward -= rule.get('buy_cross_sell_penalty', 0.07)
                elif current_state['MACD_Hist'] < 0.5 and action == 2:
                    reward += rule.get('sell_reward', 0.15)
                elif current_state['MACD_Hist'] > 0.5 and action == 2:
                    reward -= rule.get('sell_cross_buy_penalty', 0.07)
        return reward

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
        return reward

    def _evaluate_trade_profit_factor(self, rule: Dict[str, Any], current_state: pd.Series, action: int, account_info: Dict[str, Any],
                                     previous_state: Optional[pd.Series] = None, previous_previous_state: Optional[pd.Series] = None) -> float:
        reward = 0.0
        # --- 修改點：使用 step_pnl_change 而非 total_pnl ---
        if 'step_pnl_change' in account_info:
            pnl_change = account_info['step_pnl_change']
            weight = self.hyperparameters.expert_reward_weight_trade_profit
            if pnl_change > 0:
                reward += pnl_change * weight
            else:
                reward += pnl_change * weight
        return reward

    def _evaluate_hold_incentive(self, rule: Dict[str, Any], current_state: pd.Series, action: int, account_info: Dict[str, Any],
                                 previous_state: Optional[pd.Series] = None, previous_previous_state: Optional[pd.Series] = None) -> float:
        """
        在市場趨勢不明朗時，對「持有」動作給予正面獎勵。
        """
        if action == 0:  # 持有
            self.consecutive_holds += 1
            upperbound = self.hyperparameters.expert_reward_hold_upperbound
            
            if self.consecutive_holds <= upperbound:
                volatility_threshold = self.hyperparameters.expert_reward_hold_volatility_threshold
                hold_reward = self.hyperparameters.expert_reward_hold_incentive
                # 假設狀態中有名為 'ATR_14' 的波動率指標
                if 'ATR_14' in current_state and current_state['ATR_14'] < volatility_threshold:
                    # 當波動率低於閾值，代表市場可能處於盤整，持有是合理策略
                    return hold_reward
        else:  # 非持有動作，重置計數器
            self.consecutive_holds = 0
            
        return 0.0

    def calculate_reward(self,
                         current_state: pd.Series,
                         action: int,
                         account_info: Dict[str, Any],
                         previous_state: Optional[pd.Series] = None,
                         previous_previous_state: Optional[pd.Series] = None) -> float: # 移除 current_price, open_positions
        """
        根據專家規則計算總獎勵。

        Args:
            current_state (pd.Series): 當前的市場狀態特徵 (由 dataprocess.py 提供)。
            action (int): 模型採取的交易動作 (例如：0=持有, 1=買入, 2=賣出)。
            account_info (Dict[str, Any]): 當前的帳戶資訊 (例如：現金、持倉、損益)。
            previous_state (Optional[pd.Series]): 前一個時間步的市場狀態特徵。
            previous_previous_state (Optional[pd.Series]): 前兩個時間步的市場狀態特徵。

        Returns:
            float: 根據所有專家規則計算出的總獎勵。
        """
        total_expert_reward = 0.0

        for rule in self.rules:
            rule_reward = self._evaluate_rule(rule, current_state, action, account_info, previous_state, previous_previous_state)
            total_expert_reward += rule_reward

        return total_expert_reward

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

# 範例使用
if __name__ == "__main__":
    from modules.params import Hyperparameters # 導入 Hyperparameters
    hp = Hyperparameters()
    expert_feedback = ExpertFeedback(hyperparameters=hp)

    # 模擬市場狀態和帳戶資訊
    mock_account_1 = {'cash': 10000, 'total_pnl': 50} # 修正為 total_pnl
    action_buy = 1
    action_sell = 2
    action_hold = 0

    # 測試 RSI 超賣買入
    mock_state_rsi_oversold = pd.Series({'RSI_14': 0.25, 'MACD_Hist': 0.6, 'Close': 100}) # RSI 標準化
    reward_rsi_oversold_buy = expert_feedback.calculate_reward(mock_state_rsi_oversold, action_buy, mock_account_1)
    print(f"在狀態 (RSI 超賣) 執行買入動作的獎勵: {reward_rsi_oversold_buy:.4f}")

    # 測試 RSI 超買賣出
    mock_state_rsi_overbought = pd.Series({'RSI_14': 0.75, 'MACD_Hist': 0.4, 'Close': 105}) # RSI 標準化
    reward_rsi_overbought_sell = expert_feedback.calculate_reward(mock_state_rsi_overbought, action_sell, mock_account_1)
    print(f"在狀態 (RSI 超買) 執行賣出動作的獎勵: {reward_rsi_overbought_sell:.4f}")

    # 測試 MACD 金叉買入
    mock_prev_state_macd_golden_cross = pd.Series({'RSI_14': 0.5, 'MACD_Hist': 0.4, 'Close': 102})
    mock_curr_state_macd_golden_cross = pd.Series({'RSI_14': 0.55, 'MACD_Hist': 0.6, 'Close': 103})
    reward_macd_golden_cross_buy = expert_feedback.calculate_reward(mock_curr_state_macd_golden_cross, action_buy, mock_account_1, previous_state=mock_prev_state_macd_golden_cross)
    print(f"在狀態 (MACD 金叉) 執行買入動作的獎勵: {reward_macd_golden_cross_buy:.4f}")

    # 測試 MACD 死叉賣出
    mock_prev_state_macd_death_cross = pd.Series({'RSI_14': 0.6, 'MACD_Hist': 0.6, 'Close': 104})
    mock_curr_state_macd_death_cross = pd.Series({'RSI_14': 0.55, 'MACD_Hist': 0.4, 'Close': 103})
    reward_macd_death_cross_sell = expert_feedback.calculate_reward(mock_curr_state_macd_death_cross, action_sell, mock_account_1, previous_state=mock_prev_state_macd_death_cross)
    print(f"在狀態 (MACD 死叉) 執行賣出動作的獎勵: {reward_macd_death_cross_sell:.4f}")

    # 測試 RSI 超賣時賣出 (懲罰)
    reward_rsi_oversold_sell_penalty = expert_feedback.calculate_reward(mock_state_rsi_oversold, action_sell, mock_account_1)
    print(f"在狀態 (RSI 超賣) 執行賣出動作的懲罰: {reward_rsi_oversold_sell_penalty:.4f}")

    # 測試 RSI 超買時買入 (懲罰)
    reward_rsi_overbought_buy_penalty = expert_feedback.calculate_reward(mock_state_rsi_overbought, action_buy, mock_account_1)
    print(f"在狀態 (RSI 超買) 執行買入動作的懲罰: {reward_rsi_overbought_buy_penalty:.4f}")

    # 測試 MACD 金叉時賣出 (懲罰)
    reward_macd_golden_cross_sell_penalty = expert_feedback.calculate_reward(mock_curr_state_macd_golden_cross, action_sell, mock_account_1, previous_state=mock_prev_state_macd_golden_cross)
    print(f"在狀態 (MACD 金叉) 執行賣出動作的懲罰: {reward_macd_golden_cross_sell_penalty:.4f}")

    # 測試 MACD 死叉時買入 (懲罰)
    reward_macd_death_cross_buy_penalty = expert_feedback.calculate_reward(mock_curr_state_macd_death_cross, action_buy, mock_account_1, previous_state=mock_prev_state_macd_death_cross)
    print(f"在狀態 (MACD 死叉) 執行買入動作的懲罰: {reward_macd_death_cross_buy_penalty:.4f}")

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
