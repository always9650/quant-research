import pandas as pd
import numpy as np
from typing import Dict, Any, List, Optional

# 假設 params 模組存在並包含超參數
# from modules.params import Hyperparameters 

class ExpertFeedback:
    """
    根據預設的專家策略規則計算強化學習模型的獎勵。
    這些規則基於 K 線型態學和技術分析機制。
    """
    def __init__(self, config: Dict[str, Any]):
        """
        初始化 ExpertFeedback 模組。
        載入並配置專家規則。

        Args:
            config (Dict[str, Any]): 包含專家規則配置的字典。
                                     例如：{'reward_weights': {'profit_factor': 0.5, 'rsi_signal': 0.3},
                                            'rules': [{'type': 'rsi_oversold_buy', 'threshold': 30, 'reward': 0.1},
                                                      {'type': 'macd_cross_buy', 'reward': 0.15}]}
        """
        self.config = config
        self.reward_weights = config.get('reward_weights', {})
        self.rules = config.get('rules', [])
        # 可以根據需要初始化技術分析工具或 K 線型態識別器
        # self._init_technical_indicators() 

    def _evaluate_rule(self, rule: Dict[str, Any], current_state: pd.Series, action: int, account_info: Dict[str, Any],
                        previous_state: Optional[pd.Series] = None, previous_previous_state: Optional[pd.Series] = None) -> float:
        """
        評估單一專家規則並返回其對應的獎勵。
        這是一個抽象方法，具體實現將根據規則類型而定。

        Args:
            rule (Dict[str, Any]): 單一專家規則的配置。
            current_state (pd.Series): 當前的市場狀態特徵 (由 dataprocess.py 提供)。
            action (int): 模型採取的交易動作 (例如：0=持有, 1=買入, 2=賣出)。
            account_info (Dict[str, Any]): 當前的帳戶資訊 (例如：現金、持倉、損益)。

        Returns:
            float: 該規則產生的獎勵值 (正值為獎勵，負值為懲罰)。
        """
        reward = 0.0
        rule_type = rule.get('type')

        # 範例：基於 RSI 超賣的買入信號
        if rule_type == 'rsi_oversold_buy':
            rsi_threshold = rule.get('threshold', 30)
            if 'RSI' in current_state and current_state['RSI'] < rsi_threshold and action == 1: # 假設 action 1 是買入
                reward += rule.get('reward', 0.1)
            elif 'RSI' in current_state and current_state['RSI'] < rsi_threshold and action == 2: # 假設 action 2 是賣出
                reward -= rule.get('penalty', 0.05) # 如果在超賣時賣出，給予懲罰

        # 範例：基於 MACD 金叉的買入信號
        elif rule_type == 'macd_cross_buy':
            # 假設 current_state 包含 MACD 和 MACD_Signal
            if 'MACD' in current_state and 'MACD_Signal' in current_state:
                # 需要前一個狀態來判斷金叉
                # 這裡簡化為如果 MACD > MACD_Signal 且模型買入
                if current_state['MACD'] > current_state['MACD_Signal'] and action == 1:
                    reward += rule.get('reward', 0.15)
                elif current_state['MACD'] < current_state['MACD_Signal'] and action == 1:
                    reward -= rule.get('penalty', 0.07)

        # 基於 K 線型態的獎勵
        elif rule_type == 'candlestick_pattern':
            # 確保 previous_state 存在，因為許多型態需要兩根 K 線
            if previous_state is not None:
                pattern = self._identify_candlestick_pattern(current_state, previous_state)
                if pattern is not None:
                    # 規則配置範例: {'type': 'candlestick_pattern', 'pattern_type': 'hammer', 'reward_on_action': 1, 'penalty_on_action': 2, 'reward_value': 0.2, 'penalty_value': 0.1}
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
                    # 對於十字星型態，可能需要更中性的處理或根據趨勢判斷
                    elif pattern == 'doji':
                        # 如果是 doji 且規則有定義 doji 的獎勵/懲罰
                        doji_reward_action = rule.get('doji_reward_on_action')
                        doji_penalty_action = rule.get('doji_penalty_on_action')
                        doji_reward_value = rule.get('doji_reward_value', 0.0)
                        doji_penalty_value = rule.get('doji_penalty_value', 0.0)

                        if action == doji_reward_action:
                            reward += doji_reward_value
                        elif action == doji_penalty_action:
                            reward -= doji_penalty_value

        # 範例：基於交易盈虧的獎勵 (這部分通常由 trading_environment 計算，但專家回饋可以加權)
        elif rule_type == 'trade_profit_factor':
            # 假設 account_info 包含 'current_profit_loss'
            if 'current_profit_loss' in account_info:
                profit_loss = account_info['current_profit_loss']
                if profit_loss > 0:
                    reward += profit_loss * rule.get('weight', 0.01) # 根據盈虧給予獎勵
                else:
                    reward += profit_loss * rule.get('penalty_weight', 0.02) # 根據虧損給予懲罰

        return reward

    def calculate_reward(self,
                         current_state: pd.Series,
                         action: int,
                         account_info: Dict[str, Any],
                         previous_state: Optional[pd.Series] = None,
                         previous_previous_state: Optional[pd.Series] = None, # 新增
                         current_price: Optional[float] = None,
                         open_positions: Optional[List[Dict[str, Any]]] = None) -> float:
        """
        根據專家規則計算總獎勵。

        Args:
            current_state (pd.Series): 當前的市場狀態特徵 (由 dataprocess.py 提供)。
            action (int): 模型採取的交易動作 (例如：0=持有, 1=買入, 2=賣出)。
            account_info (Dict[str, Any]): 當前的帳戶資訊 (例如：現金、持倉、損益)。
            previous_state (Optional[pd.Series]): 前一個時間步的市場狀態特徵。
            current_price (Optional[float]): 當前資產價格。
            open_positions (Optional[List[Dict[str, Any]]]): 當前持倉資訊。

        Returns:
            float: 根據所有專家規則計算出的總獎勵。
        """
        total_expert_reward = 0.0

        for rule in self.rules:
            rule_reward = self._evaluate_rule(rule, current_state, action, account_info, previous_state, previous_previous_state)
            total_expert_reward += rule_reward

        # 可以根據 reward_weights 進一步加權或組合不同來源的獎勵
        # 例如，如果 trading_environment 也計算了一個基礎獎勵，可以在這裡與專家獎勵結合
        # if 'base_reward' in account_info and 'base_reward_weight' in self.reward_weights:
        #     total_expert_reward += account_info['base_reward'] * self.reward_weights['base_reward_weight']

        return total_expert_reward

    # 可以添加更多輔助方法，例如 K 線型態識別
    def _get_ohlc(self, state: pd.Series) -> Dict[str, float]:
        """從狀態中提取 OHLC 數據。"""
        return {
            'Open': state.get('Open'),
            'High': state.get('High'),
            'Low': state.get('Low'),
            'Close': state.get('Close')
        }

    def _is_doji(self, ohlc: Dict[str, float], tolerance: float = 0.001) -> bool:
        """判斷是否為十字星。"""
        if None in ohlc.values(): return False
        return abs(ohlc['Open'] - ohlc['Close']) <= (ohlc['High'] - ohlc['Low']) * tolerance

    def _is_hammer(self, ohlc: Dict[str, float]) -> bool:
        """判斷是否為錘子線。"""
        if None in ohlc.values(): return False
        body = abs(ohlc['Open'] - ohlc['Close'])
        lower_shadow = min(ohlc['Open'], ohlc['Close']) - ohlc['Low']
        upper_shadow = ohlc['High'] - max(ohlc['Open'], ohlc['Close'])
        # 實體小，下影線長，上影線很短或沒有
        return body < (ohlc['High'] - ohlc['Low']) * 0.2 and \
               lower_shadow >= 2 * body and \
               upper_shadow < body

    def _is_inverted_hammer(self, ohlc: Dict[str, float]) -> bool:
        """判斷是否為倒錘子線。"""
        if None in ohlc.values(): return False
        body = abs(ohlc['Open'] - ohlc['Close'])
        lower_shadow = min(ohlc['Open'], ohlc['Close']) - ohlc['Low']
        upper_shadow = ohlc['High'] - max(ohlc['Open'], ohlc['Close'])
        # 實體小，上影線長，下影線很短或沒有
        return body < (ohlc['High'] - ohlc['Low']) * 0.2 and \
               upper_shadow >= 2 * body and \
               lower_shadow < body

    def _is_bullish_engulfing(self, prev_ohlc: Dict[str, float], curr_ohlc: Dict[str, float]) -> bool:
        """判斷是否為看漲吞噬。"""
        if None in prev_ohlc.values() or None in curr_ohlc.values(): return False
        # 前一根是陰線，當前是陽線
        return prev_ohlc['Close'] < prev_ohlc['Open'] and \
               curr_ohlc['Close'] > curr_ohlc['Open'] and \
               curr_ohlc['Open'] < prev_ohlc['Close'] and \
               curr_ohlc['Close'] > prev_ohlc['Open']

    def _is_bearish_engulfing(self, prev_ohlc: Dict[str, float], curr_ohlc: Dict[str, float]) -> bool:
        """判斷是否為看跌吞噬。"""
        if None in prev_ohlc.values() or None in curr_ohlc.values(): return False
        # 前一根是陽線，當前是陰線
        return prev_ohlc['Close'] > prev_ohlc['Open'] and \
               curr_ohlc['Close'] < curr_ohlc['Open'] and \
               curr_ohlc['Open'] > prev_ohlc['Close'] and \
               curr_ohlc['Close'] < prev_ohlc['Open']

    def _is_piercing_pattern(self, prev_ohlc: Dict[str, float], curr_ohlc: Dict[str, float]) -> bool:
        """判斷是否為刺穿型態。"""
        if None in prev_ohlc.values() or None in curr_ohlc.values(): return False
        # 前一根是陰線，當前是陽線
        return prev_ohlc['Close'] < prev_ohlc['Open'] and \
               curr_ohlc['Close'] > curr_ohlc['Open'] and \
               curr_ohlc['Open'] < prev_ohlc['Low'] and \
               curr_ohlc['Close'] > (prev_ohlc['Open'] + prev_ohlc['Close']) / 2 and \
               curr_ohlc['Close'] < prev_ohlc['Open']

    def _is_dark_cloud_cover(self, prev_ohlc: Dict[str, float], curr_ohlc: Dict[str, float]) -> bool:
        """判斷是否為烏雲罩頂。"""
        if None in prev_ohlc.values() or None in curr_ohlc.values(): return False
        # 前一根是陽線，當前是陰線
        return prev_ohlc['Close'] > prev_ohlc['Open'] and \
               curr_ohlc['Close'] < curr_ohlc['Open'] and \
               curr_ohlc['Open'] > prev_ohlc['High'] and \
               curr_ohlc['Close'] < (prev_ohlc['Open'] + prev_ohlc['Close']) / 2 and \
               curr_ohlc['Close'] > prev_ohlc['Open']

    def _is_morning_star(self, ohlc1: Dict[str, float], ohlc2: Dict[str, float], ohlc3: Dict[str, float]) -> bool:
        """判斷是否為晨星型態 (三根 K 線)。"""
        if None in ohlc1.values() or None in ohlc2.values() or None in ohlc3.values(): return False
        # 1. 第一根是長陰線
        is_first_bearish = ohlc1['Close'] < ohlc1['Open'] and abs(ohlc1['Open'] - ohlc1['Close']) > (ohlc1['High'] - ohlc1['Low']) * 0.6
        # 2. 第二根是小實體線 (陽線或陰線)，通常跳空低開
        is_second_small_body = abs(ohlc2['Open'] - ohlc2['Close']) < (ohlc2['High'] - ohlc2['Low']) * 0.3
        is_second_gap_down = ohlc2['Open'] < ohlc1['Close'] and ohlc2['Close'] < ohlc1['Close']
        # 3. 第三根是長陽線，收盤價深入第一根陰線實體
        is_third_bullish = ohlc3['Close'] > ohlc3['Open'] and abs(ohlc3['Open'] - ohlc3['Close']) > (ohlc3['High'] - ohlc3['Low']) * 0.6
        is_third_penetrate = ohlc3['Close'] > (ohlc1['Open'] + ohlc1['Close']) / 2

        return is_first_bearish and is_second_small_body and is_second_gap_down and is_third_bullish and is_third_penetrate

    def _is_evening_star(self, ohlc1: Dict[str, float], ohlc2: Dict[str, float], ohlc3: Dict[str, float]) -> bool:
        """判斷是否為黃昏星型態 (三根 K 線)。"""
        if None in ohlc1.values() or None in ohlc2.values() or None in ohlc3.values(): return False
        # 1. 第一根是長陽線
        is_first_bullish = ohlc1['Close'] > ohlc1['Open'] and abs(ohlc1['Open'] - ohlc1['Close']) > (ohlc1['High'] - ohlc1['Low']) * 0.6
        # 2. 第二根是小實體線 (陽線或陰線)，通常跳空高開
        is_second_small_body = abs(ohlc2['Open'] - ohlc2['Close']) < (ohlc2['High'] - ohlc2['Low']) * 0.3
        is_second_gap_up = ohlc2['Open'] > ohlc1['Close'] and ohlc2['Close'] > ohlc1['Close']
        # 3. 第三根是長陰線，收盤價深入第一根陽線實體
        is_third_bearish = ohlc3['Close'] < ohlc3['Open'] and abs(ohlc3['Open'] - ohlc3['Close']) > (ohlc3['High'] - ohlc3['Low']) * 0.6
        is_third_penetrate = ohlc3['Close'] < (ohlc1['Open'] + ohlc1['Close']) / 2

        return is_first_bullish and is_second_small_body and is_second_gap_up and is_third_bearish and is_third_penetrate

    def _identify_candlestick_pattern(self, current_state: pd.Series, previous_state: Optional[pd.Series] = None, previous_previous_state: Optional[pd.Series] = None) -> Optional[str]:
        """
        根據 K 線數據識別特定的型態。
        Args:
            current_state (pd.Series): 包含當前 OHLC 數據的市場狀態。
            previous_state (Optional[pd.Series]): 包含前一根 OHLC 數據的市場狀態。
            previous_previous_state (Optional[pd.Series]): 包含前兩根 OHLC 數據的市場狀態。
        Returns:
            Optional[str]: 識別到的 K 線型態名稱，如果沒有則為 None。
        """
        curr_ohlc = self._get_ohlc(current_state)
        if None in curr_ohlc.values():
            return None

        # 單根 K 線型態
        if self._is_doji(curr_ohlc):
            return 'doji'
        if self._is_hammer(curr_ohlc):
            return 'hammer'
        if self._is_inverted_hammer(curr_ohlc):
            return 'inverted_hammer'

        # 兩根 K 線型態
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

            # 三根 K 線型態
            if previous_previous_state is not None:
                prev_prev_ohlc = self._get_ohlc(previous_previous_state)
                if None in prev_prev_ohlc.values():
                    return None

                if self._is_morning_star(prev_prev_ohlc, prev_ohlc, curr_ohlc):
                    return 'morning_star'
                if self._is_evening_star(prev_prev_ohlc, prev_ohlc, curr_ohlc):
                    return 'evening_star'

        return None

# 範例使用 (在實際應用中，config 會從 params.py 或其他配置載入)
if __name__ == "__main__":
    # 模擬配置
    expert_config = {
        'reward_weights': {
            'profit_factor': 0.6,
            'rsi_signal': 0.4
        },
        'rules': [
            {'type': 'rsi_oversold_buy', 'threshold': 30, 'reward': 0.1, 'penalty': 0.05},
            {'type': 'macd_cross_buy', 'reward': 0.15, 'penalty': 0.07},
            {'type': 'trade_profit_factor', 'weight': 0.005, 'penalty_weight': 0.01},
            # 新增 K 線型態規則範例
            {'type': 'candlestick_pattern', 'pattern_type': 'hammer', 'reward_on_action': 1, 'penalty_on_action': 2, 'reward_value': 0.2, 'penalty_value': 0.1},
            {'type': 'candlestick_pattern', 'pattern_type': 'bullish_engulfing', 'reward_on_action': 1, 'penalty_on_action': 2, 'reward_value': 0.3, 'penalty_value': 0.15},
            {'type': 'candlestick_pattern', 'pattern_type': 'bearish_engulfing', 'reward_on_action': 2, 'penalty_on_action': 1, 'reward_value': 0.3, 'penalty_value': 0.15},
            {'type': 'candlestick_pattern', 'pattern_type': 'doji', 'doji_reward_on_action': 0, 'doji_penalty_on_action': 1, 'doji_reward_value': 0.05, 'doji_penalty_value': 0.05}, # Doji 在持有時獎勵，買入時懲罰
            {'type': 'candlestick_pattern', 'pattern_type': 'morning_star', 'reward_on_action': 1, 'penalty_on_action': 2, 'reward_value': 0.4, 'penalty_value': 0.2},
            {'type': 'candlestick_pattern', 'pattern_type': 'evening_star', 'reward_on_action': 2, 'penalty_on_action': 1, 'reward_value': 0.4, 'penalty_value': 0.2}
        ]
    }

    expert_feedback = ExpertFeedback(expert_config)

    # 模擬市場狀態和帳戶資訊
    mock_state_1 = pd.Series({'RSI': 25, 'MACD': 0.5, 'MACD_Signal': 0.3, 'Close': 100})
    mock_account_1 = {'cash': 10000, 'current_profit_loss': 50}
    action_buy = 1 # 買入
    action_sell = 2 # 賣出
    action_hold = 0 # 持有

    reward_1 = expert_feedback.calculate_reward(mock_state_1, action_buy, mock_account_1, previous_state=None, previous_previous_state=None)
    print(f"在狀態 1 (RSI 超賣, MACD 金叉, 盈利 50) 執行買入動作的獎勵: {reward_1:.4f}")

    mock_state_2 = pd.Series({'RSI': 70, 'MACD': -0.2, 'MACD_Signal': 0.1, 'Close': 105})
    mock_account_2 = {'cash': 10050, 'current_profit_loss': -20}
    reward_2 = expert_feedback.calculate_reward(mock_state_2, action_sell, mock_account_2, previous_state=None, previous_previous_state=None)
    print(f"在狀態 2 (RSI 超買, MACD 死叉, 虧損 20) 執行賣出動作的獎勵: {reward_2:.4f}")

    mock_state_3 = pd.Series({'RSI': 45, 'MACD': 0.1, 'MACD_Signal': 0.1, 'Close': 102})
    mock_account_3 = {'cash': 10020, 'current_profit_loss': 0}
    reward_3 = expert_feedback.calculate_reward(mock_state_3, action_hold, mock_account_3, previous_state=None, previous_previous_state=None)
    print(f"在狀態 3 (RSI 中性, MACD 平穩, 無盈虧) 執行持有動作的獎勵: {reward_3:.4f}")

    # 模擬 K 線型態測試
    print("\n--- K 線型態測試 ---")

    # 錘子線 (Hammer) - 預期買入獎勵
    mock_prev_state_hammer = pd.Series({'Open': 105, 'High': 106, 'Low': 98, 'Close': 100}) # 陰線
    mock_curr_state_hammer = pd.Series({'Open': 99, 'High': 100, 'Low': 95, 'Close': 99.5}) # 錘子線
    reward_hammer_buy = expert_feedback.calculate_reward(mock_curr_state_hammer, action_buy, mock_account_1, previous_state=mock_prev_state_hammer, previous_previous_state=None)
    print(f"錘子線出現時執行買入動作的獎勵: {reward_hammer_buy:.4f}")
    reward_hammer_sell = expert_feedback.calculate_reward(mock_curr_state_hammer, action_sell, mock_account_1, previous_state=mock_prev_state_hammer, previous_previous_state=None)
    print(f"錘子線出現時執行賣出動作的獎勵: {reward_hammer_sell:.4f}")

    # 看漲吞噬 (Bullish Engulfing) - 預期買入獎勵
    mock_prev_state_be = pd.Series({'Open': 100, 'High': 102, 'Low': 98, 'Close': 98}) # 陰線
    mock_curr_state_be = pd.Series({'Open': 97, 'High': 103, 'Low': 97, 'Close': 102}) # 陽線吞噬
    reward_be_buy = expert_feedback.calculate_reward(mock_curr_state_be, action_buy, mock_account_1, previous_state=mock_prev_state_be, previous_previous_state=None)
    print(f"看漲吞噬出現時執行買入動作的獎勵: {reward_be_buy:.4f}")

    # 看跌吞噬 (Bearish Engulfing) - 預期賣出獎勵
    mock_prev_state_beng = pd.Series({'Open': 100, 'High': 102, 'Low': 98, 'Close': 102}) # 陽線
    mock_curr_state_beng = pd.Series({'Open': 103, 'High': 103, 'Low': 97, 'Close': 98}) # 陰線吞噬
    reward_beng_sell = expert_feedback.calculate_reward(mock_curr_state_beng, action_sell, mock_account_1, previous_state=mock_prev_state_beng, previous_previous_state=None)
    print(f"看跌吞噬出現時執行賣出動作的獎勵: {reward_beng_sell:.4f}")

    # 十字星 (Doji) - 預期持有獎勵，買入懲罰
    mock_prev_state_doji = pd.Series({'Open': 100, 'High': 101, 'Low': 99, 'Close': 100.5})
    mock_curr_state_doji = pd.Series({'Open': 100, 'High': 101, 'Low': 99, 'Close': 100.0005}) # 十字星
    reward_doji_hold = expert_feedback.calculate_reward(mock_curr_state_doji, action_hold, mock_account_1, previous_state=mock_prev_state_doji, previous_previous_state=None)
    print(f"十字星出現時執行持有動作的獎勵: {reward_doji_hold:.4f}")
    reward_doji_buy = expert_feedback.calculate_reward(mock_curr_state_doji, action_buy, mock_account_1, previous_state=mock_prev_state_doji, previous_previous_state=None)
    print(f"十字星出現時執行買入動作的獎勵: {reward_doji_buy:.4f}")

    # 晨星 (Morning Star) - 預期買入獎勵
    mock_prev_prev_state_ms = pd.Series({'Open': 105, 'High': 106, 'Low': 98, 'Close': 99}) # 長陰線
    mock_prev_state_ms = pd.Series({'Open': 98, 'High': 99, 'Low': 97, 'Close': 98.5}) # 小實體線 (跳空低開)
    mock_curr_state_ms = pd.Series({'Open': 99, 'High': 104, 'Low': 99, 'Close': 103}) # 長陽線
    reward_ms_buy = expert_feedback.calculate_reward(mock_curr_state_ms, action_buy, mock_account_1, previous_state=mock_prev_state_ms, previous_previous_state=mock_prev_prev_state_ms)
    print(f"晨星出現時執行買入動作的獎勵: {reward_ms_buy:.4f}")

    # 黃昏星 (Evening Star) - 預期賣出獎勵
    mock_prev_prev_state_es = pd.Series({'Open': 99, 'High': 106, 'Low': 98, 'Close': 105}) # 長陽線
    mock_prev_state_es = pd.Series({'Open': 106, 'High': 107, 'Low': 105, 'Close': 105.5}) # 小實體線 (跳空高開)
    mock_curr_state_es = pd.Series({'Open': 105, 'High': 105, 'Low': 100, 'Close': 101}) # 長陰線
    reward_es_sell = expert_feedback.calculate_reward(mock_curr_state_es, action_sell, mock_account_1, previous_state=mock_prev_state_es, previous_previous_state=mock_prev_prev_state_es)
    print(f"黃昏星出現時執行賣出動作的獎勵: {reward_es_sell:.4f}")
