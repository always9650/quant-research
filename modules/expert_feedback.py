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

    def _evaluate_rule(self, rule: Dict[str, Any], current_state: pd.Series, action: int, account_info: Dict[str, Any]) -> float:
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

        # 範例：基於 K 線型態的獎勵 (需要更複雜的型態識別邏輯)
        elif rule_type == 'candlestick_pattern_reward':
            # 假設有一個函數可以識別 K 線型態
            # pattern = self._identify_candlestick_pattern(current_state)
            # if pattern == 'bullish_engulfing' and action == 1:
            #     reward += rule.get('reward', 0.2)
            pass # 待實現 K 線型態識別邏輯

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
            rule_reward = self._evaluate_rule(rule, current_state, action, account_info)
            total_expert_reward += rule_reward

        # 可以根據 reward_weights 進一步加權或組合不同來源的獎勵
        # 例如，如果 trading_environment 也計算了一個基礎獎勵，可以在這裡與專家獎勵結合
        # if 'base_reward' in account_info and 'base_reward_weight' in self.reward_weights:
        #     total_expert_reward += account_info['base_reward'] * self.reward_weights['base_reward_weight']

        return total_expert_reward

    # 可以添加更多輔助方法，例如 K 線型態識別
    # def _identify_candlestick_pattern(self, state: pd.Series) -> Optional[str]:
    #     """
    #     根據 K 線數據識別特定的型態。
    #     Args:
    #         state (pd.Series): 包含 OHLC 數據的市場狀態。
    #     Returns:
    #         Optional[str]: 識別到的 K 線型態名稱，如果沒有則為 None。
    #     """
    #     # 實現 K 線型態識別邏輯
    #     pass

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
            {'type': 'trade_profit_factor', 'weight': 0.005, 'penalty_weight': 0.01}
        ]
    }

    expert_feedback = ExpertFeedback(expert_config)

    # 模擬市場狀態和帳戶資訊
    mock_state_1 = pd.Series({'RSI': 25, 'MACD': 0.5, 'MACD_Signal': 0.3, 'Close': 100})
    mock_account_1 = {'cash': 10000, 'current_profit_loss': 50}
    action_buy = 1 # 買入

    reward_1 = expert_feedback.calculate_reward(mock_state_1, action_buy, mock_account_1)
    print(f"在狀態 1 (RSI 超賣, MACD 金叉, 盈利 50) 執行買入動作的獎勵: {reward_1:.4f}")

    mock_state_2 = pd.Series({'RSI': 70, 'MACD': -0.2, 'MACD_Signal': 0.1, 'Close': 105})
    mock_account_2 = {'cash': 10050, 'current_profit_loss': -20}
    action_sell = 2 # 賣出

    reward_2 = expert_feedback.calculate_reward(mock_state_2, action_sell, mock_account_2)
    print(f"在狀態 2 (RSI 超買, MACD 死叉, 虧損 20) 執行賣出動作的獎勵: {reward_2:.4f}")

    mock_state_3 = pd.Series({'RSI': 45, 'MACD': 0.1, 'MACD_Signal': 0.1, 'Close': 102})
    mock_account_3 = {'cash': 10020, 'current_profit_loss': 0}
    action_hold = 0 # 持有

    reward_3 = expert_feedback.calculate_reward(mock_state_3, action_hold, mock_account_3)
    print(f"在狀態 3 (RSI 中性, MACD 平穩, 無盈虧) 執行持有動作的獎勵: {reward_3:.4f}")
