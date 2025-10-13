import pandas as pd
import numpy as np
from datetime import datetime
from typing import Dict, Any, List
from modules.params import Hyperparameters

class PerformanceMetrics:
    """
    負責計算量化交易策略的各項績效指標。
    """

    def __init__(self,
                 initial_cash: float,
                 hyperparameters: Hyperparameters,
                 Buy: int, Sell: int, Hold: int):
        """
        初始化績效指標計算器。

        Args:
            initial_cash (float): 初始現金。
            hyperparameters (Hyperparameters): 超參數實例，包含 annual_risk_free_rate。
            Buy (int): Buy action constant.
            Sell (int): Sell action constant.
            Hold (int): Hold action constant.
        """
        self.initial_cash = initial_cash
        self.trade_log: List[Dict[str, Any]] = []
        self.portfolio_value_history: np.ndarray = np.array([])
        self.dates: pd.DatetimeIndex = pd.DatetimeIndex([])
        self.hyperparameters = hyperparameters
        self.risk_free_rate = self.hyperparameters.annual_risk_free_rate
        
        self.Buy = Buy
        self.Sell = Sell
        self.Hold = Hold
        

    def _calculate_daily_returns(self) -> pd.Series:
        """
        計算每日收益率。
        """
        portfolio_series = pd.Series(self.portfolio_value_history, index=self.dates)
        portfolio_series = portfolio_series.groupby(portfolio_series.index.date).last()
        portfolio_series.index = pd.to_datetime(portfolio_series.index)

        daily_returns = portfolio_series.pct_change().dropna()
        return daily_returns

    def calculate_cagr(self) -> float:
        """
        計算年化報酬率 (CAGR)。
        """
        if len(self.portfolio_value_history) < 2:
            return 0.0

        start_date = self.dates.min()
        end_date = self.dates.max()
        
        delta_years = (end_date - start_date).days / 365.25
        
        if delta_years <= 0:
            return 0.0

        final_value = self.portfolio_value_history[-1]
        
        if self.initial_cash <= 0:
            return 0.0

        cagr = ((final_value / self.initial_cash) ** (1 / delta_years)) - 1
        return cagr

    def calculate_max_drawdown(self) -> float:
        """
        計算最大回撤 (Max Drawdown)。
        """
        if len(self.portfolio_value_history) < 2:
            return 0.0

        portfolio_series = pd.Series(self.portfolio_value_history)
        
        peak = portfolio_series.expanding(min_periods=1).max()
        drawdown = (portfolio_series - peak) / peak
        max_drawdown = drawdown.min()
        return abs(max_drawdown)

    def calculate_sharpe_ratio(self) -> float:
        """
        計算夏普比率 (Sharpe Ratio)。
        """
        if len(self.daily_returns) < 2:
            return 0.0

        daily_risk_free_rate = (1 + self.risk_free_rate) ** (1/252) - 1

        excess_returns = self.daily_returns - daily_risk_free_rate
        
        avg_excess_return = excess_returns.mean()
        std_excess_return = excess_returns.std()

        if std_excess_return == 0:
            return 0.0

        sharpe_ratio = avg_excess_return / std_excess_return
        annualized_sharpe_ratio = sharpe_ratio * np.sqrt(252)
        return annualized_sharpe_ratio

    def calculate_sortino_ratio(self) -> float:
        """
        計算索提諾比率 (Sortino Ratio)。
        """
        if len(self.daily_returns) < 2:
            return 0.0

        daily_risk_free_rate = (1 + self.risk_free_rate) ** (1/252) - 1

        excess_returns = self.daily_returns - daily_risk_free_rate
        
        downside_returns = excess_returns[excess_returns < 0]
        
        if len(downside_returns) == 0:
            return float('inf') if excess_returns.mean() > 0 else 0.0

        downside_std = downside_returns.std()

        if downside_std == 0:
            return float('inf') if excess_returns.mean() > 0 else 0.0

        sortino_ratio = excess_returns.mean() / downside_std
        annualized_sortino_ratio = sortino_ratio * np.sqrt(252)
        return annualized_sortino_ratio

    def _analyze_trades(self) -> List[Dict[str, Any]]:
        """
        分析交易日誌，識別完整的買賣對，並計算每筆交易的盈虧和持倉時間。
        """
        analyzed_trades = []
        open_positions = {}

        for log in self.trade_log:
            action_type = log["action_type"]
            trade_success = log["trade_success"]
            current_price = log["current_price"]
            trade_amount = log["trade_amount"]
            datetime_obj = log["datetime"]
            step = log["step"]

            stock_id = "default_stock"

            if action_type == self.Buy and trade_success:
                open_positions[stock_id] = {
                    "entry_price": current_price,
                    "entry_time": datetime_obj,
                    "entry_step": step,
                    "amount": trade_amount
                }
            elif action_type == self.Sell and trade_success: # 修正 action_type 判斷
                if stock_id in open_positions:
                    buy_info = open_positions.pop(stock_id)
                    entry_price = buy_info["entry_price"]
                    entry_time = buy_info["entry_time"]
                    entry_step = buy_info["entry_step"]
                    amount = buy_info["amount"]

                    profit_loss = (current_price - entry_price) * amount
                    holding_time_days = (datetime_obj - entry_time).total_seconds() / (24 * 3600)
                    
                    analyzed_trades.append({
                        "entry_time": entry_time,
                        "exit_time": datetime_obj,
                        "entry_price": entry_price,
                        "exit_price": current_price,
                        "amount": amount,
                        "profit_loss": profit_loss,
                        "holding_time_days": holding_time_days,
                        "is_win": profit_loss > 0
                    })
        return analyzed_trades

    def calculate_profit_loss_ratio(self) -> float:
        """
        計算盈虧比 (Profit/Loss Ratio)。
        """
        if not self.trade_analysis:
            return 0.0

        total_profit = sum(t["profit_loss"] for t in self.trade_analysis if t["profit_loss"] > 0)
        total_loss = sum(abs(t["profit_loss"]) for t in self.trade_analysis if t["profit_loss"] < 0)

        if total_loss == 0:
            return float('inf') if total_profit > 0 else 0.0
        
        return total_profit / total_loss

    def calculate_win_rate(self) -> float:
        """
        計算勝率 (Win Rate)。
        """
        if not self.trade_analysis:
            return 0.0

        num_wins = sum(1 for t in self.trade_analysis if t["is_win"])
        total_trades = len(self.trade_analysis)
        
        return num_wins / total_trades

    def calculate_average_holding_time(self) -> float:
        """
        計算平均持倉時間 (以天為單位)。
        """
        if not self.trade_analysis:
            return 0.0

        total_holding_time = sum(t["holding_time_days"] for t in self.trade_analysis)
        total_trades = len(self.trade_analysis)
        
        return total_holding_time / total_trades

    def calculate_metrics(self,
                          trade_log: List[Dict[str, Any]],
                          portfolio_value_history: List[float], 
                          dates: pd.DatetimeIndex,) -> Dict[str, Any]: # 更名 get_all_metrics 為 calculate_metrics
        """
        計算並返回所有績效指標。
        Args:
            trade_log (List[Dict[str, Any]]): 交易環境記錄的交易日誌。
            portfolio_value_history (List[float]): 每個時間步的投資組合價值歷史。
            dates (pd.DatetimeIndex): 環境中對應的日期時間索引。
        """

        self.trade_log = trade_log
        self.portfolio_value_history = np.array(portfolio_value_history)
        self.dates = dates

        if len(self.portfolio_value_history) != len(self.dates):
            min_len = min(len(self.portfolio_value_history), len(self.dates))
            self.portfolio_value_history = self.portfolio_value_history[:min_len]
            self.dates = self.dates[:min_len]
            if len(self.portfolio_value_history) == 0:
                self.portfolio_value_history = np.array([self.initial_cash])
                self.dates = pd.DatetimeIndex([self.dates[0]]) if len(self.dates) > 0 else pd.DatetimeIndex([datetime.now()])
            
        self.daily_returns = self._calculate_daily_returns()
        self.trade_analysis = self._analyze_trades()

        metrics = {
            "CAGR": self.calculate_cagr(),
            "Max Drawdown": self.calculate_max_drawdown(),
            "Sharpe Ratio": self.calculate_sharpe_ratio(),
            "Sortino Ratio": self.calculate_sortino_ratio(),
            "profit_factor": self.calculate_profit_loss_ratio(), # Changed key from "Profit/Loss Ratio" to "profit_factor"
            "Win Rate": self.calculate_win_rate(),
            "Average Holding Time (Days)": self.calculate_average_holding_time(),
            "Total Trades": len(self.trade_analysis),
            "Daily returns": self.daily_returns,
            "Trade analysis": self.trade_analysis,
        }
        return metrics

# 範例使用
if __name__ == "__main__":
    # 模擬數據
    initial_cash = 10000.0
    
    # 模擬交易日誌
    # 假設 Buy = 1, Sell = 0, Hold = -1
    # 假設 trade_success = True
    mock_trade_log = [
        {"step": 0, "datetime": datetime(2023, 1, 1), "action_type": 1, "trade_success": True, "trade_amount": 10, "current_cash": 9000, "current_position": 10, "current_price": 100},
        {"step": 1, "datetime": datetime(2023, 1, 2), "action_type": -1, "trade_success": True, "trade_amount": 0, "current_cash": 9000, "current_position": 10, "current_price": 101},
        {"step": 2, "datetime": datetime(2023, 1, 3), "action_type": 0, "trade_success": True, "trade_amount": 10, "current_cash": 10050, "current_position": 0, "current_price": 105}, # 盈利交易
        {"step": 3, "datetime": datetime(2023, 1, 4), "action_type": 1, "trade_success": True, "trade_amount": 5, "current_cash": 9550, "current_position": 5, "current_price": 100},
        {"step": 4, "datetime": datetime(2023, 1, 5), "action_type": -1, "trade_success": True, "trade_amount": 0, "current_cash": 9550, "current_position": 5, "current_price": 98},
        {"step": 5, "datetime": datetime(2023, 1, 6), "action_type": 0, "trade_success": True, "trade_amount": 5, "current_cash": 10000, "current_position": 0, "current_price": 90}, # 虧損交易
    ]

    # 模擬投資組合價值歷史
    mock_portfolio_value_history = [
        10000, # 2023-01-01
        10100, # 2023-01-02
        10050, # 2023-01-03
        9550,  # 2023-01-04
        9900,  # 2023-01-05
        10000  # 2023-01-06
    ]
    
    # 模擬日期
    mock_dates = pd.to_datetime([
        "2023-01-01", "2023-01-02", "2023-01-03",
        "2023-01-04", "2023-01-05", "2023-01-06"
    ])

    # 範例使用時，需要傳入 hyperparameters
    hp = Hyperparameters() # 創建一個 Hyperparameters 實例
    calculator = PerformanceMetrics(
        initial_cash=initial_cash,
        hyperparameters=hp, # 傳入 hyperparameters
        Buy=1, Sell=0, Hold=-1 # 傳入常量
    )

    metrics = calculator.calculate_metrics(
        trade_log=mock_trade_log,
        portfolio_value_history=mock_portfolio_value_history,
        dates=mock_dates
    )

    print("\n--- 模擬交易績效指標結果 ---")
    for key, value in metrics.items():
        if isinstance(value, float):
            print(f"- {key}: {value:.4f}")
        else:
            print(f"- {key}: {value}")

    # 測試邊界情況：只有一個數據點
    print("\n--- 測試邊界情況：單一數據點 ---")
    single_point_history = [initial_cash] # 只有初始現金
    single_point_dates = pd.to_datetime(["2023-01-01"])
    single_point_calculator = PerformanceMetrics(
        initial_cash=initial_cash,
        hyperparameters=hp,
        Buy=1, Sell=0, Hold=-1
    )
    single_metrics = single_point_calculator.calculate_metrics(
        trade_log=[], # 沒有交易
        portfolio_value_history=single_point_history,
        dates=single_point_dates
    )
    print("預期結果：CAGR, Max Drawdown, Sharpe Ratio, Sortino Ratio 應為 0.0 或 inf，Total Trades 為 0")
    for key, value in single_metrics.items():
        if isinstance(value, float):
            print(f"- {key}: {value:.4f}")
        else:
            print(f"- {key}: {value}")

    # 測試沒有交易的情況 (多個數據點，但沒有實際買賣)
    print("\n--- 測試邊界情況：沒有交易 (多個數據點) ---")
    no_trade_history = [10000, 10100, 10200, 10300, 10400] # 投資組合價值隨時間增長
    no_trade_dates = pd.to_datetime([
        "2023-01-01", "2023-01-02", "2023-01-03", "2023-01-04", "2023-01-05"
    ])
    no_trade_calculator = PerformanceMetrics(
        initial_cash=initial_cash,
        hyperparameters=hp,
        Buy=1, Sell=0, Hold=-1
    )
    no_trade_metrics = no_trade_calculator.calculate_metrics(
        trade_log=[], # 沒有交易
        portfolio_value_history=no_trade_history,
        dates=no_trade_dates
    )
    print("預期結果：Profit/Loss Ratio, Win Rate, Average Holding Time, Total Trades 應為 0.0 或 0")
    for key, value in no_trade_metrics.items():
        if isinstance(value, float):
            print(f"- {key}: {value:.4f}")
        else:
            print(f"- {key}: {value}")
