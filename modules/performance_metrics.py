import pandas as pd
import numpy as np
from datetime import datetime
from typing import Dict, Any, List
from modules.params import Hyperparameters

# ── Metric display name mapping (single definition, used by all callbacks) ──
METRIC_DISPLAY_NAMES: Dict[str, str] = {
    "sharpe_ratio": "Sharpe Ratio",
    "total_assets": "total_assets",
    "profit_factor": "profit_factor",
    "cagr": "CAGR",
    "max_drawdown": "Max Drawdown",
    "sortino_ratio": "Sortino Ratio",
    "win_rate": "Win Rate",
}


class PerformanceMetrics:
    """
    負責計算量化交易策略的各項績效指標。
    calculate_metrics() 是無狀態的：不在 self 上儲存臨時計算資料。
    """

    def __init__(self,
                 initial_cash: float,
                 hyperparameters: Hyperparameters,
                 Buy: int, Sell: int, Hold: int):
        self.initial_cash = initial_cash
        self.hyperparameters = hyperparameters
        self.risk_free_rate = self.hyperparameters.annual_risk_free_rate
        self.Buy = Buy
        self.Sell = Sell
        self.Hold = Hold

    # ── Private helpers (all take data as args, no instance state) ──────────

    def _calculate_daily_returns(self, portfolio_history: np.ndarray, dates: pd.DatetimeIndex) -> pd.Series:
        portfolio_series = pd.Series(portfolio_history, index=dates)
        portfolio_series = portfolio_series.groupby(portfolio_series.index.date).last()
        portfolio_series.index = pd.to_datetime(portfolio_series.index)
        return portfolio_series.pct_change().dropna()

    def _calculate_cagr(self, portfolio_history: np.ndarray, dates: pd.DatetimeIndex) -> float:
        if len(portfolio_history) < 2:
            return 0.0
        delta_years = (dates.max() - dates.min()).days / 365.25
        if delta_years <= 0 or self.initial_cash <= 0:
            return 0.0
        final_value = portfolio_history[-1]
        if final_value <= 0:
            return -1.0
        return float((final_value / self.initial_cash) ** (1 / delta_years) - 1)

    def _calculate_max_drawdown(self, portfolio_history: np.ndarray) -> float:
        if len(portfolio_history) < 2:
            return 0.0
        s = pd.Series(portfolio_history)
        peak = s.expanding(min_periods=1).max()
        return float(abs(((s - peak) / peak).min()))

    def _calculate_sharpe_ratio(self, daily_returns: pd.Series) -> float:
        if len(daily_returns) < 2:
            return 0.0
        rfr = (1 + self.risk_free_rate) ** (1 / 252) - 1
        excess = daily_returns - rfr
        std = excess.std()
        return float(excess.mean() / std * np.sqrt(252)) if std > 0 else 0.0

    def _calculate_sortino_ratio(self, daily_returns: pd.Series) -> float:
        if len(daily_returns) < 2:
            return 0.0
        rfr = (1 + self.risk_free_rate) ** (1 / 252) - 1
        excess = daily_returns - rfr
        downside = excess[excess < 0]
        if len(downside) == 0:
            return float('inf') if excess.mean() > 0 else 0.0
        std = downside.std()
        if std == 0:
            return float('inf') if excess.mean() > 0 else 0.0
        return float(excess.mean() / std * np.sqrt(252))

    def _analyze_trades(self, trade_log: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        analyzed_trades = []
        open_positions: Dict[str, Any] = {}
        for log in trade_log:
            action_type = log["action_type"]
            trade_success = log["trade_success"]
            current_price = log["current_price"]
            trade_amount = log["trade_amount"]
            datetime_obj = log["Date"]
            step = log["step"]
            stock_id = "default_stock"
            if action_type == self.Buy and trade_success:
                open_positions[stock_id] = {
                    "entry_price": current_price,
                    "entry_time": datetime_obj,
                    "entry_step": step,
                    "amount": trade_amount,
                }
            elif action_type == self.Sell and trade_success:
                if stock_id in open_positions:
                    buy_info = open_positions.pop(stock_id)
                    profit_loss = (current_price - buy_info["entry_price"]) * buy_info["amount"]
                    holding_days = (datetime_obj - buy_info["entry_time"]).total_seconds() / 86400
                    analyzed_trades.append({
                        "entry_time": buy_info["entry_time"],
                        "exit_time": datetime_obj,
                        "entry_price": buy_info["entry_price"],
                        "exit_price": current_price,
                        "amount": buy_info["amount"],
                        "profit_loss": profit_loss,
                        "holding_time_days": holding_days,
                        "is_win": profit_loss > 0,
                    })
        return analyzed_trades

    def _calculate_profit_loss_ratio(self, trade_analysis: List[Dict[str, Any]]) -> float:
        if not trade_analysis:
            return 0.0
        profit = sum(t["profit_loss"] for t in trade_analysis if t["profit_loss"] > 0)
        loss = sum(abs(t["profit_loss"]) for t in trade_analysis if t["profit_loss"] < 0)
        return profit / loss if loss > 0 else (float('inf') if profit > 0 else 0.0)

    def _calculate_win_rate(self, trade_analysis: List[Dict[str, Any]]) -> float:
        if not trade_analysis:
            return 0.0
        return sum(1 for t in trade_analysis if t["is_win"]) / len(trade_analysis)

    def _calculate_avg_holding_time(self, trade_analysis: List[Dict[str, Any]]) -> float:
        if not trade_analysis:
            return 0.0
        return sum(t["holding_time_days"] for t in trade_analysis) / len(trade_analysis)

    # ── Public API ───────────────────────────────────────────────────────────

    def calculate_metrics(self,
                          trade_log: List[Dict[str, Any]],
                          portfolio_value_history: List[float]) -> Dict[str, Any]:
        """
        計算並返回所有績效指標。無狀態：不修改 self 的任何屬性。
        """
        portfolio_history = np.array(portfolio_value_history, dtype=np.float64)
        dates = pd.DatetimeIndex([log['Date'] for log in trade_log]) if trade_log else pd.DatetimeIndex([])

        daily_returns = self._calculate_daily_returns(portfolio_history, dates) if len(dates) >= 2 else pd.Series([], dtype=float)
        trade_analysis = self._analyze_trades(trade_log)

        return {
            "CAGR": self._calculate_cagr(portfolio_history, dates),
            "Max Drawdown": self._calculate_max_drawdown(portfolio_history),
            "Sharpe Ratio": self._calculate_sharpe_ratio(daily_returns),
            "Sortino Ratio": self._calculate_sortino_ratio(daily_returns),
            "profit_factor": self._calculate_profit_loss_ratio(trade_analysis),
            "Win Rate": self._calculate_win_rate(trade_analysis),
            "Average Holding Time (Days)": self._calculate_avg_holding_time(trade_analysis),
            "Total Trades": len(trade_analysis),
            "total_assets": float(portfolio_history[-1]) if len(portfolio_history) > 0 else self.initial_cash,
            "Daily returns": daily_returns,
            "Trade analysis": trade_analysis,
        }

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
        portfolio_value_history=mock_portfolio_value_history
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
        portfolio_value_history=single_point_history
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
        portfolio_value_history=no_trade_history
    )
    print("預期結果：Profit/Loss Ratio, Win Rate, Average Holding Time, Total Trades 應為 0.0 或 0")
    for key, value in no_trade_metrics.items():
        if isinstance(value, float):
            print(f"- {key}: {value:.4f}")
        else:
            print(f"- {key}: {value}")
            print(f"- {key}: {value:.4f}")
