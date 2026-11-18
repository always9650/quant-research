import logging

import pandas as pd
import numpy as np
from datetime import datetime
from typing import Dict, Any, List, Optional
from scipy.stats import spearmanr
from modules.params import Hyperparameters
from modules.env.base_trading_env import LIQUIDATION_ACTION_TYPE

logger = logging.getLogger(__name__)

# ── Metric display name mapping (single definition, used by all callbacks) ──
METRIC_DISPLAY_NAMES: Dict[str, str] = {
    "sharpe_ratio": "Sharpe Ratio",
    "total_assets": "total_assets",
    "cagr": "CAGR",
    "max_drawdown": "Max Drawdown",
    "sortino_ratio": "Sortino Ratio",
    "win_rate": "Win Rate",
    "calmar_ratio": "Calmar Ratio",
    "ulcer_index": "Ulcer Index",
}

# Direction-diagnostic horizons (steps). h=5 = short-term, h=30 = trend.
DIAGNOSTIC_HORIZONS = (5, 30)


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

        # C8: 年化因子參數化。periods_per_year>0 顯式指定；0=自動依市場判斷
        # （虛擬貨幣 USDT 全年無休 → 365；台股等 → 252）。CAGR 仍用日曆年，不受影響。
        ppy = int(getattr(self.hyperparameters, 'periods_per_year', 0) or 0)
        if ppy <= 0:
            symbols = getattr(self.hyperparameters, 'symbols', []) or []
            is_crypto = any(str(s).upper().endswith('USDT') for s in symbols)
            ppy = 365 if is_crypto else 252
        self.periods_per_year = ppy

        # Sortino/Calmar 無下檔時的有限上限 sentinel（取代 inf），避免污染 best-model 選擇
        # 與跨 episode 聚合（inf 會凍結 max 比較、使 np.mean 變 inf）。
        # C1: 參數化（預設 100.0 → 行為不變）。
        self._RATIO_CAP = float(getattr(self.hyperparameters, 'ratio_cap', 100.0))
        # C1: 診斷 horizons 與 reward-return corr 最少樣本數（預設 (5,30) / 30 → 行為不變）。
        self._diagnostic_horizons = tuple(getattr(self.hyperparameters, 'diagnostic_horizons', DIAGNOSTIC_HORIZONS))
        self._min_corr_samples = int(getattr(self.hyperparameters, 'min_corr_samples', 30))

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
        ppy = self.periods_per_year
        rfr = (1 + self.risk_free_rate) ** (1 / ppy) - 1
        excess = daily_returns - rfr
        std = excess.std()
        return float(excess.mean() / std * np.sqrt(ppy)) if std > 0 else 0.0

    def _calculate_sortino_ratio(self, daily_returns: pd.Series) -> float:
        if len(daily_returns) < 2:
            return 0.0
        ppy = self.periods_per_year
        rfr = (1 + self.risk_free_rate) ** (1 / ppy) - 1
        excess = daily_returns - rfr
        downside = excess[excess < 0]
        # C2: 無下檔 / 下檔 std=0 時回傳有限上限（依 mean 正負給 +cap / 0），
        # 不再回 inf —— inf 會凍結 best-model 比較並使聚合 mean 變 inf（L-V01 Hold-bias 成因）。
        if len(downside) == 0:
            return self._RATIO_CAP if excess.mean() > 0 else 0.0
        std = downside.std()
        if std == 0:
            return self._RATIO_CAP if excess.mean() > 0 else 0.0
        return float(np.clip(excess.mean() / std * np.sqrt(ppy), -self._RATIO_CAP, self._RATIO_CAP))

    def _analyze_trades(self, trade_log: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """C7: 以 current_position 轉換配對往返交易，同時支援做多（0→+→0）與做空
        （0→-→0），並把強平（position 歸零）計為已平倉交易。取代舊版只配 Buy→Sell
        的長單邏輯（long_short 模式下會漏掉所有空單與強平）。"""
        analyzed_trades: List[Dict[str, Any]] = []
        open_pos: Optional[Dict[str, Any]] = None
        prev_position = 0.0
        eps = 1e-9

        def _open(price, t, step, position):
            return {
                "entry_price": price, "entry_time": t, "entry_step": step,
                "amount": abs(position), "direction": 1 if position > 0 else -1,
            }

        def _close(price, t):
            d = open_pos["direction"]
            profit_loss = d * (price - open_pos["entry_price"]) * open_pos["amount"]
            holding_days = (t - open_pos["entry_time"]).total_seconds() / 86400
            analyzed_trades.append({
                "entry_time": open_pos["entry_time"],
                "exit_time": t,
                "entry_price": open_pos["entry_price"],
                "exit_price": price,
                "amount": open_pos["amount"],
                "profit_loss": profit_loss,
                "holding_time_days": holding_days,
                "is_win": profit_loss > 0,
                "direction": "long" if d > 0 else "short",
            })

        for log in trade_log:
            curr_position = float(log.get("current_position", 0.0))
            price = log["current_price"]
            t = log["Date"]
            step = log["step"]

            was_flat = abs(prev_position) < eps
            is_flat = abs(curr_position) < eps

            if was_flat and not is_flat:
                open_pos = _open(price, t, step, curr_position)
            elif (not was_flat) and is_flat and open_pos is not None:
                _close(price, t)
                open_pos = None
            elif (not was_flat) and (not is_flat) \
                    and np.sign(curr_position) != np.sign(prev_position) and open_pos is not None:
                # 直接反向（mask 通常會先平倉；保險處理）：先結算舊倉、再開新倉。
                _close(price, t)
                open_pos = _open(price, t, step, curr_position)

            prev_position = curr_position

        return analyzed_trades

    def _calculate_win_rate(self, trade_analysis: List[Dict[str, Any]]) -> float:
        if not trade_analysis:
            return 0.0
        return sum(1 for t in trade_analysis if t["is_win"]) / len(trade_analysis)

    # ── Slow-bleed / leverage diagnostics ─────────────────────────────────

    def _calculate_ulcer_index(self, portfolio_history: np.ndarray) -> float:
        """Ulcer Index = RMS of drawdown depths. Sensitive to long shallow DDs
        (slow-bleed) that Max DD treats as just one number."""
        if len(portfolio_history) < 2:
            return 0.0
        s = pd.Series(portfolio_history)
        peak = s.expanding(min_periods=1).max()
        underwater = (s - peak) / peak  # negative or 0
        return float(np.sqrt((underwater ** 2).mean()))

    def _calculate_calmar_ratio(self, cagr: float, max_dd: float) -> float:
        """Calmar = CAGR / MaxDD (MaxDD as positive). Industry standard for leverage."""
        # C2: max_dd≈0 時回傳有限上限而非 inf（同 Sortino，避免污染聚合/選擇）。
        if max_dd <= 1e-6:
            return self._RATIO_CAP if cagr > 0 else 0.0
        return float(np.clip(cagr / max_dd, -self._RATIO_CAP, self._RATIO_CAP))

    # ── L-D12 direction-prediction diagnostics ────────────────────────────

    def _build_action_return_arrays(self, trade_log: List[Dict[str, Any]], h: int):
        """Return (actions, future_returns, rewards) aligned at step t; future
        return = (price[t+h] - price[t]) / price[t]. Last h steps dropped."""
        if len(trade_log) <= h:
            return None
        actions = np.array([log["predict_action"] for log in trade_log], dtype=np.int32)
        prices = np.array([log["current_price"] for log in trade_log], dtype=np.float64)
        rewards = np.array([log["reward"] for log in trade_log], dtype=np.float64)
        future_ret = (prices[h:] - prices[:-h]) / np.maximum(prices[:-h], 1e-9)
        return actions[:-h], future_ret, rewards[:-h]

    def _calculate_directional_accuracy(self, trade_log: List[Dict[str, Any]], h: int) -> float:
        """Fraction of directional bets (Buy/Sell) whose sign matches realized return:
        Buy correct if return_h > 0; Sell correct if return_h < 0. Hold excluded.
        Output 0.5 = random; < 0.5 = anti-signal (L-D12 smoking gun)."""
        arrays = self._build_action_return_arrays(trade_log, h)
        if arrays is None:
            return 0.5  # neutral when insufficient data
        actions, future_ret, _ = arrays
        directional_mask = (actions == self.Buy) | (actions == self.Sell)
        if not directional_mask.any():
            return 0.5
        buy_correct = (actions == self.Buy) & (future_ret > 0)
        sell_correct = (actions == self.Sell) & (future_ret < 0)
        correct = buy_correct | sell_correct
        return float(correct[directional_mask].mean())

    def _calculate_action_conditional_returns(self, trade_log: List[Dict[str, Any]], h: int) -> Dict[str, float]:
        """Median future return conditional on action. Anti-signal diagnostic:
        if Buy_median < Hold_median, agent is betting against the trend."""
        arrays = self._build_action_return_arrays(trade_log, h)
        out = {"buy": 0.0, "sell": 0.0, "hold": 0.0}
        if arrays is None:
            return out
        actions, future_ret, _ = arrays
        for name, code in (("buy", self.Buy), ("sell", self.Sell), ("hold", self.Hold)):
            mask = actions == code
            if mask.any():
                out[name] = float(np.median(future_ret[mask]))
        return out

    def _calculate_reward_return_correlation(self, trade_log: List[Dict[str, Any]], h: int) -> float:
        """Spearman corr(reward_t, future_return_{t,t+h}). Negative = reward
        shaping is Goodhart (rewards behavior that anti-correlates with returns)."""
        arrays = self._build_action_return_arrays(trade_log, h)
        if arrays is None:
            return 0.0
        _, future_ret, rewards = arrays
        # Drop rows where reward is exactly zero (silent steps add noise to corr)
        nz = rewards != 0.0
        if nz.sum() < self._min_corr_samples:
            return 0.0
        try:
            rho, _ = spearmanr(rewards[nz], future_ret[nz])
        except (ValueError, FloatingPointError) as exc:
            logger.warning("reward-return spearman failed (h=%d, n=%d): %s; reported as 0.0",
                           h, int(nz.sum()), exc)
            return 0.0
        return float(rho) if not np.isnan(rho) else 0.0

    def _calculate_safety_override_rate(self, trade_log: List[Dict[str, Any]]) -> float:
        """Fraction of steps where trading_rules.py (2nd defense) overrode the
        agent's chosen action. High = action_masks (1st defense) failed to
        constrain the policy and overnight/leverage guards are doing the work."""
        if not trade_log:
            return 0.0
        pa = np.array([log["predict_action"] for log in trade_log], dtype=np.int32)
        at = np.array([log["action_type"] for log in trade_log], dtype=np.int32)
        # exclude liquidation events (action_type == 3) which are env-side, not override
        valid = at != LIQUIDATION_ACTION_TYPE
        if not valid.any():
            return 0.0
        return float((pa[valid] != at[valid]).mean())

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
        cagr = self._calculate_cagr(portfolio_history, dates)
        max_dd = self._calculate_max_drawdown(portfolio_history)

        out: Dict[str, Any] = {
            "CAGR": cagr,
            "Max Drawdown": max_dd,
            "Sharpe Ratio": self._calculate_sharpe_ratio(daily_returns),
            "Sortino Ratio": self._calculate_sortino_ratio(daily_returns),
            "Win Rate": self._calculate_win_rate(trade_analysis),
            "Total Trades": len(trade_analysis),
            "total_assets": float(portfolio_history[-1]) if len(portfolio_history) > 0 else self.initial_cash,
            # Slow-bleed / leverage diagnostics
            "Ulcer Index": self._calculate_ulcer_index(portfolio_history),
            "Calmar Ratio": self._calculate_calmar_ratio(cagr, max_dd),
            # L-D12 direction-prediction diagnostics (scalar per horizon)
            "Safety Override Rate": self._calculate_safety_override_rate(trade_log),
            "Daily returns": daily_returns,
            "Trade analysis": trade_analysis,
        }
        for h in self._diagnostic_horizons:
            out[f"Directional Accuracy h{h}"] = self._calculate_directional_accuracy(trade_log, h)
            out[f"Reward-Return Corr h{h}"] = self._calculate_reward_return_correlation(trade_log, h)
            cond = self._calculate_action_conditional_returns(trade_log, h)
            out[f"ActCondRet h{h} Buy"] = cond["buy"]
            out[f"ActCondRet h{h} Sell"] = cond["sell"]
            out[f"ActCondRet h{h} Hold"] = cond["hold"]
        return out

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
