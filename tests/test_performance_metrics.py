"""`modules/performance_metrics.py` 的指標規則（合成數字，不讀 `Datas/`、不連 DB）。

每個測試的 docstring 寫明它鎖住 `docs/performance_metrics.md` 的哪一節。
"""
from datetime import datetime, timedelta

import numpy as np
import pytest

from modules.params import Hyperparameters
from modules.performance_metrics import PerformanceMetrics

CASH = 10_000.0
SELL, BUY, HOLD = 0, 1, 2


def make_pm(**hp_attrs):
    hp = Hyperparameters()
    for k, v in hp_attrs.items():
        setattr(hp, k, v)
    return PerformanceMetrics(initial_cash=CASH, hyperparameters=hp, Buy=BUY, Sell=SELL, Hold=HOLD)


def log_rows(prices, positions=None, actions=None, rewards=None, start=datetime(2024, 1, 1)):
    n = len(prices)
    positions = positions if positions is not None else [0.0] * n
    actions = actions if actions is not None else [HOLD] * n
    rewards = rewards if rewards is not None else [0.0] * n
    return [
        {
            "step": i, "Date": start + timedelta(days=i), "current_price": float(prices[i]),
            "current_position": float(positions[i]), "predict_action": int(actions[i]),
            "action_type": int(actions[i]), "reward": float(rewards[i]),
        }
        for i in range(n)
    ]


# ── §M1 年化因子 ───────────────────────────────────────────────────────────────

@pytest.mark.parametrize("symbols,ppy,expected", [
    (["BTCUSDT"], 0, 365),
    (["2330"], 0, 252),
    ([], 0, 252),
    (["BTCUSDT"], 52, 52),
])
def test_periods_per_year(symbols, ppy, expected):
    """§M1：periods_per_year > 0 直接用；否則 USDT 代號 → 365，其餘 → 252。"""
    assert make_pm(symbols=symbols, periods_per_year=ppy).periods_per_year == expected


# ── §M2 報酬與回撤 ─────────────────────────────────────────────────────────────

def test_max_drawdown_and_ulcer():
    """§M2：最大回撤 = max((peak − v)/peak)；Ulcer = 回撤深度均方根。"""
    pm = make_pm()
    hist = np.array([100.0, 120.0, 90.0, 110.0, 60.0, 130.0])
    assert pm._calculate_max_drawdown(hist) == pytest.approx(0.5)
    dd = np.array([0, 0, -0.25, -10 / 120, -0.5, 0])
    assert pm._calculate_ulcer_index(hist) == pytest.approx(np.sqrt((dd ** 2).mean()))


def test_cagr_rules():
    """§M2：CAGR 用日曆年；期末 ≤ 0 → −1；點數不足 → 0。"""
    pm = make_pm()
    rows = log_rows([1.0] * 2, start=datetime(2024, 1, 1))
    rows[1]["Date"] = datetime(2024, 1, 1) + timedelta(days=730)
    m = pm.calculate_metrics(rows, [CASH, CASH * 1.21])
    assert m["CAGR"] == pytest.approx(1.21 ** (365.25 / 730) - 1)
    assert pm.calculate_metrics(rows, [CASH, 0.0])["CAGR"] == -1.0
    assert pm.calculate_metrics(rows[:1], [CASH])["CAGR"] == 0.0


def test_short_history_gives_zero_metrics():
    """§M2：少於 2 點 → 回撤、Ulcer、Sharpe、Sortino 皆為 0；total_assets 退回初始現金。"""
    m = make_pm().calculate_metrics([], [])
    for key in ("Max Drawdown", "Ulcer Index", "Sharpe Ratio", "Sortino Ratio", "CAGR"):
        assert m[key] == 0.0
    assert m["total_assets"] == CASH
    assert m["Total Trades"] == 0


def test_daily_returns_use_last_value_per_day():
    """§M2：同一天多筆淨值只取最後一筆，再算 pct_change。"""
    pm = make_pm()
    rows = log_rows([1.0] * 4)
    for r, h in zip(rows, (0, 12, 0, 12)):
        r["Date"] = datetime(2024, 1, 1 + r["step"] // 2, h)
    m = pm.calculate_metrics(rows, [CASH, CASH * 1.1, CASH * 2, CASH * 1.21])
    assert list(m["Daily returns"].round(12)) == [0.1]


# ── §M3 比率上限 ───────────────────────────────────────────────────────────────

def test_sortino_and_calmar_capped_not_inf():
    """§M3：無下檔 → Sortino 回 ratio_cap；MaxDD≈0 → Calmar 回 ratio_cap；不回 inf。"""
    pm = make_pm()
    rows = log_rows([1.0] * 10)
    up = [CASH * (1.01 ** i) for i in range(10)]
    m = pm.calculate_metrics(rows, up)
    assert m["Sortino Ratio"] == 100.0
    assert m["Calmar Ratio"] == 100.0
    assert np.isfinite(m["Sharpe Ratio"])
    flat = pm.calculate_metrics(rows, [CASH] * 10)
    assert flat["Sortino Ratio"] == 0.0 and flat["Calmar Ratio"] == 0.0 and flat["Sharpe Ratio"] == 0.0


def test_ratio_cap_is_configurable_and_clips():
    """§M3：ratio_cap 可設；有回撤時 Calmar = CAGR / MaxDD 並夾在 ±cap。"""
    pm = make_pm(ratio_cap=5.0)
    assert pm._calculate_calmar_ratio(0.5, 1e-7) == 5.0
    assert pm._calculate_calmar_ratio(-0.5, 1e-7) == 0.0
    assert pm._calculate_calmar_ratio(0.2, 0.1) == pytest.approx(2.0)
    assert pm._calculate_calmar_ratio(10.0, 0.1) == 5.0
    assert pm._calculate_calmar_ratio(-10.0, 0.1) == -5.0


# ── §M4 交易配對與勝率 ─────────────────────────────────────────────────────────

def test_round_trips_long_short_and_flip():
    """§M4：0→+→0、0→−→0、正負直接翻轉都配成往返；損益 = 方向 × 價差 × 數量。"""
    prices = [100, 110, 120, 100, 90, 95, 105]
    positions = [0, 2, 0, -1, 0, 3, -2]
    trades = make_pm()._analyze_trades(log_rows(prices, positions))
    assert [t["direction"] for t in trades] == ["long", "short", "long"]
    assert [t["profit_loss"] for t in trades] == pytest.approx([20.0, 10.0, 30.0])
    m = make_pm().calculate_metrics(log_rows(prices, positions), [CASH] * len(prices))
    assert m["Total Trades"] == 3
    assert m["Win Rate"] == 1.0


def test_win_rate_counts_only_positive_pnl():
    """§M4：勝率 = 損益 > 0 的往返比例；打平不算勝；沒有往返 → 0。"""
    prices = [100, 90, 100, 100, 100, 120]
    positions = [0, 1, 0, 1, 0, 0]       # 90 進 100 出 = +10；100 進 100 出 = 0
    pm = make_pm()
    trades = pm._analyze_trades(log_rows(prices, positions))
    assert [t["profit_loss"] for t in trades] == pytest.approx([10.0, 0.0])
    assert pm._calculate_win_rate(trades) == 0.5
    assert pm._calculate_win_rate([]) == 0.0


# ── §M5 方向診斷 ───────────────────────────────────────────────────────────────

def test_directional_accuracy():
    """§M5：Buy 且未來漲、Sell 且未來跌算對；Hold 不計；資料不足 → 0.5。"""
    pm = make_pm()
    prices = [100, 101, 100, 99, 100]
    # h=1 的未來報酬：+, −, −, +（最後一步丟棄）；方向性動作 = 前三個：Buy+、Sell−、Sell− 皆對
    rows = log_rows(prices, actions=[BUY, SELL, SELL, HOLD, BUY])
    assert pm._calculate_directional_accuracy(rows, 1) == 1.0
    rows_wrong = log_rows(prices, actions=[SELL, BUY, BUY, HOLD, HOLD])
    assert pm._calculate_directional_accuracy(rows_wrong, 1) == 0.0
    assert pm._calculate_directional_accuracy(rows[:1], 1) == 0.5
    assert pm._calculate_directional_accuracy(log_rows(prices), 1) == 0.5


def test_reward_return_correlation_paths():
    """§M5：reward=0 的列丟掉；樣本 < min_corr_samples → 0；常數 reward（NaN）→ 0；單調一致 → 1。"""
    pm = make_pm()
    n = 50
    prices = 100.0 * np.cumprod(1 + np.linspace(-0.02, 0.03, n + 1))
    future = (prices[1:] - prices[:-1]) / prices[:-1]
    rewards = list(future) + [0.0]
    rows = log_rows(prices, rewards=rewards)
    assert pm._calculate_reward_return_correlation(rows, 1) == pytest.approx(1.0)
    few = log_rows(prices, rewards=[0.0] * (n - 10) + [1.0] * 11)
    assert pm._calculate_reward_return_correlation(few, 1) == 0.0
    const = log_rows(prices, rewards=[1.0] * (n + 1))
    assert pm._calculate_reward_return_correlation(const, 1) == 0.0
    assert pm._calculate_reward_return_correlation(rows[:1], 1) == 0.0


def _raising(exc):
    def boom(*_a, **_k):
        raise exc
    return boom


def _corr_rows():
    return log_rows(np.linspace(100, 150, 60), rewards=list(np.linspace(1, 2, 60)))


@pytest.mark.parametrize("exc", [ValueError("bad input"), FloatingPointError("overflow")])
def test_reward_return_correlation_numeric_error_logs_and_returns_zero(monkeypatch, caplog, exc):
    """§M5：spearmanr 拋數值類例外 → 記 warning、回 0。"""
    import modules.performance_metrics as pm_mod
    monkeypatch.setattr(pm_mod, "spearmanr", _raising(exc))
    with caplog.at_level("WARNING", logger="modules.performance_metrics"):
        assert make_pm()._calculate_reward_return_correlation(_corr_rows(), 1) == 0.0
    assert "spearman" in caplog.text


def test_reward_return_correlation_other_errors_propagate(monkeypatch):
    """§M5：非數值類例外（程式錯誤）不再被吞掉。"""
    import modules.performance_metrics as pm_mod
    monkeypatch.setattr(pm_mod, "spearmanr", _raising(RuntimeError("bug")))
    with pytest.raises(RuntimeError):
        make_pm()._calculate_reward_return_correlation(_corr_rows(), 1)


def test_safety_override_rate_excludes_liquidation():
    """§M5：覆寫率 = predict_action != action_type 的比例，排除強平事件（action_type == 3）。"""
    rows = log_rows([1.0] * 5, actions=[BUY, BUY, SELL, HOLD, BUY])
    rows[1]["action_type"] = HOLD        # 被第二道防線改成 Hold
    rows[4]["action_type"] = 3           # 強平：不計
    assert make_pm()._calculate_safety_override_rate(rows) == pytest.approx(1 / 4)
    assert make_pm()._calculate_safety_override_rate([]) == 0.0


def test_calculate_metrics_is_stateless():
    """前言：calculate_metrics 不改 self；同一輸入兩次輸出相同。"""
    pm = make_pm()
    prices = [100, 110, 120, 100, 90, 95, 105]
    rows = log_rows(prices, [0, 2, 0, -1, 0, 3, -2])
    hist = [CASH, 10100, 10300, 10200, 10350, 10300, 10500]
    before = dict(vars(pm))
    a = pm.calculate_metrics(rows, hist)
    b = pm.calculate_metrics(rows, hist)
    assert vars(pm) == before
    scalar = [k for k, v in a.items() if isinstance(v, float)]
    assert scalar and all(a[k] == b[k] for k in scalar)
