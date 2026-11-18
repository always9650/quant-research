"""`modules/broker.py` 的撮合、淨值、破產、強平與資金費率規則（合成數字，不讀 `Datas/`、不連 DB）。

每個測試的 docstring 寫明它鎖住 `docs/accounting.md` 的哪一節。
"""
from datetime import datetime

import pandas as pd
import pytest

from modules.account import AccountManager
from modules.broker import Broker
from modules.params import Hyperparameters
from modules.trading_rules import TradingRules

CASH = 10_000.0
SELL, BUY, HOLD = 0, 1, 2
FAIL, SUCCESS = 0, 1


def make_broker(
    *, leverage=1.0, cost=0.0, margin_ratio=0.0, direction="long_short",
    position_ratio=1.0, bankruptcy_threshold=0.0, settlement_times=(),
    funding_rate=0.0, enable_funding=False, allow_day_trading=False, dates=None,
):
    hp = Hyperparameters()
    hp.trade.trading_direction = direction
    hp.trade.position_ratio = position_ratio
    hp.trade.bankruptcy_threshold = bankruptcy_threshold
    hp.trade.settlement_times = list(settlement_times)
    hp.trade.funding_rate = funding_rate
    hp.trade.enable_funding_rate = enable_funding
    hp.trade.allow_day_trading = allow_day_trading
    hp.trade.min_trade_size = 0.001
    hp.trade.max_trade_volume = int(1e8)
    account = AccountManager(
        initial_cash=CASH, leverage=leverage,
        trading_cost_rate=cost, margin_ratio=margin_ratio,
    )
    series = pd.Series(dates if dates is not None else [], dtype="datetime64[ns]")
    return Broker(account, TradingRules(hp), hp, series, SELL, BUY, HOLD, FAIL, SUCCESS)


# ── §2 淨值 ────────────────────────────────────────────────────────────────────

def test_portfolio_value_long_includes_unrealized():
    """§2：淨值 = 初始現金 + 已實現 + (p − 多頭均價)·持倉量；鎖住的保證金仍屬權益。"""
    b = make_broker(leverage=2.0, cost=0.001, position_ratio=0.5)
    b.execute(BUY, 100.0, 0, leverage=2.0)
    q = b.account.position
    assert q == pytest.approx(CASH * 2.0 * 0.5 / 100.0)
    fee = q * 100.0 * 0.001
    assert b.portfolio_value(100.0) == pytest.approx(CASH - fee)
    assert b.portfolio_value(120.0) == pytest.approx(CASH - fee + 20.0 * q)
    assert b.account.cash < b.portfolio_value(100.0)


def test_portfolio_value_short_and_flat():
    """§2：空倉未實現 = (空頭均價 − p)·|持倉量|；無倉時淨值 = 初始現金 + 已實現。"""
    b = make_broker(position_ratio=0.5)
    b.execute(SELL, 100.0, 0)
    q = abs(b.account.position)
    assert b.portfolio_value(90.0) == pytest.approx(CASH + 10.0 * q)
    b.execute(BUY, 90.0, 1)
    assert b.account.position == 0.0
    assert b.portfolio_value(12345.0) == pytest.approx(CASH + 10.0 * q)


def test_account_state_matches_individual_queries():
    """§2／§3：account_state() 的欄位與 portfolio_value／is_bankrupt 一致。"""
    b = make_broker(leverage=3.0, cost=0.0005, margin_ratio=0.01, position_ratio=0.8)
    b.execute(SELL, 50.0, 0, leverage=3.0)
    for price in (40.0, 50.0, 60.0, 70.0):
        st = b.account_state(price)
        assert st["portfolio_value"] == pytest.approx(b.portfolio_value(price))
        assert st["is_bankrupt"] == b.is_bankrupt(price)
        assert st["total_pnl"] == pytest.approx(st["realized_pnl"] + st["unrealized_pnl"])
        assert st["required_margin"] == pytest.approx(abs(st["position"] * price) * 0.01)


# ── §3 破產 ────────────────────────────────────────────────────────────────────

def _bankrupt_both(b, price):
    a, s = b.is_bankrupt(price), b.account_state(price)["is_bankrupt"]
    assert a == s, "is_bankrupt 與 account_state 的破產判斷不一致"
    return a


def test_bankrupt_when_cash_negative():
    """§3 條件 1：cash < 0 即破產。"""
    b = make_broker()
    assert not _bankrupt_both(b, 100.0)
    b.account.cash = -0.01
    assert _bankrupt_both(b, 100.0)


def test_bankrupt_on_maintenance_margin():
    """§3 條件 2：淨值 < |持倉·p|·margin_ratio。"""
    b = make_broker(leverage=10.0, margin_ratio=0.05, position_ratio=1.0)
    b.execute(BUY, 100.0, 0, leverage=10.0)
    q = b.account.position                       # 1000 單位，名義 100k
    assert not _bankrupt_both(b, 100.0)
    # 淨值 = 10000 + (p−100)·q；維持 = q·p·0.05 → 臨界 p = 90000/950
    p_crit = (100.0 * q - CASH) / (q * (1 - 0.05))
    assert not _bankrupt_both(b, p_crit + 1e-3)
    assert _bankrupt_both(b, p_crit - 1e-3)


def test_bankrupt_on_threshold():
    """§3 條件 3：淨值 < 初始現金·bankruptcy_threshold；threshold=0 時不啟用。"""
    b = make_broker(bankruptcy_threshold=0.5, position_ratio=1.0)
    b.execute(BUY, 100.0, 0)                     # 100 單位，cash 歸零
    assert not _bankrupt_both(b, 50.01)
    assert _bankrupt_both(b, 49.99)
    off = make_broker(bankruptcy_threshold=0.0, position_ratio=1.0)
    off.execute(BUY, 100.0, 0)
    assert not _bankrupt_both(off, 1.0)


def test_bankrupt_threshold_equality_is_not_bankrupt():
    """§3 條件 3：淨值恰等於 初始現金·threshold 時不算破產（嚴格小於）。"""
    b = make_broker(bankruptcy_threshold=0.5, position_ratio=1.0)
    b.execute(BUY, 100.0, 0)                     # 100 單位；p=50 → 淨值 5000 = 10000·0.5
    assert not _bankrupt_both(b, 50.0)


def test_bankrupt_maintenance_equality_is_not_bankrupt():
    """§3 條件 2：淨值恰等於 |持倉·p|·margin_ratio 時不算破產（嚴格小於）。"""
    b = make_broker(leverage=4.0, margin_ratio=0.25, position_ratio=1.0)
    assert b.execute(BUY, 100.0, 0, leverage=4.0)[0]
    assert b.account.position == 400.0           # 淨值 10000 = 400·100·0.25
    assert not _bankrupt_both(b, 100.0)


def test_trading_rules_terminates_on_bankruptcy():
    """§3：破產是 episode 終止條件。"""
    b = make_broker()
    b.account.cash = -1.0
    assert b.trading_rules.should_terminate_episode(b, 100.0)


# ── §4 開倉量與開倉檢查 ────────────────────────────────────────────────────────

def test_open_amount_and_caps():
    """§4：開倉量 = min(淨值·L·position_ratio/p, max_trade_volume)，下限 min_trade_size；p≈0 時 0。"""
    b = make_broker(leverage=2.0, position_ratio=0.25)
    assert b.open_amount(50.0) == pytest.approx(CASH * 2.0 * 0.25 / 50.0)
    b.hyperparameters.trade.max_trade_volume = 3
    assert b.open_amount(50.0) == pytest.approx(3.0)
    b.hyperparameters.trade.max_trade_volume = int(1e8)
    assert b.open_amount(1e12) == pytest.approx(0.001)
    assert b.open_amount(0.0) == 0.0


def test_no_pyramiding():
    """§4：已有持倉時不能再開倉。"""
    b = make_broker(direction="long", position_ratio=0.1)
    assert b.execute(BUY, 100.0, 0)[0]
    q = b.account.position
    ok, amount, action = b.execute(BUY, 100.0, 1)
    assert (ok, amount, action) == (False, 0.0, HOLD)
    assert b.account.position == q


def test_open_rejected_on_insufficient_cash_sets_flag():
    """§4：現金 < 保證金＋手續費 → 拒絕並設 is_unable_to_trade；之後成功開倉即清除。"""
    b = make_broker(cost=0.01, position_ratio=1.0)
    ok, _, action = b.execute(BUY, 100.0, 0)      # 需要 10000 + 100 手續費 > 10000
    assert (ok, action) == (False, HOLD)
    assert b.account.position == 0.0
    assert b.account_state(100.0)["is_unable_to_trade"] is True
    b.hyperparameters.trade.position_ratio = 0.5
    assert b.execute(BUY, 100.0, 1)[0]
    assert b.account_state(100.0)["is_unable_to_trade"] is False


def test_open_rejected_on_maintenance_margin():
    """§4：margin_ratio > 0 時，淨值 − 手續費 < |開倉後持倉·p|·margin_ratio → 拒絕。"""
    b = make_broker(leverage=100.0, margin_ratio=0.02, position_ratio=1.0)
    # 名義 1,000,000 × 0.02 = 20,000 > 淨值 10,000
    ok, _, _ = b.execute(BUY, 100.0, 0, leverage=100.0)
    assert not ok
    assert b.account.position == 0.0
    assert b.account_state(100.0)["is_unable_to_trade"] is True


def test_open_maintenance_check_subtracts_fee():
    """§4：維持保證金檢查用 淨值 − 手續費；淨值恰等於需求時，手續費讓它被拒。"""
    b = make_broker(leverage=10.0, margin_ratio=0.2, cost=0.001, position_ratio=0.5)
    # q=500、名義 50000 → 需求 10000 = 淨值；手續費 50 → 10000 − 50 < 10000
    ok, _, _ = b.execute(BUY, 100.0, 0, leverage=10.0)
    assert not ok
    assert b.account_state(100.0)["is_unable_to_trade"] is True


# ── §5 逐倉強平 ────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("lev,mmr", [(10.0, 0.004), (5.0, 0.01), (2.0, 0.0)])
def test_isolated_liq_price_long(lev, mmr):
    """§5：多倉 P_liq = 多頭均價·(1 − 1/L)/(1 − MMR)。"""
    b = make_broker(leverage=lev, margin_ratio=mmr, position_ratio=0.1)
    b.execute(BUY, 200.0, 0, leverage=lev)
    assert b.liquidation_price() == pytest.approx(200.0 * (1 - 1 / lev) / (1 - mmr))


@pytest.mark.parametrize("lev,mmr", [(10.0, 0.004), (5.0, 0.01), (2.0, 0.0)])
def test_isolated_liq_price_short(lev, mmr):
    """§5：空倉 P_liq = 空頭均價·(1 + 1/L)/(1 + MMR)。"""
    b = make_broker(leverage=lev, margin_ratio=mmr, position_ratio=0.1)
    b.execute(SELL, 200.0, 0, leverage=lev)
    assert b.liquidation_price() == pytest.approx(200.0 * (1 + 1 / lev) / (1 + mmr))


def test_no_liq_price_when_flat_or_mmr_one():
    """§5：無倉或 MMR ≥ 1 時沒有強平價。"""
    b = make_broker(leverage=5.0, margin_ratio=0.01)
    assert b.liquidation_price() is None
    assert b.check_intra_bar_liquidation(0.0, 1e9) is None
    b.execute(BUY, 100.0, 0, leverage=5.0)
    b.account.margin_ratio = 1.0
    assert b.liquidation_price() is None


def test_intra_bar_trigger_is_inclusive():
    """§5：多倉 bar_low ≤ P_liq、空倉 bar_high ≥ P_liq 觸發（含等號）。"""
    long_b = make_broker(leverage=10.0, margin_ratio=0.0, position_ratio=0.1)
    long_b.execute(BUY, 100.0, 0, leverage=10.0)
    liq = long_b.liquidation_price()            # 90
    assert long_b.check_intra_bar_liquidation(liq + 1e-6, 120.0) is None
    assert long_b.check_intra_bar_liquidation(liq, 120.0) == pytest.approx(liq)

    short_b = make_broker(leverage=10.0, margin_ratio=0.0, position_ratio=0.1)
    short_b.execute(SELL, 100.0, 0, leverage=10.0)
    liq = short_b.liquidation_price()           # 110
    assert short_b.check_intra_bar_liquidation(80.0, liq - 1e-6) is None
    assert short_b.check_intra_bar_liquidation(80.0, liq) == pytest.approx(liq)


def test_force_liquidate_closes_whole_position_at_liq_price():
    """§5：強平以 P_liq 平掉整個部位；虧損 ≈ 保證金（MMR=0、無手續費時恰為保證金）。"""
    b = make_broker(leverage=10.0, margin_ratio=0.0, position_ratio=0.5)
    b.execute(BUY, 100.0, 0, leverage=10.0)
    q = b.account.position
    liq = b.liquidation_price()
    event = b.force_liquidate(liq)
    assert event == {"liquidated": True, "liq_price": liq, "position_before": q, "amount": q}
    assert b.account.position == 0.0
    margin = q * 100.0 / 10.0
    assert b.account.realized_pnl == pytest.approx(-margin)
    assert b.entry_datetime is None


# ── §6 資金費率與結算 bar ──────────────────────────────────────────────────────

SETTLE = ("00:00", "08:00", "16:00")


@pytest.mark.parametrize("dt,expected", [
    (datetime(2024, 1, 1, 8, 0), True),
    (datetime(2024, 1, 1, 8, 0, 59), True),       # 只比 HH:MM
    (datetime(2024, 1, 1, 8, 1), False),          # 不是時間窗
    (datetime(2024, 1, 1, 7, 59), False),
    (pd.Timestamp("2024-01-01 16:00"), True),
    (None, False),
    ("08:00", False),                             # 沒有 .time() 的值
])
def test_settlement_bar_is_exact_hhmm(dt, expected):
    """§6：結算 bar = HH:MM 精確命中 settlement_times；缺時間或無法取時間 → 否。"""
    b = make_broker(settlement_times=SETTLE)
    assert b.is_settlement_bar(dt) is expected


def test_settlement_bar_empty_list():
    """§6：settlement_times 為空時沒有結算 bar。"""
    assert make_broker().is_settlement_bar(datetime(2024, 1, 1, 0, 0)) is False


@pytest.mark.parametrize("side", [BUY, SELL])
def test_funding_fee_charged_both_sides(side):
    """§6：費用 = |持倉|·p·rate，多空都付；扣 cash 並記入已實現，不動持倉。"""
    b = make_broker(settlement_times=SETTLE, funding_rate=0.0001, enable_funding=True,
                    position_ratio=0.5)
    b.execute(side, 100.0, 0)
    pos, cash = b.account.position, b.account.cash
    fee = b.apply_funding_fee(datetime(2024, 1, 1, 16, 0), 110.0)
    assert fee == pytest.approx(abs(pos) * 110.0 * 0.0001)
    assert b.account.cash == pytest.approx(cash - fee)
    assert b.account.position == pos


@pytest.mark.parametrize("kwargs,dt,price,open_pos", [
    ({"enable_funding": False}, datetime(2024, 1, 1, 8, 0), 100.0, True),
    ({"funding_rate": 0.0}, datetime(2024, 1, 1, 8, 0), 100.0, True),
    ({}, datetime(2024, 1, 1, 8, 1), 100.0, True),
    ({}, datetime(2024, 1, 1, 8, 0), 0.0, True),
    ({}, datetime(2024, 1, 1, 8, 0), 100.0, False),
])
def test_funding_fee_not_charged(kwargs, dt, price, open_pos):
    """§6：未啟用、rate ≤ 0、非結算 bar、價格 ≤ 0、無持倉 → 不扣（回傳 0）。"""
    base = {"settlement_times": SETTLE, "funding_rate": 0.0001, "enable_funding": True}
    b = make_broker(**{**base, **kwargs}, position_ratio=0.5)
    if open_pos:
        b.execute(BUY, 100.0, 0)
    cash = b.account.cash
    assert b.apply_funding_fee(dt, price) == 0.0
    assert b.account.cash == cash


# ── §7 動作語意 ────────────────────────────────────────────────────────────────

def test_long_only_action_semantics():
    """§7：long 方向 Buy=開多、Sell=平多；無倉時 Sell 不開空；Hold 永遠成功。"""
    b = make_broker(direction="long", position_ratio=0.5)
    assert b.execute(SELL, 100.0, 0) == (False, 0.0, HOLD)
    assert b.account.position == 0.0
    ok, q, action = b.execute(BUY, 100.0, 1)
    assert ok and action == BUY and q > 0
    assert b.execute(HOLD, 100.0, 2) == (True, 0.0, HOLD)
    ok, q2, action = b.execute(SELL, 100.0, 3)
    assert ok and action == SELL and q2 == pytest.approx(q)
    assert b.account.position == 0.0


def test_long_short_action_semantics():
    """§7：long_short 方向 Sell 在無倉時開空、Buy 在空倉時平空（不直接反手）。"""
    b = make_broker(direction="long_short", position_ratio=0.5)
    ok, q, action = b.execute(SELL, 100.0, 0)
    assert ok and action == SELL and b.account.position == pytest.approx(-q)
    ok, _, action = b.execute(BUY, 100.0, 1)
    assert ok and action == BUY and b.account.position == 0.0


def test_unknown_action_raises():
    """§7：未知動作索引 → ValueError。"""
    with pytest.raises(ValueError):
        make_broker().execute(99, 100.0, 0)


def test_target_hold_is_free_and_flip_pays_two_legs():
    """§7：目標模式選當前狀態 = 零成本 hold；反手同一步先平再開、兩腿各自計費。"""
    b = make_broker(cost=0.001, position_ratio=0.5)
    assert b.execute_target(1, 100.0, 0) == (True, 0.0, 1)
    assert b.account.realized_pnl == 0.0
    ok, q, state = b.execute_target(2, 100.0, 1)
    assert ok and state == 2 and b.account.position == pytest.approx(q)
    pnl_before = b.account.realized_pnl
    ok, total, state = b.execute_target(0, 100.0, 2)
    assert ok and state == 0 and b.account.position < 0
    q_short = abs(b.account.position)
    assert total == pytest.approx(q + q_short)
    assert b.account.realized_pnl == pytest.approx(pnl_before - q * 100 * 0.001 - q_short * 100 * 0.001)


def test_target_flip_open_leg_failure_stays_flat():
    """§7：平倉腿成交但開倉腿失敗 → 停在「平」並回報失敗。"""
    b = make_broker(position_ratio=0.5)
    b.execute_target(2, 100.0, 0)
    q = b.account.position
    b.hyperparameters.trade.position_ratio = 1.0
    b.account.trading_cost_rate = 0.5               # 開倉腿手續費過高 → 現金不足
    ok, total, state = b.execute_target(0, 100.0, 1)
    assert (ok, state) == (False, 1)
    assert total == pytest.approx(q)
    assert b.account.position == 0.0


def test_second_defense_blocks_overnight_close_in_single_session_daytrading():
    """§7＋`docs/trading_rules.md`：單節當沖時隔夜平倉被第二道防線拒絕（代表上游 mask 有 bug）。"""
    dates = [datetime(2024, 1, 10, 10, 0), datetime(2024, 1, 11, 9, 0)]
    b = make_broker(direction="long", allow_day_trading=True, settlement_times=("13:30",),
                    position_ratio=0.5, dates=dates)
    assert b.execute(BUY, 100.0, 0)[0]
    assert b.execute(SELL, 100.0, 1) == (False, 0.0, HOLD)
    assert b.account.position > 0
    assert b.execute_target(1, 100.0, 1) == (False, 0.0, 2)


def test_day_trade_close_allowed_same_day():
    """§7＋`docs/trading_rules.md`：同日平倉屬 day_trade，當沖設定下允許。"""
    dates = [datetime(2024, 1, 10, 10, 0), datetime(2024, 1, 10, 13, 0)]
    b = make_broker(direction="long", allow_day_trading=True, settlement_times=("13:30",),
                    position_ratio=0.5, dates=dates)
    b.execute(BUY, 100.0, 0)
    assert b.execute(SELL, 101.0, 1)[0]
    assert b.account.position == 0.0


# ── §3 單一破產函式 ────────────────────────────────────────────────────────────

BASE_STATE = dict(cash=1.0, portfolio=100.0, position=0.0, price=10.0,
                  margin_ratio=0.0, initial_cash=100.0, threshold=0.0)


@pytest.mark.parametrize("override,expected", [
    ({}, False),
    ({"cash": -0.01}, True),                                              # 條件 1
    ({"margin_ratio": 0.1, "position": -100.0, "portfolio": 99.99}, True),  # 條件 2：要求 100
    ({"margin_ratio": 0.1, "position": -100.0, "portfolio": 100.0}, False), # 恰好相等不算
    ({"threshold": 0.5, "portfolio": 49.99}, True),                       # 條件 3：要求 50
    ({"threshold": 0.5, "portfolio": 50.0}, False),
    ({"threshold": 0.0, "margin_ratio": 0.0, "portfolio": -1e9}, False),  # 兩條件關閉時只看現金
])
def test_is_bankrupt_state_conditions(override, expected):
    """§3：is_bankrupt 與 account_state 共用的單一破產函式，三條件與臨界點。"""
    from modules.broker import is_bankrupt_state
    assert is_bankrupt_state(**{**BASE_STATE, **override}) is expected


def test_settlement_bar_unreadable_time_logs_and_returns_false(caplog):
    """§6：有 .time 卻取不出 HH:MM（NaT）→ 不是結算 bar，並記 warning。"""
    b = make_broker(settlement_times=("00:00",))
    with caplog.at_level("WARNING", logger="modules.broker"):
        assert b.is_settlement_bar(pd.NaT) is False
    assert "is_settlement_bar" in caplog.text
