"""`modules/account.py` 的帳務規則（合成數字，不讀 `Datas/`、不連 DB）。

每個測試的 docstring 寫明它鎖住 `docs/accounting.md` 的哪一節。
"""
import pytest

from modules.account import AccountManager, PositionState

CASH = 10_000.0


def make_account(leverage=1.0, cost=0.0, margin_ratio=0.0, cash=CASH):
    return AccountManager(
        initial_cash=cash, leverage=leverage,
        trading_cost_rate=cost, margin_ratio=margin_ratio,
    )


# ── §1 建構驗證 ────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("kwargs", [
    {"initial_cash": -1.0},
    {"initial_cash": CASH, "leverage": 0.5},
    {"initial_cash": CASH, "margin_ratio": -0.1},
    {"initial_cash": CASH, "margin_ratio": 1.1},
])
def test_constructor_rejects_invalid_config(kwargs):
    """§1：initial_cash ≥ 0、leverage ≥ 1、0 ≤ margin_ratio ≤ 1。"""
    with pytest.raises(ValueError):
        AccountManager(**kwargs)


@pytest.mark.parametrize("method", ["buy", "sell", "short", "cover"])
@pytest.mark.parametrize("amount,price", [(0.0, 100.0), (-1.0, 100.0), (1.0, 0.0), (1.0, -5.0)])
def test_non_positive_amount_or_price_is_rejected(method, amount, price):
    """§1：amount ≤ 0 或 price ≤ 0 → 回傳 False，狀態不變。"""
    acc = make_account(cost=0.001)
    assert getattr(acc, method)(amount, price) is False
    assert acc.cash == CASH
    assert acc.position == 0.0
    assert acc.realized_pnl == 0.0


# ── §1 多頭現金流 ──────────────────────────────────────────────────────────────

def test_long_round_trip_cash_and_pnl():
    """§1：開多扣保證金＋手續費；平多釋放保證金並入帳價差減手續費，兩腿各收一次手續費。"""
    acc = make_account(leverage=2.0, cost=0.001)
    assert acc.buy(10.0, 100.0)
    # 保證金 1000/2=500，手續費 1000*0.001=1
    assert acc.cash == pytest.approx(CASH - 501.0)
    assert acc.position == pytest.approx(10.0)
    assert acc.realized_pnl == pytest.approx(-1.0)

    assert acc.sell(10.0, 110.0)
    # 價差 +100，平倉手續費 1100*0.001=1.1
    assert acc.position == pytest.approx(0.0)
    assert acc.realized_pnl == pytest.approx(-1.0 + 100.0 - 1.1)
    assert acc.cash == pytest.approx(CASH + acc.realized_pnl)


def test_partial_close_releases_margin_proportionally():
    """§1：平倉按 平倉量/持倉量 比例釋放保證金；均價不變。"""
    acc = make_account(leverage=4.0)
    acc.buy(8.0, 100.0)
    assert acc._pos.current_isolated_margin == pytest.approx(200.0)
    acc.sell(2.0, 100.0)
    assert acc._pos.current_isolated_margin == pytest.approx(150.0)
    assert acc._pos.average_buy_price == pytest.approx(100.0)
    assert acc.cash == pytest.approx(CASH - 150.0)


def test_weighted_average_buy_price():
    """§1／§2：分批買入的多頭均價為成交金額加權。"""
    acc = make_account()
    acc.buy(1.0, 100.0)
    acc.buy(3.0, 200.0)
    assert acc._pos.average_buy_price == pytest.approx(175.0)


# ── §1 空頭現金流 ──────────────────────────────────────────────────────────────

def test_short_round_trip_cash_and_pnl():
    """§1：開空扣保證金＋手續費；平空入帳 (空頭均價 − 平倉價)·q 減手續費。"""
    acc = make_account(leverage=5.0, cost=0.002)
    assert acc.short(5.0, 200.0)
    # 保證金 1000/5=200，手續費 1000*0.002=2
    assert acc.cash == pytest.approx(CASH - 202.0)
    assert acc.position == pytest.approx(-5.0)

    assert acc.cover(5.0, 180.0)
    # 價差 +100，平倉手續費 900*0.002=1.8
    assert acc.position == pytest.approx(0.0)
    assert acc.realized_pnl == pytest.approx(-2.0 + 100.0 - 1.8)
    assert acc.cash == pytest.approx(CASH + acc.realized_pnl)
    assert acc._pos.current_isolated_margin == 0.0


def test_full_unwind_resets_tracking():
    """§1：全部平掉時保證金、均價歸零（避免浮點殘差留下鬼倉位）。"""
    pos = PositionState()
    pos.record_buy(0.3, 30.0, margin=30.0)
    pos.unwind_buy(0.1)
    pos.unwind_buy(0.2)
    assert pos.average_buy_price == 0.0
    assert pos.current_isolated_margin == 0.0


# ── §6 資金費率記帳 ────────────────────────────────────────────────────────────

def test_funding_fee_hits_cash_and_realized_not_position():
    """§6：資金費率扣 cash 並記入已實現損益，不動持倉；非正數不扣。"""
    acc = make_account()
    acc.buy(1.0, 100.0)
    cash_before, pnl_before = acc.cash, acc.realized_pnl
    acc.charge_funding_fee(0.5)
    assert acc.cash == pytest.approx(cash_before - 0.5)
    assert acc.realized_pnl == pytest.approx(pnl_before - 0.5)
    assert acc.position == pytest.approx(1.0)
    acc.charge_funding_fee(0.0)
    acc.charge_funding_fee(-3.0)
    assert acc.cash == pytest.approx(cash_before - 0.5)


def test_reset_restores_initial_state():
    """§1：reset 回到初始現金與空倉。"""
    acc = make_account(leverage=3.0, cost=0.001)
    acc.short(2.0, 50.0)
    acc.reset()
    assert acc.cash == CASH
    assert acc.position == 0.0
    assert acc.realized_pnl == 0.0
    assert acc._pos.current_isolated_margin == 0.0
