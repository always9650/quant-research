#!/usr/bin/env python
"""`modules/us_daily.py` 與兩支取數工具的測試（HH-670；拋棄式 SQLite，不連 DB／yfinance／Alpaca）。

涵蓋：

  1. 查詢帶 `close IS NOT NULL`，`date=2000-01-01` 的全 NULL 種子列被排除
     （經真的 SQL 執行，不只字串比對——SQLite 以 ATTACH 模擬 `us_daily` schema）
  2. 還原是 `adj_close / close` 乘到 OHLC；volume 不乘
  3. split 日不出現假翻倉：原始價 4:1 跳空，還原後的 TSMOM 訊號不翻號
  4. 兩批擷取之間發生 split（as-of 斷點）→ raise，而不是吐出一條帶假跳空的序列
  5. 非 raw 口徑、缺 symbol → raise
  6. `equity_fetch.py`／`us_probe.py` 原始碼不再 import yfinance／requests／Alpaca

執行：uv run python tests/test_us_daily.py
"""
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]   # tests/ 位於 repo 根下一層
sys.path.insert(0, str(REPO_ROOT))

import numpy as np                                # noqa: E402
import pandas as pd                               # noqa: E402
from sqlalchemy import create_engine, text        # noqa: E402
from sqlalchemy.pool import StaticPool            # noqa: E402

from modules import us_daily as ud                # noqa: E402

BATCH1 = "2026-10-11 13:31:15+00:00"
BATCH2 = "2026-11-02 21:00:00+00:00"


def _engine(rows):
    """單連線 in-memory SQLite，`us_daily.bars` 以 ATTACH 提供 schema 名。"""
    eng = create_engine("sqlite://", poolclass=StaticPool)
    with eng.begin() as c:
        c.execute(text("ATTACH DATABASE ':memory:' AS us_daily"))
        c.execute(text("CREATE TABLE us_daily.bars (symbol TEXT, date TEXT, open REAL, high REAL, "
                       "low REAL, close REAL, volume REAL, adj_close REAL, price_basis TEXT, "
                       "ingested_at TEXT, PRIMARY KEY (symbol, date))"))
        c.execute(text("INSERT INTO us_daily.bars VALUES (:symbol, :date, :open, :high, :low, :close, "
                       ":volume, :adj_close, :price_basis, :ingested_at)"), rows)
    return eng


def _row(sym, date, close, adj_close, basis="raw", ingested=BATCH1, volume=1000.0):
    return {"symbol": sym, "date": date, "open": close * 0.99, "high": close * 1.01,
            "low": close * 0.98, "close": close, "volume": volume, "adj_close": adj_close,
            "price_basis": basis, "ingested_at": ingested}


def _seed(sym):
    return {"symbol": sym, "date": "2000-01-01", "open": None, "high": None, "low": None,
            "close": None, "volume": None, "adj_close": None, "price_basis": None,
            "ingested_at": "2026-10-11 00:00:00+00:00"}


def _split_fixture(sym="XYZ", n=60, split_at=40, ratio=4.0, ingested_after=BATCH1):
    """原始價穩定上漲、第 `split_at` 天 4:1 split；同一批擷取的 adj_close 已把 split 吸收。"""
    dates = pd.bdate_range("2024-01-02", periods=n).strftime("%Y-%m-%d")
    true_px = 100.0 * np.exp(0.002 * np.arange(n))                  # 經濟上的價格路徑
    raw = np.where(np.arange(n) < split_at, true_px * ratio, true_px)  # 掛牌價：split 前是 4 倍
    rows = [_seed(sym)]
    for i, d in enumerate(dates):
        ing = BATCH1 if i < split_at else ingested_after
        # 一致的 as-of：同一批擷取時 adj_close 都在 split 後尺度；跨批時舊列停在舊尺度
        adj = true_px[i] if ing == ingested_after else (raw[i] if ingested_after != BATCH1 else true_px[i])
        rows.append(_row(sym, d, float(raw[i]), float(adj), ingested=ing, volume=1000.0 + i))
    return rows, dates


def test_seed_rows_excluded_by_query():
    assert "close IS NOT NULL" in str(ud.build_query("2024-01-01", "2024-12-31"))
    rows, dates = _split_fixture()
    bars = ud.read_bars(["xyz"], engine=_engine(rows))              # 小寫也接受
    assert len(bars) == len(dates), len(bars)
    assert bars["close"].notna().all() and (bars["date"] > "2000-01-01").all()
    assert bars["price_basis"].eq("raw").all()
    print("ok  種子列被 close IS NOT NULL 排除")


def test_start_end_are_inclusive():
    rows, dates = _split_fixture()
    bars = ud.read_bars(["XYZ"], start=dates[5], end=dates[9], engine=_engine(rows))
    assert list(bars["date"].dt.strftime("%Y-%m-%d")) == list(dates[5:10])
    print("ok  start／end 含端點")


def test_factor_is_adj_close_over_close():
    rows = [_row("AAA", "2024-03-01", 200.0, 190.0), _row("AAA", "2024-03-04", 210.0, 210.0)]
    adj = ud.adjust_ohlc(ud.read_bars(["AAA"], engine=_engine(rows)))
    np.testing.assert_allclose(adj["factor"], [0.95, 1.0])
    np.testing.assert_allclose(adj["close"], [190.0, 210.0])
    np.testing.assert_allclose(adj["open"], [200.0 * 0.99 * 0.95, 210.0 * 0.99])
    np.testing.assert_allclose(adj["volume"], [1000.0, 1000.0])  # 量不乘 factor
    print("ok  factor = adj_close / close，OHLC 皆乘，volume 不乘")


def test_split_day_has_no_false_flip():
    rows, _ = _split_fixture()
    eng = _engine(rows)
    bars = ud.read_bars(["XYZ"], engine=eng)
    adj = ud.close_panel(ud.adjust_ohlc(bars))["XYZ"]
    raw = bars.set_index("date")["close"]
    lb = 20
    sig_raw = np.sign(raw / raw.shift(lb) - 1).dropna()
    sig_adj = np.sign(adj / adj.shift(lb) - 1).dropna()
    assert (sig_raw < 0).any(), "fixture 應讓原始價在 split 後出現假翻空"
    assert (sig_adj > 0).all(), "還原後的 TSMOM 訊號不應在 split 日翻號"
    assert np.abs(np.diff(np.log(adj.to_numpy()))).max() < 0.01
    print("ok  split 日不出現假翻倉")


def test_split_between_ingest_batches_raises():
    rows, _ = _split_fixture(ingested_after=BATCH2)
    bars = ud.read_bars(["XYZ"], engine=_engine(rows))
    try:
        ud.adjust_ohlc(bars)
    except ud.UsDailyError as e:
        assert "as-of" in str(e), e
    else:
        raise AssertionError("跨擷取批次的 split 必須 raise")
    # 跨批次但沒有公司行動 → 正常通過
    ok_rows = [_row("BBB", "2024-03-01", 100.0, 100.0),
               _row("BBB", "2024-03-04", 101.0, 101.0, ingested=BATCH2)]
    ud.adjust_ohlc(ud.read_bars(["BBB"], engine=_engine(ok_rows)))
    print("ok  as-of 斷點 raise、無斷點的跨批次通過")


def test_small_split_between_batches_is_documented_gap():
    """已知限制（HH-700 MEDIUM-1）：5:4 split 跨批次落在 ln 1.5 門檻內，不 raise。

    這不是期望的行為，是**文件化的缺口**：由上游在公司行動時重寫歷史負責。
    哪天門檻或檢查方式改了、這條開始 raise，就要同步改模組 docstring。
    """
    rows, _ = _split_fixture(ratio=1.25, ingested_after=BATCH2)
    ud.adjust_ohlc(ud.read_bars(["XYZ"], engine=_engine(rows)))      # 不 raise
    rows, _ = _split_fixture(ratio=2.0, ingested_after=BATCH2)
    try:
        ud.adjust_ohlc(ud.read_bars(["XYZ"], engine=_engine(rows)))
    except ud.UsDailyError:
        pass
    else:
        raise AssertionError("2:1 split 跨批次必須 raise")
    print("ok  as-of 粗篩：2:1 raise、5:4 不擋（文件化缺口）")


def test_non_raw_basis_raises():
    rows = [_row("CCC", "2024-03-01", 100.0, 100.0), _row("CCC", "2024-03-04", 101.0, 101.0, basis="adjusted")]
    try:
        ud.adjust_ohlc(ud.read_bars(["CCC"], engine=_engine(rows)))
    except ud.UsDailyError:
        pass
    else:
        raise AssertionError("非 raw 口徑必須 raise")
    print("ok  非 raw 口徑 raise")


def test_missing_symbol_raises():
    rows, _ = _split_fixture()
    try:
        ud.read_bars(["XYZ", "NOPE"], engine=_engine(rows))
    except ud.UsDailyError as e:
        assert "NOPE" in str(e)
    else:
        raise AssertionError("缺 symbol 必須 raise")
    print("ok  缺 symbol raise")


def test_us_probe_fetch_keeps_old_pickle_shape():
    from tools.tw_xsec.us_probe import fetch_us_daily
    rows = (_split_fixture("XYZ")[0]
            + [_row("SPY", d, 400.0 + i, 400.0 + i) for i, d in enumerate(_split_fixture()[1])])
    us = fetch_us_daily(["SPY", "XYZ"], start="2024-01-01", engine=_engine(rows))
    assert list(us.columns) == ["SPY", "XYZ"] and us.index.name == "d"
    assert isinstance(us.index, pd.DatetimeIndex) and us.notna().all().all()
    print("ok  us_probe.fetch_us_daily 維持舊 pickle 形狀")


def test_equity_fetch_writes_universal_npy():
    import tempfile
    from tools.universal_probe import equity_fetch as ef
    rows, dates = _split_fixture(n=260, split_at=200)
    adj = ud.load_adjusted(["XYZ"], engine=_engine(rows))
    with tempfile.TemporaryDirectory() as d:
        r = ef.fetch_one("XYZ", adj, Path(d))
        arr = np.load(Path(d) / "XYZ_1day.npy")
    assert r["ok"] and arr.shape == (260, 6), (r, arr.shape)
    assert (arr[:, 0] % 86400 == 0).all() and pd.to_datetime(arr[0, 0], unit="s") == pd.Timestamp(dates[0])
    assert np.abs(np.diff(np.log(arr[:, 4]))).max() < 0.01           # 還原後 split 日無跳空
    print("ok  equity_fetch 寫出 [N,6] universal npy")


def test_fetchers_no_longer_call_vendors():
    for rel in ("tools/universal_probe/equity_fetch.py", "tools/tw_xsec/us_probe.py"):
        src = (REPO_ROOT / rel).read_text()
        for bad in ("import yfinance", "yf.download", "import requests", "alpaca.markets",
                    "alpaca_key", "alpaca_secret"):
            assert bad not in src, f"{rel} 仍含 {bad!r}"
    print("ok  取數工具不再 import／呼叫 yfinance、Alpaca")


if __name__ == "__main__":
    test_seed_rows_excluded_by_query()
    test_start_end_are_inclusive()
    test_factor_is_adj_close_over_close()
    test_split_day_has_no_false_flip()
    test_split_between_ingest_batches_raises()
    test_small_split_between_batches_is_documented_gap()
    test_non_raw_basis_raises()
    test_missing_symbol_raises()
    test_us_probe_fetch_keeps_old_pickle_shape()
    test_equity_fetch_writes_universal_npy()
    test_fetchers_no_longer_call_vendors()
    print("\nall ok  tests/test_us_daily.py")
