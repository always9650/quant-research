#!/usr/bin/env python
"""`modules/tw_price_basis.py` 的測試（合成資料，不連 DB）。

涵蓋 HH-290 的四條要求：

  1. `select_list` 在欄位**不存在**時代換成 `NULL` 常數——欄位是 HH-132 PR merge 後
     下一次擷取才出現的，讀取端必須同時能跑在加欄位前後
  2. `NULL` 不是「大概是 raw」：它是獨立的第三種值，`accept` 要不要收它由呼叫點明寫
  3. `'adjusted'` 被 `ACCEPT_RAW_OR_UNKNOWN` 擋下（下游會再 back-adjust 一次）
  4. 全部被擋下時 raise，而不是回空表——空表會在下游變成「這段期間沒有資料」

執行：uv run python tests/test_tw_price_basis.py
"""
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]   # tests/ 位於 repo 根下一層
sys.path.insert(0, str(REPO_ROOT))

import pandas as pd                               # noqa: E402

from modules import tw_price_basis as pb          # noqa: E402


class FakeEngine:
    """只有 `url`；`connect()` 直接炸掉＝探測不到欄位（模擬尚未加欄位的 DB）。"""

    def __init__(self, url):
        self.url = url

    def connect(self):
        raise RuntimeError("no DB in tests")


def bars(basis_values, with_column=True):
    n = len(basis_values)
    df = pd.DataFrame({
        "symbol": ["2330.TW"] * n,
        "date": pd.bdate_range("2024-01-01", periods=n),
        "close": [100.0] * n,
    })
    if with_column:
        df["price_basis"] = basis_values
    return df


def test_select_list_degrades_when_columns_absent():
    e = FakeEngine("postgresql://u:***@h:5432/netget_stocks")
    assert pb.columns_available(e) is False
    assert pb.select_list(e) == ("NULL::double precision AS adj_close,"
                                 "NULL::text AS price_basis")
    assert pb.select_list(e, with_adj_close=False) == "NULL::text AS price_basis"
    print("ok  欄位不存在：SELECT 代換成 NULL 常數，欄名不變")


def test_select_list_uses_real_columns_when_present():
    e = FakeEngine("postgresql://u:***@h:5432/after_migration")
    pb._columns_cache[str(e.url)] = frozenset(
        {"symbol", "date", "open", "high", "low", "close", "volume",
         "adj_close", "price_basis", "ingested_at"})
    assert pb.columns_available(e) is True
    assert pb.select_list(e) == "adj_close,price_basis"
    assert pb.select_list(e, with_adj_close=False) == "price_basis"
    print("ok  欄位存在：直接選真欄位")


def test_null_is_its_own_third_value():
    df = bars(["raw", None, "raw"])

    strict = pb.enforce_basis(df, accept=pb.ACCEPT_RAW_ONLY, site="t")
    assert len(strict) == 2, strict
    assert strict.attrs["price_basis"]["counts"] == {"raw": 2, "unknown": 1}
    assert strict.attrs["price_basis"]["rows_dropped"] == 1

    lenient = pb.enforce_basis(df, accept=pb.ACCEPT_RAW_OR_UNKNOWN, site="t")
    assert len(lenient) == 3, lenient
    assert lenient.attrs["price_basis"]["rows_dropped"] == 0

    # 兩個宣告讀同一批列卻拿到不同結果＝NULL 沒有被偷偷當成 raw
    assert "price_basis" not in strict.columns and "price_basis" not in lenient.columns
    print("ok  NULL 是獨立的第三種值，收不收由 accept 決定")


def test_adjusted_rows_are_rejected_by_default():
    df = bars(["raw", "adjusted", None])
    out = pb.enforce_basis(df, accept=pb.ACCEPT_RAW_OR_UNKNOWN, site="t")
    assert len(out) == 2, out
    assert out.attrs["price_basis"]["counts"]["adjusted"] == 1
    print("ok  'adjusted' 被預設 accept 擋下（否則下游雙重還原）")


def test_misspelled_basis_is_not_cleaned_up():
    """NetGetStocks 的 CHECK 只允許小寫兩值；拼錯的值必須被擋，不是被洗乾淨。"""
    out = pb.enforce_basis(bars(["RAW", None]), accept=pb.ACCEPT_RAW_OR_UNKNOWN, site="t")
    assert len(out) == 1, out
    assert out.attrs["price_basis"]["counts"] == {"RAW": 1, "unknown": 1}
    print("ok  'RAW' 不被正規化成 'raw'")


def test_everything_dropped_raises():
    try:
        pb.enforce_basis(bars([None, None]), accept=pb.ACCEPT_RAW_ONLY, site="t")
    except pb.PriceBasisError as exc:
        assert "rebuild_tw_daily_raw.py" in str(exc), str(exc)
        assert "tw_min.klines" in str(exc), str(exc)
    else:
        raise AssertionError("全部被擋下時必須 raise，不能回空表")

    # 本來就沒有列：不是口徑問題，不該 raise
    empty = pb.enforce_basis(bars([]), accept=pb.ACCEPT_RAW_ONLY, site="t")
    assert len(empty) == 0
    print("ok  全被擋下 → raise（含補救路徑）；本來就空 → 不 raise")


def test_missing_column_counts_as_unknown():
    """欄位不在回傳的 frame 裡，與「列的口徑是 NULL」是同一件事。"""
    df = bars([None, None], with_column=False)
    out = pb.enforce_basis(df, accept=pb.ACCEPT_RAW_OR_UNKNOWN, site="t")
    assert len(out) == 2
    assert out.attrs["price_basis"]["counts"] == {"unknown": 2}
    try:
        pb.enforce_basis(df, accept=pb.ACCEPT_RAW_ONLY, site="t")
    except pb.PriceBasisError:
        pass
    else:
        raise AssertionError("沒有欄位時 ACCEPT_RAW_ONLY 必須 raise")
    print("ok  欄位缺席＝全部 unknown")


if __name__ == "__main__":
    test_select_list_degrades_when_columns_absent()
    test_select_list_uses_real_columns_when_present()
    test_null_is_its_own_third_value()
    test_adjusted_rows_are_rejected_by_default()
    test_misspelled_basis_is_not_cleaned_up()
    test_everything_dropped_raises()
    test_missing_column_counts_as_unknown()
    print("\nall ok  tests/test_tw_price_basis.py")
