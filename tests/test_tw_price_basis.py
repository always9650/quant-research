#!/usr/bin/env python
"""`modules/tw_price_basis.py` 的測試（合成資料，不連 DB）。

涵蓋 HH-290 的四條要求：

  1. `select_list` 在欄位**不存在**時代換成 `NULL` 常數——欄位是 HH-132 PR merge 後
     下一次擷取才出現的，讀取端必須同時能跑在加欄位前後
  2. `NULL` 不是「大概是 raw」：它是獨立的第三種值，`accept` 要不要收它由呼叫點明寫
  3. `'adjusted'` 被 `ACCEPT_RAW_OR_UNKNOWN` 擋下（下游會再 back-adjust 一次），
     而且是 **raise** 不是逐列丟掉——丟掉只會留下一條挖了洞的混口徑序列（HH-302）
  4. 全部被擋下時 raise，而不是回空表——空表會在下游變成「這段期間沒有資料」

另外釘住 HH-302 的 LOW-1：欄位探測失敗必須在 stderr 留一行，否則與「欄位還沒加」
分辨不出來，整批列會被默默讀成 unknown。

執行：uv run python tests/test_tw_price_basis.py
"""
import contextlib
import io
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]   # tests/ 位於 repo 根下一層
sys.path.insert(0, str(REPO_ROOT))

import pandas as pd                               # noqa: E402

from modules import tw_price_basis as pb          # noqa: E402


class FakeEngine:
    """只有 `url`；`connect()` 直接炸掉＝探測不到欄位（模擬尚未加欄位的 DB）。"""

    def __init__(self, url, exc: Exception | None = None):
        self.url = url
        self.exc = exc or RuntimeError("no DB in tests")

    def connect(self):
        raise self.exc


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
    # 探測失敗的指紋是行程級的，製造它的測試負責收乾淨（HH-257 LOW-2 建立的慣例），
    # 以免洩漏到同行程的其他測試模組。指紋鍵是 `(engine.url, 例外型別名)`，本檔兩條
    # 探測測試的 URL 刻意不同，所以目前不會互相影響（HH-310 LOW-1 實測）
    try:
        assert pb.columns_available(e) is False
        assert pb.select_list(e) == ("NULL::double precision AS adj_close,"
                                     "NULL::text AS price_basis")
        assert pb.select_list(e, with_adj_close=False) == "NULL::text AS price_basis"
    finally:
        pb._probe_failures.discard((str(e.url), "RuntimeError"))
    print("ok  欄位不存在：SELECT 代換成 NULL 常數，欄名不變")


def test_select_list_uses_real_columns_when_present():
    e = FakeEngine("postgresql://u:***@h:5432/after_migration")
    # 替換是行程級的，所以還原也必須由本測試負責（HH-257 LOW-2 建立的慣例）
    pb._columns_cache[str(e.url)] = frozenset(
        {"symbol", "date", "open", "high", "low", "close", "volume",
         "adj_close", "price_basis", "ingested_at"})
    try:
        assert pb.columns_available(e) is True
        assert pb.select_list(e) == "adj_close,price_basis"
        assert pb.select_list(e, with_adj_close=False) == "price_basis"
    finally:
        pb._columns_cache.pop(str(e.url), None)
    print("ok  欄位存在：直接選真欄位")


def test_probe_failure_is_announced_not_silent():
    """探測失敗不能靜默：否則與「欄位還沒加」在 run log 上分辨不出來。

    靜默回 False 的後果是整批列被讀成 unknown、`ACCEPT_RAW_OR_UNKNOWN` 一列不丟。

    例外刻意用**真實形狀**（psycopg2 `OperationalError` 實測是四行，見 HH-308 LOW-2）：
    合成一個本來就只有一行的 `RuntimeError("no DB in tests")` 驗不到正規化有沒有發生。
    """
    e = FakeEngine("postgresql://u:***@h:5432/probe_fails", exc=RuntimeError(
        '(psycopg2.OperationalError) connection to server at "127.0.0.1", '
        'port 59999 failed: Connection refused\n'
        '\tIs the server running on that host and accepting TCP/IP connections?\n'
        '\n(Background on this error at: https://sqlalche.me/e/20/e3q8)'))
    buf = io.StringIO()
    try:
        with contextlib.redirect_stderr(buf):
            assert pb.columns_available(e) is False
            assert pb.columns_available(e) is False   # 同一個錯誤只印一次
    finally:
        pb._probe_failures.discard((str(e.url), "RuntimeError"))

    lines = [l for l in buf.getvalue().splitlines() if l.strip()]
    assert len(lines) == 1, lines                    # 多行例外被正規化成一行
    assert "RuntimeError" in lines[0] and "unknown" in lines[0], lines[0]
    assert "Connection refused" in lines[0], lines[0]        # 第一行＝原因，保留
    assert "TCP/IP" not in lines[0], lines[0]                # 後續行（hint／連結）截掉
    # 本模組不內插 `engine.url`；例外自己帶的 host／port 不在它的控制範圍（LOW-2）
    assert "***" not in lines[0] and "probe_fails" not in lines[0], lines[0]
    print("ok  探測失敗印一行（多行例外被正規化），不內插 engine.url")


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


def test_adjusted_rows_raise_instead_of_leaving_a_hole():
    """`'adjusted'` 不能逐列丟掉：剩下的列不是一條完整的 raw 序列。

    丟掉會讓時間序列中間被挖洞（口徑混用的標的還會被截頭），而結果接著被寫成
    canonical npy，之後 `--skip-existing` 與 npy-first 永遠沿用那份殘缺 cache。
    """
    df = bars(["raw", "adjusted", None])
    try:
        pb.enforce_basis(df, accept=pb.ACCEPT_RAW_OR_UNKNOWN, site="t")
    except pb.PriceBasisError as exc:
        assert "tw_min.klines" in str(exc), str(exc)
        assert "'adjusted'" in str(exc), str(exc)
    else:
        raise AssertionError("'adjusted' 出現且不被 accept 時必須 raise，不能只丟掉那幾列")

    # 明寫收它的呼叫點照常拿到全部列（本函式不替呼叫點決定）
    out = pb.enforce_basis(df, accept=(pb.RAW, pb.ADJUSTED, pb.UNKNOWN), site="t")
    assert len(out) == 3, out
    assert out.attrs["price_basis"]["counts"]["adjusted"] == 1
    print("ok  'adjusted' 不被 accept → raise；明寫收它 → 照常通過")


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
    test_probe_failure_is_announced_not_silent()
    test_null_is_its_own_third_value()
    test_adjusted_rows_raise_instead_of_leaving_a_hole()
    test_misspelled_basis_is_not_cleaned_up()
    test_everything_dropped_raises()
    test_missing_column_counts_as_unknown()
    print("\nall ok  tests/test_tw_price_basis.py")
