#!/usr/bin/env python
"""`load_daily_panels` 的 `end` 右界回歸測試（合成資料，stub 掉 `pd.read_sql`、不連 DB）。

HH-253 LOW-3：`end` 分支原本只由 owner 與審核者各自以拋棄式 stub 驗過，沒有留下會再跑一次的東西。

涵蓋四件事：

  1. `end=None` 的 SQL 與 params **逐字**等於 1.5.0（`ebf4adf^`）的版本——預設路徑不得漂移
  2. `end` 給值時多出 `AND date <= :e`（`<=`，不是 `<`）且 `params['e']` 原樣帶入
  3. 右界 inclusive 的另一半：stub 回傳一列剛好等於 `end` 的資料，該列仍在 panel 裡
     （證明沒有再做一次 client 端右切）
  4. docstring 宣告的 back-adjust 錨點行為：`end` 之後還有 corp action 的 symbol，
     adj 軌的**水準**整段乘一個常數、**比值不變**
  5. 本檔自身的衛生：`pd.read_sql` 的行程級替換在離開 `read_sql_stub` 時就還原，
     不會汙染同一行程裡的其他測試（HH-257 LOW-2）

執行：uv run python tools/tw_xsec/test_common.py
"""
import contextlib
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]   # tools/<instrument>/ 位於 repo 根下兩層
sys.path.insert(0, str(REPO_ROOT))

import numpy as np                                # noqa: E402
import pandas as pd                               # noqa: E402

from tools.tw_xsec import common                  # noqa: E402

# 1.5.0（`ebf4adf^`）的無右界查詢，逐字釘住。
BASELINE_SQL = ("SELECT symbol,date,open,high,low,close,volume FROM tw_daily.bars "
                "WHERE date >= :s")

SENTINEL_ENGINE = object()   # 只用來證明 get_engine() 不會被呼叫


@contextlib.contextmanager
def read_sql_stub(monkey_frame):
    """把 `pd.read_sql` 換成錄下 (sql, params) 並回傳 `monkey_frame(params)` 的 stub。

    `common.pd` 就是 pandas 模組本身，替換是**行程級**的；因此還原與替換同層、綁在這個
    context manager 上，離開 with 區塊即生效，不依賴呼叫端記得收尾（HH-257 LOW-2）。

    yield `calls` list；每筆是 `{'sql': <str>, 'params': <dict>}`。
    """
    calls = []

    def fake_read_sql(sql, con, params=None, **kw):
        assert con is SENTINEL_ENGINE, "engine 被換掉了＝get_engine() 被呼叫，測試會連真 DB"
        calls.append({"sql": str(sql), "params": dict(params or {})})
        return monkey_frame(params or {})

    real_read_sql = common.pd.read_sql
    common.pd.read_sql = fake_read_sql
    try:
        yield calls
    finally:
        common.pd.read_sql = real_read_sql


def raw_rows(symbol="2330.TW", split_at=None, n=8, start="2024-01-01"):
    """n 根日 bar 的 raw 寬表列（欄序同 SQL：symbol,date,open,high,low,close,volume）。

    `split_at` 給索引時，該根起 close 腰斬（-50% ⇒ 超過 0.105 門檻 ⇒ 被認成 corp action）。
    """
    dates = pd.bdate_range(start, periods=n)
    close = np.full(n, 100.0)
    if split_at is not None:
        close[split_at:] = 50.0
    return pd.DataFrame({
        "symbol": [symbol] * n,
        "date": dates,
        "open": close, "high": close * 1.01, "low": close * 0.99, "close": close,
        "volume": np.full(n, 1_000_000.0),
    })


def frame_bounded_by(rows):
    """依 stub 收到的 params 在 client 端套用同一個右界，模擬 DB 的回傳。"""
    def build(params):
        out = rows[rows["date"] >= pd.Timestamp(params["s"])]
        if "e" in params:
            out = out[out["date"] <= pd.Timestamp(params["e"])]
        return out.reset_index(drop=True)
    return build


def test_default_path_sql_is_byte_identical():
    with read_sql_stub(frame_bounded_by(raw_rows())) as calls:
        p = common.load_daily_panels("2015-01-01", engine=SENTINEL_ENGINE)

    assert len(calls) == 1, calls
    assert calls[0]["sql"] == BASELINE_SQL, repr(calls[0]["sql"])
    assert calls[0]["params"] == {"s": "2015-01-01"}, calls[0]["params"]
    assert p.meta["end"] is None, p.meta
    print("ok  end=None：SQL 與 params 逐字等於 1.5.0")


def test_end_appends_inclusive_bound():
    with read_sql_stub(frame_bounded_by(raw_rows())) as calls:
        p = common.load_daily_panels("2015-01-01", engine=SENTINEL_ENGINE, end="2024-01-05")

    assert calls[0]["sql"] == BASELINE_SQL + " AND date <= :e", repr(calls[0]["sql"])
    assert " <= :e" in calls[0]["sql"], "右界必須是 <=（inclusive），不是 <"
    assert calls[0]["params"] == {"s": "2015-01-01", "e": "2024-01-05"}, calls[0]["params"]
    assert p.meta["end"] == "2024-01-05", p.meta
    print("ok  end 給值：多出 AND date <= :e，params 原樣帶入")


def test_right_bound_row_survives():
    """inclusive 的另一半：等於 `end` 的那一列不得在 client 端被切掉。"""
    end = "2024-01-05"
    with read_sql_stub(frame_bounded_by(raw_rows(n=8))) as calls:
        p = common.load_daily_panels("2024-01-01", engine=SENTINEL_ENGINE, end=end)

    assert pd.Timestamp(end) in p.raw_close.index, p.raw_close.index.tolist()
    assert p.raw_close.index.max() == pd.Timestamp(end), p.raw_close.index.max()
    assert calls[0]["params"]["e"] == end
    print("ok  end 當日的列仍在 panel 裡，且就是最後一列")


def test_end_reanchors_back_adjust():
    """docstring 的 back-adjust 錨點宣告：水準整段縮放、比值不變。

    corp action（close 腰斬）落在索引 5；`end` 取索引 3 ⇒ 右界在事件之前。
    """
    rows = raw_rows(n=8, split_at=5)
    event_date = rows["date"].iloc[5]
    before_event = rows["date"].iloc[3].strftime("%Y-%m-%d")

    with read_sql_stub(frame_bounded_by(rows)):
        full = common.load_daily_panels("2024-01-01", engine=SENTINEL_ENGINE)
    with read_sql_stub(frame_bounded_by(rows)):
        bounded = common.load_daily_panels("2024-01-01", engine=SENTINEL_ENGINE,
                                           end=before_event)

    assert full.meta["corp_action_events"] == 1, full.meta
    assert bounded.meta["corp_action_events"] == 0, bounded.meta
    assert event_date not in bounded.adj_close.index

    overlap = bounded.adj_close.index
    a = full.adj_close.loc[overlap, "2330"]
    b = bounded.adj_close.loc[overlap, "2330"]

    # 水準：整段差一個常數（這裡是腰斬的 0.5）
    ratio = (a / b).dropna()
    assert len(ratio) == len(overlap) and ratio.notna().all(), ratio
    assert np.allclose(ratio.to_numpy(), 0.5), ratio.to_numpy()

    # 比值：段內逐期變化完全相同（raw 軌是定值，兩邊的 pct_change 都該是 0）
    assert np.allclose(a.pct_change().dropna().to_numpy(),
                       b.pct_change().dropna().to_numpy()), "比值不該隨 end 改變"
    print("ok  end 之後有 corp action：adj 水準 ×0.5、比值不變")


def test_stub_does_not_leak():
    """替換是行程級的，所以還原也必須在 with 收尾，而不是留給呼叫端。"""
    real_read_sql = pd.read_sql
    with read_sql_stub(frame_bounded_by(raw_rows())):
        assert pd.read_sql is not real_read_sql, "stub 沒裝上"
    assert pd.read_sql is real_read_sql, "離開 with 之後 pd.read_sql 仍是 stub"
    print("ok  stub 不外洩：離開 with 區塊即還原 pd.read_sql")


if __name__ == "__main__":
    test_default_path_sql_is_byte_identical()
    test_end_appends_inclusive_bound()
    test_right_bound_row_survives()
    test_end_reanchors_back_adjust()
    test_stub_does_not_leak()
    print("\nall ok  tools/tw_xsec/test_common.py")
