#!/usr/bin/env python
"""`tools/universal_probe/us_daily_compare.py:compare_one` 的小 fixture 測試（HH-705；不連 DB）。

涵蓋：

  1. 只比重疊區間，且右端被 `end` 截斷
  2. 日期集合差：old 有 new 沒有＝missing，反之＝extra
  3. level 差（as-of 錨點的常數倍）只進 `max_rel`，不進日報酬差 `max_dret`
  4. 單日報酬差被 `max_dret`／`argmax_dret`／`n_dret_gt_1e-3` 抓到
  5. 兩邊都有 volume 才報 `vol_ratio_med`

執行：uv run python tests/test_us_daily_compare.py
"""
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]   # tests/ 位於 repo 根下一層
sys.path.insert(0, str(REPO_ROOT))

import numpy as np                                # noqa: E402
import pandas as pd                               # noqa: E402

from tools.universal_probe.us_daily_compare import compare_one  # noqa: E402


def _frame(dates, close, volume=None):
    d = {"close": np.asarray(close, dtype=float)}
    if volume is not None:
        d["volume"] = np.asarray(volume, dtype=float)
    return pd.DataFrame(d, index=pd.DatetimeIndex(dates))


def test_overlap_and_end_clip():
    new = _frame(pd.date_range("2024-01-01", periods=10), np.arange(10) + 100.0)
    old = _frame(pd.date_range("2024-01-03", periods=10), np.arange(2, 12) + 100.0)
    r = compare_one(new, old, end="2024-01-08")
    assert r["range"] == "2024-01-03~2024-01-08", r["range"]
    assert r["rows_new"] == r["rows_old"] == 6
    assert r["d_rows"] == 0 and r["missing"] == r["extra"] == 0
    assert r["max_rel"] == 0 and r["max_dret"] == 0
    print("ok  overlap ∩ end 截斷")


def test_date_set_differences():
    days = pd.date_range("2024-01-01", periods=6)
    new = _frame(days.delete(2), np.full(5, 100.0))            # 少 01-03
    old = _frame(days.delete(4), np.full(5, 100.0))            # 少 01-05
    r = compare_one(new, old, end="2024-12-31")
    assert (r["missing"], r["missing_eg"]) == (1, "2024-01-03"), r
    assert (r["extra"], r["extra_eg"]) == (1, "2024-01-05"), r
    print("ok  missing／extra 日期")


def test_level_offset_is_not_return_diff():
    days = pd.date_range("2024-01-01", periods=5)
    c = np.array([100.0, 101.0, 99.0, 102.0, 103.0])
    r = compare_one(_frame(days, c), _frame(days, c * 1.02), end="2024-12-31")
    assert abs(r["max_rel"] - abs(1 / 1.02 - 1)) < 1e-12, r["max_rel"]
    assert r["max_dret"] < 1e-12 and r["n_dret_gt_1e-3"] == 0, r
    print("ok  常數倍 level 差只在 max_rel")


def test_single_day_return_diff():
    days = pd.date_range("2024-01-01", periods=5)
    c = np.array([100.0, 101.0, 99.0, 102.0, 103.0])
    o = c.copy()
    o[3] = 101.0                                               # 01-04 一天偏離
    r = compare_one(_frame(days, c), _frame(days, o), end="2024-12-31")
    assert r["argmax_dret"] in ("2024-01-04", "2024-01-05"), r["argmax_dret"]
    assert r["n_dret_gt_1e-3"] == 2, r                          # 偏離日＋回補日
    print("ok  單日報酬差")


def test_volume_ratio_only_when_both_have_volume():
    days = pd.date_range("2024-01-01", periods=4)
    c = np.full(4, 100.0)
    old = _frame(days, c, volume=[200.0, 200.0, 400.0, 200.0])
    assert "vol_ratio_med" not in compare_one(_frame(days, c), old, end="2024-12-31")
    r = compare_one(_frame(days, c, volume=[100.0] * 4), old, end="2024-12-31")
    assert r["vol_ratio_med"] == 2.0, r["vol_ratio_med"]
    print("ok  vol_ratio_med")


if __name__ == "__main__":
    test_overlap_and_end_clip()
    test_date_set_differences()
    test_level_offset_is_not_return_diff()
    test_single_day_return_diff()
    test_volume_ratio_only_when_both_have_volume()
    print("\nall ok  tests/test_us_daily_compare.py")
