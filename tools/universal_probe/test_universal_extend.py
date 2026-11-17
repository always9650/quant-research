#!/usr/bin/env python
"""universal_extend 的純函式測試（合成資料，不連 DB）：reconcile、日期驗證、打包重現性。

執行：uv run python -m pytest tools/universal_probe/test_universal_extend.py
"""
import sys
from datetime import date
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

import argparse                                           # noqa: E402

import numpy as np                                        # noqa: E402
import pandas as pd                                       # noqa: E402
import pytest                                             # noqa: E402

# 資料同步工具 tools/data_manifest 不隨公開版發佈；缺模組時整檔 skip 而非收集錯誤
pytest.importorskip(
    "tools.data_manifest.pack",
    reason="需要 tools/data_manifest（內部資料同步工具，不隨 repo 發佈）")
from tools.data_manifest.pack import read_pack            # noqa: E402
from tools.universal_probe.equity_fetch import to_universal_npy  # noqa: E402
from tools.universal_probe.universal_extend import (      # noqa: E402
    check_ends, check_old_dir, daily_frame, pack_dir, parse_date, reconcile,
)

DAY = 86400.0


def series(n=10, start=1_700_000_000 // 86400 * 86400):
    rng = np.random.default_rng(0)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
    return np.column_stack([start + DAY * np.arange(n), close * 0.99, close * 1.01, close * 0.98, close,
                            rng.uniform(1e3, 2e3, n)])


def test_identical():
    a = series()
    r = reconcile(a.copy(), a)
    assert r["diff_rows"] == 0 and r["identical_rows"] == 10 and r["ret_diff_rows"] == 0


def test_constant_scale_keeps_returns():
    a = series()
    b = a.copy()
    b[:, 1:5] *= 0.99
    r = reconcile(b, a)
    assert r["diff_rows"] == 10 and r["ret_diff_rows"] == 0 and r["vol_diff_rows"] == 0
    assert r["close_ratio_min"] == pytest.approx(0.99) and r["close_ratio_max"] == pytest.approx(0.99)


def test_volume_only():
    a = series()
    b = a.copy()
    b[3, 5] += 7
    r = reconcile(b, a)
    assert r["vol_diff_rows"] == 1 and r["diff_rows"] == 1 and r["ret_diff_rows"] == 0
    assert r["first_diff_date"] == pd.to_datetime(a[3, 0], unit="s").date().isoformat()


def test_rows_after_old_range_not_overlap():
    big = series(14)
    a = big[:10]
    r = reconcile(big, a)
    assert r["overlap_rows_new"] == 10 and r["only_in_new"] == 0 and r["diff_rows"] == 0


def test_only_in_old_and_only_in_new():
    a = series(10)
    b = np.delete(a, 4, axis=0)
    assert reconcile(b, a)["only_in_old"] == 1
    c = a.copy()
    c[4, 0] += DAY / 2  # 新序列在舊範圍內多出一個舊檔沒有的日期
    r = reconcile(c, a)
    assert r["only_in_new"] == 1 and r["only_in_old"] == 1


def test_daily_frame_to_npy_roundtrip():
    a = series(5)
    df = pd.DataFrame({"d": pd.to_datetime(a[:, 0], unit="s").date, "Open": a[:, 1], "High": a[:, 2],
                       "Low": a[:, 3], "Close": a[:, 4], "Volume": a[:, 5]})
    np.testing.assert_array_equal(to_universal_npy(daily_frame(df)), a)


def test_parse_date():
    assert parse_date("2026-10-13") == date(2026, 10, 13)
    with pytest.raises(argparse.ArgumentTypeError):
        parse_date("2026/10/13")


def test_check_ends():
    today = date(2026, 10, 14)
    check_ends(date(2026, 10, 14), date(2026, 10, 13), today)
    with pytest.raises(ValueError, match="crypto-end"):
        check_ends(date(2026, 10, 13), today, today)
    with pytest.raises(ValueError, match="equity-end"):
        check_ends(date(2026, 10, 15), date(2026, 10, 13), today)


def test_check_old_dir(tmp_path):
    np.save(tmp_path / "A_1day.npy", series())
    check_old_dir(tmp_path, ["A"])
    with pytest.raises(FileNotFoundError, match="B_1day.npy"):
        check_old_dir(tmp_path, ["A", "B"])


def test_pack_dir_reproducible(tmp_path):
    out = tmp_path / "o"
    out.mkdir()
    for s in ("B", "A"):
        np.save(out / f"{s}_1day.npy", series())
        (out / f"{s}_1day.txt").write_text("Date\nOpen\n")
    h1 = pack_dir(out, ["B", "A"], tmp_path / "p1" / "universal_ext_x.npz")
    h2 = pack_dir(out, ["A", "B"], tmp_path / "p2" / "universal_ext_x.npz")
    assert h1 == h2
    assert sorted(read_pack(tmp_path / "p1" / "universal_ext_x.npz")) == [
        f"universal_ext_x/{s}_1day.{e}" for s in "AB" for e in ("npy", "txt")]
