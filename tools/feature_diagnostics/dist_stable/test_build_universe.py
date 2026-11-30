#!/usr/bin/env python
"""`build_universe.transfer_one` 的口徑紀錄存活測試（合成資料，不連 DB、不寫 `Datas/`）。

HH-302 LOW-4(a)：`transfer_one` → `main()` 的口徑紀錄整條靠 pandas `__finalize__`
把 `df.attrs` 帶過 `drop` → `copy` → `back_adjust_ohlcv` → `df["Date"] = …` 四步。
在釘住的 pandas 2.2.3 上這四步都保留 attrs，但沒有任何測試釘住它：將來 bump pandas
時 `price_basis_rows` 會默默變成每檔都算進 `symbols_reused_npy`，而且不會有人發現——
這類「安靜地退化成沒有紀錄」正是 `price_basis_rows` 這份紀錄想防的形狀。

同時釘住 `main()` 消費的 attrs 契約（`counts` ＋ `accept`）：LOW-3 的
`price_basis_rows` / `price_basis_rows_dropped` 拆分就是靠 `accept` 判斷哪些列進了 npy。

執行：uv run python tools/feature_diagnostics/dist_stable/test_build_universe.py
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))

import pandas as pd                                        # noqa: E402

from modules import tw_price_basis as pb                    # noqa: E402
from tools.feature_diagnostics.dist_stable import build_universe as bu   # noqa: E402

SYMBOL = "2330.TW"


class FakeLoader:
    """只提供 `transfer_one` 用到的 `load_stocks`，回傳帶口徑欄的合成日線。"""

    def __init__(self, basis_values):
        self.basis_values = basis_values

    def load_stocks(self, symbols, force_raw=False):
        n = len(self.basis_values)
        df = pd.DataFrame({
            "Date": pd.bdate_range("2024-01-01", periods=n),
            "Open": [100.0] * n,
            "High": [101.0] * n,
            "Low": [99.0] * n,
            # 第 n-1 根腰斬＝一個公司行動跳空，讓 back_adjust_ohlcv 真的動到價格
            "Close": [100.0] * (n - 1) + [50.0],
            "Volume": [1000.0] * n,
            "price_basis": self.basis_values,
        })
        # 走真的 enforce_basis，attrs 才是正式路徑寫上去的那一份
        df = pb.enforce_basis(df, accept=pb.ACCEPT_RAW_OR_UNKNOWN,
                              site="test_build_universe")
        yield df, symbols[0]


def test_attrs_survive_transfer_one():
    loader = FakeLoader(["raw"] * 5 + [None] * 5)
    with tempfile.TemporaryDirectory() as d:
        out, n_events = bu.transfer_one(loader, SYMBOL, d, enable_volume=True,
                                        skip_existing=False, back_adjust=True)

    assert out is not None and len(out) == 10, out
    assert n_events == 1, n_events          # 腰斬那一根被認出來＝真的跑過 back_adjust
    meta = out.attrs.get(pb.BASIS_COLUMN)
    assert meta, "attrs['price_basis'] 在 transfer_one 之後消失了（pandas __finalize__ 退化？）"
    assert meta["counts"] == {"raw": 5, "unknown": 5}, meta
    assert meta["accept"] == ["raw", "unknown"], meta   # main() 的 kept/dropped 拆分靠這欄
    print("ok  口徑紀錄活過 drop → copy → back_adjust → Date 賦值四步")


def test_reused_npy_has_no_basis_record():
    """`--skip-existing` 讀回來的 frame 沒有口徑紀錄——那是檔數，不是列數。

    `main()` 因此把它記進 `symbols_reused_npy`，不混進 `price_basis_rows`。
    """
    loader = FakeLoader(["raw"] * 4)
    with tempfile.TemporaryDirectory() as d:
        bu.transfer_one(loader, SYMBOL, d, enable_volume=True,
                        skip_existing=False, back_adjust=True)
        again, n_events = bu.transfer_one(loader, SYMBOL, d, enable_volume=True,
                                          skip_existing=True, back_adjust=True)

    assert again is not None and n_events == -1, n_events
    assert pb.BASIS_COLUMN not in again.attrs, again.attrs
    print("ok  reused npy 沒有口徑紀錄（單位是檔數，與列數分開記）")


def test_adjusted_rows_abort_the_transfer():
    """口徑是 `'adjusted'` 時 `transfer_one` 不能寫出一份殘缺的 canonical npy。"""
    loader = FakeLoader(["raw", "adjusted", "raw", None])
    with tempfile.TemporaryDirectory() as d:
        try:
            bu.transfer_one(loader, SYMBOL, d, enable_volume=True,
                            skip_existing=False, back_adjust=True)
        except pb.PriceBasisError:
            written = list(Path(d).iterdir())
            assert not written, f"raise 之後不該留下檔案：{written}"
        else:
            raise AssertionError("'adjusted' 必須讓 transfer_one 失敗，不是挖洞後寫 npy")
    print("ok  'adjusted' 讓 transfer 失敗，不會留下殘缺 npy")


def test_split_basis_counts_buckets_by_accept():
    """`price_basis_rows` / `_rows_dropped` 的分桶是純函式，直接測（HH-308 LOW-4）。

    `main()` 的彙總本身要連 DB 跑 1443 檔才驗得到，但「哪些列進了 npy」這個判斷不必：
    它只看 attrs 的 `accept` 與 `counts`。
    """
    kept, dropped = bu.split_basis_counts(
        {"accept": ["raw"], "counts": {"raw": 3, "unknown": 2}})
    assert kept == {"raw": 3} and dropped == {"unknown": 2}, (kept, dropped)

    # 拼錯的值不在 accept 裡＝被丟掉（`_normalize` 刻意不洗乾淨）
    kept, dropped = bu.split_basis_counts(
        {"accept": ["raw", "unknown"], "counts": {"raw": 1, "RAW": 4, "unknown": 2}})
    assert kept == {"raw": 1, "unknown": 2} and dropped == {"RAW": 4}, (kept, dropped)

    # 欄位缺席＝整批 unknown；`ACCEPT_RAW_OR_UNKNOWN` 收它，所以全進 npy
    kept, dropped = bu.split_basis_counts(
        {"accept": ["raw", "unknown"], "counts": {"unknown": 7}})
    assert kept == {"unknown": 7} and dropped == {}, (kept, dropped)
    print("ok  分桶只看 accept：不被接受的列（含拼錯值）歸 dropped")


if __name__ == "__main__":
    test_attrs_survive_transfer_one()
    test_reused_npy_has_no_basis_record()
    test_adjusted_rows_abort_the_transfer()
    test_split_basis_counts_buckets_by_accept()
    print("\nall ok  tools/feature_diagnostics/dist_stable/test_build_universe.py")
