#!/usr/bin/env python
"""wbr1_p1_sep.RawBook 的 DEV_END 防線測試（合成資料，不讀 Datas/、不連 DB）。

涵蓋 HH-119 第 2 項的四件事（HH-120 MEDIUM finding）：
  1. DEV_END 是 well_bcretest1 design.md §P1 的 2022-01-01，且上界**不含** DEV_END 本身
  2. 切前／切後，dev 前綴的每條通道與每個方法輸出逐格相同（切尾端動不到留下來的列）
  3. 來源沒覆蓋到 dev 末端 → raise（訊息含「未覆蓋 dev 末端」）
  4. 來源完全沒有 DEV_END 之前的 bar → raise

執行：uv run python tools/well_gen/test_wbr1_p1_sep.py
"""
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]   # tools/<instrument>/ 位於 repo 根下兩層
sys.path.insert(0, str(REPO_ROOT))

import numpy as np                                        # noqa: E402
import pandas as pd                                       # noqa: E402

from tools.well_gen import wbr1_p1_sep as S                # noqa: E402

DEV_END = pd.Timestamp("2022-01-01 00:00:00")
PER_ROW = ("ts", "ret", "up", "lo", "body", "logv", "sigma", "vbar", "gap")

FAILURES = []


def check(label, cond, detail=""):
    print(f"{'PASS' if cond else 'FAIL'}  {label}{f' — {detail}' if detail and not cond else ''}")
    if not cond:
        FAILURES.append(label)


def same(a, b) -> bool:
    """逐格相同；NaN 視為相等（sigma / vbar 的暖機段本來就是 NaN）。"""
    if a.shape != b.shape:
        return False
    if a.dtype.kind == "f":
        na, nb = np.isnan(a), np.isnan(b)
        return bool(np.array_equal(na, nb) and np.array_equal(a[~na], b[~nb]))
    return bool(np.array_equal(a, b))


def write_raw(path: Path, start, end, gap_at=None) -> pd.DatetimeIndex:
    """合成 {SYM}_1min_OHLCV.npy：cols = Date(pd.Timestamp), Open, High, Low, Close, Volume。

    `end` 為含（要讓來源真的有一根落在 DEV_END 上，才測得出上界含不含）。
    `gap_at` 起 30 分鐘的缺 bar，用來讓 gap / n_gap 通道非全零。
    """
    idx = pd.date_range(start, end, freq="1min")
    if gap_at is not None:
        idx = idx.difference(pd.date_range(gap_at, periods=30, freq="1min"))
    rng = np.random.default_rng(7)
    n = len(idx)
    c = 10_000.0 * np.exp(np.cumsum(rng.normal(0.0, 1e-4, n)))
    o = np.concatenate([[c[0]], c[:-1]])
    h = np.maximum(o, c) * (1.0 + np.abs(rng.normal(0.0, 5e-5, n)))
    lo = np.minimum(o, c) * (1.0 - np.abs(rng.normal(0.0, 5e-5, n)))
    v = np.abs(rng.normal(100.0, 10.0, n)) + 1.0
    arr = np.empty((n, 6), dtype=object)
    arr[:, 0] = list(idx)
    for j, col in enumerate((o, h, lo, c, v), start=1):
        arr[:, j] = col
    np.save(path, arr)
    return idx


def build(dev_end) -> S.RawBook:
    S.DEV_END = dev_end
    return S.RawBook()


def main():
    check("DEV_END 是 well_bcretest1 spec 的 2022-01-01", S.DEV_END == DEV_END, str(S.DEV_END))

    with tempfile.TemporaryDirectory() as tmp:
        S.RAW_NPY = Path(tmp) / "BTCUSDT_1min_OHLCV.npy"

        # 來源跨過 DEV_END：dev 段 21 天，尾端再多 5 天（＝改動前會一起讀進來的那段）
        idx = write_raw(S.RAW_NPY, DEV_END - pd.Timedelta(days=21), DEV_END + pd.Timedelta(days=5),
                        gap_at=DEV_END - pd.Timedelta(days=3))
        check("合成來源含恰好落在 DEV_END 的那根 bar", (idx == DEV_END).any())

        cut = build(DEV_END)                                   # 本 PR 的行為
        full = build(idx.max() + pd.Timedelta(minutes=1))      # 等價於改動前：讀到陣列尾端
        n = len(cut.ts)

        # 1. 上界不含 DEV_END 本身
        check("切後列數 < 未切列數（切確實有作用）", n < len(full.ts), f"{n} vs {len(full.ts)}")
        check("切後末根 = DEV_END 前一分鐘",
              pd.Timestamp(cut.ts[-1]) == DEV_END - pd.Timedelta(minutes=1),
              str(pd.Timestamp(cut.ts[-1])))
        check("切後沒有任何 bar >= DEV_END", cut.ts.max() < DEV_END.value)

        # 2. dev 前綴逐通道 identical
        for name in PER_ROW:
            check(f"通道 {name} 切前／切後 identical",
                  same(getattr(full, name)[:n], getattr(cut, name)))
        check("gap 通道非全 False（缺 bar 有被測到）", bool(cut.gap.any()))

        k = int(np.searchsorted(full.cidx15, n - 1, side="right"))
        check(f"atr15_rel[:{k}] identical", same(full.atr15_rel[:k], cut.atr15_rel[:k]))
        check(f"cidx15[:{k}] identical", same(full.cidx15[:k], cut.cidx15[:k]))
        check("切後 15-min bar 數涵蓋整個 dev 段", len(cut.atr15_rel) >= k)

        rng = np.random.default_rng(0)
        sample = np.unique(np.concatenate([
            rng.integers(S.SIGMA_WIN, n, size=2000), [S.SIGMA_WIN, n - 2, n - 1]]))
        v = np.where(rng.random(len(sample)) > 0.5, 1.0, -1.0)
        for L in S.WINDOWS:
            Wf, Wc = full.window(sample, v, L), cut.window(sample, v, L)
            check(f"window(L={L}) identical（{len(sample)} 個 dev 索引）", same(Wf, Wc))
            if L == 240:
                check("summary(240) identical", same(full.summary(Wf), cut.summary(Wc)))
        for name in ("level", "atr"):
            check(f"{name}() identical", same(getattr(full, name)(sample), getattr(cut, name)(sample)))
        for L in S.WINDOWS:
            check(f"n_gap(L={L}) identical", full.n_gap(sample, L) == cut.n_gap(sample, L))
        check("locate() identical",
              same(full.locate(cut.ts[sample])[0], cut.locate(cut.ts[sample])[0]))

        # 3. 來源沒覆蓋到 dev 末端 → raise
        write_raw(S.RAW_NPY, DEV_END - pd.Timedelta(days=21), DEV_END - pd.Timedelta(days=2))
        try:
            build(DEV_END)
            check("來源未覆蓋 dev 末端要 raise", False)
        except ValueError as exc:
            check("來源未覆蓋 dev 末端要 raise", True)
            check("訊息指出未覆蓋 dev 末端", "未覆蓋 dev 末端" in str(exc), str(exc))

        # 容差邊界：dev 末端前 1 小時仍在 1 天容差內，不該 raise
        write_raw(S.RAW_NPY, DEV_END - pd.Timedelta(days=21), DEV_END - pd.Timedelta(hours=1))
        try:
            book = build(DEV_END)
            check("dev 末端前 1 小時在容差內、不 raise",
                  pd.Timestamp(book.ts[-1]) == DEV_END - pd.Timedelta(hours=1))
        except ValueError as exc:
            check("dev 末端前 1 小時在容差內、不 raise", False, str(exc))

        # 4. 完全沒有 DEV_END 之前的 bar → raise
        write_raw(S.RAW_NPY, DEV_END, DEV_END + pd.Timedelta(days=5))
        try:
            build(DEV_END)
            check("沒有 dev 段 bar 要 raise", False)
        except ValueError as exc:
            check("沒有 dev 段 bar 要 raise", True)
            check("訊息指出沒有 dev 段 bar", "之前的 1-min bar" in str(exc), str(exc))

    print("\n" + ("全部通過" if not FAILURES else f"失敗 {len(FAILURES)}：{FAILURES}"))
    return 1 if FAILURES else 0


if __name__ == "__main__":
    sys.exit(main())
