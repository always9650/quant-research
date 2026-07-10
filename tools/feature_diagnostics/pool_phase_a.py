"""Phase A data engineering for the crypto 1MIN pooled GBDT-WF probe.

Pre-registered design: autoresearch/crypto_1min_gbdt_wf_pool/design.md (§2).

Subcommands:
  derive    strip the Volume column from {SYM}USDT_1min_OHLCV.npy to produce
            {SYM}USDT_1min_raw.npy (+ paired .txt, 5 lines), bitwise-isomorphic
            to BTCUSDT_1min_raw.npy. BTC itself is skipped (raw pre-exists).
  validate  hard verification gate (design.md §2.3):
              * per-symbol _v3.txt identical line-by-line to BTCUSDT_1min_v3.txt
              * v3 npy numeric, 99 cols, rows == raw rows - 100
              * Date strictly increasing
              * BTC calendar-window selection reproduces the previous round's
                row geometry exactly (train 460,000 / test 115,000 per fold)
            then emits the per-symbol range table + symbol x fold coverage
            matrix + frozen pool dict (markdown to stdout, paste into design §12).

Run from the repo root (Datas/ must resolve):
    uv run python <path>/pool_phase_a.py derive
    uv run python <path>/pool_phase_a.py validate
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd

DATAS = "Datas"
SYMBOLS = ["ADA", "AVAX", "BNB", "BTC", "DOGE", "ETH", "SOL", "TRX", "XRP"]
NON_BTC = [s for s in SYMBOLS if s != "BTC"]

RAW_COLS = ["Date", "Open", "High", "Low", "Close"]
OHLCV_COLS = RAW_COLS + ["Volume"]

HEAD_DROP = 5000
FROZEN_TEST_START = pd.Timestamp("2022-01-01 00:00:00")

# design.md §3 — calendar fold windows (UTC, closed intervals)
FOLD_WINDOWS = [
    ("2017-08-20 17:00", "2018-07-08 20:30", "2018-07-09 20:31", "2018-09-27 17:10"),
    ("2018-09-23 10:13", "2019-08-10 00:23", "2019-08-11 00:24", "2019-10-30 05:03"),
    ("2019-10-25 22:06", "2020-09-10 04:10", "2020-09-11 04:11", "2020-11-30 00:50"),
    ("2020-11-25 17:53", "2021-10-12 03:17", "2021-10-13 03:18", "2021-12-31 23:57"),
]
# design.md §4 — frozen entry rule
TEST_COV_MIN = 0.99
TRAIN_COV_MIN = 0.50

BTC_EXPECT = dict(train=460_000, test=115_000)


def npy_header_shape(path: str):
    """Read npy shape without loading (object arrays cannot be mmapped)."""
    with open(path, "rb") as fh:
        version = np.lib.format.read_magic(fh)
        shape, _, dtype = np.lib.format._read_array_header(fh, version)
    return shape, dtype


def read_txt(path: str):
    return [l.strip() for l in open(path).read().splitlines() if l.strip()]


# ------------------------------------------------------------------ derive
def cmd_derive():
    for sym in NON_BTC:
        stem = f"{sym}USDT_1min"
        raw_npy = os.path.join(DATAS, f"{stem}_raw.npy")
        if os.path.exists(raw_npy):
            print(f"[skip] {raw_npy} exists")
            continue
        src = os.path.join(DATAS, f"{stem}_OHLCV.npy")
        cols = read_txt(os.path.join(DATAS, f"{stem}_OHLCV.txt"))
        assert cols == OHLCV_COLS, f"{sym}: unexpected OHLCV cols {cols}"
        print(f"[load] {src}", flush=True)
        arr = np.load(src, allow_pickle=True)
        assert arr.shape[1] == 6, arr.shape
        raw = arr[:, :5]
        np.save(raw_npy, raw)
        with open(os.path.join(DATAS, f"{stem}_raw.txt"), "w") as fh:
            fh.write("\n".join(RAW_COLS) + "\n")
        print(f"[done] {raw_npy} shape={raw.shape}", flush=True)
        del arr, raw
    print("[derive] all done")


# ------------------------------------------------------------------ validate
def cmd_validate():
    ref_txt = read_txt(os.path.join(DATAS, "BTCUSDT_1min_v3.txt"))
    assert len(ref_txt) == 99, len(ref_txt)
    ok = {}
    info = {}
    for sym in SYMBOLS:
        stem = f"{sym}USDT_1min"
        errs = []
        txt_p = os.path.join(DATAS, f"{stem}_v3.txt")
        npy_p = os.path.join(DATAS, f"{stem}_v3.npy")
        raw_p = os.path.join(DATAS, f"{stem}_raw.npy")
        if not (os.path.exists(txt_p) and os.path.exists(npy_p)):
            ok[sym] = ["v3 cache missing"]
            continue
        txt = read_txt(txt_p)
        if txt != ref_txt:
            diff = [i for i, (a, b) in enumerate(
                zip(txt + [""] * 99, ref_txt + [""] * 99)) if a != b][:5]
            errs.append(f"txt mismatch (len {len(txt)} vs 99, first diffs {diff})")
        arr = np.load(npy_p, mmap_mode="r")
        if arr.dtype.kind != "f":
            errs.append(f"dtype {arr.dtype} not float")
        if arr.shape[1] != 99:
            errs.append(f"ncols {arr.shape[1]} != 99")
        raw_shape, _ = npy_header_shape(raw_p)
        if arr.shape[0] != raw_shape[0] - 100:
            errs.append(f"rows {arr.shape[0]} != raw {raw_shape[0]} - 100")
        dates = np.asarray(arr[:, 0], dtype=np.int64)
        if not np.all(np.diff(dates) > 0):
            errs.append("Date not strictly increasing")
        ok[sym] = errs
        info[sym] = dict(rows=arr.shape[0], dates=dates)

    # per-symbol range table + coverage matrix
    print("\n### Per-symbol 資料範圍（v3 cache）\n")
    print("| symbol | rows | 首 bar (UTC) | 末 bar (UTC) | dev 內 bar 數 (<2022, 含 head-drop 排除) |")
    print("|---|---|---|---|---|")
    dev_end_s = int(FROZEN_TEST_START.timestamp())
    for sym in SYMBOLS:
        if sym not in info:
            continue
        d = info[sym]["dates"]
        n_dev = int(np.searchsorted(d, dev_end_s, side="left"))
        n_dev_usable = max(0, n_dev - HEAD_DROP)
        print(f"| {sym} | {len(d):,} | {pd.Timestamp(d[0], unit='s')} "
              f"| {pd.Timestamp(d[-1], unit='s')} | {n_dev_usable:,} |")

    print("\n### Symbol × fold 覆蓋矩陣（train cov / test cov；規則 train≥0.50 且 test≥0.99）\n")
    hdr = "| symbol | " + " | ".join(f"fold {k}" for k in range(4)) + " | 入折 |"
    print(hdr)
    print("|---|" + "---|" * 5)
    pool = {k: [] for k in range(4)}
    counts = {}
    for sym in SYMBOLS:
        if sym not in info:
            continue
        d = info[sym]["dates"]
        cells = []
        folds_in = []
        for k, (trs, tre, tes, tee) in enumerate(FOLD_WINDOWS):
            covs = []
            ns = []
            for (s, e) in ((trs, tre), (tes, tee)):
                s_ts = int(pd.Timestamp(s).timestamp())
                e_ts = int(pd.Timestamp(e).timestamp())
                lo = int(np.searchsorted(d, s_ts, side="left"))
                hi = int(np.searchsorted(d, e_ts, side="right"))
                lo = max(lo, HEAD_DROP)          # head-drop 5000 excluded first
                n = max(0, hi - lo)
                cal_min = (e_ts - s_ts) // 60 + 1
                covs.append(n / cal_min)
                ns.append(n)
            passed = covs[0] >= TRAIN_COV_MIN and covs[1] >= TEST_COV_MIN
            if passed:
                pool[k].append(sym)
                folds_in.append(k)
            counts[(sym, k)] = ns
            cells.append(f"{covs[0]:.3f}/{covs[1]:.3f}{' ✓' if passed else ' ✗'}")
        print(f"| {sym} | " + " | ".join(cells) + f" | {folds_in} |")

    print("\n### 入折名單（FROZEN_POOL，貼進 probe）\n")
    print("FROZEN_POOL = {")
    for k in range(4):
        print(f"    {k}: {pool[k]!r},")
    print("}")
    fix = sorted(set(pool[0]) & set(pool[1]) & set(pool[2]) & set(pool[3]))
    print(f"FIX_SUBSET = {fix!r}   # 四折皆入折")

    # BTC fold-geometry reproduction check
    print("\n### BTC row-geometry 重現檢查（必須 train=460,000 / test=115,000）\n")
    d = info["BTC"]["dates"]
    geo_ok = True
    for k in range(4):
        ntr, nte = counts[("BTC", k)]
        flag = "OK" if (ntr == BTC_EXPECT["train"] and nte == BTC_EXPECT["test"]) else "FAIL"
        geo_ok &= flag == "OK"
        print(f"fold {k}: train {ntr:,} test {nte:,}  [{flag}]")

    print("\n### 驗證 gate 結果\n")
    all_ok = geo_ok
    for sym in SYMBOLS:
        errs = ok.get(sym, ["missing"])
        st = "PASS" if not errs else "FAIL: " + "; ".join(errs)
        all_ok &= not errs
        print(f"{sym}: {st}")
    print(f"\n[GATE] {'ALL PASS' if all_ok else 'FAILURES PRESENT — do NOT enter Phase B'}")
    return 0 if all_ok else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["derive", "validate"])
    args = ap.parse_args()
    if args.cmd == "derive":
        return cmd_derive()
    return cmd_validate()


if __name__ == "__main__":
    sys.exit(main())
