"""5-minute bin cache for the whole 1min universe (design.md §2.1 / §12; P0-b).

Every (symbol, date) gets 53 bins covering 09:01-13:25 on Taipei wall clock
(`ts::time`, never bar ordinals, never a timezone conversion -- the column
carries Taipei time under a UTC label), each bin `(lo, hi]`:

    bin 0  = (09:00, 09:05]     bin 47 = (12:55, 13:00]
    bin 1  = (09:05, 09:10]     bin 48 = (13:00, 13:05]
    ...                         bin 52 = (13:20, 13:25]

Per bin, on volume>0 bars only: o (first open), h, l, c (last close), v (lots),
amt (exchange amount), cv (sum close*volume -> vwap = cv / v), n (prints).
Empty bins (no print) are stored with v = 0, n = 0, prices NaN; the reader
(`load_year(..., ffill=True)`) forward-fills prices inside the day and marks
`empty = 1`.  The 13:00 minute bar is stored separately (`b1300_*`): the
checkpoint window c10 is `13:00 <= t <= 13:25` and therefore equals the 13:00
bar plus bins 48..52, while c01 = bins 0..2 and c03 = bins 6..11 exactly.
These identities against `Datas/tw_tristate_exec.pkl` are the sanity gate
(`--check`, rel diff <= 1e-6 on the float64 sums) that must pass on one month
before the full build is launched with nohup.

Output: one pickle per calendar year, `Datas/tw_5min_bins_{YYYY}.pkl`, a dict
  {"index": MultiIndex (date, sym), "bins": {field: float32 (N, 53)},
   "b1300": DataFrame (N x [o,h,l,c,v,amt,cv,n]), "meta": {...}}
plus `Datas/tw_5min_bins_meta.json`.

    # sanity month + identity check (must pass before the full run)
    uv run --no-sync python -m tools.tw_handbook_dl.build_bins --start 2024-01-01 --end 2024-02-01 \
        --out-prefix Datas/tw_5min_bins_sanity --check
    # full period, background
    nohup uv run --no-sync python -m tools.tw_handbook_dl.build_bins --full > logs/hd_build_bins.log 2>&1 &
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd
from sqlalchemy import text

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from tools.tw_xsec.common import get_engine, norm_symbol  # noqa: E402

DATAS = os.path.join(PROJECT_ROOT, "Datas")
OUT_PREFIX = os.path.join(DATAS, "tw_5min_bins")
EXEC_PKL = os.path.join(DATAS, "tw_tristate_exec.pkl")
N_BINS = 53
BIN_MIN = 5
SESSION_START_MIN = 9 * 60          # 09:00 -> bin index = (minute_of_day - 540 - 1) // 5
FIELDS = ("o", "h", "l", "c", "v", "amt", "cv", "n")
FULL_START, FULL_END = "2019-01-01", "2026-08-07"     # END exclusive; readings stop at 2026-08-06
# checkpoint window -> bin indices (design §2.1; c10 additionally needs the 13:00 bar)
CP_BINS = {"c01": range(0, 3), "c02": range(3, 6), "c03": range(6, 12), "c04": range(12, 18),
           "c05": range(18, 24), "c06": range(24, 30), "c07": range(30, 36), "c08": range(36, 42),
           "c09": range(42, 48), "c10": range(48, 53)}
TAU_BINS = {"09:30": 6, "10:00": 12, "13:00": 48}      # number of bins known at tau (bins 0..n-1)

SQL_BINS = """
SELECT symbol, (ts)::date AS d,
       ((extract(hour from ts)::int * 60 + extract(minute from ts)::int) - :smin - 1) / :bmin AS b,
       (array_agg(open  ORDER BY ts))[1]      AS o,
       max(high)                              AS h,
       min(low)                               AS l,
       (array_agg(close ORDER BY ts DESC))[1] AS c,
       sum(volume)                            AS v,
       sum(amount)                            AS amt,
       sum(close * volume)                    AS cv,
       count(*)                               AS n
FROM tw_min.klines
WHERE ts >= :a AND ts < :b AND ts::time > '09:00' AND ts::time <= '13:25' AND volume > 0
GROUP BY symbol, (ts)::date, b
"""
SQL_1300 = """
SELECT symbol, (ts)::date AS d, open o, high h, low l, close c, volume v, amount amt, close*volume cv, 1 n
FROM tw_min.klines
WHERE ts >= :a AND ts < :b AND ts::time = '13:00' AND volume > 0
"""


def month_edges(start: str, end: str) -> list[tuple[str, str]]:
    e = pd.date_range(pd.Timestamp(start).normalize().replace(day=1), end, freq="MS")
    if len(e) == 0 or e[0] > pd.Timestamp(start):
        e = pd.DatetimeIndex([pd.Timestamp(start)]).append(e)
    if e[-1] < pd.Timestamp(end):
        e = e.append(pd.DatetimeIndex([pd.Timestamp(end)]))
    return [(str(a.date()), str(b.date())) for a, b in zip(e[:-1], e[1:]) if a < b]


def fetch_month(engine, a: str, b: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    prm = {"a": a, "b": b, "smin": SESSION_START_MIN, "bmin": BIN_MIN}
    bins = pd.read_sql(text(SQL_BINS), engine, params=prm)
    b13 = pd.read_sql(text(SQL_1300), engine, params={"a": a, "b": b})
    return bins, b13


def to_arrays(bins: pd.DataFrame, b13: pd.DataFrame) -> dict:
    """Long (symbol, d, b) rows -> dense (N, 53) arrays keyed by field."""
    bins = bins[(bins.b >= 0) & (bins.b < N_BINS)].copy()
    bins["d"] = pd.to_datetime(bins["d"])
    bins["sym"] = bins["symbol"].map(norm_symbol)
    b13 = b13.copy()
    b13["d"] = pd.to_datetime(b13["d"])
    b13["sym"] = b13["symbol"].map(norm_symbol)
    cells = pd.MultiIndex.from_frame(
        pd.concat([bins[["d", "sym"]], b13[["d", "sym"]]]).drop_duplicates().sort_values(["d", "sym"]),
        names=["date", "sym"])
    pos = pd.Series(np.arange(len(cells)), index=cells)
    row = pos.reindex(pd.MultiIndex.from_frame(bins[["d", "sym"]], names=["date", "sym"])).to_numpy()
    col = bins["b"].to_numpy().astype(int)
    out = {}
    for f in FIELDS:
        arr = np.full((len(cells), N_BINS), np.nan, dtype=np.float64)
        arr[row, col] = bins[f].to_numpy(dtype=np.float64)
        if f in ("v", "amt", "cv", "n"):
            arr = np.nan_to_num(arr, nan=0.0)
        out[f] = arr
    b13i = b13.set_index(pd.MultiIndex.from_frame(b13[["d", "sym"]], names=["date", "sym"]))[list(FIELDS)]
    b13i = b13i.astype(np.float64).reindex(cells)
    for f in ("v", "amt", "cv", "n"):
        b13i[f] = b13i[f].fillna(0.0)
    return {"index": cells, "bins": out, "b1300": b13i}


def concat_years(parts: list[dict]) -> dict:
    idx = parts[0]["index"].append([p["index"] for p in parts[1:]]) if len(parts) > 1 else parts[0]["index"]
    bins = {f: np.concatenate([p["bins"][f] for p in parts]) for f in FIELDS}
    b13 = pd.concat([p["b1300"] for p in parts])
    return {"index": idx, "bins": bins, "b1300": b13}


def downcast(d: dict) -> dict:
    d["bins"] = {f: v.astype(np.float32) for f, v in d["bins"].items()}
    d["b1300"] = d["b1300"].astype(np.float32)
    return d


# ── reader ────────────────────────────────────────────────────────────────
def year_path(year: int, prefix: str = OUT_PREFIX) -> str:
    return f"{prefix}_{year}.pkl"


def load_year(year: int, prefix: str = OUT_PREFIX, n_bins: int | None = None, ffill: bool = True) -> dict:
    """Load one year; optionally truncate to the first `n_bins` (tau) and forward-fill
    prices inside the day.  Adds `empty` (1 where the bin had no print) and `vwap`."""
    d = pd.read_pickle(year_path(year, prefix))
    B = d["bins"]
    if n_bins is not None:
        B = {f: v[:, :n_bins] for f, v in B.items()}
    B = {f: v.astype(np.float64) for f, v in B.items()}
    B["empty"] = (B["n"] <= 0).astype(np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        B["vwap"] = np.where(B["v"] > 0, B["cv"] / np.where(B["v"] > 0, B["v"], 1.0), np.nan)
    if ffill:
        for f in ("o", "h", "l", "c", "vwap"):
            B[f] = _ffill_rows(B[f])
    d["bins"] = B
    return d


def _ffill_rows(a: np.ndarray) -> np.ndarray:
    """Forward-fill NaN along axis 1 (within the day); leading NaNs stay NaN."""
    mask = np.isnan(a)
    idx = np.where(~mask, np.arange(a.shape[1]), 0)
    np.maximum.accumulate(idx, axis=1, out=idx)
    out = a[np.arange(a.shape[0])[:, None], idx]
    lead = np.cumsum(~mask, axis=1) == 0
    out[lead] = np.nan
    return out


# ── identity check against the checkpoint cache ───────────────────────────
def check_against_exec(d: dict, exec_pkl: str = EXEC_PKL, tol: float = 1e-6) -> bool:
    ex = pd.read_pickle(exec_pkl)
    ex = ex.set_index(pd.MultiIndex.from_arrays([pd.to_datetime(ex["d"]), ex["sym"]], names=["date", "sym"]))
    common = d["index"].intersection(ex.index)
    ex = ex.loc[common]
    pos = pd.Series(np.arange(len(d["index"])), index=d["index"]).loc[common].to_numpy()
    B = {f: v[pos].astype(np.float64) for f, v in d["bins"].items()}
    b13 = d["b1300"].loc[common].astype(np.float64)
    print(f"\n=== identity check vs exec cache: {len(common):,} (date, sym) overlap of {len(d['index']):,} ===")
    ok_all = True
    rows = []
    for tag, rg in CP_BINS.items():
        sl = list(rg)
        cv, v, n = B["cv"][:, sl].sum(axis=1), B["v"][:, sl].sum(axis=1), B["n"][:, sl].sum(axis=1)
        hi, lo = np.nanmax(np.where(B["n"][:, sl] > 0, B["h"][:, sl], np.nan), axis=1), \
            np.nanmin(np.where(B["n"][:, sl] > 0, B["l"][:, sl], np.nan), axis=1)
        checks = [("vwap", None), ("v", v), ("n", n), ("hi", hi), ("lo", lo)]
        if tag == "c10":                        # window is 13:00 <= t <= 13:25 -> add the 13:00 bar
            cv, v, n = cv + b13["cv"].to_numpy(), v + b13["v"].to_numpy(), n + b13["n"].to_numpy()
            hi = np.fmax(hi, b13["h"].to_numpy())
            lo = np.fmin(lo, b13["l"].to_numpy())
            checks = [("vwap", None), ("v", v), ("n", n), ("hi", hi), ("lo", lo)]
        if tag == "c09":                        # window is 12:30 < t < 13:00 -> remove the 13:00 bar (bin 47 holds it)
            cv, v, n = cv - b13["cv"].to_numpy(), v - b13["v"].to_numpy(), n - b13["n"].to_numpy()
            checks = [("vwap", None), ("v", v), ("n", n)]      # hi/lo of a max-aggregate cannot be un-mixed: skipped
        with np.errstate(invalid="ignore", divide="ignore"):
            vwap = np.where(v > 0, cv / np.where(v > 0, v, 1.0), np.nan)
        for lab, a, b in ((f"{k}_{tag}", (vwap if k == "vwap" else arr), ex[f"{k}_{tag}"].to_numpy(dtype=float))
                          for k, arr in checks):
            both = ~np.isnan(a) & ~np.isnan(b) & (b != 0)
            rel = np.abs(a[both] - b[both]) / np.abs(b[both])
            only_new = int((~np.isnan(a) & (a != 0) & (np.isnan(b) | (b == 0))).sum())
            only_ex = int(((np.isnan(a) | (a == 0)) & ~np.isnan(b) & (b != 0)).sum())
            p99 = float(np.quantile(rel, 0.99)) if rel.size else np.nan
            mx = float(rel.max()) if rel.size else np.nan
            bad = int((rel > tol).sum())
            # vwap is stored as float32 in the exec cache -> float32 rounding (~6e-8) is expected
            passed = (mx <= tol) and only_new == 0 and only_ex == 0
            ok_all &= passed
            rows.append((lab, int(both.sum()), only_new, only_ex, p99, mx, bad, passed))
    for lab, nb, on, oe, p99, mx, bad, passed in rows:
        print(f"  {lab:9s} both {nb:8d} only_new {on:5d} only_exec {oe:5d} | rel p99 {p99:.2e} max {mx:.2e} "
              f"| >{tol:g}: {bad:4d} | {'PASS' if passed else 'FAIL'}")
    # session vwap @13:00 = bins 0..47 (t <= 13:00 includes the 13:00 bar)
    cv = B["cv"][:, :48].sum(axis=1)
    v = B["v"][:, :48].sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        sv = np.where(v > 0, cv / np.where(v > 0, v, 1.0), np.nan)
    b = ex["svwap1300"].to_numpy(dtype=float)
    both = ~np.isnan(sv) & ~np.isnan(b)
    rel = np.abs(sv[both] - b[both]) / np.abs(b[both])
    print(f"  svwap1300 both {int(both.sum()):8d} | rel p99 {np.quantile(rel, .99):.2e} max {rel.max():.2e} "
          f"| {'PASS' if rel.max() <= tol else 'FAIL'}")
    ok_all &= bool(rel.max() <= tol)
    # empty-bin statistics (2025 之前無成交分鐘未回補)
    emp = (B["n"] <= 0).mean()
    print(f"  empty-bin share {emp:.4f} | cells with all 53 bins {(B['n'] > 0).all(axis=1).mean():.4f} | "
          f"13:00 bar present {(b13['n'] > 0).mean():.4f}")
    print(f"  IDENTITY {'PASS' if ok_all else 'FAIL'} (tol {tol:g})")
    return bool(ok_all)


# ── main ──────────────────────────────────────────────────────────────────
def build_range(start: str, end: str, out_prefix: str, engine=None, check: bool = False) -> dict:
    engine = engine or get_engine()
    t_all = time.time()
    by_year: dict[int, list[dict]] = {}
    for a, b in month_edges(start, end):
        t0 = time.time()
        bins, b13 = fetch_month(engine, a, b)
        part = to_arrays(bins, b13)
        y = int(a[:4])
        by_year.setdefault(y, []).append(part)
        print(f"  {a}..{b}: rows {len(bins):9,d} cells {len(part['index']):7,d} "
              f"{time.time()-t0:6.1f}s (elapsed {time.time()-t_all:6.0f}s)", flush=True)
        # flush completed years to disk to bound memory
        done_years = [yy for yy in by_year if yy < y]
        for yy in done_years:
            _save_year(yy, by_year.pop(yy), out_prefix)
    last = None
    for yy in sorted(by_year):
        last = _save_year(yy, by_year.pop(yy), out_prefix)
    meta = {"fields": FIELDS, "n_bins": N_BINS, "bin_minutes": BIN_MIN, "cp_bins": {k: [v.start, v.stop] for k, v in CP_BINS.items()},
            "tau_bins": TAU_BINS, "start": start, "end_exclusive": end, "built": str(pd.Timestamp.now()),
            "note": "bins on volume>0 bars, ts::time (Taipei wall clock), (lo, hi]; c10 = b1300 + bins 48..52"}
    with open(f"{out_prefix}_meta.json", "w") as fh:
        json.dump(meta, fh, indent=1, default=str)
    if check and last is not None:
        return {"ok": check_against_exec(last), "meta": meta}
    return {"meta": meta}


def _save_year(year: int, parts: list[dict], out_prefix: str) -> dict:
    d = downcast(concat_years(parts))
    d["meta"] = {"year": year, "cells": len(d["index"]), "symbols": int(d["index"].get_level_values("sym").nunique())}
    p = year_path(year, out_prefix)
    pd.to_pickle(d, p)
    mb = sum(v.nbytes for v in d["bins"].values()) / 1e6
    print(f"  saved {p}: cells {len(d['index']):,} symbols {d['meta']['symbols']} bins {mb:.0f} MB", flush=True)
    return d


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--start", default=FULL_START)
    ap.add_argument("--end", default=FULL_END, help="exclusive")
    ap.add_argument("--out-prefix", default=OUT_PREFIX)
    ap.add_argument("--full", action="store_true", help="full period into the default prefix")
    ap.add_argument("--check", action="store_true", help="identity check against the checkpoint cache (last year built)")
    a = ap.parse_args()
    if a.full:
        a.start, a.end, a.out_prefix = FULL_START, FULL_END, OUT_PREFIX
    t0 = time.time()
    r = build_range(a.start, a.end, a.out_prefix, check=a.check)
    print(f"done {a.start}..{a.end} -> {a.out_prefix}_*.pkl  wall {time.time()-t0:.0f}s"
          + (f"  identity {'PASS' if r.get('ok') else 'FAIL'}" if a.check else ""))


if __name__ == "__main__":
    main()
