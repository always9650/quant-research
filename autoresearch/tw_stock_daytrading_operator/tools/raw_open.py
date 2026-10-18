"""Raw 09:00 opening print per (symbol, date) from tw_min.klines (HH-1219, design §8.5).

gap v3 (design §8.2) needs raw_open(t) on the 1min (raw) track. The first 1min bar is labelled 09:01
(Taipei wall clock under a wrong UTC label -- do NOT convert timezones, same as `build_exec`) and its
`open` is the 09:00 opening-auction print. Only that minute is pulled; a (sym, d) without a 09:01 bar
did not print at the auction and stays NaN (no fallback to a later bar -- that would be after 09:00).

    uv run python -m autoresearch.tw_stock_daytrading_operator.tools.raw_open \
        --out ~/jobs/hh1219-raw-open/tw_min_open0901.pkl
"""
from __future__ import annotations

import argparse
import hashlib
import os
import time

import pandas as pd
from sqlalchemy import text

from tools.tw_xsec.common import get_engine, norm_symbol

SQL = """
SELECT symbol, (ts)::date AS d, open AS px_open, close AS px_open_close, volume AS v_open
FROM tw_min.klines
WHERE ts >= :a AND ts < :b AND ts::time = '09:01'
"""


def build(start_year: int, end_year: int, engine=None) -> pd.DataFrame:
    """Wide panel (d x sym) of the 09:01 bar's open; years are [start_year, end_year)."""
    engine = engine or get_engine()
    parts = []
    for y in range(start_year, end_year):
        t0 = time.time()
        d = pd.read_sql(text(SQL), engine, params={"a": f"{y}-01-01", "b": f"{y+1}-01-01"})
        parts.append(d)
        print(f"  09:01 bars {y}: {len(d):7d} rows {time.time()-t0:5.1f}s", flush=True)
    out = pd.concat(parts, ignore_index=True)
    out["d"] = pd.to_datetime(out["d"])
    out["sym"] = out.symbol.map(norm_symbol)
    return out.pivot_table(index="d", columns="sym", values="px_open")


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--start-year", type=int, default=2019)
    ap.add_argument("--end-year", type=int, default=2025)     # DEV ends 2024-12-31
    a = ap.parse_args()
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    w = build(a.start_year, a.end_year)
    w.to_pickle(a.out)
    print(f"wrote {a.out} {w.shape} sha256 {sha256(a.out)}")


if __name__ == "__main__":
    main()
