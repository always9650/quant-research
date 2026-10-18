"""Raw opening print per (symbol, date) from tw_min.klines (HH-1219, design §8.5).

gap v3 (design §8.2) needs raw_open(t) on the 1min (raw) track: the `open` of the day's first 1min bar.
Bars are labelled by their end minute (first bar 09:01; Taipei wall clock under a wrong UTC label -- do
NOT convert timezones, same as `build_exec`). Names that gap hard are often matched late (TWSE delays the
opening match when the trial price moves too far), so their first bar is 09:02-09:05: taking only the
09:01 bar would drop exactly the large-gap tail. The first bar is therefore searched in 09:01-09:30 --
the am leg's buy window, which `am_pool` already requires to trade (vw30 notna). This is the same
information time as tw_daily's Open (first trade of the day) used by v1. `first_min` records the bar.

    uv run python -m autoresearch.tw_stock_daytrading_operator.tools.raw_open \
        --out ~/jobs/hh1219-raw-open/tw_min_open_first.pkl
"""
from __future__ import annotations

import argparse
import os
import time

import pandas as pd
from sqlalchemy import text

from modules.input_pin import file_sha256
from tools.tw_xsec.common import get_engine, norm_symbol

SQL = """
SELECT symbol, (ts)::date AS d,
  (array_agg(open ORDER BY ts))[1] AS px_open,
  extract(hour FROM min(ts)) * 60 + extract(minute FROM min(ts)) - 540 AS first_min
FROM tw_min.klines
WHERE ts >= :a AND ts < :b AND ts::time > '09:00' AND ts::time <= '09:30'
GROUP BY symbol, (ts)::date
"""


def build(start_year: int, end_year: int, engine=None) -> dict[str, pd.DataFrame]:
    """{"open": first-bar open, "first_min": its minute after 09:00}, wide (d x sym); years [start, end)."""
    engine = engine or get_engine()
    parts = []
    for y in range(start_year, end_year):
        t0 = time.time()
        d = pd.read_sql(text(SQL), engine, params={"a": f"{y}-01-01", "b": f"{y+1}-01-01"})
        parts.append(d)
        print(f"  first bars {y}: {len(d):7d} rows {time.time()-t0:5.1f}s", flush=True)
    out = pd.concat(parts, ignore_index=True)
    out["d"] = pd.to_datetime(out["d"])
    out["sym"] = out.symbol.map(norm_symbol)
    return {c: out.pivot_table(index="d", columns="sym", values=v)
            for c, v in (("open", "px_open"), ("first_min", "first_min"))}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--start-year", type=int, default=2019)
    ap.add_argument("--end-year", type=int, default=2025)     # DEV ends 2024-12-31
    a = ap.parse_args()
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    w = build(a.start_year, a.end_year)
    pd.to_pickle(w, a.out)
    print(f"wrote {a.out} {w['open'].shape} sha256 {file_sha256(a.out)}")


if __name__ == "__main__":
    main()
