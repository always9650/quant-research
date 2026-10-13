"""Extract per (symbol, date) execution-window prices from tw_min.klines.

Windows (Taipei wall clock -- ts carries it under a wrong UTC label, do NOT
convert timezones):

    w30 = 09:01-09:30   first 30 bars, the U-convention buy window
    w15 = 09:01-09:15   the sell window for both conventions
    mid = 09:30-13:00   the session BETWEEN them -- not an execution window, but
                        the only channel that is already observable at the 13:00
                        decision point the abstention gate acts on (G2.5)
    wpc = 13:00-13:25   the V-convention buy window (excludes the 13:30
                        closing auction, per the user's execution constraint)
    1300 snapshot       last print <= 13:00 plus session high/low up to then
                        (p1300 / hi1300 / lo1300): the legal "locked at the
                        limit at decision time" flag for design §5.8

Bars are NOT backfilled before ~2025, so every window is filtered by
`ts::time` and never by row number.

Prices come out RAW; `--adjust` rescales them by the daily back-adjust factor
so they can be differenced across a corporate action.

    uv run python tools/tw_xsec/build_exec.py --out Datas/tw_xsec_exec.pkl
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np
import pandas as pd
from sqlalchemy import text

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from tools.tw_xsec.common import get_engine, load_daily_panels, norm_symbol  # noqa: E402

SQL = """
SELECT symbol, (ts)::date AS d,
  count(*) n_bars, sum(volume) v_day,
  count(*) FILTER (WHERE ts::time > '09:00' AND ts::time <= '09:30' AND volume > 0) nb30,
  avg(close)        FILTER (WHERE ts::time > '09:00' AND ts::time <= '09:30') p30,
  stddev(close)     FILTER (WHERE ts::time > '09:00' AND ts::time <= '09:30') s30,
  sum(close*volume) FILTER (WHERE ts::time > '09:00' AND ts::time <= '09:30') cv30,
  sum(volume)       FILTER (WHERE ts::time > '09:00' AND ts::time <= '09:30') v30,
  avg(close)        FILTER (WHERE ts::time > '09:00' AND ts::time <= '09:15') p15,
  stddev(close)     FILTER (WHERE ts::time > '09:00' AND ts::time <= '09:15') s15,
  sum(close*volume) FILTER (WHERE ts::time > '09:00' AND ts::time <= '09:15') cv15,
  sum(volume)       FILTER (WHERE ts::time > '09:00' AND ts::time <= '09:15') v15,
  avg(close)        FILTER (WHERE ts::time > '09:30' AND ts::time < '13:00') pmid,
  sum(volume)       FILTER (WHERE ts::time > '09:30' AND ts::time < '13:00') vmid,
  avg(close)        FILTER (WHERE ts::time >= '13:00' AND ts::time <= '13:25') ppc,
  stddev(close)     FILTER (WHERE ts::time >= '13:00' AND ts::time <= '13:25') spc,
  sum(close*volume) FILTER (WHERE ts::time >= '13:00' AND ts::time <= '13:25') cvpc,
  sum(volume)       FILTER (WHERE ts::time >= '13:00' AND ts::time <= '13:25') vpc,
  max(high) hi, min(low) lo,
  -- 13:00 decision snapshot (design §5.8): last print at or before 13:00 and the
  -- session extremes up to then, so "sitting at the limit at 13:00" is decidable
  -- with information that exists at the decision, not after the buy window.
  (array_agg(close ORDER BY ts DESC) FILTER (WHERE ts::time <= '13:00'))[1] p1300,
  max(high) FILTER (WHERE ts::time <= '13:00') hi1300,
  min(low)  FILTER (WHERE ts::time <= '13:00') lo1300,
  (array_agg(close ORDER BY ts))[1]      px_first,
  (array_agg(close ORDER BY ts DESC))[1] px_last
FROM tw_min.klines
WHERE ts >= :a AND ts < :b
GROUP BY symbol, (ts)::date
"""


def build(start_year: int = 2019, end_year: int = 2027, engine=None) -> pd.DataFrame:
    engine = engine or get_engine()
    parts = []
    for y in range(start_year, end_year):
        t0 = time.time()
        d = pd.read_sql(text(SQL), engine, params={"a": f"{y}-01-01", "b": f"{y+1}-01-01"})
        parts.append(d)
        print(f"  1min {y}: {len(d):7d} rows {time.time()-t0:5.1f}s", flush=True)
    out = pd.concat(parts, ignore_index=True)
    out["d"] = pd.to_datetime(out["d"])
    out["sym"] = out.symbol.map(norm_symbol)
    return out


def attach_adjust_factor(exec_df: pd.DataFrame, engine=None) -> pd.DataFrame:
    """Multiply 1min prices by adj_close/raw_close so they cross corp actions."""
    p = load_daily_panels(start="2018-12-01", engine=engine)
    fac = (p.adj_close / p.raw_close).stack().rename("fac").reset_index()
    fac.columns = ["d", "sym", "fac"]
    out = exec_df.merge(fac, on=["sym", "d"], how="left")
    for c in ("p30", "p15", "ppc", "pmid", "px_first", "px_last", "hi", "lo",
              "p1300", "hi1300", "lo1300"):
        out[c + "_a"] = out[c] * out["fac"]
    out["vw30"] = (out.cv30 / out.v30.replace(0, np.nan)) * out.fac
    out["vw15"] = (out.cv15 / out.v15.replace(0, np.nan)) * out.fac
    out["vwpc"] = (out.cvpc / out.vpc.replace(0, np.nan)) * out.fac
    # within-window price dispersion = the slippage scale (relative)
    out["rs30"] = out.s30 / out.p30
    out["rs15"] = out.s15 / out.p15
    out["rspc"] = out.spc / out.ppc
    return out


def to_panels(exec_df: pd.DataFrame, extra: tuple[str, ...] = ()) -> dict:
    """`extra` adds columns beyond the default set (e.g. `("px_last",)` for the
    HH-775 pool fixes); the default set is unchanged so existing caches match."""
    pw = lambda c: exec_df.pivot_table(index="d", columns="sym", values=c)  # noqa: E731
    # `ppc`/`p15` are RAW (unadjusted) window means -- the buyability audit in
    # g1_baselines compares them against the RAW daily high/low, so they must
    # stay on the same price track as the daily bars (design.md §7 red line 3).
    return {k: pw(k) for k in
            ("vw30", "vw15", "vwpc", "p30_a", "p15_a", "ppc_a",
             "rs30", "rs15", "rspc", "v_day", "v30", "nb30",
             "ppc", "p15", "vpc", "v15", "fac", "pmid", "pmid_a", "vmid",
             "p1300", "hi1300", "lo1300") + tuple(extra)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="Datas/tw_xsec_exec.pkl")
    ap.add_argument("--start-year", type=int, default=2019)
    ap.add_argument("--end-year", type=int, default=2027)
    ap.add_argument("--no-adjust", action="store_true",
                    help="skip the corporate-action rescale (diagnostic only)")
    a = ap.parse_args()

    df = build(a.start_year, a.end_year)
    if not a.no_adjust:
        df = attach_adjust_factor(df)
    df.to_pickle(a.out)
    print(f"saved {a.out} {df.shape} {df.d.min().date()}..{df.d.max().date()}"
          f"  symbols={df.sym.nunique()}", flush=True)


if __name__ == "__main__":
    main()
