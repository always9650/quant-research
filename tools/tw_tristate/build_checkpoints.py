"""M0 checkpoint cache -- ten 30-minute VWAP checkpoints per (symbol, date).

Extends `tools/tw_xsec/build_exec.py` (design.md §4.1 / §6). Every window is a
`ts::time` filter on Taipei wall clock (the column carries it under a wrong UTC
label -- never convert, never use bar ordinals: bars are not backfilled before
~2025). Every per-window aggregate is defined on volume>0 bars only (design §8:
minute-level rules exist only where a print exists).

    c01  09:01-09:15   (09:00 <  t <= 09:15)   == build_exec w15
    c02  09:15-09:30   (09:15 <  t <= 09:30)   c01 u c02 == build_exec w30
    c03  09:30-10:00   (09:30 <  t <= 10:00)
    c04  10:00-10:30
    c05  10:30-11:00
    c06  11:00-11:30
    c07  11:30-12:00
    c08  12:00-12:30
    c09  12:30-13:00   (12:30 <  t <  13:00)
    c10  13:00-13:25   (13:00 <= t <= 13:25)   == build_exec wpc (no 13:30 auction)

Per window: vwap (sum(close*volume)/sum(volume)), v (lots; shares during the
pre-listing 興櫃 period, D002 open thread), amt (exchange amount column), n,
hi, lo, sd/mean (-> rs, the slippage scale), px (last print in the window).
Session columns: sv1300 = session VWAP at 13:00 (sum(close*volume)/sum(volume)
FILTER ts::time <= '13:00'), p1300 / hi1300 / lo1300, hi1130 / lo1130, the last
five minutes' volume before 09:30 and before 13:00 (P-B condition C), the
12:45-13:00 low/high (13:00 lock test, §3.4), and day hi / lo / v_day / px_first
/ px_last. Realised range (hi - lo) / px_last(t-1) is computed downstream from
`Datas/tw_min_close_panel.pkl` (1min-track previous close, L-OP07).

`fac` is copied from the existing exec cache (`Datas/tw_xsec_exec.pkl`) so that
adjusted prices sit on exactly the same back-adjusted track as vw30/vw15/vwpc
(L-TSM12). Same-day VWAP->VWAP ratios never need it.

    # sanity month, then compare with the exec cache
    uv run --no-sync python -m tools.tw_tristate.build_checkpoints --start 2019-01-01 --end 2019-02-01 \
        --out Datas/tw_tristate_exec_sanity.pkl --check
    # full period (background)
    nohup uv run --no-sync python -m tools.tw_tristate.build_checkpoints > logs/tristate_checkpoints.log 2>&1 &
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

from tools.tw_xsec.common import get_engine, norm_symbol  # noqa: E402

DEFAULT_OUT = os.path.join(PROJECT_ROOT, "Datas", "tw_tristate_exec.pkl")
EXEC_PKL = os.path.join(PROJECT_ROOT, "Datas", "tw_xsec_exec.pkl")

# label -> (lo_op, lo, hi_op, hi)
WINDOWS = {
    "c01": (">", "09:00", "<=", "09:15"),
    "c02": (">", "09:15", "<=", "09:30"),
    "c03": (">", "09:30", "<=", "10:00"),
    "c04": (">", "10:00", "<=", "10:30"),
    "c05": (">", "10:30", "<=", "11:00"),
    "c06": (">", "11:00", "<=", "11:30"),
    "c07": (">", "11:30", "<=", "12:00"),
    "c08": (">", "12:00", "<=", "12:30"),
    "c09": (">", "12:30", "<", "13:00"),
    "c10": (">=", "13:00", "<=", "13:25"),
}
WINDOW_LABEL = {
    "c01": "09:01-09:15", "c02": "09:15-09:30", "c03": "09:30-10:00", "c04": "10:00-10:30",
    "c05": "10:30-11:00", "c06": "11:00-11:30", "c07": "11:30-12:00", "c08": "12:00-12:30",
    "c09": "12:30-13:00", "c10": "13:00-13:25",
}
PER_WINDOW = ("vwap", "v", "amt", "n", "hi", "lo", "rs", "px")


def _w(lo_op, lo, hi_op, hi) -> str:
    return f"(ts::time {lo_op} '{lo}' AND ts::time {hi_op} '{hi}' AND volume > 0)"


def _window_sql(tag: str, cond: str) -> str:
    return f"""
  sum(close*volume) FILTER (WHERE {cond}) cv_{tag},
  sum(volume)       FILTER (WHERE {cond}) v_{tag},
  sum(amount)       FILTER (WHERE {cond}) amt_{tag},
  count(*)          FILTER (WHERE {cond}) n_{tag},
  max(high)         FILTER (WHERE {cond}) hi_{tag},
  min(low)          FILTER (WHERE {cond}) lo_{tag},
  stddev(close)     FILTER (WHERE {cond}) sd_{tag},
  avg(close)        FILTER (WHERE {cond}) mean_{tag},
  (array_agg(close ORDER BY ts DESC) FILTER (WHERE {cond}))[1] px_{tag},"""


def build_sql() -> str:
    parts = ["SELECT symbol, (ts)::date AS d, count(*) n_bars,",
             "  sum(volume) FILTER (WHERE volume > 0) v_day,",
             "  sum(amount) FILTER (WHERE volume > 0) amt_day,",
             "  max(high) FILTER (WHERE volume > 0) hi, min(low) FILTER (WHERE volume > 0) lo,",
             "  (array_agg(close ORDER BY ts)      FILTER (WHERE volume > 0))[1] px_first,",
             "  (array_agg(close ORDER BY ts DESC) FILTER (WHERE volume > 0))[1] px_last,"]
    for tag, spec in WINDOWS.items():
        parts.append(_window_sql(tag, _w(*spec)))
    s1300 = "(ts::time <= '13:00' AND volume > 0)"
    s1130 = "(ts::time <= '11:30' AND volume > 0)"
    parts.append(f"""
  sum(close*volume) FILTER (WHERE {s1300}) scv1300,
  sum(volume)       FILTER (WHERE {s1300}) sv1300,
  (array_agg(close ORDER BY ts DESC) FILTER (WHERE {s1300}))[1] p1300,
  max(high) FILTER (WHERE {s1300}) hi1300,
  min(low)  FILTER (WHERE {s1300}) lo1300,
  max(high) FILTER (WHERE {s1130}) hi1130,
  min(low)  FILTER (WHERE {s1130}) lo1130,
  sum(volume) FILTER (WHERE ts::time > '09:25' AND ts::time <= '09:30' AND volume > 0) v5_0930,
  sum(volume) FILTER (WHERE ts::time > '12:55' AND ts::time <= '13:00' AND volume > 0) v5_1300,
  min(low)  FILTER (WHERE ts::time > '12:45' AND ts::time <= '13:00' AND volume > 0) lo_1245,
  max(high) FILTER (WHERE ts::time > '12:45' AND ts::time <= '13:00' AND volume > 0) hi_1245
FROM tw_min.klines
WHERE ts >= :a AND ts < :b
GROUP BY symbol, (ts)::date""")
    return "\n".join(parts)


SQL = build_sql()


def month_edges(start: str, end: str) -> list[tuple[str, str]]:
    e = pd.date_range(pd.Timestamp(start).normalize().replace(day=1), end, freq="MS")
    e = e.append(pd.DatetimeIndex([pd.Timestamp(end)])) if e[-1] < pd.Timestamp(end) else e
    return [(str(a.date()), str(b.date())) for a, b in zip(e[:-1], e[1:])]


def finish(df: pd.DataFrame) -> pd.DataFrame:
    """Derive vwap / rs per window, drop raw sums, downcast, attach fac."""
    df["d"] = pd.to_datetime(df["d"])
    df["sym"] = df.symbol.map(norm_symbol)
    for tag in WINDOWS:
        v = df[f"v_{tag}"].replace(0, np.nan)
        df[f"vwap_{tag}"] = df[f"cv_{tag}"] / v
        df[f"rs_{tag}"] = df[f"sd_{tag}"] / df[f"mean_{tag}"]
        df.drop(columns=[f"cv_{tag}", f"sd_{tag}", f"mean_{tag}"], inplace=True)
    df["svwap1300"] = df["scv1300"] / df["sv1300"].replace(0, np.nan)
    df.drop(columns=["scv1300"], inplace=True)
    # cumulative volume / amount at the END of each checkpoint (09:01 -> window end)
    cv, ca = 0.0, 0.0
    for tag in WINDOWS:
        cv = cv + df[f"v_{tag}"].fillna(0.0)
        ca = ca + df[f"amt_{tag}"].fillna(0.0)
        df[f"cumv_{tag}"] = cv
        df[f"cumamt_{tag}"] = ca
    f32 = [c for c in df.columns if c.split("_")[0] in
           ("vwap", "rs", "hi", "lo", "px", "amt", "cumamt", "v", "cumv")
           or c in ("svwap1300", "sv1300", "p1300", "hi1300", "lo1300", "hi1130", "lo1130",
                    "v5_0930", "v5_1300", "lo_1245", "hi_1245", "hi", "lo", "px_first",
                    "px_last", "v_day", "amt_day")]
    for c in f32:
        df[c] = df[c].astype("float32")
    for c in [f"n_{t}" for t in WINDOWS] + ["n_bars"]:
        df[c] = df[c].fillna(0).astype("int16")
    return df


def attach_fac(df: pd.DataFrame, exec_pkl: str = EXEC_PKL) -> pd.DataFrame:
    """Copy the daily back-adjust factor from the exec cache (same track)."""
    if not os.path.exists(exec_pkl):
        print(f"  [warn] {exec_pkl} missing -- fac not attached", flush=True)
        df["fac"] = np.nan
        return df
    ex = pd.read_pickle(exec_pkl)[["d", "sym", "fac"]]
    out = df.merge(ex, on=["d", "sym"], how="left")
    out["fac"] = out["fac"].astype("float32")
    miss = out.fac.isna().mean()
    print(f"  fac attached from exec cache: missing {miss:.4%} of rows "
          f"(exec cache ends {ex.d.max().date()})", flush=True)
    return out


def build(start: str, end: str, engine=None, log_every: bool = True) -> pd.DataFrame:
    engine = engine or get_engine()
    parts = []
    t_all = time.time()
    for a, b in month_edges(start, end):
        t0 = time.time()
        d = pd.read_sql(text(SQL), engine, params={"a": a, "b": b})
        parts.append(d)
        if log_every:
            print(f"  1min {a}..{b}: {len(d):7d} rows {time.time()-t0:6.1f}s "
                  f"(elapsed {time.time()-t_all:7.0f}s)", flush=True)
    return finish(pd.concat(parts, ignore_index=True))


def to_panels(df: pd.DataFrame, keys) -> dict[str, pd.DataFrame]:
    return {k: df.pivot_table(index="d", columns="sym", values=k, aggfunc="first") for k in keys}


def check_against_exec(df: pd.DataFrame, exec_pkl: str = EXEC_PKL) -> None:
    """Identity checks on the overlap with the exec cache (design §4.1 sanity):
    vw30 == vol-weighted (c01 u c02); vw15 == c01; vwpc == c10; p1300 == p1300."""
    ex = pd.read_pickle(exec_pkl)
    ex = ex[(ex.d >= df.d.min()) & (ex.d <= df.d.max())]
    m = df.merge(ex[["d", "sym", "vw30", "vw15", "vwpc", "p1300", "hi", "lo", "v_day", "fac",
                     "hi1300", "lo1300", "px_last", "vmid"]],
                 on=["d", "sym"], how="inner", suffixes=("", "_ex"))
    print(f"\n=== check vs exec cache: {len(m):,} (d, sym) overlap of {len(df):,} ===")
    v30 = m.v_c01.fillna(0) + m.v_c02.fillna(0)
    vw30_new = (m.vwap_c01.fillna(0) * m.v_c01.fillna(0) + m.vwap_c02.fillna(0) * m.v_c02.fillna(0)) \
        / v30.replace(0, np.nan) * m.fac
    rows = [("vw30  == vw(c01+c02)*fac", vw30_new, m.vw30),
            ("vw15  == vwap_c01*fac", m.vwap_c01 * m.fac, m.vw15),
            ("vwpc  == vwap_c10*fac", m.vwap_c10 * m.fac, m.vwpc),
            ("p1300 == p1300 (raw)", m.p1300, m.p1300_ex),
            ("hi1300 == hi1300", m.hi1300, m.hi1300_ex),
            ("hi    == hi (raw)", m.hi, m.hi_ex),
            ("lo    == lo (raw)", m.lo, m.lo_ex),
            ("px_last == px_last", m.px_last, m.px_last_ex),
            ("v_day == v_day", m.v_day, m.v_day_ex),
            ("vmid  == sum v(c03..c09)", m[[f"v_c{i:02d}" for i in range(3, 10)]].fillna(0).sum(axis=1),
             m.vmid)]
    for lab, a, b in rows:
        a, b = a.astype(float), b.astype(float)
        both = a.notna() & b.notna()
        rel = ((a - b).abs() / b.abs().replace(0, np.nan))[both]
        print(f"  {lab:28s} both {both.mean():.4f} | only_new {(a.notna() & b.isna()).sum():5d} "
              f"only_exec {(a.isna() & b.notna()).sum():5d} | rel diff p50 {rel.median():.2e} "
              f"p99 {rel.quantile(0.99):.2e} max {rel.max():.2e} | >1e-4: {(rel > 1e-4).sum()}")
    print(f"  session VWAP@13:00 vs p1300 ratio p50 {(m.p1300 / m.svwap1300).median():.4f}")
    print(f"  per-window fill rate: " + " ".join(
        f"{t}={m[f'vwap_{t}'].notna().mean():.3f}" for t in WINDOWS))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--start", default="2019-01-01")
    ap.add_argument("--end", default="2026-09-16")
    ap.add_argument("--check", action="store_true", help="compare with the exec cache after building")
    a = ap.parse_args()
    t0 = time.time()
    df = build(a.start, a.end)
    df = attach_fac(df)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    df.to_pickle(a.out)
    print(f"saved {a.out} {df.shape} {df.d.min().date()}..{df.d.max().date()} "
          f"symbols={df.sym.nunique()} mem={df.memory_usage(deep=True).sum()/1e6:.0f}MB "
          f"wall {time.time()-t0:.0f}s", flush=True)
    if a.check:
        check_against_exec(df)


if __name__ == "__main__":
    main()
