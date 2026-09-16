"""Shared plumbing for tw_stock_tristate (thin layer over tw_xsec / tw_strong_move).

Conventions (design.md §0 / §7 red lines):
  * previous close and limit prices come from the 1min track
    (`Datas/tw_min_close_panel.pkl` == exec-cache `px_last`), never from
    `tw_daily.bars` (back-adjusted quotes, L-OP07)
  * ratios stay inside one price track (L-TSM12); same-day VWAP ratios need no fac
  * minute rules exist only on volume>0 bars; windows are `ts::time` (build_checkpoints)
  * limit up   LU = floor(prev * 1.1 / tick) * tick, tick of the RESULTING price
    limit down LD = ceil (prev * 0.9 / tick) * tick, tol = 0.5 tick (§3.4)
  * post-publication data (flags.attention, margin.*, daytrade share) enter the
    decision on t only as (t-1) values (L-BP02)
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd
from sqlalchemy import text

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from tools.tw_tristate.build_checkpoints import WINDOWS, WINDOW_LABEL, to_panels  # noqa: E402,F401
from tools.tw_tristate.d001_flags import md  # noqa: E402,F401
from tools.tw_xsec.common import get_engine, norm_symbol  # noqa: E402

DATAS = os.path.join(PROJECT_ROOT, "Datas")
CP_PKL = os.path.join(DATAS, "tw_tristate_exec.pkl")
CP_PANELS = os.path.join(DATAS, "tw_tristate_panels.pkl")
POOLS_PKL = os.path.join(DATAS, "tw_tristate_pools.pkl")
CLOSE_PKL = os.path.join(DATAS, "tw_min_close_panel.pkl")
INDUSTRY_PKL = os.path.join(DATAS, "tw_industry.pkl")
REPORTS = os.path.join(PROJECT_ROOT, "autoresearch", "tw_stock_tristate", "reports")
YEARS = list(range(2019, 2027))
SPENT_START, SPENT_END = "2025-01-02", "2026-08-06"    # the already-consumed 2025-26 face
DEV_END = "2024-12-31"

CP_KEYS = tuple(
    [f"{k}_{t}" for t in WINDOWS for k in ("vwap", "v", "amt", "n", "hi", "lo", "rs", "px", "cumv", "cumamt")]
    + ["svwap1300", "sv1300", "p1300", "hi1300", "lo1300", "hi1130", "lo1130", "v5_0930", "v5_1300",
       "lo_1245", "hi_1245", "hi", "lo", "px_first", "px_last", "v_day", "amt_day", "n_bars", "fac"])


# ── tick / limit prices (vectorised `short_exec.tick_size / limit_up`) ─────
def tick_size(px):
    px = np.asarray(px, dtype=float)
    return np.select([px < 10, px < 50, px < 100, px < 500, px < 1000],
                     [0.01, 0.05, 0.1, 0.5, 1.0], default=5.0)


def limit_up(prev):
    x = np.asarray(prev, dtype=float) * 1.1
    t = tick_size(x)
    return np.floor(x / t + 1e-6) * t


def limit_down(prev):
    x = np.asarray(prev, dtype=float) * 0.9
    t = tick_size(x)
    return np.ceil(x / t - 1e-6) * t


def _apply(fn, df: pd.DataFrame) -> pd.DataFrame:
    out = fn(df.to_numpy())
    return pd.DataFrame(np.where(df.notna().to_numpy(), out, np.nan), index=df.index, columns=df.columns)


def limit_panels(prev_close: pd.DataFrame) -> dict[str, pd.DataFrame]:
    LU, LD = _apply(limit_up, prev_close), _apply(limit_down, prev_close)
    return {"LU": LU, "LD": LD, "tolU": 0.5 * _apply(tick_size, LU), "tolD": 0.5 * _apply(tick_size, LD)}


# ── caches ────────────────────────────────────────────────────────────────
def load_cp_panels(cp_pkl: str = CP_PKL, cache: str | None = CP_PANELS, keys=CP_KEYS) -> dict:
    """(date x sym) panels of the checkpoint cache; built once, cached."""
    if cache and os.path.exists(cache):
        cp = pd.read_pickle(cache)
        if all(k in cp for k in keys):
            return cp
    df = pd.read_pickle(cp_pkl)
    cp = to_panels(df, keys)
    if cache:
        pd.to_pickle(cp, cache)
    return cp


def prev_close_panel(idx: pd.DatetimeIndex, cols: pd.Index) -> pd.DataFrame:
    """1min-track close(t-1), aligned to (idx, cols). NaN where no print on t-1."""
    last = pd.read_pickle(CLOSE_PKL)["last"]
    return last.shift(1).reindex(index=idx, columns=cols)


def industry_table() -> pd.DataFrame:
    return pd.read_pickle(INDUSTRY_PKL)


def is_etf(cols: pd.Index) -> pd.Series:
    """ETF/ETN codes on TWSE/TPEx start with 00 (0050, 006208, 00878 ...)."""
    return pd.Series([str(c).startswith("00") for c in cols], index=cols)


# ── post-publication tables (NetGetStocks) ────────────────────────────────
def load_flag_panels(idx: pd.DatetimeIndex, cols: pd.Index, engine=None,
                     start: str = "2018-11-01") -> dict[str, pd.DataFrame]:
    """disposal(t) window mask, in_list(t), attention(t), dt_share(t) (all as-of t;
    callers shift attention / dt_share by one day)."""
    engine = engine or get_engine()
    q = lambda s: pd.read_sql(text(s), engine, params={"s": start})  # noqa: E731
    dis = q("SELECT symbol, start_date, end_date FROM flags.disposal WHERE end_date >= :s")
    att = q("SELECT symbol, date, clauses FROM flags.attention WHERE date >= :s")
    dl = q("SELECT date, symbol, dt_shares FROM flags.daytrade_list WHERE date >= :s")
    for df in (dis, att, dl):
        df["sym"] = df["symbol"].map(norm_symbol)
    dis_m = pd.DataFrame(False, index=idx, columns=cols)
    for r in dis.itertuples():
        if r.sym in dis_m.columns:
            a, b = pd.Timestamp(r.start_date), pd.Timestamp(r.end_date)
            dis_m.loc[(dis_m.index >= a) & (dis_m.index <= b), r.sym] = True
    att["date"] = pd.to_datetime(att["date"])
    att_m = (att.assign(v=True).pivot_table(index="date", columns="sym", values="v", aggfunc="first")
             .reindex(index=idx, columns=cols).fillna(False).astype(bool))
    att13 = att.assign(v=att.clauses.astype(str).str.contains(r"(^|[^0-9])13([^0-9]|$)"))
    att13_m = (att13.pivot_table(index="date", columns="sym", values="v", aggfunc="max")
               .reindex(index=idx, columns=cols).fillna(False).astype(bool))
    dl["date"] = pd.to_datetime(dl["date"])
    in_list = (dl.assign(v=True).pivot_table(index="date", columns="sym", values="v", aggfunc="first")
               .reindex(index=idx, columns=cols).fillna(False).astype(bool))
    dt_shares = (dl.pivot_table(index="date", columns="sym", values="dt_shares", aggfunc="first")
                 .reindex(index=idx, columns=cols))
    return {"disposal": dis_m, "attention": att_m, "attention13": att13_m,
            "in_list": in_list, "dt_shares": dt_shares}


def load_margin_panels(idx: pd.DatetimeIndex, cols: pd.Index, engine=None,
                       start: str = "2018-11-01") -> dict[str, pd.DataFrame]:
    engine = engine or get_engine()
    mg = pd.read_sql(text("SELECT date, symbol, fin_balance, fin_limit FROM margin.daily WHERE date >= :s"),
                     engine, params={"s": start})
    mg["sym"] = mg["symbol"].map(norm_symbol)
    mg["date"] = pd.to_datetime(mg["date"])
    pv = lambda c: (mg.pivot_table(index="date", columns="sym", values=c, aggfunc="first")  # noqa: E731
                    .reindex(index=idx, columns=cols))
    return {"fin_balance": pv("fin_balance"), "fin_limit": pv("fin_limit")}


# ── stats helpers ─────────────────────────────────────────────────────────
def block_boot_ci(x: np.ndarray, block: int = 5, reps: int = 1000, rng=None) -> tuple[float, float]:
    """5-95% CI of the mean, moving-block bootstrap (g1_rules.block_boot, block=5)."""
    rng = rng or np.random.default_rng(0)
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    n = len(x)
    if n < 2 * block:
        return (np.nan, np.nan)
    nb = int(np.ceil(n / block))
    starts = rng.integers(0, n - block + 1, size=(reps, nb))
    idx = (starts[:, :, None] + np.arange(block)[None, None, :]).reshape(reps, -1)[:, :n]
    m = x[idx].mean(axis=1)
    return (float(np.percentile(m, 5)), float(np.percentile(m, 95)))


def per_year(s: pd.Series) -> pd.Series:
    return s.groupby(s.index.year).mean()


def sign_str(vals) -> str:
    return "".join("+" if v > 0 else ("−" if v < 0 else "·") for v in vals)


def fmt_bps(x: float) -> str:
    return "" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x * 1e4:+.1f}"
