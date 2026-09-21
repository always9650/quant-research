"""Does last night's US session carry information about our label?

Timing contract -- the thing that decides whether any of this is legal:

    label day t (V convention) = 13:25(t) Taipei -> 09:15(t+1) Taipei
    the US session INSIDE that window is US date t   (21:30 Taipei t -> 04:00 t+1)
    the US session KNOWN at the 13:00 decision is US date t-1

So US[t-1] is a feature and US[t] is contemporaneous -- an upper bound on how
much the US session matters, never a tradable signal. Both are reported; the
distance between them prices what is actually available.

Three questions, in order of what they would change:

  A  how much of the label does the US session drive at all (contemporaneous)
  B  does the prior session predict the pool day-mean      -> abstention gate
  C  do individual stocks load on it differently           -> selector arm
     (with a split-half check, because a beta dispersion made of estimation
      noise would look identical to a real one)

    uv run python tools/tw_xsec/us_probe.py --exec Datas/tw_xsec_exec.pkl
"""
from __future__ import annotations

import argparse
import math
import os
import sys
import time

import numpy as np
import pandas as pd
import requests

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from tools.tw_xsec.common import (Panels, board_turnover_prev, get_engine,  # noqa: E402
                                  load_daily_panels, top_n_members)

DEFAULT_SYMS = ["SPY", "QQQ", "SOXX", "SMH", "TSM"]
CACHE = os.path.join("Datas", "us_daily.pkl")


def fetch_alpaca_daily(syms, start="2018-12-01", end=None, cache=CACHE):
    """Adjusted daily closes from Alpaca. Cached -- the probe is rerun often."""
    if cache and os.path.exists(cache):
        df = pd.read_pickle(cache)
        if set(syms).issubset(df.columns):
            return df[syms]
    from dotenv import load_dotenv
    load_dotenv(os.path.join(PROJECT_ROOT, ".env"))
    key, sec = os.getenv("alpaca_key"), os.getenv("alpaca_secret")
    if not (key and sec):
        raise RuntimeError("alpaca_key / alpaca_secret missing from .env")
    # Alpaca's free tier refuses recent SIP data (403), so never ask for today.
    end = end or (pd.Timestamp.today() - pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    headers = {"APCA-API-KEY-ID": key, "APCA-API-SECRET-KEY": sec}
    rows, page = [], None
    while True:
        params = {"symbols": ",".join(syms), "timeframe": "1Day", "start": start,
                  "end": end, "limit": 10000, "adjustment": "all"}
        if page:
            params["page_token"] = page
        r = requests.get("https://data.alpaca.markets/v2/stocks/bars",
                         headers=headers, params=params, timeout=60)
        if r.status_code == 403:
            raise RuntimeError(
                "Alpaca returned 403. The free tier cannot serve recent SIP bars; "
                f"retry with an earlier --end (requested end={end}).")
        r.raise_for_status()
        j = r.json()
        for s, bars in (j.get("bars") or {}).items():
            rows += [(s, b["t"][:10], b["c"]) for b in bars]
        page = j.get("next_page_token")
        if not page:
            break
        time.sleep(0.2)
    df = pd.DataFrame(rows, columns=["sym", "d", "close"])
    df["d"] = pd.to_datetime(df.d)
    out = df.pivot_table(index="d", columns="sym", values="close")
    if cache:
        os.makedirs(os.path.dirname(cache), exist_ok=True)
        out.to_pickle(cache)
    return out


def us_aligned(us_ret: pd.DataFrame, tw_dates: pd.DatetimeIndex,
               lag_sessions: int) -> pd.DataFrame:
    """US returns aligned onto the TW calendar.

    lag_sessions=0 -> the US session of TW date t (contemporaneous, inside the
    holding window); =1 -> the prior US session, known at the 13:00 decision.
    Alignment is by searchsorted on the US calendar rather than a merge, so a
    TW holiday can never silently borrow a future US bar.
    """
    pos = us_ret.index.searchsorted(tw_dates, side="right") - 1 - lag_sessions
    vals = np.full((len(tw_dates), us_ret.shape[1]), np.nan)
    ok = pos >= 0
    vals[ok] = us_ret.to_numpy()[pos[ok]]
    return pd.DataFrame(vals, index=tw_dates, columns=us_ret.columns)


def build_labels(p: Panels, ex: dict, n: int) -> dict:
    ok = (p.hygiene_mask() & ex["vwpc"].notna() & ex["vw15"].notna()
          & ex["vw30"].notna())
    mem = top_n_members(board_turnover_prev(p), ok, n, "pm")
    return {"V (overnight)": (ex["vw15"].shift(-1) / ex["vwpc"] - 1.0).where(mem),
            "U (full day) ": (ex["vw15"].shift(-1) / ex["vw30"] - 1.0).where(mem)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exec", dest="exec_pkl", default="Datas/tw_xsec_exec.pkl")
    ap.add_argument("--start", default="2019-01-01")
    ap.add_argument("--n-top", type=int, default=100)
    ap.add_argument("--syms", default=",".join(DEFAULT_SYMS))
    ap.add_argument("--beta-ref", default="SOXX")
    ap.add_argument("--min-obs", type=int, default=250)
    a = ap.parse_args()
    syms = a.syms.split(",")

    us = fetch_alpaca_daily(syms)
    us_ret = np.log(us / us.shift(1))
    print(f"US daily: {us.shape} {us.index.min().date()}..{us.index.max().date()}")

    from tools.tw_xsec.build_exec import to_panels
    p = load_daily_panels(a.start, engine=get_engine())
    ex = to_panels(pd.read_pickle(a.exec_pkl))
    cols = sorted(set(ex["vwpc"].columns) & set(p.raw_close.columns))
    idx = ex["vwpc"].index.intersection(p.raw_close.index)
    r = lambda x: x.reindex(index=idx, columns=cols)  # noqa: E731
    p = Panels(r(p.raw_close), r(p.raw_high), r(p.raw_low), r(p.volume),
               r(p.adj_close), r(p.adj_open))
    ex = {k: r(v) for k, v in ex.items()}
    labels = build_labels(p, ex, a.n_top)

    print("\n=== A. contemporaneous vs prior US session (correlation w/ day-mean) ===")
    print(f"   {'label':16s} {'series':6s} {'prior US[t-1]':>14s} {'contemp US[t]':>15s}")
    for lname, Y in labels.items():
        Yk = Y[Y.notna().sum(axis=1).ge(20)]
        mu = Yk.mean(axis=1)
        prior, contemp = us_aligned(us_ret, Yk.index, 1), us_aligned(us_ret, Yk.index, 0)
        for s in syms:
            print(f"   {lname:16s} {s:6s} {mu.corr(prior[s]):+14.4f} "
                  f"{mu.corr(contemp[s]):+15.4f}")

    print("\n=== B. gate question: prior US[t-1] -> pool day-mean (Spearman IC) ===")
    for lname, Y in labels.items():
        Yk = Y[Y.notna().sum(axis=1).ge(20)]
        mu = Yk.mean(axis=1)
        pr = us_aligned(us_ret, Yk.index, 1)
        nn = len(mu)
        cells = []
        for s in syms:
            ic = mu.corr(pr[s], method="spearman")
            t = ic * math.sqrt(nn - 2) / math.sqrt(max(1 - ic ** 2, 1e-9))
            cells.append(f"{s}={ic:+.4f}(t={t:+.1f})")
        print(f"   {lname}: n={nn}  " + "  ".join(cells))

    print(f"\n=== C. selector question: per-stock beta to prior {a.beta_ref}[t-1] ===")
    Y = labels["V (overnight)"]
    Yk = Y[Y.notna().sum(axis=1).ge(20)]
    pr = us_aligned(us_ret, Yk.index, 1)[a.beta_ref]
    half = len(Yk) // 2
    betas, b1, b2 = {}, {}, {}
    for c in Yk.columns:
        y = Yk[c]
        m = y.notna() & pr.notna()
        if m.sum() < a.min_obs:
            continue
        betas[c] = np.polyfit(pr[m], y[m], 1)[0]
        for tag, sl in (("h1", slice(None, half)), ("h2", slice(half, None))):
            ys, ps = y.iloc[sl], pr.iloc[sl]
            ms = ys.notna() & ps.notna()
            if ms.sum() >= a.min_obs // 2:
                (b1 if tag == "h1" else b2)[c] = np.polyfit(ps[ms], ys[ms], 1)[0]
    b = pd.Series(betas)
    print(f"   n={len(b)}  mean={b.mean():+.3f} sd={b.std():.3f} "
          f"p10={b.quantile(.1):+.3f} p90={b.quantile(.9):+.3f} "
          f"spread={b.quantile(.9)-b.quantile(.1):.3f}")
    s1, s2 = pd.Series(b1), pd.Series(b2)
    common = s1.index.intersection(s2.index)
    if len(common) >= 30:
        rho = s1[common].corr(s2[common], method="spearman")
        print(f"   split-half persistence (n={len(common)}): rho={rho:+.3f}")
        print("   -> dispersion is only usable to the selector if this rho is "
              "meaningfully > 0; near zero means the spread is estimation noise")
    else:
        print("   split-half skipped: too few symbols clear --min-obs in both halves")


if __name__ == "__main__":
    main()
