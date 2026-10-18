"""D002 -- Phase 0 D2 verification: day-trade volume / share (both exchanges).

Reads what NetGetStocks (`stock_crawler/twse_daytrade.py`, `backfill_daytrade.py`) built:

  daytrade.market_daily   per (date, market) totals + the exchange's own market share (%)
  flags.daytrade_list     per (date, symbol) dt_shares / dt_buy_amount / dt_sell_amount
                          (TW rows since D1; TWO rows filled by D2 from TPEx intraday/stat)

and answers, for the tristate campaign (design.md §2.2 D2: 當沖比重特徵):

  1. inventory        rows / date range per market; fill rate of the volume columns
  2. coverage         share of 1min-universe and aprime (t, sym) cells that carry a
                      day-trade volume, per year (names in the list but not traded
                      by day-traders carry 0, absent names carry NaN)
  3. dt_share         per-stock day-trade share = dt_shares / (v_day × 1000), where
                      v_day is the exec-cache 1min volume (張, exchange track --
                      L-BP04: never `tw_daily.bars.volume`); yearly quantiles, share
                      of cells > 1 (dimension violation), implied trade price
                      (dt_buy_amount / dt_shares) vs the 1min-track close
  4. market check     Σ dt_shares over universe / Σ v_day×1000 vs the exchange's own
                      published market share (universe ⊂ all securities, so expect
                      close-but-below on shares)
  5. attention #13    attention clause 13 (當日沖銷比率) rows: dt_share(t) and the
                      6-day mean vs universe base rate (the clause is the exchange's
                      own view of the same quantity)
  6. borrow fee       `Datas/tw_daytrade_borrow_fee.pkl` (BFIF8U / TPEx fee, L-OP06)
                      rows: covered by a dt volume? borrowed shares / dt_shares ratio;
                      dt_share of fee names vs base rate

Timing: both sources are published after the close -> usable from t+1 only
(L-BP02). The feature candidates recorded here are dt_share(t-1) and the trailing
5-day mean; nothing here is a return measurement.

Usage (from the worktree root; Datas/.env/.venv are symlinks):
    uv run --no-sync python -m tools.tw_tristate.d002_daytrade_share \
        --out autoresearch/tw_stock_tristate/reports/d002_daytrade_share.md
"""
from __future__ import annotations

import argparse
import os
import sys
from datetime import date

import numpy as np
import pandas as pd
from sqlalchemy import text

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from tools.tw_strong_move.common import load_panels          # noqa: E402
from tools.tw_tristate.d001_flags import md                    # noqa: E402
from tools.tw_xsec.common import LEGACY_POOL, get_engine, norm_symbol, pool_mask  # noqa: E402

YEARS = list(range(2019, 2027))
FEE_PKL = os.path.join(PROJECT_ROOT, "Datas", "tw_daytrade_borrow_fee.pkl")
CLOSE_PKL = os.path.join(PROJECT_ROOT, "Datas", "tw_min_close_panel.pkl")
Q = (0.10, 0.25, 0.50, 0.75, 0.90)


# ── loading ──────────────────────────────────────────────────────────────

def load_db(engine, start: str = "2019-01-01") -> dict[str, pd.DataFrame]:
    q = lambda s: pd.read_sql(text(s), engine, params={"s": start})  # noqa: E731
    dl = q("SELECT date, symbol, market, dt_shares, dt_buy_amount, dt_sell_amount "
           "FROM flags.daytrade_list WHERE date >= :s")
    mk = q("SELECT * FROM daytrade.market_daily WHERE date >= :s")
    at = q("SELECT symbol, date, market, clauses FROM flags.attention WHERE date >= :s")
    for df in (dl, mk, at):
        df["date"] = pd.to_datetime(df["date"])
        if "symbol" in df:
            df["sym"] = df["symbol"].map(norm_symbol)
    return {"dtlist": dl, "market": mk, "attention": at}


def to_panel(dl: pd.DataFrame, col: str, idx: pd.DatetimeIndex, cols: pd.Index) -> pd.DataFrame:
    x = dl[dl["sym"].isin(cols) & dl["date"].isin(idx)]
    return (x.pivot_table(index="date", columns="sym", values=col, aggfunc="first")
             .reindex(index=idx, columns=cols))


def _q(s: pd.Series) -> dict:
    s = s.dropna()
    d = {f"p{int(q * 100)}": float(s.quantile(q)) for q in Q}
    d["mean"] = float(s.mean())
    d["n"] = int(len(s))
    return d


# ── sections ─────────────────────────────────────────────────────────────

def sec_inventory(db: dict) -> str:
    mk, dl = db["market"], db["dtlist"]
    rows = []
    for m, g in mk.groupby("market"):
        rows.append({"table": "daytrade.market_daily", "market": m, "rows": len(g),
                     "first": g["date"].min().date(), "last": g["date"].max().date(),
                     "days": g["date"].nunique()})
    for m, g in dl.groupby("market"):
        rows.append({"table": "flags.daytrade_list", "market": m, "rows": len(g),
                     "first": g["date"].min().date(), "last": g["date"].max().date(),
                     "days": g["date"].nunique(),
                     "vol_filled %": round(100 * g["dt_shares"].notna().mean(), 2),
                     "vol_zero %": round(100 * (g["dt_shares"] == 0).mean(), 2)})
    t = pd.DataFrame(rows)
    # yearly market share as published by the exchanges
    y = (mk.assign(year=mk["date"].dt.year)
           .groupby(["year", "market"])[["dt_shares_pct", "dt_buy_pct"]]
           .agg(["mean", "median"]).round(2))
    y.columns = [f"{a}_{b}" for a, b in y.columns]
    y = y.unstack("market")
    y.columns = [f"{a}({b})" for a, b in y.columns]
    return (md(t) + "\n\n**Published market share (%, exchange totals; mean / median of daily values)**\n\n"
            + md(y.reset_index()))


def sec_coverage(P: dict, universe_mask: pd.DataFrame, pool: pd.DataFrame, markets: pd.Series) -> str:
    rows = []
    has = P["dt_shares"].notna()
    pos = P["dt_shares"].gt(0)
    for name, mask in (("universe(1min bars)", universe_mask), ("aprime", pool)):
        for yv in YEARS:
            m = mask[mask.index.year == yv]
            n = m.values.sum()
            if not n:
                continue
            ml = m[m.index.isin(P["list_days"])]
            nl = ml.values.sum()
            row = {"set": name, "year": yv, "cells": int(n), "cells_on_list_days": int(nl),
                   "with_dt_volume %": round(100 * (ml & has.loc[ml.index]).values.sum() / max(nl, 1), 2),
                   "dt_volume>0 %": round(100 * (ml & pos.loc[ml.index]).values.sum() / max(nl, 1), 2)}
            for mk in ("TW", "TWO"):
                c = markets[markets == mk].index.intersection(ml.columns)
                nn = ml[c].values.sum()
                row[f"with_dt_volume {mk} %"] = round(100 * (ml[c] & has.loc[ml.index, c]).values.sum() / max(nn, 1), 2)
            rows.append(row)
    return md(pd.DataFrame(rows)) + "\n\n(with_dt_volume = name on that day's list with a non-NULL volume; absent names = NaN; TW / TWO = split by exchange)"


def sec_share(P: dict, universe_mask: pd.DataFrame, pool: pd.DataFrame, close: pd.DataFrame) -> str:
    share, impl = P["share"], P["impl_price"]
    rel = (impl / close - 1).abs()
    out = []
    rows = []
    for name, mask in (("universe", universe_mask), ("aprime", pool)):
        for yv in YEARS:
            m = mask[mask.index.year == yv]
            if not m.values.sum():
                continue
            s = share.loc[m.index].where(m)
            v = s.stack(future_stack=True).dropna()
            if not len(v):
                continue
            d = _q(v)
            r = rel.loc[m.index].where(m).stack(future_stack=True).dropna()
            rows.append({"set": name, "year": yv, "cells": d["n"],
                         **{k: round(d[k], 3) for k in ("p10", "p25", "p50", "p75", "p90", "mean")},
                         "share>1 %": round(100 * (v > 1).mean(), 3),
                         "share>0.6 %": round(100 * (v > 0.6).mean(), 2),
                         "|impl/close-1| p50": round(float(r.quantile(0.5)), 4),
                         "|impl/close-1| p99": round(float(r.quantile(0.99)), 4)})
    out.append(md(pd.DataFrame(rows)))
    # dimension violations: which names / days
    viol = share.where(universe_mask).gt(1)
    nv = int(viol.values.sum())
    top = viol.sum(axis=0).sort_values(ascending=False).head(10)
    out.append(f"**share > 1 cells (universe)**: {nv}; top names: "
               + ", ".join(f"{k}:{int(v)}" for k, v in top.items() if v))
    # cross-sectional dispersion per day (feature usefulness proxy: not a return measure)
    s = share.where(universe_mask)
    disp = pd.DataFrame({"xs_sd": s.std(axis=1), "xs_p90-p10": s.quantile(0.9, axis=1) - s.quantile(0.1, axis=1),
                         "n": s.notna().sum(axis=1)})
    disp = disp[disp["n"] >= 200].groupby(disp.index.year)[["xs_sd", "xs_p90-p10"]].mean().round(3)
    out.append("**Cross-sectional dispersion of dt_share per day (yearly mean)**\n\n" + md(disp.reset_index().rename(columns={"index": "year"})))
    # persistence: rank autocorrelation lag 1 and 5 (does t-1 say anything about t?)
    rk = s.rank(axis=1, pct=True)
    rows = []
    for lag in (1, 5, 20):
        c = rk.corrwith(rk.shift(lag), axis=1)
        rows.append({"lag": lag, "xs rank autocorr mean": round(float(c.mean()), 3),
                     "p10": round(float(c.quantile(0.1)), 3)})
    out.append("**Persistence of the cross-sectional rank of dt_share (mean over days)**\n\n" + md(pd.DataFrame(rows)))
    return "\n\n".join(out)


def sec_market(P: dict, db: dict, universe_mask: pd.DataFrame, pool: pd.DataFrame,
               markets: pd.Series, bars_vol: pd.DataFrame) -> str:
    """Market-level reconciliation against the exchange's own totals.

    The published share's denominator is the exchange's total market volume: dt_shares /
    (pct/100) reproduces TWSE `afterTrading/FMTQIK` 成交股數 to 4 significant digits on
    every date checked (2019-01-04, 2021-06-25, 2024-01-05, 2026-09-11), so the implied
    total is used as the authoritative denominator (L-BP04). Universe sums are taken only
    over names ON that day's list (absent names carry no dt volume). Names whose 1min
    volume is in shares rather than lots (pre-listing 興櫃 bars, ratio ≈ 1000 vs
    `tw_daily.bars.volume`) are listed separately -- they are never on a day-trade list,
    so dt_share is unaffected, but they would corrupt any Σ v_day over the whole universe."""
    dt = P["dt_shares"].where(universe_mask)
    on_list = dt.notna()
    v = P["v_day"].where(on_list)
    mk = db["market"].copy()
    mk["implied_total"] = mk["dt_shares"] / (mk["dt_shares_pct"] / 100)
    mk = mk.set_index(["date", "market"])
    rows = []
    for m in ("TW", "TWO"):
        cols = markets[markets == m].index.intersection(dt.columns)
        num = dt[cols].sum(axis=1)
        den = (v[cols] * 1000).sum(axis=1)
        ours = (100 * num / den).replace([np.inf, -np.inf], np.nan)
        pub_dt = mk.xs(m, level="market")["dt_shares"].reindex(ours.index)
        pub_tot = mk.xs(m, level="market")["implied_total"].reindex(ours.index)
        pub = mk.xs(m, level="market")["dt_shares_pct"].reindex(ours.index)
        for yv in YEARS:
            s = ours.index.year == yv
            if not s.any() or pub[s].notna().sum() < 5:
                continue
            rows.append({"market": m, "year": yv, "days": int(pub[s].notna().sum()),
                         "names_on_list": int(on_list[cols][s].sum(axis=1).mean()),
                         "num_cov": round(float((num[s] / pub_dt[s]).median()), 3),
                         "den_cov": round(float((den[s] / pub_tot[s]).median()), 3),
                         "list-names dt_share %": round(float(ours[s].mean()), 2),
                         "published %": round(float(pub[s].mean()), 2),
                         "corr(daily)": round(float(ours[s].corr(pub[s])), 3)})
    out = [md(pd.DataFrame(rows))
           + "\n\n(num_cov = Σ dt_shares over universe names on the list / published total; den_cov = Σ v_day×1000 over the "
           "same names / implied market total; both must be < 1. list-names dt_share is volume-weighted over liquid names "
           "only, so it sits above the published all-securities figure once ETF volume dominates the market.)"]
    # names whose 1min volume is in shares (pre-listing 興櫃 bars)
    r = (P["v_day"] * 1000 / bars_vol).where(bars_vol > 0)
    rows = []
    for yv in YEARS:
        ry = r[r.index.year == yv]
        if not len(ry):
            continue
        med = ry.median(axis=0)
        bad = med[med > 50].index
        cells = ry[bad].notna()
        py = pool[pool.index.year == yv]
        in_pool = (py[bad] & cells).values.sum()
        on = on_list[on_list.index.year == yv][bad].values.sum()
        rows.append({"year": yv, "names(v_day in shares)": len(bad), "cells": int(cells.values.sum()),
                     "on a dt list": int(on), "in aprime": int(in_pool),
                     "% of aprime cells": round(100 * in_pool / max(py.values.sum(), 1), 3),
                     "examples": ", ".join(map(str, bad[:6]))})
    out.append("**Universe names whose 1min volume is in shares, not lots (median v_day×1000 / bars.volume > 50; pre-listing 興櫃 bars)**\n\n"
               + md(pd.DataFrame(rows)))
    return "\n\n".join(out)


def sec_attention13(P: dict, db: dict, universe_mask: pd.DataFrame) -> str:
    at = db["attention"]
    at = at[at["sym"].isin(P["share"].columns)]
    has13 = at["clauses"].fillna("").str.split(",").apply(lambda x: "13" in x)
    a13 = at[has13]
    share = P["share"].where(universe_mask)
    m6 = share.rolling(6, min_periods=4).mean()
    idx, cols = share.index, share.columns
    ok = a13["date"].isin(idx)
    a13 = a13[ok]
    ii, jj = idx.get_indexer(a13["date"]), cols.get_indexer(a13["sym"])
    s_t = pd.Series(share.values[ii, jj], index=a13.index)
    s_6 = pd.Series(m6.values[ii, jj], index=a13.index)
    base = share.stack(future_stack=True).dropna()
    base6 = m6.where(universe_mask).stack(future_stack=True).dropna()
    rows = [
        {"set": "attention #13 rows, dt_share(t)", **{k: round(v, 3) for k, v in _q(s_t).items()},
         ">=0.6 %": round(100 * (s_t.dropna() >= 0.6).mean(), 1)},
        {"set": "attention #13 rows, 6-day mean", **{k: round(v, 3) for k, v in _q(s_6).items()},
         ">=0.6 %": round(100 * (s_6.dropna() >= 0.6).mean(), 1)},
        {"set": "universe base, dt_share(t)", **{k: round(v, 3) for k, v in _q(base).items()},
         ">=0.6 %": round(100 * (base >= 0.6).mean(), 1)},
        {"set": "universe base, 6-day mean", **{k: round(v, 3) for k, v in _q(base6).items()},
         ">=0.6 %": round(100 * (base6 >= 0.6).mean(), 1)},
    ]
    yr = (a13.assign(year=a13["date"].dt.year, s=s_t.values)
             .groupby("year")["s"].agg(n="size", p50="median", cov=lambda x: x.notna().mean()).round(3))
    return (md(pd.DataFrame(rows))
            + f"\n\nattention rows with clause 13 in universe: {len(a13)} (of {int(has13.sum())} total); "
            + "per year (n, median dt_share(t), share with a volume):\n\n" + md(yr.reset_index()))


def sec_fee(P: dict, universe_mask: pd.DataFrame) -> str:
    if not os.path.exists(FEE_PKL):
        return f"(missing {FEE_PKL})"
    fee = pd.read_pickle(FEE_PKL)
    fee = fee[fee["date"] >= "2019-01-01"]
    idx, cols = P["share"].index, P["share"].columns
    f = fee[fee["sym"].isin(cols) & fee["date"].isin(idx)]
    g = f.groupby(["date", "sym"]).agg(fee_shares=("shares", "sum"), rate=("rate", "max")).reset_index()
    ii, jj = idx.get_indexer(g["date"]), cols.get_indexer(g["sym"])
    dt = P["dt_shares"].values[ii, jj]
    sh = P["share"].where(universe_mask).values[ii, jj]
    g["dt_shares"] = dt
    g["dt_share"] = sh
    g["fee/dt"] = g["fee_shares"] / g["dt_shares"].replace(0, np.nan)
    base = P["share"].where(universe_mask).stack(future_stack=True).dropna()
    rows = [
        {"metric": "fee (t,sym) rows in universe", "value": len(g)},
        {"metric": "  with a dt volume (non-NULL)", "value": round(100 * g["dt_shares"].notna().mean(), 2)},
        {"metric": "  with dt_shares > 0", "value": round(100 * (g["dt_shares"] > 0).mean(), 2)},
        {"metric": "  fee_shares > dt_shares (%)", "value": round(100 * (g["fee/dt"] > 1).mean(), 2)},
        {"metric": "  fee_shares / dt_shares p50", "value": round(float(g["fee/dt"].median()), 4)},
        {"metric": "  fee_shares / dt_shares p90", "value": round(float(g["fee/dt"].quantile(0.9)), 4)},
        {"metric": "dt_share(t) of fee names p50", "value": round(float(g["dt_share"].median()), 3)},
        {"metric": "dt_share(t) universe base p50", "value": round(float(base.median()), 3)},
        {"metric": "dt_share(t) of fee names >= 0.6 (%)", "value": round(100 * (g["dt_share"].dropna() >= 0.6).mean(), 1)},
        {"metric": "dt_share(t) universe base >= 0.6 (%)", "value": round(100 * (base >= 0.6).mean(), 1)},
    ]
    yr = (g.assign(year=g["date"].dt.year)
           .groupby("year").agg(rows=("sym", "size"), names=("sym", "nunique"),
                                dt_share_p50=("dt_share", "median"),
                                fee_over_dt_p50=("fee/dt", "median"),
                                fee_gt_dt_pct=("fee/dt", lambda x: 100 * (x > 1).mean())).round(3))
    return (md(pd.DataFrame(rows)) + "\n\nper year:\n\n" + md(yr.reset_index())
            + "\n\n(fee_shares = shares that were day-traded short and could not be covered -> borrowed at the fee; "
            "they are a subset of that day's day-trade shares, so fee/dt should be ≤ 1)")


# ── main ─────────────────────────────────────────────────────────────────

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="autoresearch/tw_stock_tristate/reports/d002_daytrade_share.md")
    ap.add_argument("--start", default="2019-01-01")
    args = ap.parse_args()

    eng = get_engine()
    db = load_db(eng, args.start)
    p, ex = load_panels()
    universe = ex["v_day"].columns
    idx = ex["v_day"].index
    universe_mask = ex["v_day"].notna()
    pool = pool_mask(p, ex, "aprime", fixes=LEGACY_POOL).reindex(index=idx, columns=universe).fillna(False)
    close = pd.read_pickle(CLOSE_PKL)["last"].reindex(index=idx, columns=universe)

    dl = db["dtlist"]
    list_days = pd.DatetimeIndex(sorted(dl["date"].unique()))
    P = {"list_days": idx[idx.isin(list_days)], "v_day": ex["v_day"]}
    for c in ("dt_shares", "dt_buy_amount"):
        P[c] = to_panel(dl, c, idx, universe)
    P["share"] = P["dt_shares"] / (ex["v_day"] * 1000)
    P["impl_price"] = P["dt_buy_amount"] / P["dt_shares"].replace(0, np.nan)
    markets = dl.groupby("sym")["market"].first()

    parts = [
        f"# D002 — Phase 0 D2 day-trade volume / share verification (generated {date.today()})\n",
        "> Source: NetGetStocks `daytrade.market_daily` + `flags.daytrade_list` volume columns "
        "(`stock_crawler/twse_daytrade.py`, `backfill_daytrade.py`); universe = exec-cache columns (1min names); "
        "aprime = `pool_mask(p, ex, 'aprime')`; dt_share = dt_shares / (v_day × 1000) with v_day the 1min-track volume (張); "
        f"exec cache {idx.min().date()}..{idx.max().date()}; list days {P['list_days'].min().date()}..{P['list_days'].max().date()} "
        f"({len(P['list_days'])} of {len(idx)} exec days).\n",
        "## 1. Inventory\n\n" + sec_inventory(db),
        "## 2. Coverage of (t, sym) cells\n\n" + sec_coverage(P, universe_mask, pool, markets),
        "## 3. Per-stock day-trade share\n\n" + sec_share(P, universe_mask, pool, close),
        "## 4. Market-level check vs published share\n\n" + sec_market(P, db, universe_mask, pool, markets, p.volume.reindex(index=idx, columns=universe)),
        "## 5. Cross-check: attention clause 13 (當日沖銷比率)\n\n" + sec_attention13(P, db, universe_mask),
        "## 6. Cross-check: day-trade borrow fee (BFIF8U / TPEx, L-OP06)\n\n" + sec_fee(P, universe_mask),
    ]
    body = "\n\n".join(parts) + "\n"
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        f.write(body)
    print(body)
    return 0


if __name__ == "__main__":
    sys.exit(main())
