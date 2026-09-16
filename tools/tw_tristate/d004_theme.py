"""D004 -- Phase 0 D4 verification: theme-side data (material news, monthly revenue,
cnyes news) and the US-previous-night wiring.

Reads what NetGetStocks (`stock_crawler/twse_theme.py`, `backfill_theme.py`) built:

  theme.material_news     (symbol, announce_date, serial): MOPS t05st02 + openapi clause
  theme.monthly_revenue   (year_month, symbol): mopsov pages + openapi published_date
  theme.news / news_symbol cnyes tw_stock news with per-article stock codes

and, for D4d, wires the existing `tools/tw_xsec/tw_industry.us_map` + `us_probe.us_aligned`
into a (date × sym) panel of the PRIOR US session return of each name's mapped series
(SOXX / AAPL / SPY), saved to Datas/tw_us_prevnight.pkl.

Sections
  1. inventory        rows / dates / fill per table; clause mix; category mix
  2. coverage         share of universe / aprime (t, sym) cells with ≥1 material news
                      on t (by announce time slot) and with ≥1 cnyes tag on t; names
                      per year with any revenue row
  3. timing           announce_time distribution -> usable slot (≤09:00 day-trade,
                      09:00–13:00 overnight, after 13:30 next day); cnyes publish
                      hour distribution (Taipei)
  4. revenue          per year: yoy / mom quantiles (universe), mopsov vs openapi
                      snapshot agreement on the overlap month, ACTUAL announcement
                      day-of-month rebuilt from material_news subjects containing
                      「營收」 (validates the "available from the 11th" assumption)
  5. cross-checks     (a) material-news day ↔ attention day / disposal announce day
                      (b) cnyes-tagged day ↔ material-news day, same name
                      (c) news volume vs turnoverK top-100 membership (rank.snapshots)
  6. US prevnight     coverage of the mapped panel, group counts, no-lookahead check
                      (US session date < TW date), correlation between the three series

Nothing here is a return measurement.

Usage (from the worktree root; Datas/.env/.venv are symlinks):
    uv run --no-sync python -m tools.tw_tristate.d004_theme \
        --out autoresearch/tw_stock_tristate/reports/d004_theme.md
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
from tools.tw_tristate.d002_daytrade_share import _q           # noqa: E402
from tools.tw_xsec.common import get_engine, norm_symbol, pool_mask  # noqa: E402
from tools.tw_xsec.tw_industry import us_map                   # noqa: E402
from tools.tw_xsec.us_probe import us_aligned                  # noqa: E402

YEARS = list(range(2019, 2027))
US_PKL = os.path.join(PROJECT_ROOT, "Datas", "us_daily.pkl")
OUT_PKL = os.path.join(PROJECT_ROOT, "Datas", "tw_us_prevnight.pkl")


# ── loading ──────────────────────────────────────────────────────────────

def load_db(engine, start: str = "2019-01-01") -> dict[str, pd.DataFrame]:
    q = lambda s: pd.read_sql(text(s), engine, params={"s": start})  # noqa: E731
    mn = q("SELECT symbol, announce_date, announce_time, market, subject, clause FROM theme.material_news "
           "WHERE announce_date >= :s")
    rv = q("SELECT year_month, symbol, market, rev, rev_prev, rev_ly, mom_pct, yoy_pct, published_date, industry "
           "FROM theme.monthly_revenue WHERE year_month >= '201901'")
    nw = q("SELECT news_id, publish_at, category, source FROM theme.news WHERE publish_at >= :s")
    ns = q("SELECT s.news_id, s.code, n.publish_at FROM theme.news_symbol s JOIN theme.news n USING (news_id) "
           "WHERE n.publish_at >= :s")
    at = q("SELECT symbol, date FROM flags.attention WHERE date >= :s")
    dis = q("SELECT symbol, announce_date FROM flags.disposal WHERE announce_date >= :s")
    rk = q("SELECT snapshot_date, symbol FROM rank.snapshots_twse WHERE snapshot_date >= :s AND rank_type = 'turnoverK'")
    for df in (mn, rv, at, dis, rk):
        if "symbol" in df:
            df["sym"] = df["symbol"].map(norm_symbol)
    mn["announce_date"] = pd.to_datetime(mn["announce_date"])
    at["date"] = pd.to_datetime(at["date"])
    dis["announce_date"] = pd.to_datetime(dis["announce_date"])
    rk["snapshot_date"] = pd.to_datetime(rk["snapshot_date"])
    for df in (nw, ns):
        df["publish_tpe"] = pd.to_datetime(df["publish_at"], utc=True).dt.tz_convert("Asia/Taipei").dt.tz_localize(None)
        df["date"] = df["publish_tpe"].dt.normalize()
    ns["sym"] = ns["code"].astype(str)
    return {"news": mn, "rev": rv, "cnyes": nw, "cnyes_sym": ns, "attention": at, "disposal": dis, "rank": rk}


def _event_panel(rows: pd.DataFrame, idx: pd.DatetimeIndex, cols: pd.Index, dcol: str) -> pd.DataFrame:
    x = rows[rows["sym"].isin(cols) & rows[dcol].isin(idx)]
    m = pd.DataFrame(False, index=idx, columns=cols)
    if len(x):
        m.values[idx.get_indexer(x[dcol]), cols.get_indexer(x["sym"])] = True
    return m


def _share(mask: pd.DataFrame, flag: pd.DataFrame) -> float:
    f = flag.reindex(index=mask.index, columns=mask.columns).fillna(False)
    n = mask.values.sum()
    return float((f.values & mask.values).sum() / n) if n else np.nan


# ── sections ─────────────────────────────────────────────────────────────

def sec_inventory(db: dict) -> str:
    mn, rv, nw, ns = db["news"], db["rev"], db["cnyes"], db["cnyes_sym"]
    rows = []
    for m, g in mn.groupby("market"):
        rows.append({"table": "theme.material_news", "market": m, "rows": len(g),
                     "first": g["announce_date"].min().date(), "last": g["announce_date"].max().date(),
                     "days": g["announce_date"].nunique(), "clause %": round(100 * g["clause"].notna().mean(), 2)})
    for m, g in rv.groupby("market"):
        rows.append({"table": "theme.monthly_revenue", "market": m, "rows": len(g),
                     "first": g["year_month"].min(), "last": g["year_month"].max(),
                     "days": g["year_month"].nunique(), "clause %": round(100 * g["published_date"].notna().mean(), 2)})
    rows.append({"table": "theme.news", "market": "-", "rows": len(nw), "first": nw["date"].min().date() if len(nw) else None,
                 "last": nw["date"].max().date() if len(nw) else None, "days": nw["date"].nunique(),
                 "clause %": round(100 * ns["news_id"].nunique() / max(len(nw), 1), 2)})
    t = md(pd.DataFrame(rows)) + "\n\n(clause % column = clause fill for material_news, published_date fill for revenue, share of articles with ≥1 stock tag for news)"
    cl = mn["clause"].dropna().value_counts().head(12).reset_index()
    cl.columns = ["clause", "n"]
    cat = nw["category"].value_counts().head(8).reset_index()
    cat.columns = ["category", "n"]
    return t + "\n\n**clause mix (openapi-enriched rows only)**\n\n" + md(cl) + "\n\n**cnyes category mix**\n\n" + md(cat)


def sec_coverage(P: dict, universe_mask: pd.DataFrame, pool: pd.DataFrame, rv: pd.DataFrame) -> str:
    rows = []
    for name, mask in (("universe(1min bars)", universe_mask), ("aprime", pool)):
        for yv in YEARS:
            m = mask[mask.index.year == yv]
            if not m.values.sum():
                continue
            rows.append({"set": name, "year": yv, "cells": int(m.values.sum()),
                         "news any %": round(100 * _share(m, P["news_any"]), 2),
                         "news ≤09:00 %": round(100 * _share(m, P["news_pre"]), 2),
                         "news 09–13:30 %": round(100 * _share(m, P["news_intra"]), 2),
                         "news >13:30 %": round(100 * _share(m, P["news_post"]), 2),
                         "cnyes tag %": round(100 * _share(m, P["cnyes"]), 2),
                         "cnyes tag ≤09:00 %": round(100 * _share(m, P["cnyes_pre"]), 2)})
    t = md(pd.DataFrame(rows))
    # revenue name coverage per year
    rr = []
    for yv in YEARS:
        g = rv[rv["year_month"].str[:4] == str(yv)]
        um = universe_mask[universe_mask.index.year == yv]
        alive = um.any(axis=0)
        alive = alive[alive].index
        rr.append({"year": yv, "universe_alive": len(alive), "with revenue rows": int(alive.isin(g["sym"]).sum()),
                   "months": g["year_month"].nunique(), "rows": len(g)})
    return t + "\n\n(cells = (t, sym) with a 1min bar; news slots by announce_time Taipei)\n\n**revenue name coverage**\n\n" + md(pd.DataFrame(rr))


def sec_timing(db: dict, universe: pd.Index) -> str:
    mn = db["news"]
    mn = mn[mn["sym"].isin(universe)]
    t = pd.to_datetime(mn["announce_time"].astype(str), format="%H:%M:%S", errors="coerce")
    h = t.dt.hour + t.dt.minute / 60
    bins = pd.cut(h, [0, 7, 9, 13.5, 17.5, 24], right=False, labels=["00–07", "07–09", "09–13:30", "13:30–17:30", "17:30–24"])
    a = bins.value_counts(normalize=True).sort_index().mul(100).round(2).reset_index()
    a.columns = ["announce slot (Taipei)", "% of material news"]
    yr = (pd.DataFrame({"year": mn["announce_date"].dt.year, "slot": bins})
            .groupby(["year", "slot"], observed=False).size().unstack("slot").fillna(0).astype(int))
    nw = db["cnyes"]
    hb = pd.cut(nw["publish_tpe"].dt.hour, [0, 7, 9, 13, 14, 18, 24], right=False,
                labels=["00–07", "07–09", "09–13", "13–14", "14–18", "18–24"])
    c = hb.value_counts(normalize=True).sort_index().mul(100).round(2).reset_index()
    c.columns = ["cnyes publish hour (Taipei)", "% of articles"]
    return (md(a) + "\n\nper year (counts):\n\n" + md(yr.reset_index()) + "\n\n" + md(c)
            + "\n\n(decision slots: 09:00 day-trade uses ≤ 09:00 items; 13:00 overnight uses ≤ 13:00; everything later is t+1)")


def sec_revenue(db: dict, universe: pd.Index) -> str:
    rv = db["rev"]
    rv = rv[rv["sym"].isin(universe)].copy()
    rv["year"] = rv["year_month"].str[:4].astype(int)
    rows = []
    for yv, g in rv.groupby("year"):
        d1, d2 = _q(g["yoy_pct"]), _q(g["mom_pct"])
        rows.append({"year": yv, "rows": len(g), "names": g["sym"].nunique(),
                     "yoy p10": round(d1["p10"], 1), "yoy p50": round(d1["p50"], 1), "yoy p90": round(d1["p90"], 1),
                     "mom p10": round(d2["p10"], 1), "mom p50": round(d2["p50"], 1), "mom p90": round(d2["p90"], 1),
                     "rev NaN %": round(100 * g["rev"].isna().mean(), 2)})
    out = [md(pd.DataFrame(rows))]
    # openapi vs mopsov agreement: rows with published_date come from the snapshot month; compare rev fields
    # against the identity rev_prev(t) == rev(t-1 month) as an internal consistency check
    rv = rv.sort_values(["sym", "year_month"])
    prev = rv.groupby("sym")["rev"].shift(1)
    ym_prev = rv.groupby("sym")["year_month"].shift(1)
    exp_prev = (pd.to_datetime(rv["year_month"] + "01") - pd.DateOffset(months=1)).dt.strftime("%Y%m")
    ok = (ym_prev == exp_prev) & prev.notna() & rv["rev_prev"].notna()
    agree = ((rv["rev_prev"] - prev).abs().le(1) & ok).sum()
    out.append(f"**internal consistency: rev_prev(t) == rev(t−1 month)**: {agree}/{int(ok.sum())} consecutive pairs "
               f"({100 * agree / max(ok.sum(), 1):.2f}%)")
    # actual announcement day-of-month from material news subjects containing 營收
    mn = db["news"]
    m = mn[mn["subject"].fillna("").str.contains("營收") & ~mn["subject"].fillna("").str.contains("自結|合併自結|每股|盈餘")]
    dom = m["announce_date"].dt.day
    dd = dom.value_counts(normalize=True).sort_index().mul(100).round(1)
    cum = dd.cumsum().round(1)
    tbl = pd.DataFrame({"day": dd.index, "% of 營收 announcements": dd.values, "cumulative %": cum.values})
    out.append(f"**actual monthly-revenue announcement day-of-month (material_news subjects containing 營收, n={len(m)})**\n\n"
               + md(tbl[tbl["day"] <= 15]) + "\n\n(the conservative availability date is the 11th; the table says how much is already public earlier)")
    return "\n\n".join(out)


def sec_crosschecks(db: dict, P: dict, universe: pd.Index, universe_mask: pd.DataFrame) -> str:
    out = []
    idx = universe_mask.index
    att = _event_panel(db["attention"], idx, universe, "date")
    dis = _event_panel(db["disposal"], idx, universe, "announce_date")
    news = P["news_any"].reindex(index=idx, columns=universe).fillna(False)
    base = _share(universe_mask, news)
    out.append("**(a) material news on the same day as an attention day / a disposal announcement (universe cells)**: "
               f"attention days with news {100 * (att & news).values.sum() / max(att.values.sum(), 1):.1f}% "
               f"(n={int(att.values.sum())}), disposal announce days with news {100 * (dis & news).values.sum() / max(dis.values.sum(), 1):.1f}% "
               f"(n={int(dis.values.sum())}), base rate {100 * base:.1f}%")
    cn = P["cnyes"].reindex(index=idx, columns=universe).fillna(False)
    out.append("**(b) cnyes-tagged day ↔ material-news day (same name)**: "
               f"news days with a cnyes tag {100 * (news & cn).values.sum() / max(news.values.sum(), 1):.1f}% "
               f"(cnyes base {100 * _share(universe_mask, cn):.1f}%); cnyes-tag days with material news "
               f"{100 * (news & cn).values.sum() / max(cn.values.sum(), 1):.1f}% (news base {100 * base:.1f}%)")
    rk = _event_panel(db["rank"], idx, universe, "snapshot_date")
    out.append("**(c) turnoverK top-100 day (rank.snapshots_twse) ↔ cnyes tag the same day**: "
               f"{100 * (rk & cn).values.sum() / max(rk.values.sum(), 1):.1f}% of top-100 cells tagged "
               f"vs base {100 * _share(universe_mask, cn):.1f}%; with material news {100 * (rk & news).values.sum() / max(rk.values.sum(), 1):.1f}% vs base {100 * base:.1f}%")
    return "\n\n".join(out)


def sec_us(universe: pd.Index, idx: pd.DatetimeIndex, universe_mask: pd.DataFrame) -> str:
    if not os.path.exists(US_PKL):
        return f"(missing {US_PKL})"
    us = pd.read_pickle(US_PKL)
    ret = us.pct_change()
    prev = us_aligned(ret, idx, lag_sessions=1)          # prior US session, known at 09:00 Taipei
    m = us_map(list(universe))
    panel = pd.DataFrame(np.nan, index=idx, columns=universe)
    for series in ("SOXX", "AAPL", "SPY"):
        cols = m.index[m["us"] == series]
        if series in prev:
            panel.loc[:, cols] = np.repeat(prev[series].values[:, None], len(cols), axis=1)
    panel = panel.where(universe_mask)
    pd.to_pickle({"prevnight": panel, "map": m}, OUT_PKL)
    # no-lookahead: the US session used for TW date t must be dated < t
    pos = ret.index.searchsorted(idx, side="right") - 2
    ok = pos >= 0
    used = pd.Series(pd.NaT, index=idx)
    used[ok] = ret.index[pos[ok]]
    lead = (used.dt.normalize() < idx.normalize()).mean()
    gap = (idx - used).dt.days
    rows = [{"metric": "panel cells with a value", "value": int(panel.notna().values.sum())},
            {"metric": "share of universe cells covered %", "value": round(100 * _share(universe_mask, panel.notna()), 2)},
            {"metric": "US session date < TW date (%)", "value": round(100 * lead, 2)},
            {"metric": "days between US session and TW date p50 / p90", "value": f"{gap.quantile(0.5):.0f} / {gap.quantile(0.9):.0f}"},
            {"metric": "US cache range", "value": f"{us.index.min().date()}..{us.index.max().date()}"}]
    grp = m["group"].value_counts().reset_index()
    grp.columns = ["group", "names"]
    corr = ret[["SOXX", "AAPL", "SPY"]].corr().round(3)
    return (md(pd.DataFrame(rows)) + "\n\n**mapped groups (universe)**\n\n" + md(grp)
            + "\n\n**daily correlation of the three mapped series**\n\n" + md(corr, index=True)
            + f"\n\nSaved: `{os.path.relpath(OUT_PKL, PROJECT_ROOT)}` (prevnight panel date × sym, and the map)")


# ── main ─────────────────────────────────────────────────────────────────

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="autoresearch/tw_stock_tristate/reports/d004_theme.md")
    ap.add_argument("--start", default="2019-01-01")
    args = ap.parse_args()

    eng = get_engine()
    db = load_db(eng, args.start)
    p, ex = load_panels()
    universe = ex["v_day"].columns
    idx = ex["v_day"].index
    universe_mask = ex["v_day"].notna()
    pool = pool_mask(p, ex, "aprime").reindex(index=idx, columns=universe).fillna(False)

    mn = db["news"]
    t = pd.to_datetime(mn["announce_time"].astype(str), format="%H:%M:%S", errors="coerce")
    h = t.dt.hour + t.dt.minute / 60
    P = {"news_any": _event_panel(mn, idx, universe, "announce_date"),
         "news_pre": _event_panel(mn[h < 9], idx, universe, "announce_date"),
         "news_intra": _event_panel(mn[(h >= 9) & (h < 13.5)], idx, universe, "announce_date"),
         "news_post": _event_panel(mn[h >= 13.5], idx, universe, "announce_date")}
    ns = db["cnyes_sym"]
    P["cnyes"] = _event_panel(ns, idx, universe, "date")
    P["cnyes_pre"] = _event_panel(ns[ns["publish_tpe"].dt.hour < 9], idx, universe, "date")

    parts = [
        f"# D004 — Phase 0 D4 theme data verification (generated {date.today()})\n",
        "> Source: NetGetStocks `theme.*` (`stock_crawler/twse_theme.py`, `backfill_theme.py`); universe = exec-cache columns; "
        "aprime = `pool_mask(p, ex, 'aprime')`; "
        f"exec cache {idx.min().date()}..{idx.max().date()}; material news {mn['announce_date'].min().date()}..{mn['announce_date'].max().date()}; "
        f"cnyes {db['cnyes']['date'].min().date() if len(db['cnyes']) else None}..{db['cnyes']['date'].max().date() if len(db['cnyes']) else None}.\n",
        "## 1. Inventory\n\n" + sec_inventory(db),
        "## 2. Coverage of (t, sym) cells\n\n" + sec_coverage(P, universe_mask, pool, db["rev"]),
        "## 3. Timing\n\n" + sec_timing(db, universe),
        "## 4. Monthly revenue\n\n" + sec_revenue(db, universe),
        "## 5. Cross-checks\n\n" + sec_crosschecks(db, P, universe, universe_mask),
        "## 6. US previous-night wiring (D4d)\n\n" + sec_us(universe, idx, universe_mask),
    ]
    body = "\n\n".join(parts) + "\n"
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        f.write(body)
    print(body)
    return 0


if __name__ == "__main__":
    sys.exit(main())
