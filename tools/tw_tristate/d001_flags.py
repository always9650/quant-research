"""D001 -- Phase 0 D1 verification: disposal / attention / day-trade flags.

Reads the four `flags.*` tables built by NetGetStocks (`stock_crawler/twse_flags.py`,
`backfill_flags.py`) and answers, for the tristate campaign (design.md §2.2, §3.1):

  1. inventory        rows / date range per table and market
  2. coverage         share of the 1,189-name 1min universe and of the aprime pool
                      (t, sym) cells that carry each flag, per year
  3. distributions    per-name disposal / attention days per year; names-per-day
  4. cross-checks     (a) disposal window  -> absent from day-trade list
                      (b) TWTBAU2 suspend window -> `suspended` mark (TW)
                      (c) attention clause 1 (6-day gain) -> changePercent_up top-100
                          in rank.snapshots_twse on the same day, vs base rate
                      (d) disposal announce day -> turnoverK top-100, vs base rate
                      (e) '連續三次' disposals have >= 3 attention days in the 5
                          trading days before the announcement

Semantics (verified live 2026-09-15): a name under disposal disappears from both
exchanges' day-trade lists, so `in_list == False` is the authoritative "no cash
day-trade" flag; `flags.disposal` carries the reason and severity.

Usage (from the worktree root; Datas/.env/.venv are symlinks):
    uv run --no-sync python -m tools.tw_tristate.d001_flags \
        --out autoresearch/tw_stock_tristate/reports/d001_flags.md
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
from tools.tw_xsec.common import LEGACY_POOL, get_engine, norm_symbol, pool_mask  # noqa: E402

YEARS = list(range(2019, 2027))
FLAG_PANELS = ("disposal", "attention", "not_in_list", "suspended", "suspend_win")


def md(df: pd.DataFrame, index: bool = False) -> str:
    """Minimal GitHub-markdown table (no tabulate dependency)."""
    d = df.reset_index() if index else df
    cols = [str(c) for c in d.columns]
    fmt = lambda v: (f"{v:.3f}".rstrip("0").rstrip(".") if isinstance(v, float) and not np.isnan(v)
                     else ("" if isinstance(v, float) else str(v)))  # noqa: E731
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in d.iterrows():
        lines.append("| " + " | ".join(fmt(v) for v in r.values) + " |")
    return "\n".join(lines)


# ── loading ──────────────────────────────────────────────────────────────

def load_flags(engine, start: str = "2018-11-01") -> dict[str, pd.DataFrame]:
    q = lambda s: pd.read_sql(text(s), engine, params={"s": start})  # noqa: E731
    out = {
        "disposal": q("SELECT symbol, announce_date, start_date, end_date, market, "
                      "cum_count, condition, measure, match_minutes FROM flags.disposal "
                      "WHERE end_date >= :s"),
        "attention": q("SELECT symbol, date, market, cum_count, clauses FROM flags.attention "
                       "WHERE date >= :s"),
        "suspend": q("SELECT symbol, start_date, end_date, reason, market "
                     "FROM flags.daytrade_suspend WHERE end_date >= :s"),
        "dtlist": q("SELECT date, symbol, market, suspended FROM flags.daytrade_list "
                    "WHERE date >= :s"),
    }
    for k, df in out.items():
        df["sym"] = df["symbol"].map(norm_symbol)
        for c in ("date", "announce_date", "start_date", "end_date"):
            if c in df:
                df[c] = pd.to_datetime(df[c])
    return out


def load_rank(engine, start: str = "2019-01-01") -> pd.DataFrame:
    df = pd.read_sql(text("SELECT snapshot_date, rank_type, rank, symbol FROM rank.snapshots_twse "
                          "WHERE snapshot_date >= :s AND rank_type IN ('changePercent_up','turnoverK')"),
                     engine, params={"s": start})
    df["snapshot_date"] = pd.to_datetime(df["snapshot_date"])
    df["sym"] = df["symbol"].map(norm_symbol)
    return df


# ── panels ───────────────────────────────────────────────────────────────

def _window_panel(rows: pd.DataFrame, idx: pd.DatetimeIndex, cols: pd.Index,
                  start_col: str, end_col: str) -> pd.DataFrame:
    m = pd.DataFrame(False, index=idx, columns=cols)
    pos = {c: i for i, c in enumerate(cols)}
    arr = m.values
    for s, e, sym in zip(rows[start_col], rows[end_col], rows["sym"]):
        j = pos.get(sym)
        if j is None:
            continue
        a, b = idx.searchsorted(s, "left"), idx.searchsorted(e, "right")
        arr[a:b, j] = True
    return pd.DataFrame(arr, index=idx, columns=cols)


def _event_panel(rows: pd.DataFrame, idx: pd.DatetimeIndex, cols: pd.Index,
                 date_col: str) -> pd.DataFrame:
    x = rows[rows["sym"].isin(cols) & rows[date_col].isin(idx)]
    m = pd.DataFrame(False, index=idx, columns=cols)
    if len(x):
        m.values[idx.get_indexer(x[date_col]), cols.get_indexer(x["sym"])] = True
    return m


def build_panels(fl: dict, idx: pd.DatetimeIndex, cols: pd.Index) -> dict[str, pd.DataFrame]:
    dl = fl["dtlist"]
    list_days = pd.DatetimeIndex(sorted(dl["date"].unique()))
    idx_l = idx[idx.isin(list_days)]                    # days the list exists for
    in_list = _event_panel(dl, idx_l, cols, "date")
    susp = _event_panel(dl[dl["suspended"]], idx_l, cols, "date")
    return {
        "disposal": _window_panel(fl["disposal"], idx, cols, "start_date", "end_date"),
        "attention": _event_panel(fl["attention"], idx, cols, "date"),
        "in_list": in_list,
        "not_in_list": ~in_list,
        "suspended": susp,
        "suspend_win": _window_panel(fl["suspend"], idx, cols, "start_date", "end_date"),
        "list_days": idx_l,
    }


# ── sections ─────────────────────────────────────────────────────────────

def sec_inventory(fl: dict) -> str:
    rows = []
    for name, df, dcol in (("flags.disposal", fl["disposal"], "announce_date"),
                           ("flags.attention", fl["attention"], "date"),
                           ("flags.daytrade_suspend", fl["suspend"], "start_date"),
                           ("flags.daytrade_list", fl["dtlist"], "date")):
        for mk, g in df.groupby("market"):
            rows.append((name, mk, len(g), g[dcol].min().date(), g[dcol].max().date(),
                         g[dcol].nunique()))
    t = pd.DataFrame(rows, columns=["table", "market", "rows", "first", "last", "distinct_days"])
    return md(t)


def _share(mask: pd.DataFrame, flag: pd.DataFrame) -> float:
    x = flag.reindex(index=mask.index, columns=mask.columns).fillna(False)
    n = mask.values.sum()
    return float((x.values & mask.values).sum() / n) if n else np.nan


def sec_coverage(P: dict, universe_mask: pd.DataFrame, pool: pd.DataFrame) -> str:
    """Per year: cells, and share of cells carrying each flag, for universe & aprime."""
    rows = []
    for name, mask in (("universe(1min bars)", universe_mask), ("aprime", pool)):
        for y in YEARS:
            m = mask[mask.index.year == y]
            if not m.values.sum():
                continue
            ml = m[m.index.isin(P["list_days"])]
            rows.append({
                "set": name, "year": y, "days": int(m.any(axis=1).sum()),
                "cells": int(m.values.sum()),
                "names/day": round(m.sum(axis=1)[m.any(axis=1)].mean(), 1),
                "disposal": _share(m, P["disposal"]),
                "attention": _share(m, P["attention"]),
                "not_in_list": _share(ml, P["not_in_list"]) if len(ml) else np.nan,
                "suspended": _share(ml, P["suspended"]) if len(ml) else np.nan,
                "suspend_win(TW)": _share(m, P["suspend_win"]),
            })
    t = pd.DataFrame(rows)
    for c in ("disposal", "attention", "not_in_list", "suspended", "suspend_win(TW)"):
        t[c] = (t[c] * 100).round(2)
    return md(t) + "\n\n(flag columns = % of (t, sym) cells)"


def sec_name_coverage(P: dict, universe: pd.Index, universe_mask: pd.DataFrame) -> str:
    rows = []
    for y in YEARS:
        um = universe_mask[universe_mask.index.year == y]
        alive = um.any(axis=0)
        alive = alive[alive].index
        il = P["in_list"][P["in_list"].index.year == y]
        ever = il.any(axis=0)
        ever = ever[ever].index
        rows.append({"year": y, "universe_alive": len(alive),
                     "ever_in_list": int(alive.isin(ever).sum()),
                     "never_in_list": int((~alive.isin(ever)).sum()),
                     "ever_disposal": int(P["disposal"][P["disposal"].index.year == y][alive].any(axis=0).sum()),
                     "ever_attention": int(P["attention"][P["attention"].index.year == y][alive].any(axis=0).sum())})
    t = pd.DataFrame(rows)
    never = universe[~universe.isin(P["in_list"].columns[P["in_list"].any(axis=0)])]
    return (md(t)
            + f"\n\nNames never in any day-trade list 2019–2026: {len(never)} "
            + f"({', '.join(map(str, never[:25]))}{' …' if len(never) > 25 else ''})")


def sec_distributions(P: dict, universe_mask: pd.DataFrame) -> str:
    rows = []
    for y in YEARS:
        sel = universe_mask.index.year == y
        um = universe_mask[sel]
        if not um.values.sum():
            continue
        for flag in ("disposal", "attention", "not_in_list"):
            f = P[flag].reindex(index=um.index, columns=um.columns).fillna(False) & um
            per_name = f.sum(axis=0)
            per_name = per_name[um.any(axis=0)]
            hit = per_name[per_name > 0]
            per_day = f.sum(axis=1)[um.any(axis=1)]
            rows.append({"year": y, "flag": flag,
                         "names>=1d": int(len(hit)), "share_names": round(len(hit) / len(per_name), 3),
                         "days|hit med": float(hit.median()) if len(hit) else 0.0,
                         "days|hit p90": float(hit.quantile(0.9)) if len(hit) else 0.0,
                         "days|hit max": int(hit.max()) if len(hit) else 0,
                         "names/day mean": round(per_day.mean(), 1),
                         "names/day max": int(per_day.max())})
    return md(pd.DataFrame(rows))


def sec_conditions(fl: dict) -> str:
    d = fl["disposal"]
    d = d[d["announce_date"] >= "2019-01-01"]
    a = d.groupby(["market", "match_minutes"], dropna=False).size().unstack(0).fillna(0).astype(int)
    b = (d.assign(cond=d["condition"].str.slice(0, 28))
          .groupby(["market", "cond"]).size().sort_values(ascending=False)
          .groupby(level=0).head(6).reset_index(name="n"))
    at = fl["attention"]
    at = at[at["date"] >= "2019-01-01"]
    cl = (at.assign(cl=at["clauses"].fillna("").str.split(","))
            .explode("cl").query("cl != ''")
            .groupby(["market", "cl"]).size().unstack(0).fillna(0).astype(int))
    cl.index = cl.index.astype(int)
    cl = cl.sort_index()
    return ("**disposal: match_minutes × market**\n\n" + md(a, index=True)
            + "\n\n**disposal: top conditions × market**\n\n" + md(b)
            + "\n\n**attention: clause × market (row = clause number; 12 = 借券賣出, 13 = 當日沖銷比率)**\n\n"
            + md(cl, index=True))


def sec_crosschecks(fl: dict, P: dict, universe: pd.Index, rank: pd.DataFrame) -> str:
    out = []
    # (a) disposal window -> absent from day-trade list
    dis = P["disposal"].reindex(index=P["list_days"], columns=universe).fillna(False)
    absent = P["not_in_list"].reindex(index=P["list_days"], columns=universe).fillna(False)
    rows = []
    for y in YEARS:
        s = dis.index.year == y
        n = dis[s].values.sum()
        if n:
            rows.append({"year": y, "disposal_cells": int(n),
                         "absent_from_list %": round(100 * (dis[s] & absent[s]).values.sum() / n, 2)})
    out.append("**(a) disposal-window cells absent from the day-trade list (expect ≈100)**\n\n"
               + md(pd.DataFrame(rows)))
    # (a') absence not explained by disposal
    alive = P["in_list"].reindex(index=P["list_days"], columns=universe).fillna(False)
    ever = alive.any(axis=0)
    unexpl = absent & ~dis
    unexpl = unexpl.loc[:, ever]
    tot = unexpl.values.sum()
    top = unexpl.sum(axis=0).sort_values(ascending=False).head(12)
    out.append(f"**(a') absent-from-list cells NOT under disposal** (names ever listed): {int(tot)} cells; "
               f"top names: {', '.join(f'{k}:{int(v)}' for k, v in top.items())}")
    # (b) TWTBAU2 window vs suspended mark (TW names only)
    tw = [s for s in universe if (fl["dtlist"].loc[fl["dtlist"]["sym"] == s, "market"] == "TW").any()]
    win = P["suspend_win"].reindex(index=P["list_days"], columns=tw).fillna(False)
    mark = P["suspended"].reindex(index=P["list_days"], columns=tw).fillna(False)
    inl = P["in_list"].reindex(index=P["list_days"], columns=tw).fillna(False)
    win_l = win & inl
    out.append("**(b) TWTBAU2 suspend window vs `suspended` mark (TW, listed cells)**: "
               f"window cells {int(win_l.values.sum())}, marked {int((win_l & mark).values.sum())} "
               f"({100 * (win_l & mark).values.sum() / max(win_l.values.sum(), 1):.1f}%); "
               f"marked cells {int(mark.values.sum())}, inside a window {int((mark & win).values.sum())} "
               f"({100 * (mark & win).values.sum() / max(mark.values.sum(), 1):.1f}%)")
    # (c) attention clause 1 -> changePercent_up top-100 same day
    at = fl["attention"]
    at = at[(at["date"] >= "2019-01-01") & at["sym"].isin(universe)]
    c1 = at[at["clauses"].fillna("").str.split(",").apply(lambda x: "1" in x)]
    up = rank[rank["rank_type"] == "changePercent_up"]
    up_set = set(zip(up["snapshot_date"], up["sym"]))
    hit = np.mean([(d, s) in up_set for d, s in zip(c1["date"], c1["sym"])]) if len(c1) else np.nan
    n_names = P["in_list"].sum(axis=1).mean()
    out.append(f"**(c) attention clause 1 (6-day gain) names in changePercent_up top-100 the same day**: "
               f"{100 * hit:.1f}% of {len(c1)} rows (base rate ≈ 100 / {n_names:.0f} listed names = {100 * 100 / n_names:.1f}%)")
    # (d) disposal announce day -> turnoverK top-100
    dis_r = fl["disposal"]
    dis_r = dis_r[(dis_r["announce_date"] >= "2019-01-01") & dis_r["sym"].isin(universe)]
    tk = rank[rank["rank_type"] == "turnoverK"]
    tk_set = set(zip(tk["snapshot_date"], tk["sym"]))
    hit_d = np.mean([(d, s) in tk_set for d, s in zip(dis_r["announce_date"], dis_r["sym"])]) if len(dis_r) else np.nan
    out.append(f"**(d) disposal announce-day names in turnoverK top-100**: {100 * hit_d:.1f}% of {len(dis_r)} "
               f"(base rate ≈ {100 * 100 / n_names:.1f}%)")
    # (e) '連續三次' -> >= 3 attention days within the 5 trading days before announce
    idx = P["attention"].index
    att = P["attention"]
    three = dis_r[dis_r["condition"].fillna("").str.contains("連續三|連續3")]
    ok = 0
    for d, s in zip(three["announce_date"], three["sym"]):
        j = idx.searchsorted(d, "right")
        ok += int(att[s].iloc[max(0, j - 5):j].sum() >= 3)
    out.append(f"**(e) '連續三次' disposals with ≥3 attention days in the 5 trading days up to the announcement**: "
               f"{ok}/{len(three)} ({100 * ok / max(len(three), 1):.1f}%)")
    return "\n\n".join(out)


# ── main ─────────────────────────────────────────────────────────────────

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="autoresearch/tw_stock_tristate/reports/d001_flags.md")
    ap.add_argument("--start", default="2018-11-01")
    args = ap.parse_args()

    eng = get_engine()
    fl = load_flags(eng, args.start)
    rank = load_rank(eng)
    p, ex = load_panels()
    universe = ex["v_day"].columns
    idx = ex["v_day"].index
    universe_mask = ex["v_day"].notna()
    pool = pool_mask(p, ex, "aprime", fixes=LEGACY_POOL).reindex(index=idx, columns=universe).fillna(False)
    P = build_panels(fl, idx, universe)

    parts = [
        f"# D001 — Phase 0 D1 flags verification (generated {date.today()})\n",
        "> Source: NetGetStocks `flags.*` (`stock_crawler/twse_flags.py`, `backfill_flags.py`); "
        "universe = exec-cache columns (1min names); aprime = `pool_mask(p, ex, 'aprime')`; "
        f"exec cache {idx.min().date()}..{idx.max().date()}; list days {P['list_days'].min().date()}..{P['list_days'].max().date()} "
        f"({len(P['list_days'])} of {len(idx)} exec days).\n",
        "## 1. Inventory\n\n" + sec_inventory(fl),
        "## 2. Coverage of (t, sym) cells\n\n" + sec_coverage(P, universe_mask, pool),
        "## 3. Name coverage per year\n\n" + sec_name_coverage(P, universe, universe_mask),
        "## 4. Per-name / per-day distributions (universe)\n\n" + sec_distributions(P, universe_mask),
        "## 5. Condition / severity / clause mix\n\n" + sec_conditions(fl),
        "## 6. Cross-checks\n\n" + sec_crosschecks(fl, P, universe, rank),
    ]
    body = "\n\n".join(parts) + "\n"
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        f.write(body)
    print(body)
    return 0


if __name__ == "__main__":
    sys.exit(main())
