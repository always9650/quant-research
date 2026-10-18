"""D003 -- Phase 0 D3 verification: margin financing / short / securities-lending (SBL).

Reads what NetGetStocks (`stock_crawler/twse_margin.py`, `backfill_margin.py`) built:

  margin.daily          per (date, symbol): fin_* (融資), short_* (融券), offset_shares
                        (資券互抵), note; sbl_* (借券賣出), sbl_note -- ALL IN SHARES
  margin.market_daily   per (date, market) totals (TWSE MI_MARGN table 1, TPEx summary)

and answers, for the tristate campaign (design.md §2.2 D3: 散戶指標 3.3, 路線 B 券源代理):

  1. inventory        rows / dates / fill of the two blocks per market; note mix
  2. coverage         share of 1min-universe and aprime (t, sym) cells with a margin
                      row and with an SBL row, per year and per market
  3. ratios           per year: fin_util = fin_balance / fin_limit, 券資比 =
                      short_balance / fin_balance, net margin flow / v_day×1000,
                      sbl_sell / v_day×1000, sbl_balance / 20-day mean volume,
                      offset_shares / v_day×1000; dimension violations (> 1)
  4. continuity       prev(t) == balance(previous exec day) rate, margin and SBL
  5. market check     Σ fin_balance over universe / published market total; TPEx
                      fin_util_pct (published) vs fin_balance / fin_limit (ours)
  6. cross-checks     (a) attention clause 12 (借券賣出) rows: sbl_sell(t)/v_day vs base
                      (b) note 'X' (停券) in MI_MARGN vs sbl_note 'X' in TWT93U
                      (c) offset_shares (資券當沖) vs D2 dt_shares (現股當沖): ratio
                      (d) borrow-fee names (BFIF8U): short_limit − short_balance headroom

Timing: TWSE updates these tables at ~20:30 and ~22:30 -> usable from t+1 only
(L-BP02). Nothing here is a return measurement.

Usage (from the worktree root; Datas/.env/.venv are symlinks):
    uv run --no-sync python -m tools.tw_tristate.d003_margin \
        --out autoresearch/tw_stock_tristate/reports/d003_margin.md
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
from tools.tw_tristate.d002_daytrade_share import _q, to_panel  # noqa: E402
from tools.tw_xsec.common import LEGACY_POOL, get_engine, norm_symbol, pool_mask  # noqa: E402

YEARS = list(range(2019, 2027))
FEE_PKL = os.path.join(PROJECT_ROOT, "Datas", "tw_daytrade_borrow_fee.pkl")
NUM = ["fin_buy", "fin_sell", "fin_cash_repay", "fin_prev", "fin_balance", "fin_limit", "fin_util_pct",
       "short_sell", "short_buy", "short_stock_repay", "short_prev", "short_balance", "short_limit",
       "offset_shares", "sbl_prev", "sbl_sell", "sbl_return", "sbl_adjust", "sbl_balance", "sbl_next_limit"]


# ── loading ──────────────────────────────────────────────────────────────

def load_db(engine, start: str = "2019-01-01") -> dict[str, pd.DataFrame]:
    q = lambda s: pd.read_sql(text(s), engine, params={"s": start})  # noqa: E731
    mg = q("SELECT date, symbol, market, " + ", ".join(NUM) + ", note, sbl_note FROM margin.daily WHERE date >= :s")
    mk = q("SELECT * FROM margin.market_daily WHERE date >= :s")
    at = q("SELECT symbol, date, market, clauses FROM flags.attention WHERE date >= :s")
    dl = q("SELECT date, symbol, dt_shares FROM flags.daytrade_list WHERE date >= :s AND dt_shares IS NOT NULL")
    for df in (mg, mk, at, dl):
        df["date"] = pd.to_datetime(df["date"])
        if "symbol" in df:
            df["sym"] = df["symbol"].map(norm_symbol)
    return {"margin": mg, "market": mk, "attention": at, "dtlist": dl}


def _yr(mask: pd.DataFrame, yv: int) -> pd.DataFrame:
    return mask[mask.index.year == yv]


def _cells(panel: pd.DataFrame, mask: pd.DataFrame) -> pd.Series:
    return panel.where(mask).stack(future_stack=True).dropna()


# ── sections ─────────────────────────────────────────────────────────────

def sec_inventory(db: dict) -> str:
    mg, mk = db["margin"], db["market"]
    rows = []
    for m, g in mk.groupby("market"):
        rows.append({"table": "margin.market_daily", "market": m, "rows": len(g),
                     "first": g["date"].min().date(), "last": g["date"].max().date(), "days": g["date"].nunique()})
    for m, g in mg.groupby("market"):
        rows.append({"table": "margin.daily", "market": m, "rows": len(g),
                     "first": g["date"].min().date(), "last": g["date"].max().date(), "days": g["date"].nunique(),
                     "margin block %": round(100 * g["fin_balance"].notna().mean(), 2),
                     "sbl block %": round(100 * g["sbl_balance"].notna().mean(), 2),
                     "note set %": round(100 * g["note"].notna().mean(), 2),
                     "sbl_note set %": round(100 * g["sbl_note"].notna().mean(), 2)})
    t = pd.DataFrame(rows)
    # note symbol mix
    def mix(col):
        s = mg[col].dropna().str.replace(" ", "")
        ex = s.apply(list).explode()
        return ex.groupby([mg.loc[ex.index, "market"], ex]).size().unstack(0).fillna(0).astype(int)
    return (md(t) + "\n\n**note symbols × market (MI_MARGN / balance: O 停止融資, X 停止融券, @ 融資分配, % 融券分配, ! 停止買賣)**\n\n"
            + md(mix("note"), index=True)
            + "\n\n**sbl_note symbols × market (TWT93U / sbl: X 停券, Y 無信用資格, V, %, Z, !)**\n\n" + md(mix("sbl_note"), index=True))


def sec_coverage(P: dict, universe_mask: pd.DataFrame, pool: pd.DataFrame, markets: pd.Series) -> str:
    rows = []
    hm, hs = P["fin_balance"].notna(), P["sbl_balance"].notna()
    for name, mask in (("universe(1min bars)", universe_mask), ("aprime", pool)):
        for yv in YEARS:
            m = _yr(mask, yv)
            n = m.values.sum()
            if not n:
                continue
            row = {"set": name, "year": yv, "cells": int(n),
                   "margin row %": round(100 * (m & hm.loc[m.index]).values.sum() / n, 2),
                   "sbl row %": round(100 * (m & hs.loc[m.index]).values.sum() / n, 2)}
            for mk in ("TW", "TWO"):
                c = markets[markets == mk].index.intersection(m.columns)
                nn = m[c].values.sum()
                row[f"margin {mk} %"] = round(100 * (m[c] & hm.loc[m.index, c]).values.sum() / max(nn, 1), 2)
            rows.append(row)
    return md(pd.DataFrame(rows)) + "\n\n(names without a margin row = not 融資融券-eligible that day, or not yet listed; the exec cache holds pre-listing 興櫃 bars)"


def sec_ratios(P: dict, universe_mask: pd.DataFrame, pool: pd.DataFrame) -> str:
    v = (P["v_day"] * 1000).replace(0, np.nan)
    v20 = v.rolling(20, min_periods=10).mean()
    R = {
        "fin_util = fin_balance/fin_limit": P["fin_balance"] / P["fin_limit"].replace(0, np.nan),
        "券資比 = short_balance/fin_balance": P["short_balance"] / P["fin_balance"].replace(0, np.nan),
        "Δfin_balance / v_day": (P["fin_balance"] - P["fin_prev"]) / v,
        "short_sell / v_day": P["short_sell"] / v,
        "sbl_sell / v_day": P["sbl_sell"] / v,
        "sbl_balance / v20": P["sbl_balance"] / v20,
        "offset_shares / v_day": P["offset_shares"] / v,
        "short headroom = 1 − short_balance/short_limit": 1 - P["short_balance"] / P["short_limit"].replace(0, np.nan),
    }
    out = []
    for name, mask in (("universe", universe_mask), ("aprime", pool)):
        rows = []
        for key, panel in R.items():
            for yv in YEARS:
                m = _yr(mask, yv)
                if not m.values.sum():
                    continue
                s = _cells(panel.loc[m.index], m)
                if not len(s):
                    continue
                d = _q(s)
                rows.append({"ratio": key, "year": yv, "n": d["n"],
                             **{k: round(d[k], 4) for k in ("p10", "p50", "p90", "mean")},
                             ">1 %": round(100 * (s > 1).mean(), 3) if "Δ" not in key and "headroom" not in key else "",
                             "<0 %": round(100 * (s < 0).mean(), 3)})
        out.append(f"**{name}**\n\n" + md(pd.DataFrame(rows)))
    return "\n\n".join(out) + "\n\n(all share quantities in shares; v_day = 1min-track volume × 1000; ratios that must be ≤ 1: fin_util, sbl_sell / v_day, offset / v_day)"


def sec_continuity(P: dict, universe_mask: pd.DataFrame) -> str:
    rows = []
    for label, prev, bal in (("fin", "fin_prev", "fin_balance"), ("short", "short_prev", "short_balance"),
                             ("sbl", "sbl_prev", "sbl_balance")):
        p, b = P[prev].where(universe_mask), P[bal].where(universe_mask).shift(1)
        both = p.notna() & b.notna()
        for yv in YEARS:
            s = both.index.year == yv
            n = both[s].values.sum()
            if not n:
                continue
            eq = ((p[s] - b[s]).abs().le(1) & both[s]).values.sum()
            rows.append({"block": label, "year": yv, "pairs": int(n), "prev(t) == balance(t−1) %": round(100 * eq / n, 3)})
    t = pd.DataFrame(rows).pivot(index="year", columns="block", values="prev(t) == balance(t−1) %")
    return md(t.reset_index()) + "\n\n(t−1 = previous exec-cache day; mismatches = missing days in either source, corporate actions, or the '當日調整' column for SBL)"


def sec_market(P: dict, db: dict, universe_mask: pd.DataFrame, markets: pd.Series) -> str:
    mk = db["market"].set_index(["date", "market"])
    rows = []
    fb = P["fin_balance"].where(universe_mask)
    for m in ("TW", "TWO"):
        cols = markets[markets == m].index.intersection(fb.columns)
        ours = fb[cols].sum(axis=1)
        pub = mk.xs(m, level="market")["fin_balance"].reindex(ours.index)
        for yv in YEARS:
            s = ours.index.year == yv
            if pub[s].notna().sum() < 5:
                continue
            rows.append({"market": m, "year": yv, "days": int(pub[s].notna().sum()),
                         "Σ fin_balance(universe) / published": round(float((ours[s] / pub[s]).median()), 3),
                         "corr(daily)": round(float(ours[s].corr(pub[s])), 3)})
    out = [md(pd.DataFrame(rows))]
    # TPEx published util vs ours
    two = markets[markets == "TWO"].index.intersection(fb.columns)
    ours_u = (100 * P["fin_balance"][two] / P["fin_limit"][two].replace(0, np.nan)).where(universe_mask[two])
    pub_u = P["fin_util_pct"][two].where(universe_mask[two])
    both = ours_u.notna() & pub_u.notna()
    diff = (ours_u - pub_u).abs().where(both).stack(future_stack=True).dropna()
    out.append(f"**TPEx published 資使用率 vs fin_balance / fin_limit (universe TWO cells)**: n={len(diff)}, "
               f"|diff| p50={diff.quantile(0.5):.3f} pp, p99={diff.quantile(0.99):.3f} pp, share ≤ 0.05 pp = {100 * (diff <= 0.05).mean():.2f}%")
    return "\n\n".join(out)


def sec_crosschecks(P: dict, db: dict, universe_mask: pd.DataFrame) -> str:
    out = []
    v = (P["v_day"] * 1000).replace(0, np.nan)
    idx, cols = v.index, v.columns
    # (a) attention clause 12
    at = db["attention"]
    at = at[at["sym"].isin(cols) & at["date"].isin(idx)]
    a12 = at[at["clauses"].fillna("").str.split(",").apply(lambda x: "12" in x)]
    r_sbl = (P["sbl_sell"] / v).where(universe_mask)
    r_bal = (P["sbl_balance"] / v.rolling(20, min_periods=10).mean()).where(universe_mask)
    ii, jj = idx.get_indexer(a12["date"]), cols.get_indexer(a12["sym"])
    s1 = pd.Series(r_sbl.values[ii, jj]); s2 = pd.Series(r_bal.values[ii, jj])
    b1 = _cells(r_sbl, universe_mask); b2 = _cells(r_bal, universe_mask)
    rows = [{"set": "attention #12 rows, sbl_sell/v_day", **{k: round(x, 4) for k, x in _q(s1).items()}},
            {"set": "universe base, sbl_sell/v_day", **{k: round(x, 4) for k, x in _q(b1).items()}},
            {"set": "attention #12 rows, sbl_balance/v20", **{k: round(x, 4) for k, x in _q(s2).items()}},
            {"set": "universe base, sbl_balance/v20", **{k: round(x, 4) for k, x in _q(b2).items()}}]
    out.append(f"**(a) attention clause 12 (借券賣出) rows in universe: {len(a12)} of {int((at['clauses'].fillna('').str.split(',').apply(lambda x: '12' in x)).sum())}**\n\n" + md(pd.DataFrame(rows)))
    # (b) note X vs sbl_note X
    nx = P["note_X"].where(universe_mask); sx = P["sbl_note_X"].where(universe_mask)
    both = nx.notna() & sx.notna()
    a = (nx.fillna(False).astype(bool) & both); b = (sx.fillna(False).astype(bool) & both)
    out.append(f"**(b) 停券 mark agreement (cells with both blocks)**: note X {int(a.values.sum())} cells, sbl_note X {int(b.values.sum())} cells, "
               f"both {int((a & b).values.sum())} ({100 * (a & b).values.sum() / max(a.values.sum(), 1):.1f}% of note X)")
    # (c) offset vs dt_shares
    dt = P["dt_shares"].where(universe_mask)
    off = P["offset_shares"].where(universe_mask)
    both = dt.notna() & off.notna() & dt.gt(0)
    r = (off / dt).where(both)
    rows = []
    for yv in YEARS:
        s = _cells(r[r.index.year == yv], both[both.index.year == yv])
        if len(s):
            d = _q(s)
            rows.append({"year": yv, "cells": d["n"], **{k: round(d[k], 4) for k in ("p10", "p50", "p90", "mean")},
                         "offset>0 %": round(100 * (s > 0).mean(), 2)})
    out.append("**(c) 資券互抵 (margin day-trade) / 現股當沖 dt_shares (D2), same day**\n\n" + md(pd.DataFrame(rows))
               + "\n\n(the two day-trade channels are disjoint by construction; the ratio says how much of the day-trade flow runs on margin)")
    # (d) borrow-fee names: short headroom & sbl_next_limit
    if os.path.exists(FEE_PKL):
        fee = pd.read_pickle(FEE_PKL)
        fee = fee[(fee["date"] >= "2019-01-01") & fee["sym"].isin(cols) & fee["date"].isin(idx)]
        g = fee.groupby(["date", "sym"]).agg(fee_shares=("shares", "sum")).reset_index()
        ii, jj = idx.get_indexer(g["date"]), cols.get_indexer(g["sym"])
        head = (1 - P["short_balance"] / P["short_limit"].replace(0, np.nan)).where(universe_mask)
        hx = P["note_X"].where(universe_mask)
        g["short_headroom"] = head.values[ii, jj]
        g["short_stopped(X)"] = hx.values[ii, jj]
        g["sbl_next_limit"] = P["sbl_next_limit"].values[ii, jj]
        g["has_margin_row"] = ~np.isnan(P["fin_balance"].values[ii, jj])
        base_x = _cells(hx.astype(float), universe_mask)
        out.append(f"**(d) borrow-fee (BFIF8U / TPEx) rows in universe: {len(g)}**: with a margin row {100 * g['has_margin_row'].mean():.2f}%; "
                   f"停券 (note X) on that day {100 * g['short_stopped(X)'].fillna(False).astype(bool).mean():.1f}% vs universe base {100 * base_x.mean():.1f}%; "
                   f"short headroom p50 {g['short_headroom'].median():.3f} (universe p50 {_cells(head, universe_mask).median():.3f}); "
                   f"sbl_next_limit p50 {g['sbl_next_limit'].median():,.0f} shares")
    return "\n\n".join(out)


# ── main ─────────────────────────────────────────────────────────────────

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="autoresearch/tw_stock_tristate/reports/d003_margin.md")
    ap.add_argument("--start", default="2019-01-01")
    args = ap.parse_args()

    eng = get_engine()
    db = load_db(eng, args.start)
    p, ex = load_panels()
    universe = ex["v_day"].columns
    idx = ex["v_day"].index
    universe_mask = ex["v_day"].notna()
    pool = pool_mask(p, ex, "aprime", fixes=LEGACY_POOL).reindex(index=idx, columns=universe).fillna(False)

    mg = db["margin"]
    P = {"v_day": ex["v_day"]}
    for c in NUM:
        P[c] = to_panel(mg, c, idx, universe)
    mg["note_X"] = mg["note"].fillna("").str.contains("X").astype(float)
    mg["sbl_note_X"] = mg["sbl_note"].fillna("").str.contains("X").astype(float)
    P["note_X"] = to_panel(mg, "note_X", idx, universe)
    P["sbl_note_X"] = to_panel(mg, "sbl_note_X", idx, universe)
    P["dt_shares"] = to_panel(db["dtlist"], "dt_shares", idx, universe)
    markets = mg.groupby("sym")["market"].first()
    days = pd.DatetimeIndex(sorted(mg["date"].unique()))

    parts = [
        f"# D003 — Phase 0 D3 margin / short / SBL verification (generated {date.today()})\n",
        "> Source: NetGetStocks `margin.daily` + `margin.market_daily` (`stock_crawler/twse_margin.py`, `backfill_margin.py`); "
        "universe = exec-cache columns (1min names); aprime = `pool_mask(p, ex, 'aprime')`; all share quantities in shares; "
        f"exec cache {idx.min().date()}..{idx.max().date()}; margin days {days.min().date()}..{days.max().date()} "
        f"({len(idx[idx.isin(days)])} of {len(idx)} exec days).\n",
        "## 1. Inventory\n\n" + sec_inventory(db),
        "## 2. Coverage of (t, sym) cells\n\n" + sec_coverage(P, universe_mask, pool, markets),
        "## 3. Ratios\n\n" + sec_ratios(P, universe_mask, pool),
        "## 4. Continuity\n\n" + sec_continuity(P, universe_mask),
        "## 5. Market-level check\n\n" + sec_market(P, db, universe_mask, markets),
        "## 6. Cross-checks\n\n" + sec_crosschecks(P, db, universe_mask),
    ]
    body = "\n\n".join(parts) + "\n"
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        f.write(body)
    print(body)
    return 0


if __name__ == "__main__":
    sys.exit(main())
