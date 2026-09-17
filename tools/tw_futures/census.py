"""W1 -- single-stock futures coverage / liquidity census (design.md §3, frozen 2026-09-17).

Pure data work: no backtest, no return claim. Answers "do the high-drift names
(worst three deciles of the long intraday leg) have a listed stock-futures
contract with >= 100 lots/day?" year by year, plus spread / basis proxies and
contract facts.

Inputs
  Datas/tw_tristate_panels.pkl   vwap_c01 / vwap_c10 / px_last / v_day   (1min track)
  Datas/tw_tristate_pools.pkl    hygiene(t, s)
  NetGetStocks futures.daily / futures.stock_contracts / futures.margin_snapshot

Frozen definitions (design §3.2)
  L(t,s)   = vwap_c10 / vwap_c01 - 1                    intraday leg, same day same track
  D_y(s)   = mean_t L(t,s) over hygiene days in year y, names with >= 60 pool days
  W3_y     = names in deciles D1..D3 of D_y (most negative)   [in-sample, coverage only]
  W3_y^lag = W3_{y-1}
  has_contract(t,u): any single-month regular-session row for a code mapping to u
  fv(t,u)  = sum volume over those rows (lots);  liq(t,u) = fv >= 100
  liq_y(u) = mean_{t in y, has_contract} fv(t,u) >= 100
  N(t)     = |hygiene(t) & W3_y & has_contract(t) & liq(t)|
  kill     : any year with mean_t N(t) < 20 -> stock-futures path closed

    uv run --no-sync python -m tools.tw_futures.census \
        --out autoresearch/tw_stock_microstructure/reports/w001_census_tables.md
"""
from __future__ import annotations

import argparse
import os
import time

import numpy as np
import pandas as pd
from sqlalchemy import text

from tools.tw_tristate.common import CLOSE_PKL, CP_PANELS, POOLS_PKL, md
from tools.tw_xsec.common import get_engine

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
REPORTS = os.path.join(PROJECT_ROOT, "autoresearch", "tw_stock_microstructure", "reports")
END = "2026-08-06"
YEARS = list(range(2019, 2027))
MIN_POOL_DAYS = 60
LIQ_LOTS = 100
LIQ_TIERS = (100, 500, 1000)
KILL_N = 20
DECILES = 10
WORST = (1, 2, 3)


# ── loading ──────────────────────────────────────────────────────────────
def load_futures(engine, end: str = END) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    fut = pd.read_sql(text("""
        SELECT d.date, d.code, d.contract_month, d.open, d.high, d.low, d.close, d.volume, d.settle, d.oi,
               d.best_bid, d.best_ask, c.underlying, c.unit, c.listing
        FROM futures.daily d JOIN futures.stock_contracts c ON c.code = d.code
        WHERE d.session = 'regular' AND d.contract_month NOT LIKE '%%/%%' AND d.date <= :e
    """), engine, params={"e": end})
    fut["date"] = pd.to_datetime(fut["date"])
    contracts = pd.read_sql(text("SELECT * FROM futures.stock_contracts ORDER BY code"), engine)
    margin = pd.read_sql(text("SELECT * FROM futures.margin_snapshot WHERE snapshot_date = "
                              "(SELECT max(snapshot_date) FROM futures.margin_snapshot)"), engine)
    return fut, contracts, margin


def contract_calendar(engine) -> pd.DataFrame:
    """Per-code first / last regular-session day in futures.daily (all products)."""
    return pd.read_sql(text("""
        SELECT code, min(date) AS first_seen, max(date) AS last_seen, count(DISTINCT date) AS n_days
        FROM futures.daily WHERE session = 'regular' AND contract_month NOT LIKE '%%/%%' GROUP BY code
    """), engine)


# ── name-layer drift deciles ─────────────────────────────────────────────
def intraday_leg(cp: dict) -> pd.DataFrame:
    return cp["vwap_c10"] / cp["vwap_c01"] - 1.0


def yearly_deciles(L: pd.DataFrame, hyg: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(year x sym) decile 1..10 of D_y (NaN when < MIN_POOL_DAYS pool days) and D_y itself."""
    Lp = L.where(hyg)
    dec, drift = {}, {}
    for y in YEARS:
        sub = Lp[(Lp.index.year == y) & (Lp.index <= END)]
        n = sub.notna().sum()
        d = sub.mean().where(n >= MIN_POOL_DAYS)
        drift[y] = d
        ok = d.dropna()
        r = pd.qcut(ok.rank(method="first"), DECILES, labels=False) + 1
        dec[y] = r.reindex(d.index)
    return pd.DataFrame(dec).T, pd.DataFrame(drift).T


# ── futures panels ───────────────────────────────────────────────────────
def futures_panels(fut: pd.DataFrame, idx: pd.DatetimeIndex, cols: pd.Index) -> dict[str, pd.DataFrame]:
    """(date x underlying) fv (lots, all single-month contracts), near-month proxies."""
    f = fut[fut["underlying"].isin(cols)].copy()
    fv = (f.groupby(["date", "underlying"])["volume"].sum().unstack()
          .reindex(index=idx, columns=cols))
    has = (f.groupby(["date", "underlying"]).size().unstack().reindex(index=idx, columns=cols).notna())
    # near-month: smallest month with volume > 0 (per underlying: prefer the standard-size code
    # = larger unit; fall back to any)
    traded = f[f["volume"] > 0].sort_values(["date", "underlying", "unit", "contract_month"],
                                            ascending=[True, True, False, True])
    near = traded.drop_duplicates(["date", "underlying"], keep="first").set_index(["date", "underlying"])
    pv = lambda c: near[c].unstack().reindex(index=idx, columns=cols)  # noqa: E731
    quoted = ((pv("best_ask") - pv("best_bid")) / pv("settle")).where(pv("best_ask") >= pv("best_bid"))
    rng = (pv("high") - pv("low")) / pv("settle")
    settle = pv("settle")
    month = pv("contract_month")
    unit = pv("unit")
    return {"fv": fv, "has": has, "quoted": quoted, "range": rng, "settle": settle, "month": month,
            "unit": unit, "near_vol": pv("volume")}


def days_to_expiry(month: pd.DataFrame, idx: pd.DatetimeIndex) -> pd.DataFrame:
    """Trading days from t to the third Wednesday of contract_month (calendar of idx)."""
    ym = month.stack().dropna().astype(str).str[:6].unique()
    third_wed = {}
    for s in ym:
        y, m = int(s[:4]), int(s[4:6])
        d = pd.Timestamp(y, m, 1)
        wd = (2 - d.weekday()) % 7
        third_wed[s] = d + pd.Timedelta(days=wd + 14)
    exp_pos = {s: int(idx.searchsorted(t)) for s, t in third_wed.items()}
    st = month.stack().dropna().astype(str).str[:6]
    ipos = pd.Series(np.arange(len(idx)), index=idx).reindex(st.index.get_level_values(0)).to_numpy()
    d = st.map(exp_pos).to_numpy() - ipos
    return pd.Series(d, index=st.index).unstack().reindex(index=idx, columns=month.columns)


# ── tables ───────────────────────────────────────────────────────────────
def year_slice(x: pd.DataFrame, y: int) -> pd.DataFrame:
    return x[(x.index.year == y) & (x.index <= END)]


def table_a(fut: pd.DataFrame, listing: pd.Series, universe: pd.Index) -> pd.DataFrame:
    """All underlyings in futures.daily (not only the 1,189-name universe); `in_univ` = subset."""
    f = fut[fut["date"] <= END]
    fv = f.groupby(["date", "underlying"])["volume"].sum().unstack()
    rows = []
    for y in YEARS:
        sub = fv[fv.index.year == y]
        names = sub.notna().any()
        avg = sub.mean()
        r = {"year": y, "days": int(sub.notna().any(axis=1).sum()), "has_contract": int(names.sum()),
             "in_univ": int(names[names.index.isin(universe)].sum())}
        for tier in LIQ_TIERS:
            r[f"liq>={tier}"] = int((avg >= tier).sum())
        r[f"in_univ_liq>={LIQ_LOTS}"] = int((avg >= LIQ_LOTS)[avg.index.isin(universe)].sum())
        for grp in ("TW_STOCK", "TWO_STOCK", "ETF"):
            sel = listing.str.contains("ETF") if grp == "ETF" else listing.eq(grp)
            sel = sel.reindex(names.index).fillna(False)
            r[f"{grp}_has"] = int((names & sel).sum())
            r[f"{grp}_liq>={LIQ_LOTS}"] = int(((avg >= LIQ_LOTS) & sel).sum())
        rows.append(r)
    return pd.DataFrame(rows)


def table_b(fp: dict, dec: pd.DataFrame, hyg: pd.DataFrame, lag: bool = False) -> tuple[pd.DataFrame, pd.Series]:
    rows, daily = [], {}
    for y in YEARS:
        yy = y - 1 if lag else y
        if yy not in dec.index:
            rows.append({"year": y, "W3": np.nan})
            continue
        w3 = dec.loc[yy].isin(WORST)
        w3 = w3[w3].index
        has, fv = year_slice(fp["has"], y), year_slice(fp["fv"], y)
        hy = year_slice(hyg, y)
        avg = fv.where(has).mean()
        has_y = has.any()
        liq_y = avg >= LIQ_LOTS
        N = (hy & has & (fv >= LIQ_LOTS)).reindex(columns=w3).sum(axis=1)
        N = N[hy.any(axis=1)]
        daily[y] = N
        rows.append({"year": y, "W3": len(w3), "W3&contract": int(has_y.reindex(w3).fillna(False).sum()),
                     f"W3&liq_y>={LIQ_LOTS}": int(liq_y.reindex(w3).fillna(False).sum()),
                     "N/day mean": round(float(N.mean()), 1), "N/day p10": float(N.quantile(0.1)),
                     "N/day p50": float(N.median()), "N/day p90": float(N.quantile(0.9)),
                     "hyg/day": round(float(hy.sum(axis=1)[hy.any(axis=1)].mean()), 1),
                     f"kill(<{KILL_N})": "YES" if N.mean() < KILL_N else "no"})
    return pd.DataFrame(rows), pd.concat(daily) if daily else pd.Series(dtype=float)


def table_decile_coverage(fp: dict, dec: pd.DataFrame, drift: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for y in YEARS:
        if y not in dec.index:
            continue
        has, fv = year_slice(fp["has"], y), year_slice(fp["fv"], y)
        has_y, avg = has.any(), fv.where(has).mean()
        for d in range(1, DECILES + 1):
            names = dec.loc[y][dec.loc[y] == d].index
            rows.append({"year": y, "decile": d, "n": len(names),
                         "drift_bps": round(float(drift.loc[y].reindex(names).mean() * 1e4), 1),
                         "has_contract_%": round(100 * float(has_y.reindex(names).fillna(False).mean()), 1),
                         f"liq>={LIQ_LOTS}_%": round(100 * float((avg.reindex(names) >= LIQ_LOTS).mean()), 1),
                         "fv_p50": round(float(avg.reindex(names).median()), 0)})
    return pd.DataFrame(rows)


def q3(s: pd.Series, scale: float = 1.0, nd: int = 1) -> dict:
    s = s.dropna() * scale
    return {"p25": round(float(s.quantile(0.25)), nd), "p50": round(float(s.median()), nd),
            "p75": round(float(s.quantile(0.75)), nd), "n": int(len(s))}


def table_c(fp: dict, dec: pd.DataFrame, cp: dict, dte: pd.DataFrame) -> dict[str, pd.DataFrame]:
    rows_spread, rows_basis, rows_ratio = [], [], []
    px_last = cp["px_last"].reindex(index=fp["fv"].index, columns=fp["fv"].columns)
    basis = fp["settle"] / px_last - 1.0
    ratio = fp["fv"] * fp["unit"] / (cp["v_day"].reindex_like(fp["fv"]) * 1000.0)   # lots*shares / shares
    for y in YEARS:
        has, fv = year_slice(fp["has"], y), year_slice(fp["fv"], y)
        avg = fv.where(has).mean()
        liq_names = avg[avg >= LIQ_LOTS].index
        w3 = dec.loc[y][dec.loc[y].isin(WORST)].index if y in dec.index else pd.Index([])
        w3liq = w3.intersection(liq_names)
        for tag, names in (("all_contract", avg.dropna().index), (f"liq>={LIQ_LOTS}", liq_names), ("W3&liq", w3liq)):
            qd = year_slice(fp["quoted"], y).reindex(columns=names).stack()
            rg = year_slice(fp["range"], y).reindex(columns=names).stack()
            rows_spread.append({"year": y, "set": tag, "names": len(names),
                                **{f"quoted_{k}": v for k, v in q3(qd, 1e4).items()},
                                **{f"range%_{k}": v for k, v in q3(rg, 1e2, 2).items()}})
            b = year_slice(basis, y).reindex(columns=names)
            d = year_slice(dte, y).reindex(columns=names)
            bs = b.stack()
            r = {"year": y, "set": tag, "p10": round(float(bs.quantile(0.1) * 1e4), 1),
                 "p50": round(float(bs.median() * 1e4), 1), "p90": round(float(bs.quantile(0.9) * 1e4), 1),
                 "n": int(len(bs))}
            for lo, hi, lab in ((0, 5, "dte<=5"), (6, 15, "dte6-15"), (16, 999, "dte>15")):
                m = (d >= lo) & (d <= hi)
                r[f"{lab}_p50"] = round(float(b.where(m).stack().median() * 1e4), 1)
            rows_basis.append(r)
            rt = year_slice(ratio, y).reindex(columns=names).stack()
            rows_ratio.append({"year": y, "set": tag, **q3(rt, 100.0, 1)})
    return {"spread": pd.DataFrame(rows_spread), "basis": pd.DataFrame(rows_basis),
            "vol_ratio_pct": pd.DataFrame(rows_ratio)}


def basis_by_month(fp: dict, cp: dict) -> pd.DataFrame:
    px_last = cp["px_last"].reindex(index=fp["fv"].index, columns=fp["fv"].columns)
    b = (fp["settle"] / px_last - 1.0)
    b = b[b.index <= END]
    s = b.stack()
    g = s.groupby(s.index.get_level_values(0).month)
    return pd.DataFrame({"month": g.median().index, "p50_bps": (g.median() * 1e4).round(1).values,
                         "p10_bps": (g.quantile(0.1) * 1e4).round(1).values,
                         "p90_bps": (g.quantile(0.9) * 1e4).round(1).values, "n": g.size().values})


# ── main ─────────────────────────────────────────────────────────────────
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=os.path.join(REPORTS, "w001_census_tables.md"))
    ap.add_argument("--tsv", default=os.path.join(REPORTS, "w001_census.tsv"))
    a = ap.parse_args()
    t0 = time.time()
    engine = get_engine()
    fut, contracts, margin = load_futures(engine)
    cal = contract_calendar(engine)
    print(f"futures rows {len(fut):,} | contracts {len(contracts)} | margin {len(margin)} | {time.time()-t0:.0f}s", flush=True)

    P = pd.read_pickle(POOLS_PKL)
    idx, cols = P["idx"], P["cols"]
    idx = idx[idx <= END]
    hyg = P["hygiene"].reindex(index=idx, columns=cols).fillna(False).astype(bool)
    cp = pd.read_pickle(CP_PANELS)
    cp = {k: cp[k].reindex(index=idx, columns=cols) for k in ("vwap_c01", "vwap_c10", "px_last", "v_day")}
    L = intraday_leg(cp)
    dec, drift = yearly_deciles(L, hyg)
    fp = futures_panels(fut, idx, cols)
    dte = days_to_expiry(fp["month"], idx)
    listing = contracts.drop_duplicates("underlying").set_index("underlying")["listing"]
    print(f"panels ready {time.time()-t0:.0f}s | underlyings in universe {fp['has'].any().sum()}", flush=True)

    ta = table_a(fut, listing, cols)
    tb, N_daily = table_b(fp, dec, hyg)
    tb_lag, _ = table_b(fp, dec, hyg, lag=True)
    tdec = table_decile_coverage(fp, dec, drift)
    tc = table_c(fp, dec, cp, dte)
    tbm = basis_by_month(fp, cp)

    # contract facts
    units = contracts.groupby(["listing", "unit"]).size().reset_index(name="n")
    cal_u = cal.merge(contracts[["code", "underlying", "unit"]], on="code")
    by_year_new = (cal_u.assign(y=pd.to_datetime(cal_u.first_seen).dt.year).groupby("y")["underlying"].nunique())
    mg = margin.copy()
    mg_tier = mg.groupby("tier", dropna=False).agg(n=("code", "size"), init_pct=("init_pct", "first"),
                                                   maint_pct=("maint_pct", "first")).reset_index()
    # kill
    kill_years = [int(r["year"]) for _, r in tb.iterrows() if r.get(f"kill(<{KILL_N})") == "YES"]
    verdict = ("**KILL：個股期路徑關閉**（有年份 mean N(t) < 20：" + ", ".join(map(str, kill_years)) + "）"
               if kill_years else "**通過覆蓋率門檻**（每年 mean N(t) ≥ 20）；只代表可進入價差實測，不是任何報酬宣稱")

    lines = [f"# W001 census tables (auto-generated {pd.Timestamp.now():%Y-%m-%d %H:%M})", "",
             f"Universe {len(cols)} names × {len(idx)} days ({idx[0].date()}..{idx[-1].date()}, cut at {END}); "
             f"futures.daily single-month regular-session rows joined to stock_contracts: {len(fut):,}; "
             f"underlyings with any contract inside the universe: {int(fp['has'].any().sum())}. "
             f"Intraday leg L = vwap_c10/vwap_c01 − 1 on hygiene days; deciles per year over names with ≥ {MIN_POOL_DAYS} pool days; "
             f"W3 = deciles {WORST}. liq = ≥ {LIQ_LOTS} lots/day (all single-month contracts of the underlying, standard + small combined).", "",
             "## 0. Verdict (frozen kill §3.4)", "", verdict, "",
             "## (a) contracts and liquidity per year", "", md(ta), "",
             "## (b) W3 (worst three deciles, in-sample) ∩ contract ∩ liquidity", "",
             "### (b1) main definition W3_y", "", md(tb), "",
             "### (b2) decision-time definition W3_{y-1} (supplement, not in kill)", "", md(tb_lag), "",
             "### (b3) coverage by drift decile", "", md(tdec), "",
             "## (c) spread proxies, basis, volume ratio", "",
             "### (c1) quoted = (best_ask − best_bid)/settle at close [bps], range = (high − low)/settle [%] (near-month, volume>0)", "",
             md(tc["spread"]), "",
             "### (c2) basis = settle_near / px_last(1min track) − 1 [bps], by DTE (trading days to 3rd Wednesday)", "",
             md(tc["basis"]), "", "basis by calendar month (all contract names, all years):", "", md(tbm), "",
             "### (c3) futures volume × unit ÷ spot v_day×1000 [%]", "", md(tc["vol_ratio_pct"]), "",
             "## (d) contract facts from the DB", "",
             "units by listing (stock_contracts snapshot):", "", md(units), "",
             "underlyings first seen in futures.daily by year (2018 = already listed at backfill start):", "",
             md(by_year_new.reset_index().rename(columns={"y": "year", "underlying": "n_new_underlyings"})), "",
             f"margin snapshot {mg.snapshot_date.iloc[0] if len(mg) else ''} by tier:", "", md(mg_tier), ""]
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w") as f:
        f.write("\n".join(lines))
    tsv = tb.assign(definition="W3_y").pipe(lambda d: pd.concat([d, tb_lag.assign(definition="W3_{y-1}")]))
    tsv.to_csv(a.tsv, sep="\t", index=False)
    N_daily.rename("N").to_frame().to_csv(a.tsv.replace(".tsv", "_daily.tsv"), sep="\t")
    print("\n".join(lines[6:8] + lines[10:12] + [""] + lines[14:16] + [""] + lines[18:20]), flush=True)
    print(f"wrote {a.out} ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
