"""Intraday census -- what the day-trading playbook is actually worth on TW daily.

This is a MEASUREMENT, not a strategy. The campaign's carrier holds 20 sessions
and earns everything on the overnight leg (G0 §5.1: mom20 top-10 at H=20 sums
+906 bps overnight against -538 intraday). The common day-trading advice -- high
liquidity, high volatility, hot themes, gap-ups, first-30-minute volume
breakouts -- points at the same basket but keeps only the session leg. So the
question is narrow and answerable: **what does the session leg pay, gross, on
exactly those names, and does it clear a day-trade round trip?**

Pre-registered kill criterion (set before this ran):

    the gross session leg's four-fold median must exceed +43.5 bps per session
    -- the TW same-day round trip at full brokerage (transaction tax halved to
    15 bps on the sell leg + 14.25 bps brokerage each way). Discount tiers
    32.1 / 23.0 bps and the slippage scales are reported alongside.

Legs, all causally separated (the signal is complete before the buy window opens):

    A  gap        signal at 09:00 (open vs previous close)   buy vw30, sell vwpc
    C  prev-day   signal at close(t-1) (mom20 etc.)          buy vw30, sell vwpc
    B  morning    signal at 09:30 (first-30min volume / return / rank)
                  buy pmid_a (09:30-13:00 mean), sell vwpc

`vw30` = 09:01-09:30 VWAP, `vwpc` = 13:00-13:25 VWAP, both adjusted. Leg A/C is
`g0_census.conventions`' convention W. `pmid_a` is an unweighted mean of 1min
closes over 09:30-13:00 -- a TWAP proxy for "in the market during that window",
NOT an executable single fill; leg B is therefore a census reading only.

**Two adjusted price tracks, never divide across them.** The exec cache's
adjusted columns (`vw30`/`vwpc`/`pmid_a`/`*_a`) were back-adjusted from a daily
panel anchored at 2018-12-01, while `Panels.adj_close` here is anchored at the
loader's own start date. The two therefore differ by a per-symbol constant
(measured: ratio median 1.017, p90 1.044, 749 of 1189 symbols outside +-1%).
Ratios inside one track are correct in both; a ratio that mixes them carries
that constant. So the morning move is `vw30(t) / vwpc(t-1)` (exec track) and the
gap is `adj_open(t) / adj_close(t-1)` (daily track) -- never `vw30 / adj_close`.

Slippage: 0.5 x rs30 on the morning leg, 0.5 x rspc on the pm leg (same
convention as g1_rules). Costs are day-trade tiers, not the 58.5 bps swing tier.

    uv run python -m tools.tw_strong_move.g3_intraday_census \
        --out autoresearch/tw_stock_strong_move/reports/g3_intraday_census.tsv
"""
from __future__ import annotations

import argparse
import os
import time

import numpy as np
import pandas as pd

from tools.tw_strong_move.common import PROJECT_ROOT, signals
from tools.tw_xsec.common import (LEGACY_POOL, HYGIENE_FIXES, LIQ_WINDOW, MIN_LIQ_TWD, MIN_PRICE, Panels,
                                  bar_complete_mask, get_engine, load_daily_panels,
                                  px_last_aligned)
from tools.tw_xsec.folds import dev_index, folds

ANN = 245
PURGE = 41
MIN_NAMES = 20
LIMIT_UP = 0.095

# TW same-day round trip: transaction tax HALVED to 15 bps (sell leg) + 14.25 bps
# brokerage each way, at three brokerage discount tiers.
DAY_COSTS = {"no_discount": 15.0 + 14.25 * 2, "disc_60pct": 15.0 + 14.25 * 2 * 0.60,
             "disc_28pct": 15.0 + 14.25 * 2 * 0.28}
PRIMARY_DAY_COST = DAY_COSTS["no_discount"]          # 43.5 bps -- the kill line
KS = (10, 50)
CACHE = os.path.join(PROJECT_ROOT, "Datas", "tw_strong_move_intraday.pkl")
EXEC_KEYS = ("vw30", "vwpc", "pmid_a", "rs30", "rspc", "v30", "v_day",
             "p1300", "hi1300", "p15", "ppc", "vpc", "vw15")


def load(exec_pkl: str, cache: str | None = CACHE) -> tuple[Panels, dict]:
    if cache and os.path.exists(cache):
        return pd.read_pickle(cache)
    from tools.tw_xsec.build_exec import to_panels
    from tools.tw_xsec.g0_census import align
    p = load_daily_panels("2015-01-01", engine=get_engine())
    p, ex = align(p, to_panels(pd.read_pickle(exec_pkl)))
    ex = {k: ex[k] for k in EXEC_KEYS}
    if cache:
        pd.to_pickle((p, ex), cache)
    return p, ex


def am_pool(p: Panels, ex: dict, fixes: tuple[str, ...] | list[str] | None = None) -> pd.DataFrame:
    """Universe decidable in the morning: hygiene floor + 1min completeness +
    not already pinned at the ceiling by 09:30. No 13:00 information is used
    (unlike `pool_mask('aprime')`, whose limit filter reads the 13:00 snapshot,
    which is after the morning buy window).

    `fixes` = subset of `HYGIENE_FIXES` re-sourced onto `ex['px_last']` as in
    `pool_mask`; None (default, HH-947) = both. `LEGACY_POOL` = the G3 readings.
    No raw_return term, unlike `Panels.hygiene_mask` (TWD-DAT-005 s1_census)."""
    fixes = HYGIENE_FIXES if fixes is None else tuple(fixes)
    bad = set(fixes) - set(HYGIENE_FIXES)
    if bad:
        raise ValueError(f"unknown am_pool fixes {sorted(bad)}; allowed {HYGIENE_FIXES}")
    px = px_last_aligned(p, ex) if fixes else None
    turn = p.volume * px if "turnover_raw" in fixes else p.turnover
    floor = px.shift(1) if "floor_raw_prev" in fixes else p.raw_close
    liq = turn.rolling(LIQ_WINDOW).median()
    hyg = (p.volume.gt(0) & floor.ge(MIN_PRICE) & liq.ge(MIN_LIQ_TWD))
    up30 = am_move(ex)                       # exec track on both sides
    return (hyg & ex["vw30"].notna() & ex["vwpc"].notna() & ex["pmid_a"].notna()
            & bar_complete_mask(ex) & up30.lt(LIMIT_UP))


def am_move(ex: dict) -> pd.DataFrame:
    """Overnight + first 30 minutes, entirely inside the exec price track:
    pm VWAP(t-1) -> 09:01-09:30 VWAP(t). Known at 09:30."""
    return ex["vw30"] / ex["vwpc"].shift(1) - 1.0


def legs(p: Panels, ex: dict) -> dict[str, pd.DataFrame]:
    """Same-day round trips, gross."""
    return {"am": ex["vwpc"] / ex["vw30"] - 1.0,          # convention W
            "mid": ex["vwpc"] / ex["pmid_a"] - 1.0}


def slip(ex: dict, leg: str) -> pd.DataFrame:
    """0.5 x window dispersion per leg, same convention as g1_rules. For the mid
    leg `rs30` stands in for the 09:30-13:00 dispersion, which the cache does not
    carry -- a proxy, flagged in the report."""
    return 0.5 * ex["rs30"] + 0.5 * ex["rspc"]


def rules(p: Panels, ex: dict, ok: pd.DataFrame) -> dict[str, tuple[pd.DataFrame, str, str]]:
    """name -> (signal, leg, information time). Higher signal = more attractive."""
    c1 = p.adj_close.shift(1)
    sg = signals(p, ex, same_track=False)
    v30m = ex["v30"].rolling(20).median().shift(1)
    amv = am_move(ex)
    return {
        # A: known 09:00, buys the 09:01-09:30 window
        "gap": (p.adj_open / c1 - 1.0, "am", "09:00"),
        # C: known close(t-1), buys the 09:01-09:30 window
        "mom20_prev": (sg["mom20"], "am", "close(t-1)"),
        "volsurge_prev": (sg["volsurge"], "am", "close(t-1)"),
        # B: known 09:30, buys the 09:30-13:00 window
        "am_move": (amv, "mid", "09:30"),
        "am_volsurge": (ex["v30"] / v30m, "mid", "09:30"),
        "am_move_x_vol": (amv.where(ok).rank(axis=1, pct=True)
                          + (ex["v30"] / v30m).where(ok).rank(axis=1, pct=True), "mid", "09:30"),
    }


def bucket_table(sig: pd.DataFrame, leg: pd.DataFrame, ok: pd.DataFrame,
                 days: pd.DatetimeIndex, nb: int = 5) -> pd.DataFrame:
    """Gross session-leg stats by cross-sectional quintile of the signal."""
    s = sig.where(ok).loc[days]
    r = leg.where(ok).loc[days]
    q = s.rank(axis=1, pct=True)
    out = []
    for i in range(nb):
        m = q.gt(i / nb) & q.le((i + 1) / nb)
        x = r.where(m).stack()
        out.append(dict(bucket=f"Q{i+1}", n=int(len(x)), mean_bps=float(x.mean() * 1e4),
                        median_bps=float(x.median() * 1e4), pos=float((x > 0).mean())))
    return pd.DataFrame(out)


def topk_daily(sig: pd.DataFrame, leg: pd.DataFrame, slp: pd.DataFrame,
               ok: pd.DataFrame, days: pd.DatetimeIndex, k: int,
               cost_bps: float, use_slip: bool) -> pd.Series:
    m = sig.where(ok).rank(axis=1, ascending=False, method="first").le(k)
    g = leg.where(m).loc[days]
    c = cost_bps / 1e4 + (slp.where(m).loc[days] if use_slip else 0.0)
    return (g - c).mean(axis=1)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exec", default=os.path.join(PROJECT_ROOT, "Datas", "tw_xsec_exec.pkl"))
    ap.add_argument("--cache", default=CACHE)
    ap.add_argument("--out", default="autoresearch/tw_stock_strong_move/reports/g3_intraday_census.tsv")
    ap.add_argument("--draws", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    t0 = time.time()

    p, ex = load(a.exec, a.cache)
    ok = am_pool(p, ex, fixes=LEGACY_POOL)
    L = legs(p, ex)
    dev = dev_index(p.adj_close.index)
    F = folds(len(dev), PURGE)
    fold_days = [dev[f.test] for f in F]
    day_ok = ok.sum(axis=1).ge(MIN_NAMES)
    dev_days = dev[day_ok.reindex(dev).fillna(False).to_numpy()]
    R = rules(p, ex, ok)
    print(f"loaded {time.time()-t0:.0f}s | DEV {len(dev)} d ({dev_days[0].date()}..{dev_days[-1].date()}), "
          f"{len(dev_days)} scoreable | pool median {int(ok.loc[dev_days].sum(axis=1).median())} names/day")
    print(f"day-trade round trip {PRIMARY_DAY_COST:.1f} bps (tiers "
          + " / ".join(f"{v:.1f}" for v in DAY_COSTS.values()) + "); slippage scales: "
          f"rs30 median {float(ex['rs30'].stack().median())*1e4:.1f} bps, "
          f"rspc median {float(ex['rspc'].stack().median())*1e4:.1f} bps")

    rows = []
    # ── 1. unconditional: what does the session leg pay at all? ───────────
    print("\n=== 1. unconditional session leg (whole pool, gross bps) ===")
    for nm, leg in L.items():
        x = leg.where(ok).loc[dev_days].stack()
        per_day = leg.where(ok).loc[dev_days].mean(axis=1)
        fold_med = np.array([per_day.reindex(d).mean() * 1e4 for d in fold_days])
        print(f"  {nm:4s}: mean {x.mean()*1e4:+7.1f} median {x.median()*1e4:+7.1f} "
              f"%>0 {float((x > 0).mean()):.3f} n {len(x):,} | per-fold day-mean "
              f"{np.array2string(fold_med, precision=1, floatmode='fixed')}")
        rows.append(dict(section="unconditional", rule="pool_all", leg=nm, bucket="all",
                         n=int(len(x)), mean_bps=float(x.mean() * 1e4),
                         median_bps=float(x.median() * 1e4), pos=float((x > 0).mean()),
                         fold_med_bps=float(np.median(fold_med))))

    # ── 2. the day-trading playbook, bucketed ─────────────────────────────
    print("\n=== 2. session leg by rule quintile (gross bps; Q5 = the rule's own pick) ===")
    for nm, (sig, legn, known) in R.items():
        t = bucket_table(sig, L[legn], ok, dev_days)
        print(f"  {nm:14s} [{known:>11s} -> buy {'0901-0930' if legn == 'am' else '0930-1300'}] "
              + " | ".join(f"{r.bucket} {r.mean_bps:+6.0f}/{r.median_bps:+6.0f}" for r in t.itertuples()))
        for r in t.itertuples():
            rows.append(dict(section="quintile", rule=nm, leg=legn, known_at=known,
                             bucket=r.bucket, n=r.n, mean_bps=r.mean_bps,
                             median_bps=r.median_bps, pos=r.pos))

    # ── 3. the kill criterion: top-k basket, gross and net ────────────────
    print(f"\n=== 3. top-k basket per session (kill line: gross four-fold median > "
          f"+{PRIMARY_DAY_COST:.1f} bps) ===")
    for nm, (sig, legn, known) in R.items():
        for k in KS:
            gross = topk_daily(sig, L[legn], slip(ex, legn), ok, dev_days, k, 0.0, False)
            gf = np.array([gross.reindex(d).mean() * 1e4 for d in fold_days])
            net = {lab: topk_daily(sig, L[legn], slip(ex, legn), ok, dev_days, k, c, True)
                   for lab, c in DAY_COSTS.items()}
            nf = {lab: np.array([v.reindex(d).mean() * 1e4 for d in fold_days])
                  for lab, v in net.items()}
            primary = nf["no_discount"]
            # the mirror question: the session drift is negative, so what does the
            # SHORT side of the same basket earn? Same cost, same slippage scale;
            # borrow, eligibility, the uptick rule and 處置股 are NOT modelled.
            slp_paid = float(np.median(primary)) - float(np.median(gf)) + PRIMARY_DAY_COST
            short_net = -float(np.median(gf)) - PRIMARY_DAY_COST - (-slp_paid)
            short_net = -float(np.median(gf)) - (float(np.median(gf)) - float(np.median(primary)))
            short_noslip = -float(np.median(gf)) - PRIMARY_DAY_COST
            kill = float(np.median(gf)) > PRIMARY_DAY_COST
            rows.append(dict(section="topk", rule=nm, leg=legn, known_at=known, k=k,
                             gross_fold_med_bps=float(np.median(gf)),
                             gross_fold_min_bps=float(gf.min()),
                             net58_fold_med_bps=float(np.median(primary)),
                             net_ann_pct=float(np.median(primary)) / 1e4 * ANN * 100,
                             net47_fold_med_bps=float(np.median(nf["disc_60pct"])),
                             net38_fold_med_bps=float(np.median(nf["disc_28pct"])),
                             pos_days=float((net["no_discount"].reindex(dev_days) > 0).mean()),
                             short_net58_bps=short_net, short_noslip58_bps=short_noslip,
                             short_net_ann_pct=short_net / 1e4 * ANN * 100,
                             clears_kill_line=kill))
            print(f"  {nm:14s} k={k:3d}: gross folds "
                  f"{np.array2string(gf, precision=1, floatmode='fixed')} med "
                  f"{np.median(gf):+7.1f} | net@43.5 med {np.median(primary):+7.1f} bps "
                  f"= {np.median(primary)/1e4*ANN*100:+7.1f}%/yr | net@23.0 med "
                  f"{np.median(nf['disc_28pct']):+7.1f} | %days>0 "
                  f"{float((net['no_discount'].reindex(dev_days) > 0).mean()):.2f} | "
                  f"{'CLEARS' if kill else 'below'} kill line")
            print(f"                   short side: net@43.5+slip {short_net:+7.1f} bps "
                  f"= {short_net/1e4*ANN*100:+7.1f}%/yr | at ZERO slippage {short_noslip:+7.1f} bps "
                  f"= {short_noslip/1e4*ANN*100:+7.1f}%/yr")

    # ── 4. random-k null: is the spread selection luck? ───────────────────
    print("\n=== 4. random-k null (same pool, same accounting) ===")
    for legn in ("am", "mid"):
        r = L[legn].where(ok).loc[dev_days].to_numpy()
        okn = ok.loc[dev_days].to_numpy()
        draws = np.empty((a.draws, len(dev_days)))
        for i in range(a.draws):
            u = rng.random(okn.shape)
            u[~okn] = -1.0
            kth = -np.sort(-u, axis=1)[:, 9:10]
            draws[i] = np.nanmean(np.where(u >= kth, r, np.nan), axis=1)
        gf = np.array([np.percentile(np.nanmean(draws[:, dev_days.isin(d)], axis=1), 95) * 1e4
                       for d in fold_days])
        print(f"  {legn:4s} random-10 gross p95 per fold "
              f"{np.array2string(gf, precision=1, floatmode='fixed')} med {np.median(gf):+.1f} bps")
        rows.append(dict(section="null", rule="random_k10", leg=legn,
                         gross_fold_med_bps=float(np.median(gf))))

    # ── 5. per-year, on the two headline cells ────────────────────────────
    print("\n=== 5. per-year gross session leg (top-10) ===")
    years = sorted({d.year for d in dev_days})
    for nm in ("am_move", "mom20_prev"):
        sig, legn, _ = R[nm]
        g = topk_daily(sig, L[legn], slip(ex, legn), ok, dev_days, 10, 0.0, False)
        print(f"  {nm:14s} " + " ".join(
            f"{y}:{g.reindex(dev_days[dev_days.year == y]).mean()*1e4:+.0f}" for y in years))
        for y in years:
            rows.append(dict(section="per_year", rule=nm, leg=legn, bucket=str(y),
                             gross_fold_med_bps=float(g.reindex(dev_days[dev_days.year == y]).mean() * 1e4)))

    df = pd.DataFrame(rows)
    df.to_csv(a.out, sep="\t", index=False, float_format="%.4f")
    tk = df[df.section == "topk"]
    print(f"\n=== VERDICT: {int(tk.clears_kill_line.sum())} / {len(tk)} cells clear the "
          f"+{PRIMARY_DAY_COST:.1f} bps gross kill line ===")
    best = tk.loc[tk.gross_fold_med_bps.idxmax()]
    print(f"  best cell: {best.rule} k={int(best.k)} gross fold-median {best.gross_fold_med_bps:+.1f} bps "
          f"-> net@43.5 {best.net58_fold_med_bps:+.1f} bps = {best.net_ann_pct:+.1f}%/yr")
    print(f"\nwrote {a.out} ({len(df)} rows) in {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
