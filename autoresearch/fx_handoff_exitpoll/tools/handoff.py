"""Q1/Q2: session-handoff reversal across FX pairs (exploratory, FX1H-EVT-001).

drift  = log P(h) - log P(h-9h)       (9 hourly bars before handoff h)
corr   = log P(h+3h) - log P(h)       (gap=0) or log P(h+4h) - log P(h+1h) (gap=1: 3 bars h+1 -> h+4, skips the first hour)
depth  = deepest move against the drift inside [h, h+3h) from P(h), using bar High/Low.
         Computed once per day from sign(drift_adj) on the gap-0 window, so the p80/p90_depth_* columns of every
         variant/gap row in t0_cells.tsv are adj gap-0 depths (only the top-quantile day selection follows the row).
perm_q_bh = Benjamini-Hochberg q of perm_p within each (variant, gap) family of 30 pair x handoff cells.
P(T)   = Close of the bar that starts at T-1h (yfinance bars are labelled by start, UTC)
adj    = hourly returns minus their NY-local-hour mean (removes the 17:00 NY rollover quote artefact)
"""
import hashlib, json
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA, RUNS, T0 = ROOT / "data", ROOT / "runs", ROOT / "t0"   # runs/ = gitignored scratch
PAIRS = {"EURUSD": 0.5, "GBPUSD": 0.8, "JPY": 0.7, "ILS": 5.0, "KRW": 5.0, "MXN": 3.0}   # assumed one-side cost, bp
HANDOFFS = {  # name: (local hour, tz)
    "asia_open": (9, "Asia/Tokyo"),
    "tpe14_ils_eu": (14, "Asia/Taipei"),      # hub definition: Taipei 05-14 drift vs 14-17
    "europe_open": (8, "Europe/London"),
    "ny_open": (8, "America/New_York"),
    "us_equity_open": (9, "America/New_York"),  # bar 09:00-10:00 ET contains the 09:30 cash open
}
DRIFT_H, CORR_H = 9, 3
RNG = np.random.default_rng(20261029)
H = pd.Timedelta("1h")


def code_hash():
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:12]


def event_times():
    """Scheduled US releases (UTC): FOMC statement 14:00 ET, NFP 08:30 ET. Post-2024 NFP = first-Friday rule (approx.)."""
    ep = ROOT.parent / "event_news_probe"
    fomc = [l.strip() for l in (ep / "dates_fomc.txt").read_text().split() if l.strip()]
    fomc += ["2025-01-29", "2025-03-19", "2025-05-07", "2025-06-18", "2025-07-30", "2025-09-17", "2025-10-29",
             "2025-12-10", "2026-01-28", "2026-03-18", "2026-04-29", "2026-06-17", "2026-07-29", "2026-09-16", "2026-10-28"]
    nfp = [l.strip() for l in (ep / "dates_nfp_bls.txt").read_text().split() if l.strip()]
    for m in pd.period_range("2025-01", "2026-10", freq="M"):
        d = pd.Timestamp(m.start_time)
        nfp.append(str((d + pd.offsets.Week(weekday=4) if d.weekday() != 4 else d).date()))
    t = [pd.Timestamp(f"{d} 14:00", tz="America/New_York") for d in set(fomc)]
    t += [pd.Timestamp(f"{d} 08:30", tz="America/New_York") for d in set(nfp)]
    return pd.DatetimeIndex(sorted(t)).tz_convert("UTC")


def load(pair):
    df = pd.read_csv(DATA / f"{pair}_1h.csv.gz", index_col=0, parse_dates=True)
    df.index = pd.to_datetime(df.index, utc=True)
    lc = np.log(df.Close)
    r = lc.diff()
    r[df.index.to_series().diff() > 3 * H] = np.nan
    nyh = df.index.tz_convert("America/New_York").hour
    mu = r.groupby(nyh).mean()
    hod = pd.DataFrame({"ny_hour": mu.index, "mean_bp": mu.values * 1e4,
                        "t": (mu / (r.groupby(nyh).std() / np.sqrt(r.groupby(nyh).count()))).values})
    radj = r - mu.reindex(nyh).values
    grid = pd.date_range(df.index.min(), df.index.max(), freq="1h")
    g = pd.DataFrame({"r": r, "radj": radj, "lc": lc, "lo": np.log(df.Low), "hi": np.log(df.High)}).reindex(grid)
    return g, hod


def build_days(pair, g, ev):
    rows = []
    a = {k: g[k].to_numpy() for k in g}
    vol = pd.Series(a["r"]).rolling(480, min_periods=300).std().to_numpy()   # trailing ~20 trading days
    days = pd.date_range(g.index.min().date(), g.index.max().date(), freq="D")
    for name, (hr, tz) in HANDOFFS.items():
        for d in days:
            loc = pd.Timestamp(d.date()).tz_localize(tz) + pd.Timedelta(hours=hr)
            if loc.weekday() >= 5:
                continue
            h = loc.tz_convert("UTC")
            if h - DRIFT_H * H < g.index[0] or h + (CORR_H + 1) * H > g.index[-1]:
                continue
            p = g.index.get_loc(h)
            dw, cw = slice(p - DRIFT_H, p), slice(p, p + CORR_H)
            if np.isnan(a["lc"][p - 1]) or np.isnan(a["lc"][p + CORR_H - 1]):
                continue
            if np.isfinite(a["r"][dw]).sum() < DRIFT_H - 2 or np.isfinite(a["r"][cw]).sum() < CORR_H - 1:
                continue
            drift, drift_adj = np.nansum(a["r"][dw]), np.nansum(a["radj"][dw])
            corr0, corr0_adj = np.nansum(a["r"][cw]), np.nansum(a["radj"][cw])
            dl, dl_adj = np.nansum(a["r"][p - DRIFT_H - 1:p - 1]), np.nansum(a["radj"][p - DRIFT_H - 1:p - 1])
            corr1, corr1_adj = np.nansum(a["r"][p + 1:p + CORR_H + 1]), np.nansum(a["radj"][p + 1:p + CORR_H + 1])
            s = np.sign(drift_adj) or 1.0
            depth = (a["lc"][p - 1] - np.nanmin(a["lo"][cw])) if s > 0 else (np.nanmax(a["hi"][cw]) - a["lc"][p - 1])
            n_ev = ((ev >= h - DRIFT_H * H) & (ev < h + CORR_H * H)).sum()
            rows.append(dict(pair=pair, handoff=name, h_utc=h, drift=drift * 1e4, drift_adj=drift_adj * 1e4, dlag=dl * 1e4, dlag_adj=dl_adj * 1e4,
                             corr0=corr0 * 1e4, corr0_adj=corr0_adj * 1e4, corr1=corr1 * 1e4, corr1_adj=corr1_adj * 1e4,
                             depth=max(depth, 0) * 1e4, vol=vol[p - DRIFT_H] * 1e4, us_event=int(n_ev > 0)))
    return pd.DataFrame(rows)


def ctest(x, y, nperm=1000):
    m = np.isfinite(x) & np.isfinite(y)
    x, y = x[m], y[m]
    n = len(x)
    r = np.corrcoef(x, y)[0, 1]
    t = r * np.sqrt((n - 2) / (1 - r * r))
    perm = np.array([np.corrcoef(x, RNG.permutation(y))[0, 1] for _ in range(nperm)])
    return n, r, t, (np.abs(perm) >= abs(r)).mean()


def bh(p):
    p = np.asarray(p, float)
    n, o = len(p), np.argsort(p, kind="stable")
    q = np.minimum.accumulate((p[o] * n / np.arange(1, n + 1))[::-1])[::-1]
    out = np.empty(n)
    out[o] = np.minimum(q, 1.0)
    return out


def strata(df, dcol, ccol, q):
    a = df[dcol].abs()
    top = df[a >= a.quantile(q)]
    s = np.sign(top[dcol])
    back = -s * top[ccol]
    frac = back / top[dcol].abs()
    return dict(n=len(top), reverse_share=(back > 0).mean(), retrace_med=frac.median(), retrace_mean=frac.mean(),
                depth_p50=top.depth.quantile(.5), depth_p75=top.depth.quantile(.75), depth_p90=top.depth.quantile(.9),
                drift_med=top[dcol].abs().median())


def main():
    RUNS.mkdir(exist_ok=True)
    T0.mkdir(exist_ok=True)
    man = json.loads((DATA / "MANIFEST.json").read_text())
    meta = dict(code_hash=code_hash(), data_manifest_hash=man["data_manifest_hash"][:12],
                platform_version=(ROOT.parents[1] / "PLATFORM_VERSION").read_text().strip())
    ev = event_times()
    days, hods = [], []
    for pair in PAIRS:
        g, hod = load(pair)
        days.append(build_days(pair, g, ev))
        hods.append(hod.assign(pair=pair))
    days = pd.concat(days, ignore_index=True)
    days.to_csv(RUNS / "handoff_days.csv.gz", index=False, float_format="%.3f")
    pd.concat(hods).to_csv(T0 / "hour_of_day_artifact.tsv", sep="\t", index=False, float_format="%.2f")

    cells = []
    for (pair, ho), df in days.groupby(["pair", "handoff"], sort=False):
        for variant, dcol, c0, c1, dl in (("adj", "drift_adj", "corr0_adj", "corr1_adj", "dlag_adj"),
                                          ("raw", "drift", "corr0", "corr1", "dlag")):
            # gap 0: shared boundary P(h); gap 1: skip first corr hour; gap -1: drift ends at P(h-1h) (no shared quote)
            for gap, ccol, dc in ((0, c0, dcol), (1, c1, dcol), (-1, c0, dl)):
                dcol_ = dc
                n, r, t, pp = ctest(df[dcol_].to_numpy(), df[ccol].to_numpy())
                row = dict(trial=f"{pair}.{ho}.{variant}.g{gap}", pair=pair, handoff=ho, variant=variant, gap=gap,
                           n=n, corr=r, t=t, perm_p=pp, **meta)
                for q, tag in ((.8, "p80"), (.9, "p90")):
                    row.update({f"{tag}_{k}": v for k, v in strata(df, dcol_, ccol, q).items()})
                # contrarian trade on raw prices, top-20% adj drift, gap as specified
                a = df[dcol_].abs()
                top = df[a >= a.quantile(.8)]
                pnl = -np.sign(top[dcol_]) * top["corr1" if gap == 1 else "corr0"]
                row.update(fade_gross_bp=pnl.mean(), fade_win=(pnl > 0).mean(),
                           fade_net_bp=pnl.mean() - 2 * PAIRS[pair], cost_side_bp=PAIRS[pair])
                cells.append(row)
    cells = pd.DataFrame(cells)
    cells.insert(cells.columns.get_loc("perm_p") + 1, "perm_q_bh",
                 cells.groupby(["variant", "gap"]).perm_p.transform(lambda s: pd.Series(bh(s), index=s.index)))
    cells.to_csv(T0 / "t0_cells.tsv", sep="\t", index=False, float_format="%.4f")

    # Q2: conditioning on adj gap=1 (noise-robust) and gap=0, pooled over pair x handoff via within-cell z-scores
    cond = []
    for gap, ccol in ((0, "corr0_adj"), (1, "corr1_adj")):
        z = days.copy()
        grp = z.groupby(["pair", "handoff"])
        z["dz"] = z.drift_adj / grp.drift_adj.transform("std")
        z["cz"] = z[ccol] / grp[ccol].transform("std")
        z["q"] = grp.drift_adj.transform(lambda s: s.abs().rank(pct=True))
        z["hivol"] = z.vol > grp.vol.transform("median")
        z["dvz"] = (z.drift_adj.abs() / (z.vol * 3)).rank(pct=True)          # drift scaled by trailing vol (9h ~ 3 sigma-hours)
        subsets = {"all": z, "q<0.8": z[z.q < .8], "q0.8-0.9": z[(z.q >= .8) & (z.q < .9)], "q>=0.9": z[z.q >= .9],
                   "q>=0.8 lowvol": z[(z.q >= .8) & ~z.hivol], "q>=0.8 hivol": z[(z.q >= .8) & z.hivol],
                   "q>=0.8 us_event": z[(z.q >= .8) & (z.us_event == 1)], "q>=0.8 no_event": z[(z.q >= .8) & (z.us_event == 0)],
                   "volscaled top20": z[z.dvz >= .8], "q>=0.8 & volscaled<0.8": z[(z.q >= .8) & (z.dvz < .8)]}
        for name, s in subsets.items():
            n, r, t, _ = ctest(s.dz.to_numpy(), s.cz.to_numpy(), nperm=1)
            back = -np.sign(s.dz) * s.cz
            cond.append(dict(gap=gap, subset=name, n=n, corr=r, t_naive=t, reverse_share=(back > 0).mean(),
                             retrace_med=(-np.sign(s.drift_adj) * s[ccol] / s.drift_adj.abs()).median(),
                             depth_p50=s.depth.median(), depth_p75=s.depth.quantile(.75), depth_p90=s.depth.quantile(.9), **meta))
    # focus cells (the ones with |t|>3 at gap 0): stability by year / vol regime / drift tier
    foc = []
    for pair, ho in (("EURUSD", "asia_open"), ("GBPUSD", "asia_open"), ("KRW", "asia_open"), ("ILS", "tpe14_ils_eu")):
        df = days[(days.pair == pair) & (days.handoff == ho)].copy()
        df["year"] = df.h_utc.dt.year
        df["hivol"] = df.vol > df.vol.median()
        df["top20"] = df.drift_adj.abs() >= df.drift_adj.abs().quantile(.8)
        for key, sub in [("all", df)] + [(f"year={y}", g) for y, g in df.groupby("year")] + \
                        [("hivol", df[df.hivol]), ("lowvol", df[~df.hivol]), ("us_event", df[df.us_event == 1])]:
            for gap, dc, cc in ((0, "drift_adj", "corr0_adj"), (-1, "dlag_adj", "corr0_adj"), (1, "drift_adj", "corr1_adj")):
                n, r, t, _ = ctest(sub[dc].to_numpy(), sub[cc].to_numpy(), nperm=1) if len(sub) > 10 else (len(sub), np.nan, np.nan, 0)
                tp = sub[sub.top20]
                back = -np.sign(tp[dc]) * tp[cc]
                foc.append(dict(pair=pair, handoff=ho, subset=key, gap=gap, n=n, corr=r, t=t, n_top20=len(tp),
                                reverse_share_top20=(back > 0).mean(), retrace_med_top20=(back / tp[dc].abs()).median(), **meta))
    pd.DataFrame(foc).to_csv(T0 / "q2_focus_cells.tsv", sep="\t", index=False, float_format="%.4f")
    pd.DataFrame(cond).to_csv(T0 / "q2_conditions.tsv", sep="\t", index=False, float_format="%.4f")
    print(meta)


if __name__ == "__main__":
    main()
