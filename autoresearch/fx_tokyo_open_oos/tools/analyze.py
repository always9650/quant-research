"""FX1H-EVT-002 P1-P4, P6 readings (confirmatory; definitions frozen in design.md section 2).

Follows parent `fx_handoff_exitpoll/tools/handoff.py`; differences (design.md section 2):
  * mid price = (bid + ask) / 2 per OHLC field; BID tick volume 0 (Dukascopy flat fill) or NaN -> bar missing
  * only EURUSD / GBPUSD at h = 09:00 Asia/Tokyo = 00:00 UTC, Mon-Fri; tested sample = h in 2015-01 .. 2023-12
  * drift gap -k = sum r[h-9h-k, h-k), k = 1, 2, 3 (gap -1 == parent `dlag`); corr = sum r[h, h+3h); gap 1 = r[h+1h, h+4h)
  * adj: r_adj = r - mu(NY hour), mu = past-only mean of the previous 120 valid obs of that NY hour (min 60)
  * corr / t / perm p on all valid days; reverse share on top-20% |drift| days (p80 of the cell over 2015-2023)
P5 is not computed here: this script only writes the top-20% gap -1 adj day list for the 1-min fetch.
"""
import argparse, hashlib, sys
from pathlib import Path
import numpy as np, pandas as pd
from gate import load_quotes, PAIRS

ROOT = Path(__file__).resolve().parents[1]
T0, RUNS = ROOT / "t0", ROOT / "runs"   # runs/ = gitignored scratch
DRIFT_H, CORR_H, GAPS = 9, 3, (-3, -2, -1, 0, 1)
YEARS = (2015, 2023)
RNG = np.random.default_rng(20261029)   # same seed as parent
H = pd.Timedelta("1h")


def code_hash():
    tools = Path(__file__).resolve().parent
    return hashlib.sha256((tools / "analyze.py").read_bytes() + (tools / "gate.py").read_bytes()).hexdigest()[:12]


def fomc_times():
    """FOMC statement 14:00 ET (UTC): verified 2015-2016 list + event_news_probe 2017+ (parent convention)."""
    ep = ROOT.parent / "event_news_probe" / "dates_fomc.txt"
    d = (ROOT / "tools" / "dates_fomc_2015_2016.txt").read_text().split() + ep.read_text().split()
    return pd.DatetimeIndex(sorted(pd.Timestamp(f"{x} 14:00", tz="America/New_York") for x in set(d))).tz_convert("UTC")


def load(src, pair):
    q, man = load_quotes(src, pair)
    ok = q.notna().all(axis=1) & (q.bid_v > 0)
    df = q[ok]
    mid = {k: (df[f"bid_{k}"] + df[f"ask_{k}"]) / 2 for k in ("c", "l", "h")}
    lc = np.log(mid["c"])
    r = lc.diff()
    r[df.index.to_series().diff() > 3 * H] = np.nan
    nyh = pd.Series(df.index.tz_convert("America/New_York").hour, index=df.index)
    fin = r.dropna()
    mu = fin.groupby(nyh[fin.index]).transform(lambda s: s.shift(1).rolling(120, min_periods=60).mean())
    radj = r - mu.reindex(r.index)
    grid = pd.date_range(q.index.min(), q.index.max(), freq="1h")
    g = pd.DataFrame({"r": r, "radj": radj, "lc": lc, "lo": np.log(mid["l"]), "hi": np.log(mid["h"]),
                      "bc": df.bid_c, "ac": df.ask_c}).reindex(grid)
    return g, man


def build_days(pair, g, fomc):
    a = {k: g[k].to_numpy() for k in g}
    rows = []
    for h in pd.date_range(g.index[0].normalize() + pd.Timedelta("1D"), g.index[-1].normalize(), freq="D"):
        if h.weekday() >= 5 or h - (DRIFT_H + 3) * H < g.index[0] or h + (CORR_H + 1) * H > g.index[-1]:
            continue
        p = g.index.get_loc(h)
        dw, cw = slice(p - DRIFT_H, p), slice(p, p + CORR_H)
        if np.isnan(a["lc"][p - 1]) or np.isnan(a["lc"][p + CORR_H - 1]):
            continue
        if np.isfinite(a["r"][dw]).sum() < DRIFT_H - 2 or np.isfinite(a["r"][cw]).sum() < CORR_H - 1:
            continue
        span = slice(p - DRIFT_H - 3, p + CORR_H + 1)            # every window used below
        warm = np.isfinite(a["r"][span]) & ~np.isfinite(a["radj"][span])
        row = dict(pair=pair, h_utc=h, warmup_short=int(warm.any()))
        for v, col in (("raw", "r"), ("adj", "radj")):
            x = a[col]
            for k in (0, 1, 2, 3):
                row[f"drift_m{k}_{v}"] = np.nansum(x[p - DRIFT_H - k:p - k]) * 1e4
            row[f"corr0_{v}"] = np.nansum(x[cw]) * 1e4
            row[f"corr1_{v}"] = np.nansum(x[p + 1:p + CORR_H + 1]) * 1e4
        s = np.sign(row["drift_m0_adj"]) or 1.0
        depth = (a["lc"][p - 1] - np.nanmin(a["lo"][cw])) if s > 0 else (np.nanmax(a["hi"][cw]) - a["lc"][p - 1])
        row["depth"] = max(depth, 0) * 1e4
        row["fomc"] = int(((fomc >= h - 10 * H) & (fomc < h - H)).any())  # FOMC inside gap -1 drift window
        for tag, e, x in (("0", p - 1, p + CORR_H - 1), ("1", p, p + CORR_H)):   # executable bid/ask, entry at P(h) or P(h+1h)
            row[f"long_net{tag}"] = (np.log(a["bc"][x]) - np.log(a["ac"][e])) * 1e4
            row[f"short_net{tag}"] = (np.log(a["bc"][e]) - np.log(a["ac"][x])) * 1e4
        rows.append(row)
    return pd.DataFrame(rows)


def ctest(x, y, nperm=1000):
    m = np.isfinite(x) & np.isfinite(y)
    x, y = x[m], y[m]
    n = len(x)
    r = np.corrcoef(x, y)[0, 1]
    t = r * np.sqrt((n - 2) / (1 - r * r))
    if not nperm:
        return n, r, t, np.nan
    perm = np.array([np.corrcoef(x, RNG.permutation(y))[0, 1] for _ in range(nperm)])
    return n, r, t, (np.abs(perm) >= abs(r)).mean()


def cols(gap, v):
    """(drift column, corr column) for a gap."""
    return (f"drift_m0_{v}", f"corr1_{v}") if gap == 1 else (f"drift_m{-gap}_{v}", f"corr0_{v}")


def top20(df, dcol, ccol, thr=None):
    a = df[dcol].abs()
    thr = a.quantile(.8) if thr is None else thr
    top = df[a >= thr]
    s = np.sign(top[dcol])
    back = -s * top[ccol]
    return top, back, thr


def p1_cells(days, meta):
    rows = []
    for pair, df in days.groupby("pair", sort=False):
        for v in ("adj", "raw"):
            for gap in GAPS:
                dcol, ccol = cols(gap, v)
                n, r, t, pp = ctest(df[dcol].to_numpy(), df[ccol].to_numpy())
                top, back, thr = top20(df, dcol, ccol)
                _, rt, tt, _ = ctest(top[dcol].to_numpy(), top[ccol].to_numpy(), nperm=0)
                tag = "1" if gap == 1 else "0"
                fade = np.where(top[dcol] > 0, top[f"short_net{tag}"], top[f"long_net{tag}"])
                rows.append(dict(trial=f"{pair}.asia_open.{v}.g{gap}", pair=pair, variant=v, gap=gap, n=n, corr=r, t=t,
                                 perm_p=pp, p80_thr_bp=thr, p80_n=len(top), p80_reverse_share=(back > 0).mean(),
                                 p80_retrace_med=(back / top[dcol].abs()).median(), p80_corr_desc=rt, p80_t_desc=tt,
                                 p80_drift_med=top[dcol].abs().median(), fade_gross_mid_bp=back.mean(),
                                 fade_net_bidask_bp=np.nanmean(fade), fade_net_win=np.nanmean(fade > 0), **meta))
    return pd.DataFrame(rows)


def p3_years(days, meta):
    rows = []
    for pair, df in days.groupby("pair", sort=False):
        for v in ("adj", "raw"):
            dcol, ccol = cols(-1, v)
            for y, g in df.groupby(df.h_utc.dt.year):
                n, r, t, _ = ctest(g[dcol].to_numpy(), g[ccol].to_numpy(), nperm=0)
                top, back, _ = top20(g, dcol, ccol)
                rows.append(dict(trial=f"{pair}.asia_open.{v}.g-1.y{y}", pair=pair, variant=v, gap=-1, year=y, n=n,
                                 corr=r, t=t, p80_n_in_year=len(top), p80_reverse_share_in_year=(back > 0).mean(), **meta))
    return pd.DataFrame(rows)


def p4_fomc(days, meta, nboot=1000):
    rows = []
    for pair, df in days.groupby("pair", sort=False):
        for v in ("adj", "raw"):
            dcol, ccol = cols(-1, v)
            f, nf = df[df.fomc == 1], df[df.fomc == 0]
            nf_, rf, tf, _ = ctest(f[dcol].to_numpy(), f[ccol].to_numpy(), nperm=0)
            nn, rn, tn, _ = ctest(nf[dcol].to_numpy(), nf[ccol].to_numpy(), nperm=0)
            fx, fy, nx, ny = (f[dcol].to_numpy(), f[ccol].to_numpy(), nf[dcol].to_numpy(), nf[ccol].to_numpy())
            boot = []
            for _ in range(nboot):   # resample days within each group
                i, j = RNG.integers(0, len(fx), len(fx)), RNG.integers(0, len(nx), len(nx))
                boot.append(np.corrcoef(fx[i], fy[i])[0, 1] - np.corrcoef(nx[j], ny[j])[0, 1])
            lo, hi = np.nanpercentile(boot, [2.5, 97.5])
            rows.append(dict(trial=f"{pair}.asia_open.{v}.g-1.fomc", pair=pair, variant=v, gap=-1, n_fomc=nf_,
                             corr_fomc=rf, t_fomc=tf, n_non=nn, corr_non=rn, t_non=tn, dcorr=rf - rn,
                             dcorr_ci_lo=lo, dcorr_ci_hi=hi, nboot=nboot, **meta))
    return pd.DataFrame(rows)


def p6_depth(days, meta):
    rows = []
    for pair, df in days.groupby("pair", sort=False):
        y = df.h_utc.dt.year
        est, oos = df[y <= 2019], df[y >= 2020]
        top_e, _, thr = top20(est, "drift_m0_adj", "corr0_adj")
        d90 = top_e.depth.quantile(.9)
        top_o, _, _ = top20(oos, "drift_m0_adj", "corr0_adj", thr=thr)
        rows.append(dict(trial=f"{pair}.asia_open.adj.g0.p6", pair=pair, est="2015-2019", oos="2020-2023",
                         drift_p80_est_bp=thr, n_top_est=len(top_e), depth_p50_est=top_e.depth.median(),
                         depth_p90_est=d90, n_top_oos=len(top_o), exceed_share_oos=(top_o.depth > d90).mean(),
                         depth_p90_oos=top_o.depth.quantile(.9), **meta))
    return pd.DataFrame(rows)


def desc_robust(days, meta):
    """Descriptive only (design 5: no sample exclusion in the verdict): Spearman and drop the 3 largest |corr0_adj| days."""
    rows = []
    for pair, df in days.groupby("pair", sort=False):
        k = df.corr0_adj.abs().nlargest(3)
        ex = df.drop(k.index)
        for gap in GAPS:
            dcol, ccol = cols(gap, "adj")
            rows.append(dict(trial=f"{pair}.asia_open.adj.g{gap}.desc", pair=pair, gap=gap,
                             corr_all=np.corrcoef(df[dcol], df[ccol])[0, 1], spearman_all=df[[dcol, ccol]].corr("spearman").iloc[0, 1],
                             corr_ex_top3=np.corrcoef(ex[dcol], ex[ccol])[0, 1], t_ex_top3=ctest(ex[dcol].to_numpy(), ex[ccol].to_numpy(), nperm=0)[2],
                             dropped=";".join(df.loc[k.index, "h_utc"].dt.strftime("%Y-%m-%d")), **meta))
    return pd.DataFrame(rows)


def predictions(c, yrs, fo, p6):
    """Mechanical check of the frozen predictions (design.md section 3 / card section 5); verdict is ResearchReviewer's."""
    out = []
    for pair in PAIRS:
        a = c[(c.pair == pair) & (c.variant == "adj")].set_index("gap")
        g1, g3 = a.loc[-1], a.loc[-3]
        p1 = (g1['corr'] <= -.08) & (g1.t <= -2.5) & (g3['corr'] <= -.08) & (g3.t <= -2.5) & (g1.p80_reverse_share >= .56)
        ny = int((yrs[(yrs.pair == pair) & (yrs.variant == "adj")]['corr'] < 0).sum())
        fail = (g1['corr'] > -.03) | (ny <= 5)
        p1v = "HIT" if p1 else ("FAIL" if fail else "WEAK")
        f = fo[(fo.pair == pair) & (fo.variant == "adj")].iloc[0]
        e = p6[p6.pair == pair].iloc[0]
        out += [
            dict(pair=pair, pred="P1", reading=f"g-1 corr {g1['corr']:.4f} t {g1.t:.2f}; g-3 corr {g3['corr']:.4f} t {g3.t:.2f}; "
                                               f"g-1 top20 reverse {g1.p80_reverse_share:.3f}", result=p1v),
            dict(pair=pair, pred="P2", reading=f"g1 corr {a.loc[1]['corr']:.4f}", result="HIT" if abs(a.loc[1]['corr']) < .05 else "MISS"),
            dict(pair=pair, pred="P3", reading=f"negative years {ny}/9", result="HIT" if ny >= 7 else "MISS"),
            dict(pair=pair, pred="P4", reading=f"dcorr {f.dcorr:.4f} CI [{f.dcorr_ci_lo:.3f}, {f.dcorr_ci_hi:.3f}] n_fomc {f.n_fomc}",
                 result="HIT" if f.dcorr <= -.15 else "MISS"),
            dict(pair=pair, pred="P6", reading=f"2020-2023 exceed share {e.exceed_share_oos:.3f} (thr p90 {e.depth_p90_est:.1f} bp)",
                 result="HIT" if e.exceed_share_oos <= .15 else "MISS"),
            dict(pair=pair, pred="not_holding", reading=f"g-1 corr {g1['corr']:.4f} > -0.03 or negative years {ny} <= 5",
                 result="TRIGGERED" if fail else "not triggered"),
        ]
    return pd.DataFrame(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path.home() / "jobs/hh1628-fetch/out")
    a = ap.parse_args()
    T0.mkdir(exist_ok=True)
    RUNS.mkdir(exist_ok=True)
    fomc = fomc_times()
    days = []
    for pair in PAIRS:
        g, man = load(a.data, pair)
        days.append(build_days(pair, g, fomc))
    meta = dict(code_hash=code_hash(), data_manifest_hash=man["data_manifest_hash"][:12],
                platform_version=(ROOT.parents[1] / "PLATFORM_VERSION").read_text().strip())
    days = pd.concat(days, ignore_index=True)
    yr = days.h_utc.dt.year
    days = days[(yr >= YEARS[0]) & (yr <= YEARS[1]) & (days.warmup_short == 0)].reset_index(drop=True)
    days.to_csv(RUNS / "days.csv.gz", index=False, float_format="%.4f")
    c, yrs, fo, p6 = p1_cells(days, meta), p3_years(days, meta), p4_fomc(days, meta), p6_depth(days, meta)
    for name, d in (("p1_cells", c), ("p3_years", yrs), ("p4_fomc", fo), ("p6_depth", p6), ("desc_robust", desc_robust(days, meta))):
        d.to_csv(T0 / f"{name}.tsv", sep="\t", index=False, float_format="%.4f")
    pr = predictions(c, yrs, fo, p6).assign(**meta)
    pr.to_csv(T0 / "predictions.tsv", sep="\t", index=False)
    # P5 input: top-20% gap -1 adj drift days per pair (union of UTC dates for the 1-min fetch)
    p5 = []
    for pair, df in days.groupby("pair", sort=False):
        top, _, thr = top20(df, "drift_m1_adj", "corr0_adj")
        p5.append(pd.DataFrame({"pair": pair, "h_utc": top.h_utc.dt.strftime("%Y-%m-%d"),
                                "drift_sign": np.sign(top.drift_m1_adj).astype(int), "thr_bp": thr}))
    p5 = pd.concat(p5)
    p5.assign(**meta).to_csv(T0 / "p5_days.tsv", sep="\t", index=False, float_format="%.4f")
    (ROOT / "data" / "p5_dates.txt").write_text("\n".join(sorted(set(p5.h_utc))) + "\n")
    print(meta, "days", days.groupby("pair").size().to_dict(), "fomc days", days.groupby("pair").fomc.sum().to_dict())
    print(pr[["pair", "pred", "result", "reading"]].to_string(index=False))


if __name__ == "__main__":
    main()
