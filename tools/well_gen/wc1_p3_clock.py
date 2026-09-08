"""well_clock1 P3 — event-driven decision clocks vs fixed 4h (spec Q6/Q7): T0 4h, T1 vol (Σr²), T2 dollar (ΣC·V), T3 CUSUM (|Σ log r|),
T4 renewal-process null (T1 inter-arrivals permuted within symbol). W1 rule on each clock in (i) epoch units, (ii) wall-clock units.
Daily-aggregated equal-weight portfolio Sharpe_mf. Zero model."""
from __future__ import annotations
import argparse, time
import numpy as np, pandas as pd
from wc1_common import (UNIVERSE9, load_1min, price_fn, time_folds, funding_sum, sharpe, sharpe_ex2021, MAKER, REP, OUTD,
                        VALID_START, SEG_DEV_END, MIN, H4, H24, H168, H720, write_tsv)

# ─────────────────────────── clocks ───────────────────────────
def epochs_cum(series, theta, start=0):
    """epoch k+1 = first index where cumsum(series) ≥ cumsum[epoch k] + theta (series ≥ 0)."""
    cum = np.cumsum(series); out = [start]; i = start; n = len(cum)
    while True:
        j = np.searchsorted(cum, cum[i] + theta, side="left")
        if j >= n: break
        j = max(j, i + 1); out.append(j); i = j
    return np.asarray(out)

def epochs_cusum(r, theta, start=0, chunk=4096):
    """epoch k+1 = first index where |Σ r since epoch k| ≥ theta (two-sided CUSUM, reset at each epoch)."""
    cum = np.cumsum(r); out = [start]; i = start; n = len(cum)
    while True:
        j = None; a = i + 1; ch = chunk
        while a < n:
            b = min(n, a + ch); seg = np.abs(cum[a:b] - cum[i]); hit = np.where(seg >= theta)[0]
            if len(hit): j = a + hit[0]; break
            a = b; ch = min(ch * 2, 1 << 20)
        if j is None: break
        out.append(j); i = j
    return np.asarray(out)

def trailing_theta(series, idx, kind, target=240, window_days=90):
    """PIT per-minute θ_t: 'cum' → trailing-90d mean of series × target; 'cusum' → trailing-90d std of r × √target (Brownian first-passage E[τ] = θ²/σ²)."""
    s = pd.Series(series, index=idx); w = window_days * 1440
    if kind == "cum": th = s.rolling(w, min_periods=1440 * 7).mean().shift(1) * target
    else: th = s.rolling(w, min_periods=1440 * 7).std().shift(1) * np.sqrt(target)
    return th.bfill().to_numpy()

def epochs_cum_var(series, theta_t, start=0):
    cum = np.cumsum(series); out = [start]; i = start; n = len(cum)
    while True:
        j = np.searchsorted(cum, cum[i] + theta_t[i], side="left")
        if j >= n: break
        j = max(j, i + 1); out.append(j); i = j
    return np.asarray(out)

def epochs_cusum_var(r, theta_t, start=0, chunk=4096):
    cum = np.cumsum(r); out = [start]; i = start; n = len(cum)
    while True:
        j = None; a = i + 1; ch = chunk; th = theta_t[i]
        while a < n:
            b = min(n, a + ch); hit = np.where(np.abs(cum[a:b] - cum[i]) >= th)[0]
            if len(hit): j = a + hit[0]; break
            a = b; ch = min(ch * 2, 1 << 20)
        if j is None: break
        out.append(j); i = j
    return np.asarray(out)

def calibrate_k(fn, series, theta_t, train_mask, target=240, iters=14):
    """global multiplier k (fixed from fold-train) so that mean spacing on train = target; θ_t stays PIT."""
    tr = np.where(train_mask)[0]; sl = slice(tr[0], tr[-1] + 1); s = series[sl]; th = theta_t[sl]
    lo, hi = 0.05, 20.0
    for _ in range(iters):
        mid = np.sqrt(lo * hi); ep = fn(s, th * mid); sp = len(s) / max(len(ep) - 1, 1)
        if sp < target: lo = mid
        else: hi = mid
    return float(np.sqrt(lo * hi))

def calibrate_theta(fn, series, train_mask, target=240, iters=18):
    """(legacy fixed-θ calibration on fold-train; kept for the P0 comparison table)"""
    tr = np.where(train_mask)[0]; s = series[tr[0]:tr[-1] + 1]
    if fn is epochs_cum: return float(np.sum(s) / (len(s) / target))
    lo, hi = 1e-5, 1.0
    for _ in range(iters):
        mid = np.sqrt(lo * hi); ep = fn(s, mid); sp = len(s) / max(len(ep) - 1, 1)
        if sp < target: lo = mid
        else: hi = mid
    return float(np.sqrt(lo * hi))

def fixed_4h_epochs(idx):
    return np.where((idx.minute == 0) & (idx.hour % 4 == 0))[0]

# ─────────────────────────── strategy on an epoch set ───────────────────────────
L_SIG, L_AGR, REB = 42, 180, 6
def strategy_on_epochs(sym, ep, idx, close, variant="epoch", train_mask=None, P=None, sig4h=None):
    """→ DataFrame[day, t_open, net, pos, turn] per rebalance interval (maker + funding).
    variant 'epoch': lookbacks 42/180 epochs, σ = EWMA(180 epochs) of epoch log returns; 'wall': 168h/720h wall-clock, σ = 4h EWMA."""
    t = idx[ep] + MIN; p = close[ep]; lp = np.log(p)
    if variant == "epoch":
        s1 = np.sign(np.r_[np.full(L_SIG, np.nan), lp[L_SIG:] - lp[:-L_SIG]]); s7 = np.sign(np.r_[np.full(L_AGR, np.nan), lp[L_AGR:] - lp[:-L_AGR]])
        sig = pd.Series(np.diff(lp, prepend=lp[0])).ewm(span=180, min_periods=60).std().to_numpy()
    else:
        s1 = np.sign(lp - np.log(P(t - H168))); s7 = np.sign(lp - np.log(P(t - H720))); sig = sig4h(t)
    reb = np.arange(0, len(ep) - REB, REB)
    tr_reb = train_mask[ep[reb]] if train_mask is not None else np.ones(len(reb), bool)
    sd = sig[reb][tr_reb]; sigma_star = float(np.nanmedian(sd[np.isfinite(sd)]))
    vs = np.clip(sigma_star / np.where(sig[reb] > 0, sig[reb], np.nan), 0.25, 1.5)
    pos = np.nan_to_num(s1[reb] * (s1[reb] == s7[reb]) * vs)
    t_open = t[reb]; t_close = t[reb + REB]; ret = p[reb + REB] / p[reb] - 1.0
    prev = np.r_[0.0, pos[:-1]]; fund = funding_sum(sym, t_open, t_close)
    net = pos * ret - np.abs(pos - prev) * MAKER - pos * fund
    return pd.DataFrame(dict(day=t_open.floor("D"), t_open=t_open, net=net, pos=pos, turn=np.abs(pos - prev)))

def portfolio_daily(frames):
    d = pd.concat([f.groupby("day").net.sum().rename(s) for s, f in frames.items()], axis=1)
    return d.mean(axis=1)

def run_sym(s, n_null, rng):
    full, _ = load_1min(s, cols=("Close", "Volume")); idx = full.index; c = full.Close.to_numpy(); v = full.Volume.to_numpy()
    r = np.diff(np.log(c), prepend=np.log(c[0])); r2 = r * r; dv = c * v; P = price_fn(s)
    c4 = full.Close.resample("4h").last().dropna(); s4 = np.log(c4).diff().ewm(span=180, min_periods=60).std()
    s4i = s4.reindex(pd.date_range(s4.index[0], s4.index[-1] + H4, freq="min")).ffill()
    def sig4h(t): return s4i.reindex(pd.DatetimeIndex(t).floor("min")).to_numpy()
    res = {}; rows = []
    th_v = trailing_theta(r2, idx, "cum"); th_d = trailing_theta(dv, idx, "cum"); th_c = trailing_theta(r, idx, "cusum")
    for k, (tr, va, cut, end) in enumerate(time_folds(idx)):
        kv = calibrate_k(epochs_cum_var, r2, th_v, tr); kd = calibrate_k(epochs_cum_var, dv, th_d, tr); kc = calibrate_k(epochs_cusum_var, r, th_c, tr)
        th = {"T1": kv, "T2": kd, "T3": kc}
        clocks = {"T0": fixed_4h_epochs(idx), "T1": epochs_cum_var(r2, th_v * kv), "T2": epochs_cum_var(dv, th_d * kd), "T3": epochs_cusum_var(r, th_c * kc),
                  "T1x0.5": epochs_cum_var(r2, th_v * kv * 0.5), "T1x2": epochs_cum_var(r2, th_v * kv * 2), "T3x0.5": epochs_cusum_var(r, th_c * kc * 0.5), "T3x2": epochs_cusum_var(r, th_c * kc * 2)}
        gaps = np.diff(clocks["T1"]); base = clocks["T1"][0]
        for d in range(n_null): clocks[f"T4_{d}"] = base + np.r_[0, np.cumsum(rng.permutation(gaps))]
        for cname, ep in clocks.items():
            for var in ("epoch", "wall"):
                df = strategy_on_epochs(s, ep, idx, c, variant=var, train_mask=tr, P=P, sig4h=sig4h)
                dv_ = df[(df.t_open >= cut) & (df.t_open < end)]; res[(k, cname, var)] = dv_
                if not cname.startswith("T4"):
                    rows.append(dict(sym=s, fold=k, clock=cname, variant=var, theta=th.get(cname[:2], np.nan), n_intervals=len(dv_),
                                     mean_spacing_min=float(np.diff(ep[(ep >= np.where(va)[0].min()) & (ep <= np.where(va)[0].max())]).mean()) if va.any() else np.nan, net_bps=float(dv_.net.mean() * 1e4), expo=float((dv_.pos != 0).mean()),
                                     turn=float(dv_.turn.mean()), sharpe_daily=sharpe(dv_.groupby("day").net.sum())))
    return res, rows

def main(n_null=300, seed=0):
    t0 = time.time(); rng = np.random.default_rng(seed); per_sym = {}; rows = []
    for s in UNIVERSE9:
        per_sym[s], rw = run_sym(s, n_null, rng); rows += rw; print(f"{s} done {time.time() - t0:.0f}s", flush=True)
    per = pd.DataFrame(rows); per.to_csv(REP / "wc1_p3_per_sym.tsv", sep="\t", index=False, float_format="%.4f")
    names = ["T0", "T1", "T2", "T3", "T1x0.5", "T1x2", "T3x0.5", "T3x2"] + [f"T4_{d}" for d in range(n_null)]
    def pooled(cname, var, k=None):
        ks = range(3) if k is None else [k]
        fr = {s: pd.concat([per_sym[s][(kk, cname, var)] for kk in ks]) for s in UNIVERSE9}
        return portfolio_daily({s: f for s, f in fr.items() if len(f)})
    out = []; port = {}
    for cname in names:
        for var in ("epoch", "wall"):
            dp = pooled(cname, var); port[(cname, var)] = dp
            if not cname.startswith("T4"):
                fs = [sharpe(pooled(cname, var, k)) for k in range(3)]
                out.append(dict(clock=cname, variant=var, sharpe_mf=sharpe(dp), ex2021=sharpe_ex2021(dp), ann_pct=float(dp.mean() * 365 * 100), f0=fs[0], f1=fs[1], f2=fs[2], n_days=len(dp)))
    res = pd.DataFrame(out)
    for var in ("epoch", "wall"):
        s0 = sharpe(port[("T0", var)]); s0x = sharpe_ex2021(port[("T0", var)])
        nulls = np.array([sharpe(port[(f"T4_{d}", var)]) - s0 for d in range(n_null)]); nullx = np.array([sharpe_ex2021(port[(f"T4_{d}", var)]) - s0x for d in range(n_null)])
        m = res.variant == var
        res.loc[m, "delta_vs_T0"] = res.loc[m, "sharpe_mf"] - s0; res.loc[m, "delta_ex2021"] = res.loc[m, "ex2021"] - s0x
        res.loc[m, "T4_p95"] = float(np.quantile(nulls, 0.95)); res.loc[m, "T4_ex2021_p95"] = float(np.quantile(nullx, 0.95))
        res.loc[m, "T4_mean"] = float(nulls.mean()); res.loc[m, "T4_std"] = float(nulls.std())
    for i, rw in res.iterrows():
        cnt = tot = 0
        for s in UNIVERSE9:
            a = pd.concat([per_sym[s][(k, rw.clock, rw.variant)] for k in range(3)]); b = pd.concat([per_sym[s][(k, "T0", rw.variant)] for k in range(3)])
            if len(a) and len(b): tot += 1; cnt += int(sharpe(a.groupby("day").net.sum()) > sharpe(b.groupby("day").net.sum()))
        res.loc[i, "syms_better"] = f"{cnt}/{tot}"
        t0row = res[(res.clock == "T0") & (res.variant == rw.variant)].iloc[0]
        res.loc[i, "folds_better"] = int(sum(rw[f"f{k}"] > t0row[f"f{k}"] for k in range(3)))
    res.to_csv(REP / "wc1_p3_arms.tsv", sep="\t", index=False, float_format="%.4f")
    print(res.to_string()); print(f"total {time.time() - t0:.0f}s")
    return res

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--n_null", type=int, default=300); a = ap.parse_args(); main(a.n_null)
