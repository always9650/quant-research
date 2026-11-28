"""TWI-REG-001 readout: S masks, limit filter, T0 rows, S x T decomposition, R5 portfolio, three figures."""
from __future__ import annotations

import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from autoresearch.tw_intraday_two_windows.tools.run import (CANON_AM, COST_BPS, K_S, LIMIT_NEAR, MOD_T, MOD_X, OUT,
                                                            RAND_DRAWS, rand_band, stats)

AM_S = ("pool", "amt", "vol", "on", "gap_top", "gap_mid", "mkt")
PM_S = ("pool", "amt", "p1230", "vol", "on", "mkt")
PM_T = ("R3v15", "R3v20", "R3nv", "R3novol", "none")


def pm_t_mask(t: pd.DataFrame, name: str) -> pd.Series:
    return {"R3v15": t.condA & (t.vr >= 1.5), "R3v20": t.condA & (t.vr >= 2.0), "R3nv": t.condA & (t.vr < 1.0),
            "R3novol": t.condA, "none": pd.Series(True, index=t.index)}[name]


def attach(t: pd.DataFrame, dp: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    t = t.merge(dp[["date", "sym", "prev"] + cols], on=["date", "sym"], how="inner")
    return t[(t.ep / t.prev < LIMIT_NEAR)].reset_index(drop=True)


def row(name, group, arm, s, t_, x, win, st, prov) -> dict:
    yrs = st.pop("years", {})
    return dict(trial=name, group=group, arm=arm, S=s, T=t_, X=x, window=win, **st,
                **{f"y{k}": v for k, v in yrs.items()}, **prov)


def readout(am, pm, nds, dp, rng, prov, cells) -> None:
    os.makedirs(OUT, exist_ok=True)
    scols_am = [f"S_am_{s}" for s in AM_S]
    scols_pm = [f"S_pm_{s}" for s in PM_S]
    am = am.copy()
    am["nid"] = -1
    canon_idx = np.flatnonzero(am.cell.to_numpy() == CANON_AM)
    am.loc[canon_idx, "nid"] = np.arange(len(canon_idx))
    am = attach(am, dp, ["amt_prev"] + scols_am)
    pm = attach(pm, dp, scols_pm)
    pm["rk_amt"] = pm.groupby(["tau", "date"]).amt_tau.rank(ascending=False, method="first")
    rows, band = [], {}
    meta = {c["name"]: c for c in cells}
    for name, t in am.groupby("cell", sort=False):
        c = meta[name]
        tt = c.get("t", "R1" if c["group"] != "vol_ctrl" else "R1nv")
        if c["group"] != "mod":
            rows.append(row(name, c["group"], "R1", "pool", f"{c['z']}/{c['vol']}/c{c['conf']}", c["x"], c["win"],
                            stats(t, "null"), prov))
            continue
        for s in AM_S:
            st = stats(t[t[f"S_am_{s}"]], "null")
            rows.append(row(f"{name}_S{s}", "mod", "R1", s, tt, c["x"], "am", st, prov))
        band[name] = rand_band(t, dp, rng)
    p44 = pm[pm.tau == "1245"]
    for n in (20, 50):
        for v in ("R3v15", "R3v20"):
            rows.append(row(f"grid_R3_N{n}_{v}", "grid", "R3", f"top{n}amt_tau", v, "1310", "1245",
                            stats(p44[(p44.rk_amt <= n) & pm_t_mask(p44, v)]), prov))
    for v, grp in (("R3nv", "vol_ctrl"), ("none", "cond_null")):
        rows.append(row(f"ctrl_R3_N20_{v}", grp, "R3", "top20amt_tau", v, "1310", "1245",
                        stats(p44[(p44.rk_amt <= 20) & pm_t_mask(p44, v)]), prov))
    for tau, t in pm.groupby("tau"):
        for v in ("R3v15", "none"):
            rows.append(row(f"time_R3_{tau}_{v}", "time", "R3", "top20amt_tau", v, "1310", tau,
                            stats(t[(t.rk_amt <= 20) & pm_t_mask(t, v)]), prov))
    for v in PM_T:
        tv = p44[pm_t_mask(p44, v)]
        for s in PM_S:
            rows.append(row(f"mod_{v}_S{s}", "mod", "R3", s, v, "1310", "1245", stats(tv[tv[f"S_pm_{s}"]]), prov))
        band[f"mod_{v}"] = rand_band(tv, dp, rng)
    t0 = pd.DataFrame(rows)
    t0.to_csv(os.path.join(OUT, "t0.tsv"), sep="\t", index=False, float_format="%.4f")
    dec = decomposition(t0)
    dec.to_csv(os.path.join(OUT, "decomp.tsv"), sep="\t", index=False, float_format="%.2f")
    r5 = portfolio(am, p44, nds, rng)
    figures(t0, r5, am, p44)
    summary = dict(trials=len(t0) + len(band), t0_rows=len(t0), rand_band=band, prov=prov,
                   r5={k: v for k, v in r5.items() if k in ("stats", "years_net")})
    with open(os.path.join(OUT, "summary.json"), "w") as f:
        json.dump(summary, f, indent=1, default=float, ensure_ascii=False)
    print(json.dumps(summary["r5"], default=float, ensure_ascii=False, indent=1))


def decomposition(t0: pd.DataFrame) -> pd.DataFrame:
    m = t0[t0.group == "mod"]
    out = []
    for arm, x, ts, ss in (("R1", "box", [t for t in MOD_T if t != "none"], AM_S), ("R3", "1310", PM_T[:-1], PM_S)):
        g = m[(m.arm == arm) & (m.X == x)].set_index(["S", "T"]).gross_bps
        for s in ss:
            for t in ts:
                out.append(dict(arm=arm, S=s, T=t, G=g[(s, t)], S_eff=g[(s, "none")] - g[("pool", "none")],
                                T_eff=g[("pool", t)] - g[("pool", "none")],
                                inter=g[(s, t)] - g[(s, "none")] - g[("pool", t)] + g[("pool", "none")]))
    return pd.DataFrame(out)


def portfolio(am, p44, nds, rng) -> dict:
    """R5: earliest canonical R1 (S=pool) + largest-turnover R3 N20/v1.5 per day; null swaps in matched draws."""
    a = am[am.cell == CANON_AM].sort_values(["date", "e", "amt_sig"], ascending=[True, True, False])
    a = a.groupby("date").head(1).set_index("date")
    top20 = p44[p44.rk_amt <= 20]
    b = top20[pm_t_mask(top20, "R3v15")].sort_values(["date", "amt_tau"], ascending=[True, False])
    b = b.groupby("date").head(1).set_index("date")
    days = a.index.union(b.index)
    real = pd.concat([a.ret, b.ret], axis=1).reindex(days).mean(axis=1)
    sims = []
    pool_by_day = {d: g.ret.to_numpy() for d, g in top20.groupby("date")}
    for j in range(RAND_DRAWS):
        an = pd.Series(nds[a.nid.to_numpy(), j % nds.shape[1]], index=a.index)
        bn = pd.Series([rng.choice(pool_by_day[d]) for d in b.index], index=b.index)
        sims.append(pd.concat([an, bn], axis=1).reindex(days).mean(axis=1))
    net = real - COST_BPS / 1e4
    st = dict(days=len(days), r1_days=len(a), r3_days=len(b), gross_bps=real.mean() * 1e4, net_bps=net.mean() * 1e4,
              t=real.mean() / (real.std(ddof=1) / np.sqrt(len(real))))
    return dict(stats=st, years_net={int(k): v * 1e4 for k, v in net.groupby(net.index.year).mean().items()},
                real=real, sims=pd.concat(sims, axis=1), a=a, b=b)


def figures(t0, r5, am, p44) -> None:
    fig, ax = plt.subplots(figsize=(9, 4.5))
    cum = lambda s: (s - COST_BPS / 1e4).cumsum() * 100
    sims = r5["sims"].apply(cum)
    ax.fill_between(sims.index, sims.quantile(0.05, axis=1), sims.quantile(0.95, axis=1), color="0.8",
                    label="null band p5–p95 (exposure-matched)")
    ax.plot(cum(r5["real"]), color="C0", lw=1.6, label="R5 two-per-day (net 43.5 bps)")
    ax.plot(cum(r5["a"].ret), color="C1", lw=1, label="R1 only (box/m2/c1)")
    ax.plot(cum(r5["b"].ret), color="C2", lw=1, label="R3 only (N20/v1.5)")
    ax.set_ylabel("cumulative net, % (sum of daily returns)")
    ax.set_title("TWI-REG-001  cumulative net vs null band, DEV 2019–2024")
    ax.legend(fontsize=8)
    fig.tight_layout(), fig.savefig(os.path.join(OUT, "fig1_cum.png"), dpi=120), plt.close(fig)

    sel = {"R1 box/m2/c1": am[am.cell == CANON_AM],
           "R3 N20/v1.5": p44[(p44.rk_amt <= 20) & pm_t_mask(p44, "R3v15")]}
    fig, ax = plt.subplots(figsize=(9, 4))
    w = 0.38
    for i, (lab, t) in enumerate(sel.items()):
        d = t.groupby("date").ret.mean()
        yr = d.groupby(d.index.year)
        xs = np.arange(len(yr)) + (i - 0.5) * w
        ax.bar(xs, yr.mean() * 1e4, w, label=f"{lab} day-mean", color=f"C{i+1}")
        ax.scatter(xs, t.groupby(t.date.dt.year).ret.median() * 1e4, color="k", marker="_", s=120, zorder=3)
        ax.scatter(xs, t.groupby(t.date.dt.year).ret.quantile(0.25) * 1e4, color="k", marker="v", s=18, zorder=3)
    ax.axhline(COST_BPS, color="r", ls="--", lw=1, label="cost 43.5 bps")
    ax.axhline(0, color="k", lw=0.6)
    ax.set_xticks(np.arange(6)), ax.set_xticklabels(range(2019, 2025))
    ax.set_ylabel("gross bps"), ax.set_title("per-year gross (bar = day mean; — = trade median; ▼ = trade Q1)")
    ax.legend(fontsize=8)
    fig.tight_layout(), fig.savefig(os.path.join(OUT, "fig2_years.png"), dpi=120), plt.close(fig)

    fig, axs = plt.subplots(1, 3, figsize=(14, 4.2))
    order = ["open", "early", "am", "lunch", "pre"]
    for z, mk in (("roll3", "o"), ("roll6", "s")):
        r = t0[(t0.group == "time") & (t0.arm == "R1") & t0.trial.str.contains(z)].set_index("window")
        r = r.reindex([w for w in order if w in r.index])
        se = r.excess_bps / r.excess_t
        axs[0].errorbar(r.index, r.excess_bps, 1.96 * se, marker=mk, capsize=3, label=f"R1 {z}: excess vs matched null")
        axs[0].plot(r.index, r.gross_bps, marker=mk, ls=":", label=f"R1 {z}: gross")
    axs[0].axhline(0, color="k", lw=0.6), axs[0].axhline(COST_BPS, color="r", ls="--", lw=1)
    axs[0].set_title("R1 time gate (allowed = am)"), axs[0].legend(fontsize=7), axs[0].set_ylabel("bps")
    r = t0[(t0.group == "time") & (t0.arm == "R3")]
    for v, mk in (("R3v15", "o"), ("none", "x")):
        q = r[r["T"] == v].set_index("window").sort_index()
        axs[1].errorbar(q.index, q.gross_bps, 1.96 * q.gross_bps / q.t, marker=mk, capsize=3, label=f"top20 {v}")
    axs[1].axhline(0, color="k", lw=0.6), axs[1].axhline(COST_BPS, color="r", ls="--", lw=1)
    axs[1].set_title("R3 time gate (allowed = 1245), hold 20 min"), axs[1].legend(fontsize=7)
    m = t0[(t0.group == "mod") & (t0.arm == "R1") & (t0.X == "box")].pivot(index="S", columns="T", values="gross_bps")
    im = axs[2].imshow(m.to_numpy(), cmap="RdBu", vmin=-60, vmax=60)
    axs[2].set_xticks(range(m.shape[1]), m.columns), axs[2].set_yticks(range(m.shape[0]), m.index)
    for (i, j), val in np.ndenumerate(m.to_numpy()):
        axs[2].text(j, i, f"{val:.0f}", ha="center", va="center", fontsize=8)
    axs[2].set_title("AM S x T gross bps (X=box)"), fig.colorbar(im, ax=axs[2], shrink=0.8)
    fig.tight_layout(), fig.savefig(os.path.join(OUT, "fig3_diag.png"), dpi=120), plt.close(fig)
