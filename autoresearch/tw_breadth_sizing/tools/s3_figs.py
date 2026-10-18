"""TWD-PTF-001 -- the three standard figures (DoD 6).

    fig1  cumulative equity vs the circular-roll null band
    fig2  per-fold bars with Q1 / median marked
    fig3  verdict diagnostic: the breadth quintile curve on four faces

Figure 3 is the one that decides this card, so it is drawn to make the decision
legible rather than flattering: four faces per carrier, with the carriers in
separate panels. Keeping them separate is the point -- mom20 and mom60 behave
differently, and an earlier draft of this report conflated them (HH-210).

    uv run python autoresearch/tw_breadth_sizing/tools/s3_figs.py
"""
from __future__ import annotations

import argparse
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from tools.tw_strong_move.common import MIN_NAMES, fwd_ret, load_panels, signals, top_k
from tools.tw_strong_move.g1_rules import ann, cohort_frames, day_net
from tools.tw_xsec.common import LEGACY_POOL, pool_mask
from tools.tw_xsec.folds import dev_index, folds
from tools.tw_xsec.g1_baselines import flags
from s1_k1_feasibility import breadth_series, causal_u, quintile_table  # noqa: E402
from s2_breadth_sizing import (COST, MAIN_K, MAIN_H, MAIN_LAMBDA, PURGE,  # noqa: E402
                               ROLL_OFFSETS, Book, sharpe, tilt)

FIG = "autoresearch/tw_breadth_sizing/reports/fig"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache", default="Datas/tw_strong_move_panels.pkl")
    ap.add_argument("--carrier", default="mom20")
    a = ap.parse_args()
    k, H = MAIN_K, MAIN_H
    os.makedirs(FIG, exist_ok=True)

    p, ex = load_panels(cache=a.cache)
    ok = pool_mask(p, ex, "aprime", fixes=LEGACY_POOL)
    unbuy = flags(p, ex)["unbuyable"]
    dev = dev_index(p.adj_close.index)
    F = folds(len(dev), PURGE)
    R = fwd_ret(ex["vwpc"], p.adj_close, H)
    day_ok = ok.sum(axis=1).ge(MIN_NAMES)
    b = breadth_series(p, ex, ok)
    u = causal_u(b)

    M = top_k(signals(p, ex, same_track=False)[a.carrier], ok, k) & day_ok.to_numpy()[:, None]
    cf = cohort_frames(R, M, H, ex["rspc"], unbuy)
    s_base = day_net(cf, COST, True, True)
    bk = Book(M, cf, p.adj_close, k, H)

    iv_folds = [dev[f.inner_val] for f in F]
    face = iv_folds[0].append(iv_folds[1:]).sort_values()
    w1 = pd.Series(1.0, index=s_base.index)
    w = tilt(u, MAIN_LAMBDA)

    # ── fig 1: cumulative equity vs circular-roll null band ────────────────
    def eq(wx):
        return (1 + bk.of(wx).reindex(face).fillna(0)).cumprod()

    e_base, e_tilt = eq(w1), eq(w)
    bd = b.reindex(dev).to_numpy()
    nulls = []
    for off in ROLL_OFFSETS:
        br = b.copy()
        br.loc[dev] = np.roll(bd, off)
        nulls.append(eq(tilt(causal_u(br), MAIN_LAMBDA)).to_numpy())
    N = np.array(nulls)

    fig, ax = plt.subplots(figsize=(11, 5.5))
    ax.fill_between(face, np.percentile(N, 5, axis=0), np.percentile(N, 95, axis=0),
                    color="0.80", label="circular-roll null, 5-95% (20 offsets)")
    ax.plot(face, np.median(N, axis=0), color="0.45", lw=1.2, ls="--", label="roll null median")
    ax.plot(face, e_base, color="black", lw=1.6, label=f"baseline (Sharpe {sharpe(bk.of(w1).reindex(face)):+.2f})")
    ax.plot(face, e_tilt, color="crimson", lw=1.8,
            label=f"breadth tilt $\\lambda$=1 (Sharpe {sharpe(bk.of(w).reindex(face)):+.2f})")
    for f in iv_folds[1:]:
        ax.axvline(f[0], color="0.85", lw=0.8, zorder=0)
    ax.set_title(f"TWD-PTF-001 fig1 — {a.carrier} k={k} H={H}, inner-val, sticky+slip 58.5bps\n"
                 "the tilt sits inside the roll-null band: random alignments of the same "
                 "breadth series do as well (p≈0.25)", fontsize=10)
    ax.set_ylabel("cumulative equity (capital-neutral)")
    ax.legend(fontsize=8, loc="upper left")
    ax.grid(alpha=.25)
    fig.tight_layout()
    fig.savefig(f"{FIG}/bsz_001_cum_vs_null.png", dpi=140)
    plt.close(fig)

    # ── fig 2: per-fold bars, Q1 and median marked ─────────────────────────
    fb = np.array([ann(np.nanmean(s_base.reindex(d).to_numpy(dtype=float)), H) for d in iv_folds])
    ft = np.array([ann(np.nanmean((s_base * w).reindex(d).to_numpy(dtype=float)), H) for d in iv_folds])
    fig, ax = plt.subplots(figsize=(9, 5))
    x = np.arange(4)
    ax.bar(x - .2, fb, .4, color="0.35", label="baseline")
    ax.bar(x + .2, ft, .4, color="crimson", label="breadth tilt $\\lambda$=1")
    for v, c, nm in ((np.median(fb), "0.35", "base med"), (np.sort(fb)[1], "0.35", "base Q1"),
                     (np.median(ft), "crimson", "tilt med"), (np.sort(ft)[1], "crimson", "tilt Q1")):
        ax.axhline(v, color=c, lw=1.0, ls=":" if "Q1" in nm else "--", alpha=.8)
        ax.text(3.45, v, f" {nm} {v:+.1f}", color=c, fontsize=7, va="center")
    ax.axhline(0, color="black", lw=.8)
    ax.set_xticks(x, [f"f{i+1}\n{d[0].date()}" for i, d in enumerate(iv_folds)], fontsize=8)
    ax.set_ylabel("annualised net %/yr")
    ax.set_title(f"TWD-PTF-001 fig2 — per-fold net, {a.carrier} inner-val\n"
                 "criteria are Q1 / maxDD / Sharpe; 'median not down' is banned (L-TSM08)",
                 fontsize=10)
    ax.legend(fontsize=8)
    ax.grid(alpha=.25, axis="y")
    fig.tight_layout()
    fig.savefig(f"{FIG}/bsz_001_folds.png", dpi=140)
    plt.close(fig)

    # ── fig 3: verdict diagnostic -- the quintile curve by face ────────────
    te = [dev[f.test] for f in F]
    wv = u.reindex(dev).dropna().index
    faces = {"inner_val (L-TSM06 face, n=700)": face,
             "test (n=700)": te[0].append(te[1:]).sort_values(),
             "all w-valid DEV (n=1184)": wv,
             "all DEV breadth-valid (n=1433)": b.reindex(dev).dropna().index}
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5), sharey=True)
    for axi, carrier in zip(axes, ("mom20", "mom60")):
        Mc = top_k(signals(p, ex, same_track=False)[carrier], ok, k) & day_ok.to_numpy()[:, None]
        sc = day_net(cohort_frames(R, Mc, H, ex["rspc"], unbuy), COST, True, True)
        for (fname, idx), col in zip(faces.items(), ("crimson", "darkorange", "navy", "teal")):
            piv, dg = quintile_table(sc.reindex(idx), b.reindex(idx), fname)
            axi.plot(range(1, 6), piv.bps.to_numpy(), "o-", color=col, lw=1.6,
                     label=f"{fname}  $\\rho$={dg['spearman']:+.3f}")
        axi.axhline(0, color="black", lw=.8)
        axi.set_xticks(range(1, 6), [f"Q{i}" for i in range(1, 6)])
        axi.set_xlabel("breadth quintile (Q1 = weakest market)")
        axi.set_title(carrier, fontsize=11)
        axi.grid(alpha=.25)
        axi.legend(fontsize=7.5)
    axes[0].set_ylabel("entry-day cohort net (bps/trade)")
    fig.suptitle("TWD-PTF-001 fig3 (verdict diagnostic) — read the carriers SEPARATELY: "
                 "mom20 (this card's main cell) fails P-BSZ-02 on all four faces,\nincluding "
                 "inner-val, and goes U-shaped on the wide ones; mom60 (the carrier L-TSM06 "
                 "claims) still passes on 3 of 4 — what decays there is magnitude, not shape",
                 fontsize=9.5)
    fig.tight_layout()
    fig.savefig(f"{FIG}/bsz_001_verdict_diag.png", dpi=140)
    plt.close(fig)
    print(f"wrote 3 figures to {FIG}/")


if __name__ == "__main__":
    main()
