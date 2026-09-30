#!/usr/bin/env python
"""btcusdt_1min_fbtime — the three standard campaign figures.

  fig1  pooled cumulative net (bps) A vs B1 vs B2 against a sign-flip null
        band (the null answers "is the A-vs-B gap bigger than reshuffling
        noise", not "is the strategy profitable")
  fig2  per-fold bars, chain_med and chain_q1, A vs B1 vs B2
  fig3  verdict diagnostic: per-event B2-A shift on the 336 fallback
        events, and that shift against the 300 s adverse move it prices in
"""
from __future__ import annotations

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT = os.path.join("autoresearch", "btcusdt_1min_fbtime")
REP = os.path.join(OUT, "reports")
EV = os.path.join(OUT, "results_stage1_events.tsv")
SEED = 20_260_930
VAR = [("net_chain", "A  exit-minute (frozen)", "#1f77b4"),
       ("net_chain_b1", "B1 t_d price, exit-minute spread", "#ff7f0e"),
       ("net_chain_b2", "B2 t_d price + t_d spread", "#d62728")]


def main():
    os.makedirs(REP, exist_ok=True)
    m = pd.read_csv(EV, sep="\t").sort_values(["fold", "pos"])
    num = {c: pd.to_numeric(m[c], errors="coerce") for c, _, _ in VAR}

    # ---- fig1: pooled cumulative net vs sign-flip null band
    fig, ax = plt.subplots(figsize=(9, 4.6))
    base = num["net_chain"].to_numpy(np.float64)
    ok = ~np.isnan(base)
    rng = np.random.default_rng(SEED)
    v = base[ok]
    null = np.cumsum(v * rng.choice([-1.0, 1.0], size=(400, v.size)),
                     axis=1)
    lo, hi = np.percentile(null, [5, 95], axis=0)
    x = np.arange(1, v.size + 1)
    ax.fill_between(x, lo, hi, color="grey", alpha=.25,
                    label="sign-flip null, 5-95% (n=400)")
    # B1 is drawn dashed and wider: it tracks B2 to within ~5 bps over the
    # whole pool, so a solid line of equal weight would vanish under it
    for (c, lab, col), ls, lw in zip(VAR, ("-", "--", "-"),
                                     (1.4, 2.2, 1.4)):
        ax.plot(x, np.nancumsum(num[c].to_numpy(np.float64)[ok]),
                lw=lw, ls=ls, color=col, label=lab)
    ax.set(xlabel="event (fold-ordered)", ylabel="cumulative net (bps)",
           title="BTC1M-EXE-007 fig1 — pooled cumulative maker-chain net, "
                 "fallback repricing vs null")
    ax.axhline(0, color="k", lw=.6)
    ax.legend(fontsize=7.5, loc="upper left")
    fig.tight_layout()
    fig.savefig(os.path.join(REP, "fig1_cumnet_vs_null.png"), dpi=140)
    plt.close(fig)

    # ---- fig2: per-fold median / Q1 bars
    s = pd.read_csv(os.path.join(OUT, "results_stage1.tsv"), sep="\t")
    s = s[s["fold"].astype(str).str.isdigit()].astype({"fold": int})
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    w, folds = 0.26, s["fold"].to_numpy()
    for ax, stat, name in ((axes[0], "chain_med", "median"),
                           (axes[1], "chain_q1", "Q1 (left tail)")):
        for i, (sfx, lab, col) in enumerate(
                [("", VAR[0][1], VAR[0][2]), ("_b1", VAR[1][1], VAR[1][2]),
                 ("_b2", VAR[2][1], VAR[2][2])]):
            ax.bar(folds + (i - 1) * w,
                   s[f"{stat}{sfx}"].astype(float), width=w,
                   color=col, label=lab)
        ax.axhline(0, color="k", lw=.6)
        ax.set(xlabel="fold", ylabel="bps",
               title=f"chain {name} per fold")
        ax.set_xticks(folds, [f"f{k}" for k in folds])
    axes[0].legend(fontsize=7.5)
    fig.suptitle("BTC1M-EXE-007 fig2 — per-fold chain economics, "
                 "A vs B1 vs B2", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(REP, "fig2_perfold_bars.png"), dpi=140)
    plt.close(fig)

    # ---- fig3: verdict diagnostic on the fallback subset
    fb = m[(m["ent_def60"] == 1) & (m["exit_def300"] == 0)].copy()
    d = (pd.to_numeric(fb["net_chain_b2"], errors="coerce")
         - pd.to_numeric(fb["net_chain"], errors="coerce")).dropna()
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    axes[0].hist(d, bins=60, color="#d62728", alpha=.85)
    axes[0].axvline(0, color="k", lw=.8)
    axes[0].axvline(float(d.median()), color="k", ls="--", lw=1,
                    label=f"median {float(d.median()):+.2f} bps")
    axes[0].set(xlabel="per-event B2 - A (bps)", ylabel="events",
                title=f"fallback subset shift (n={len(d)})")
    axes[0].legend(fontsize=8)
    axes[1].scatter(pd.to_numeric(fb["spread_bps"], errors="coerce"),
                    pd.to_numeric(fb["spread_bps_dec"], errors="coerce"),
                    s=9, alpha=.5, color="#1f77b4")
    lim = [0, float(np.nanpercentile(pd.to_numeric(
        fb["spread_bps"], errors="coerce"), 99))]
    axes[1].plot(lim, lim, "k--", lw=.8, label="y = x")
    axes[1].set(xlim=lim, ylim=lim, xlabel="spread @ exit minute (bps)",
                ylabel="spread @ decision minute t_d (bps)",
                title="spread relocation (B1 -> B2 term)")
    axes[1].legend(fontsize=8)
    fig.suptitle("BTC1M-EXE-007 fig3 — verdict diagnostic: where the "
                 "repricing shift comes from", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(REP, "fig3_verdict_diag.png"), dpi=140)
    plt.close(fig)

    print(f"fallback subset n={len(d)}  median {float(d.median()):+.3f}  "
          f"mean {float(d.mean()):+.3f}  "
          f"q1 {float(d.quantile(.25)):+.3f}  "
          f"q99 {float(d.quantile(.99)):+.3f}")
    print("wrote fig1/fig2/fig3 into", REP)


if __name__ == "__main__":
    main()
