"""TWD-LBL-005: the three standard plots.

    1  cumulative net@38.0 vs the same-k random-null band
    2  per-fold bar (fold median and Q1)
    3  verdict diagnostic -- the +-10% daily-limit violation rate by year,
       which is what makes the cross-track board mechanically impossible

Figures 1 and 2 re-derive their series from the exec cache rather than trusting
a cached frame, so a plot can never disagree with the reading it illustrates.
Figures 1 and 3 also read `s1_raw.json` -- figure 1 for the gate statistic it
prints in the title (`D_roll_null` rank and p), figure 3 for the per-year
violation and ratio tables -- so s1 must have been run into `--out` first.

Figure 3 covers the whole sample including the frozen span -- it is an
instrument diagnostic, not a decision reading, and is labelled as such on the
axis. Figures 1 and 2 are DEV-only.

    uv run --no-sync python autoresearch/tw_xsec_gainer_track/tools/s2_plots.py \
        --exec $HOME/hh102/cache/tw_xsec_exec.pkl --out <dir>
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from tools.tw_xsec import folds as F  # noqa: E402
from tools.tw_xsec.common import COST_TIERS  # noqa: E402

sys.path.insert(0, os.path.dirname(__file__))
from s1_track_displacement import (denominators, ew, gain_1300,  # noqa: E402
                                   load, pool, top_k)

COST = COST_TIERS["disc_28pct"]      # 38.0 bps -- the tier the card names
K = 10


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exec", dest="exec_pkl", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--start", default="2015-01-01")
    ap.add_argument("--draws", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    p, ex, _ = load(a.exec_pkl, a.start)
    den = denominators(p, ex)
    idx = p.raw_close.index
    dev = F.dev_index(idx)
    fl = F.folds(len(dev))
    pl = {t: pool(p, ex, d) for t, d in den.items()}
    R = ex["vw15"].shift(-1) / ex["vwpc"] - 1.0

    arms = {
        "cross-track board + cross-track pool (current main)": ("cross", "cross"),
        "same-track board + same-track pool (the fix)": ("same", "same"),
    }
    s = {lab: ew(top_k(gain_1300(ex, den[b]), pl[q], K), R).reindex(dev) * 1e4 - COST
         for lab, (b, q) in arms.items()}

    # ── null band: same-k random selection from the same pool ───────────────
    rng = np.random.default_rng(a.seed)
    live = (pl["same"] & R.notna()).reindex(dev)
    Rv = R.reindex(dev).to_numpy(dtype=float)
    av = live.to_numpy()
    avail = [np.flatnonzero(av[i]) for i in range(av.shape[0])]
    paths = np.full((a.draws, len(dev)), np.nan)
    for j in range(a.draws):
        pick = np.zeros_like(av)
        for i, ii in enumerate(avail):
            if ii.size:
                pick[i, rng.choice(ii, size=min(K, ii.size), replace=False)] = True
        cnt = pick.sum(axis=1)
        tot = np.where(pick, Rv, 0.0).sum(axis=1)
        d = np.divide(tot, cnt, out=np.full_like(tot, np.nan), where=cnt > 0)
        paths[j] = np.nancumsum(np.nan_to_num(d * 1e4 - COST, nan=0.0))
    lo, hi = np.percentile(paths, [5, 95], axis=0)

    # ── circular-roll band: the parent's §D null, and the demanding one. A
    # rolled real signal keeps the autocorrelation a random pick throws away,
    # so this band sits far higher than the random-k band. Plotting only the
    # latter would flatter the arm.
    OFFSETS = [o for o in range(-50, 51, 5) if o]
    score_s = gain_1300(ex, den["same"]).reindex(dev)   # roll inside DEV
    msk_s, R_dev = pl["same"].reindex(dev), R.reindex(dev)
    rpaths = np.full((len(OFFSETS), len(dev)), np.nan)
    for j, o in enumerate(OFFSETS):
        rolled = pd.DataFrame(np.roll(score_s.to_numpy(), o, axis=0),
                              index=dev,
                              columns=score_s.columns).where(score_s.notna())
        d = ew(top_k(rolled, msk_s, K), R_dev).to_numpy() * 1e4 - COST
        rpaths[j] = np.nancumsum(np.nan_to_num(d, nan=0.0))
    rlo, rhi = np.percentile(rpaths, [5, 95], axis=0)

    # ── 1. cumulative net vs null bands ─────────────────────────────────────
    fig, axx = plt.subplots(figsize=(11, 5.2))
    axx.fill_between(dev, lo, hi, color="0.75", alpha=0.6,
                     label=f"random-k null band p5-p95 (k={K}, {a.draws} draws)")
    axx.fill_between(dev, rlo, rhi, color="C4", alpha=0.22,
                     label=f"circular-roll null band p5-p95 ({len(OFFSETS)} offsets, "
                           f"parent §D) — the binding one")
    for lab, ser in s.items():
        axx.plot(dev, np.nancumsum(np.nan_to_num(ser.to_numpy(), nan=0.0)),
                 lw=1.6, label=lab)
    for f in fl:
        axx.axvline(dev[f.test][0], color="0.4", ls=":", lw=0.8)
    # The gate statistic is the median over the four TEST faces, not this
    # cumulative path -- so state it on the figure. A reader who only sees the
    # curve would read a margin the decision statistic does not support.
    with open(os.path.join(a.out, "s1_raw.json")) as fh:
        rn = json.load(fh)["D_roll_null"][f"k{K}_same"]
    axx.set_title(
        f"TWD-LBL-005  13:00 gainers board, k={K}, V leg, "
        f"cumulative net@{COST:.1f}bps (DEV only)\n"
        f"GATE STATISTIC = median of the 4 TEST faces: observed {rn['observed']:+.2f} "
        f"vs circular-roll null rank {rn['rank']}/{rn['n_total']} "
        f"(p={rn['p_one_sided']:.3f}) — "
        f"{'distinguishable' if rn['beats_all'] else 'NOT distinguishable'}",
        fontsize=10)
    axx.set_ylabel("cumulative net bps")
    axx.legend(fontsize=8, loc="upper left")
    axx.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, "fig1_cum_net_vs_null.png"), dpi=130)
    plt.close(fig)

    # ── 2. per-fold bar ─────────────────────────────────────────────────────
    per = {lab: [float(np.nanmean(ser.reindex(dev[f.test]).to_numpy(dtype=float)))
                 for f in fl] for lab, ser in s.items()}
    fig, axx = plt.subplots(figsize=(9, 4.6))
    w, xs = 0.38, np.arange(len(fl))
    for i, (lab, v) in enumerate(per.items()):
        axx.bar(xs + (i - 0.5) * w, v, w, label=lab)
        axx.axhline(np.median(v), color=f"C{i}", ls="--", lw=1.0)
        axx.axhline(sorted(v)[1], color=f"C{i}", ls=":", lw=1.0)
    axx.axhline(0, color="k", lw=0.9)
    axx.set_xticks(xs)
    axx.set_xticklabels([f"fold {f.k}\n{dev[f.test][0].date()}" for f in fl], fontsize=8)
    axx.set_ylabel(f"net@{COST:.1f} bps/day")
    axx.set_title("per-fold net (dashed = fold median, dotted = Q1 = 2nd lowest fold)")
    axx.legend(fontsize=8)
    axx.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, "fig2_per_fold.png"), dpi=130)
    plt.close(fig)

    # ── 3. verdict diagnostic ───────────────────────────────────────────────
    with open(os.path.join(a.out, "s1_raw.json")) as fh:
        rec = json.load(fh)
    v = pd.DataFrame(rec["A_limit_violation"]).pivot(index="year", columns="track",
                                                     values="viol_pct")
    ratio = pd.Series(rec["A_same_over_cross_median_by_year"]).astype(float)
    ratio.index = ratio.index.astype(int)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.6))
    v.plot(kind="bar", ax=a1, color=["C3", "C0"], width=0.8)
    a1.set_yscale("symlog", linthresh=0.01)
    a1.set_ylabel("% of board cells with |gain| > 10.5%")
    a1.set_title("the board asked for moves the exchange forbids\n"
                 "(Taiwan daily limit is +-10%)")
    a1.set_xlabel("year\n(instrument diagnostic — full sample incl. frozen\n"
                  "2025-01-01 onward; not a decision reading)", fontsize=8)
    a1.grid(alpha=0.3, axis="y")
    a1.legend(["cross-track denominator", "same-track denominator"], fontsize=8)
    a2.plot(ratio.index, ratio.values, "o-", color="C2")
    a2.axhline(1.0, color="k", lw=0.9, ls="--")
    a2.set_title("median(1min prev close / daily adjusted prev close)\n"
                 "the back-adjust factor unwinds toward its 2024 anchor")
    a2.set_ylabel("ratio")
    a2.grid(alpha=0.3)
    for x, y in zip(ratio.index, ratio.values):
        a2.annotate(f"{y:.3f}", (x, y), textcoords="offset points",
                    xytext=(0, 7), fontsize=7, ha="center")
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, "fig3_verdict_diagnostic.png"), dpi=130)
    plt.close(fig)

    print("wrote fig1_cum_net_vs_null.png fig2_per_fold.png "
          "fig3_verdict_diagnostic.png")
    print("per-fold net@38.0:", {k2: [round(x, 2) for x in v2] for k2, v2 in per.items()})


if __name__ == "__main__":
    main()
