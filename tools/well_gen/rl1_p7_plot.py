"""rulelib_htf1 P7 figure: (1) maker Sharpe of every volume arm against the price-only TSMOM(168h) reference,
(2) the volume-median split of the trend carrier vs its gate-shift null, with the realised-vol gate as the attribution control."""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.sans-serif": ["Heiti TC", "Arial Unicode MS", "DejaVu Sans"], "axes.unicode_minus": False})

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.well_gen.rl1_common import REP   # noqa: E402

SURF = "#fcfcfb"; INK = "#1c1c1a"; INK2 = "#5c5c58"; GRID = "#e4e4df"
C4, C1D, CG = "#2a78d6", "#eb6834", "#1baf7a"


def style(a):
    a.set_facecolor(SURF)
    for sp in ("top", "right"):
        a.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        a.spines[sp].set_color(GRID)
    a.tick_params(colors=INK2, labelsize=9, length=3)
    a.grid(True, color=GRID, lw=0.7, zorder=0); a.set_axisbelow(True)


def main():
    D = pd.read_csv(REP / "rl1_p7_volume.tsv", sep="\t")
    G = pd.read_csv(REP / "rl1_p7_gatenull.tsv", sep="\t")
    fig, ax = plt.subplots(1, 2, figsize=(13.2, 5.6), facecolor=SURF, gridspec_kw=dict(width_ratios=[1.35, 1.0], wspace=0.42))
    for a in ax:
        style(a)

    p = ax[0]
    arms = [a for a in D[D.tf == "1D"].arm.tolist() if a != "tsmom(168h)"]
    y = np.arange(len(arms))[::-1]
    for tf, c, off in (("4h", C4, 0.17), ("1D", C1D, -0.17)):
        d = D[D.tf == tf].set_index("arm")
        v = [d.loc[a, "sharpe_maker"] for a in arms]
        gated = [bool(d.loc[a, "econ_gate"]) for a in arms]
        p.scatter(v, y + off, s=[74 if g else 32 for g in gated], c=c, edgecolors=SURF, linewidths=1.5, zorder=3, label=f"{tf}（大點 = 過 econ gate）")
        p.axvline(d.loc["tsmom(168h)", "sharpe_maker"], color=c, lw=1.4, ls=(0, (5, 3)), zorder=1)
        p.text(d.loc["tsmom(168h)", "sharpe_maker"], len(arms) - 0.35, f"  純價格 REF {tf}", color=c, fontsize=8.5, ha="left", va="center")
    p.set_yticks(y); p.set_yticklabels(arms, fontsize=9)
    p.set_ylim(-0.9, len(arms) - 0.1)
    p.set_xlabel("net maker Sharpe（2020–24，U9 basket）", fontsize=10, color=INK)
    p.set_title("成交量臂 vs 純價格 TSMOM(168h)：有高有低，沒有一格過獨立 gate", fontsize=11.5, color=INK, loc="left", pad=10)
    p.legend(frameon=False, fontsize=9, loc="lower right", labelcolor=INK)

    q = ax[1]
    labs, acts, p95s, p50s, cols = [], [], [], [], []
    for _, r in G.iterrows():
        labs.append(f"{r.tf}\n{'成交量 z' if r.gate=='volume_z' else '已實現波動 z'}")
        acts.append(r.d_sharpe_gross); p95s.append(r.null_p95); p50s.append(r.null_p50)
        cols.append(C4 if r.gate == "volume_z" else CG)
    x = np.arange(len(labs))
    for i in x:
        q.plot([i, i], [p50s[i], p95s[i]], color=GRID, lw=9, solid_capstyle="round", zorder=1)
        q.plot([i - 0.17, i + 0.17], [p95s[i]] * 2, color=INK2, lw=1.4, zorder=2)
    q.scatter(x, acts, s=110, c=cols, edgecolors=SURF, linewidths=1.8, zorder=3)
    for i in x:
        q.annotate(f"{acts[i]:+.2f}", (i, acts[i]), xytext=(0, 12), textcoords="offset points", ha="center", fontsize=9, color=INK)
    q.annotate("gate-shift null 的 p50–p95 帶", (0.42, p95s[0]), xytext=(0.55, 1.02), textcoords="data", fontsize=8.5, color=INK2,
               arrowprops=dict(arrowstyle="-", color=INK2, lw=1))
    q.axhline(0, color=INK2, lw=1, zorder=1)
    q.set_xticks(x); q.set_xticklabels(labs, fontsize=9)
    q.set_xlim(-0.6, len(labs) - 0.4)
    q.set_ylabel("Δ gross Sharpe（gate 開 − gate 關，各 50% bar）", fontsize=10, color=INK)
    q.set_title("趨勢報酬集中在高成交量 bar，而且不是波動度代理", fontsize=11.5, color=INK, loc="left", pad=10)
    q.text(0.02, 0.03, "p = 0.033 / 0.030（成交量）· 0.27 / 0.63（波動度）", transform=q.transAxes, fontsize=8.5, color=INK2)

    fig.savefig(REP / "rl1_p7_volume.png", dpi=170, facecolor=SURF, bbox_inches="tight")
    print("png written")


if __name__ == "__main__":
    main()
