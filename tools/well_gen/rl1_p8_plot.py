"""rulelib_htf1 P8 figure: (1) family S — the volume-z median split vs its three controls, 10 cells each, against the gate-shift null;
(2) family H — the always-in volume tilt: maker delta vs taker delta, showing the improvement lives only in the maker cost regime."""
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
CC = {"volume_z": "#2a78d6", "rv_z": "#1baf7a", "absr_z": "#eda100", "volume_z_lag30": "#e87ba4"}
CL = {"volume_z": "成交量 z（測試）", "rv_z": "已實現波動 z", "absr_z": "|1-bar 報酬| z", "volume_z_lag30": "成交量 z 落後 30 bar（placebo）"}
TFC = {"4h": "#2a78d6", "1D": "#eb6834"}


def style(a):
    a.set_facecolor(SURF)
    for sp in ("top", "right"):
        a.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        a.spines[sp].set_color(GRID)
    a.tick_params(colors=INK2, labelsize=9, length=3)
    a.grid(True, color=GRID, lw=0.7, zorder=0); a.set_axisbelow(True)


def main():
    D = pd.read_csv(REP / "rl1_p8_volcond.tsv", sep="\t")
    S = D[D.family == "S"]; H = D[D.family == "H"]
    fig, ax = plt.subplots(1, 2, figsize=(13.0, 5.4), facecolor=SURF, gridspec_kw=dict(width_ratios=[1.1, 1.0], wspace=0.30))
    for a in ax:
        style(a)

    p = ax[0]
    order = ["volume_z", "absr_z", "rv_z", "volume_z_lag30"]
    rng = np.random.default_rng(7)
    p.axvline(0, color=INK2, lw=1, zorder=1)
    for i, c in enumerate(order):
        g = S[S.cond == c]; y = len(order) - 1 - i
        jit = rng.uniform(-0.15, 0.15, len(g))
        p.scatter(g.d_sharpe_gross, y + jit, s=58, c=CC[c], edgecolors=SURF, linewidths=1.4, zorder=3)
        p.plot([g.d_sharpe_gross.median()] * 2, [y - 0.3, y + 0.3], color=CC[c], lw=2.6, zorder=4)
        p.scatter(g.null_p95, y + jit, s=26, marker="|", c=INK2, zorder=2)
        n_sig = int((g.p_null < 0.005).sum())
        p.annotate(f"中位數 {g.d_sharpe_gross.median():+.2f} · Δ>0 {int((g.d_sharpe_gross>0).sum())}/10 · p<0.005 {n_sig}/10",
                   (2.05, y), fontsize=8.5, color=INK, va="center")
    p.set_yticks(range(len(order))[::-1]); p.set_yticklabels([CL[c] for c in order], fontsize=9.5)
    p.set_ylim(-0.6, len(order) - 0.4); p.set_xlim(-1.6, 3.9)
    p.set_xlabel("Δ gross Sharpe（條件高半邊 − 低半邊，各 50% bar）", fontsize=10, color=INK)
    p.set_title("條件分半：符號 10/10 全對，但只有 2/10 過預註冊的 α = 0.005", fontsize=11.5, color=INK, loc="left", pad=10)
    p.text(-1.55, -0.45, "細豎線 = 該格的 gate-shift null p95（400 抽）", fontsize=8.5, color=INK2)

    q = ax[1]
    q.axhline(0, color=INK2, lw=1, zorder=1); q.axvline(0, color=INK2, lw=1, zorder=1)
    for tf in ("4h", "1D"):
        g = H[H.tf == tf]
        q.scatter(g.d_sharpe_maker, g.d_sharpe_taker, s=np.where(g.pass_gate, 130, 52), c=TFC[tf],
                  edgecolors=SURF, linewidths=1.5, zorder=3, label=f"{tf}（大點 = 過 α_H = 0.00167）")
    for _, r in H[H.pass_gate].iterrows():
        q.annotate(f"{r.carrier}|{r.cond}", (r.d_sharpe_maker, r.d_sharpe_taker), xytext=(-6, -16),
                   textcoords="offset points", fontsize=8.5, color=INK, ha="right")
    q.fill_between([-0.02, 0.20], -0.02, -0.25, color="#eb6834", alpha=0.05, zorder=0)
    q.text(0.19, -0.225, "maker 變好、taker 變壞", fontsize=8.5, color=INK2, ha="right")
    q.set_xlabel("Δ net maker Sharpe（加權 − 同 warmup 載體）", fontsize=10, color=INK)
    q.set_ylabel("Δ net taker Sharpe", fontsize=10, color=INK)
    q.set_title("可變現性：兩格過 gate，但兩格的 taker 都是負的", fontsize=11.5, color=INK, loc="left", pad=10)
    q.legend(frameon=False, fontsize=9, loc="upper left", labelcolor=INK)

    fig.savefig(REP / "rl1_p8_volcond.png", dpi=170, facecolor=SURF, bbox_inches="tight")
    print("png written")


if __name__ == "__main__":
    main()
