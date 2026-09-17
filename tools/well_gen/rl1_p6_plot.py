"""rulelib_htf1 P6 figure: (1) the independence plane — Pearson corr(W1) vs worst-5% tail co-occurrence for all 64 cells,
(2) start-date sensitivity of the tail co-occurrence for the one cell that clears the gate. Reads the P6 tsv files."""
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
COL = {"A": "#2a78d6", "B": "#eb6834", "C": "#1baf7a", "D": "#eda100"}
LAB = {"A": "A 文章規則", "B": "B 純橫斷面", "C": "C regime-only", "D": "D 中性腿（A 扣 regime）"}


def main():
    D = pd.read_csv(REP / "rl1_p6_csregime.tsv", sep="\t")
    S = pd.read_csv(REP / "rl1_p6_supp.tsv", sep="\t")
    fig, ax = plt.subplots(1, 2, figsize=(12.6, 5.2), facecolor=SURF, gridspec_kw=dict(width_ratios=[1.12, 1.0], wspace=0.28))
    for a in ax:
        a.set_facecolor(SURF)
        for sp in ("top", "right"):
            a.spines[sp].set_visible(False)
        for sp in ("left", "bottom"):
            a.spines[sp].set_color(GRID)
        a.tick_params(colors=INK2, labelsize=9, length=3)
        a.grid(True, color=GRID, lw=0.7, zorder=0)
        a.set_axisbelow(True)

    # ── panel 1: independence plane ────────────────────────────────────────
    p = ax[0]
    p.axvspan(-0.05, 0.3, color="#2a78d6", alpha=0.045, zorder=0)
    p.axhline(2.0, color=INK2, lw=1.2, ls=(0, (5, 3)), zorder=1)
    p.axvline(0.3, color=INK2, lw=1.2, ls=(0, (5, 3)), zorder=1)
    for arm in ("A", "B", "C", "D"):
        d = D[D.arm == arm]
        p.scatter(d.corr_w1, d.tail_cooc, s=np.where(d.econ_gate, 72, 30), c=COL[arm], alpha=0.9,
                  edgecolors=SURF, linewidths=1.6, zorder=3, label=LAB[arm])
    w = D[D.indep_gate].iloc[0]
    p.scatter([w.corr_w1], [w.tail_cooc], s=260, facecolors="none", edgecolors=INK, linewidths=1.6, zorder=4)
    p.annotate("1D · D · L_reg 168 / L_cs 720 / k=2\ncorr 0.01 · 共現 1.98（64 格唯一過 gate）", (w.corr_w1, w.tail_cooc),
               xytext=(0.11, 4.9), textcoords="data", fontsize=8.5, color=INK,
               arrowprops=dict(arrowstyle="-", color=INK2, lw=1))
    p.text(0.315, 1.05, "indep gate：corr < 0.3 ∧ 共現 < 2×；小點 = 未過 econ gate", fontsize=8.5, color=INK2, ha="left")
    p.set_xlabel("與 W1 的日損益相關（ts+1 日對齊）", fontsize=10, color=INK)
    p.set_ylabel("最差 5% 日共現比（× 隨機）", fontsize=10, color=INK)
    p.set_title("獨立性平面：64 cells 只有一格落進左下角", fontsize=11.5, color=INK, loc="left", pad=10)
    p.set_xlim(-0.05, 0.85); p.set_ylim(0.6, 12.0)
    p.legend(frameon=False, fontsize=9, loc="upper left", labelcolor=INK, handletextpad=0.4, borderaxespad=0.8)

    # ── panel 2: start-date sensitivity ────────────────────────────────────
    q = ax[1]
    sw = S[S.arm == "start_sweep"].copy()
    xs = list(dict.fromkeys(sw.start))
    xi = {s: i for i, s in enumerate(xs)}
    q.axhline(2.0, color=INK2, lw=1.2, ls=(0, (5, 3)), zorder=1)
    q.text(0.05, 2.08, "indep gate 門檻 2.0×", fontsize=8.5, color=INK2)
    series = [("D k=2", sw[sw.k == 2], COL["D"], "-"), ("D k=3", sw[sw.k == 3], COL["D"], (0, (4, 2)))]
    for nm, d, c, ls in series:
        y = [d[d.start == s].cooc05.iloc[0] for s in xs]
        q.plot([xi[s] for s in xs], y, color=c, lw=2, ls=ls, marker="o", ms=7, mec=SURF, mew=1.6, zorder=3, label=nm)
        q.annotate(nm, (len(xs) - 1, y[-1]), xytext=(6, 0), textcoords="offset points", fontsize=9, color=c, va="center")
    b2 = sw[sw.k == 2]
    bq = [b2[b2.start == s].cooc05_B.iloc[0] for s in xs]                # B(720,k2) 同樣本讀數
    q.plot(range(len(xs)), bq, color=COL["B"], lw=2, marker="s", ms=6.5, mec=SURF, mew=1.6, zorder=3, label="B k=2（同參數）")
    q.annotate("B k=2", (len(xs) - 1, bq[-1]), xytext=(6, 0), textcoords="offset points", fontsize=9, color=COL["B"], va="center")
    q.set_xticks(range(len(xs))); q.set_xticklabels([s[2:7] for s in xs], rotation=0)
    q.set_xlim(-0.35, len(xs) - 0.35 + 0.9); q.set_ylim(0.4, 4.2)
    q.set_xlabel("統計窗起點（終點固定 2024-12-10）", fontsize=10, color=INK)
    q.set_ylabel("最差 5% 日共現比（× 隨機）", fontsize=10, color=INK)
    q.set_title("門檻邊緣讀數的樣本脆弱性：1.98 只在預註冊起點成立", fontsize=11.5, color=INK, loc="left", pad=10)
    q.legend(frameon=False, fontsize=9, loc="lower left", labelcolor=INK)

    fig.savefig(REP / "rl1_p6_csregime.png", dpi=170, facecolor=SURF, bbox_inches="tight")
    print("png written")


if __name__ == "__main__":
    main()
