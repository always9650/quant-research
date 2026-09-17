"""rulelib_htf1 P4 figure (rebuilt 2026-09-17 from the committed tsv). Left: gross Sharpe across decision clocks for
arms that all carry the SAME 168h memory — the rectangular kernel swings 0.62-1.39 while the price-EMA-difference
kernel is flat 1.27-1.33; the user's fixed-bar diagonal (L=168 bars) peaks at 4h because that is where it equals 672h.
Right: the mechanism — legs per year on a log axis. The rectangular kernel's turnover explodes 16x toward 1min while
the EMA-difference kernel stays at 99-100 legs, bit-for-bit (L-RL1-02)."""
from __future__ import annotations
import sys
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.well_gen.rl1_common import REP                                     # noqa: E402
from tools.well_gen.rl1_plotlib import fig, title, save, PAL, INK, INK2, GRID   # noqa: E402

FREQS = ["1min", "15m", "1h", "4h", "1D"]
ARMS = [(("TSMOM", "L=168h"), "TSMOM 168h（矩形核）", PAL[0], "-"),
        (("MACD_scaled", "zero->168h"), "MACD 零軸 →168h（EMA 差核）", PAL[2], "-"),
        (("MACD_scaled", "cross->168h"), "MACD 金叉 →168h（EMA 差核）", PAL[3], "-"),
        (("TSMOM_diag", "L=168bars"), "TSMOM L=168 根（用戶對角線）", PAL[4], (0, (4, 2)))]
CTX = [(("TSMOM", "L=42h"), "TSMOM 42h"), (("TSMOM", "L=672h"), "TSMOM 672h")]


def series(D, key, col):
    g = D[(D.family == key[0]) & (D.arm == key[1])].set_index("freq")
    return [g.loc[f, col] for f in FREQS]


def main():
    D = pd.read_csv(REP / "rl1_p4_freqgrid.tsv", sep="\t")
    f, (p, q) = fig(2, w=13.2, h=5.3, ratios=[1.0, 1.0], wspace=0.24)
    x = range(len(FREQS))

    p.axhline(0, color=INK2, lw=1, zorder=1)
    for key, lab in CTX:
        p.plot(x, series(D, key, "sharpe_gross"), color=GRID, lw=2, marker="o", ms=4.5, zorder=2)
        p.annotate(lab, (len(FREQS) - 1, series(D, key, "sharpe_gross")[-1]), xytext=(7, 0),
                   textcoords="offset points", fontsize=8.5, color=INK2, va="center")
    for key, lab, c, ls in ARMS:
        y = series(D, key, "sharpe_gross")
        p.plot(x, y, color=c, lw=2.2, ls=ls, marker="o", ms=6.5, mec="#fcfcfb", mew=1.4, zorder=3, label=lab)
    p.annotate("同一個 168h 記憶，換時鐘就從 0.62 走到 1.39", (0, 0.62), xytext=(0.12, -0.72),
               textcoords="data", fontsize=8.5, color=INK, arrowprops=dict(arrowstyle="-", color=INK2, lw=1))
    p.set_xticks(list(x)); p.set_xticklabels(FREQS)
    p.set_xlim(-0.3, len(FREQS) - 0.3 + 0.55); p.set_ylim(-3.2, 2.0)
    p.set_xlabel("決策時鐘（K 線週期）", fontsize=10, color=INK)
    p.set_ylabel("gross Sharpe（2020–24，U9 basket）", fontsize=10, color=INK)
    title(p, "時鐘不變性不是時鐘的性質，是核的性質")
    p.legend(frameon=False, fontsize=8.5, loc="lower right", labelcolor=INK, handletextpad=0.4)

    for key, lab, c, ls in ARMS:
        y = series(D, key, "legs_per_year")
        q.plot(x, y, color=c, lw=2.2, ls=ls, marker="o", ms=6.5, mec="#fcfcfb", mew=1.4, zorder=3, label=lab)
    for i, v in enumerate(series(D, ("TSMOM", "L=168h"), "legs_per_year")):
        q.annotate(f"{v:,.0f}", (i, v), xytext=(0, 9), textcoords="offset points", ha="center", fontsize=8, color=PAL[0])
    zl = series(D, ("MACD_scaled", "zero->168h"), "legs_per_year")
    cl = series(D, ("MACD_scaled", "cross->168h"), "legs_per_year")
    q.annotate(f"零軸 {min(zl):.0f}–{max(zl):.0f}、金叉 {min(cl):.0f}–{max(cl):.0f}：五個時鐘逐位不變",
               (2, zl[2]), xytext=(0, 13), textcoords="offset points", ha="center", fontsize=8.5, color=INK)
    q.set_yscale("log"); q.set_xticks(list(x)); q.set_xticklabels(FREQS)
    q.set_xlim(-0.3, len(FREQS) - 0.7); q.set_ylim(8, 90000)
    q.set_xlabel("決策時鐘（K 線週期）", fontsize=10, color=INK)
    q.set_ylabel("每年換手腿數（log 軸）", fontsize=10, color=INK)
    title(q, "機制：矩形核在零點附近抖動，平滑核不抖")
    q.legend(frameon=False, fontsize=8.5, loc="upper right", labelcolor=INK, handletextpad=0.4)

    save(f, REP / "rl1_p4_freqgrid.png")


if __name__ == "__main__":
    main()
