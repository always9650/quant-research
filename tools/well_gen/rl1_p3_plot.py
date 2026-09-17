"""rulelib_htf1 P3 figure (rebuilt 2026-09-17 from the committed tsv; the original plotting code was never
version-controlled because tools/ was gitignored). Left: net maker Sharpe against equivalent lookback hours for the
five families, with the 60-800h plateau and the W1 live recipe marked. Right: the same families' correlation with W1,
which peaks at W1's own 168h and decays both ways while the tail co-occurrence stays 7-13x throughout."""
from __future__ import annotations
import sys
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.well_gen.rl1_common import REP                                   # noqa: E402
from tools.well_gen.rl1_plotlib import fig, title, plateau_band, endlabel, save, PAL, INK, INK2, GRID   # noqa: E402

FAM = [("TSMOM_H4", "TSMOM 再平衡 4h", PAL[0]), ("TSMOM_H24", "TSMOM 再平衡 24h（W1 時鐘）", PAL[1]),
       ("MACD_zero", "MACD 零軸", PAL[2]), ("MACD_cross", "MACD 金叉", PAL[3]), ("MACD_gated", "MACD 零軸分級", PAL[4])]
W1_SHARPE = 1.20                                                            # wg1 maker daily, same window (report §W1 比較)


def main():
    D = pd.read_csv(REP / "rl1_p3_sweetspot.tsv", sep="\t").sort_values("hours")
    f, (p, q) = fig(2, w=13.4, h=5.4, ratios=[1.12, 1.0], wspace=0.24)

    plateau_band(p, y=1.93)
    p.axhline(0, color=INK2, lw=1, zorder=1)
    for fam, lab, c in FAM:
        g = D[D.family == fam]
        p.plot(g.hours, g.sharpe_maker, color=c, lw=2, marker="o", ms=5.5, mec="#fcfcfb", mew=1.3, zorder=3, label=lab)
    g4 = D[D.family == "TSMOM_H4"]
    p.plot(g4.hours, g4.null_p95, color=GRID, lw=2.4, ls=(0, (4, 2)), zorder=2, label="倉位 shift null p95")
    p.scatter([168], [W1_SHARPE], s=190, marker="*", c=INK, zorder=5)
    p.annotate(f"W1 live 配方 {W1_SHARPE:+.2f}\n同框 TSMOM 168h/H24 = 1.19、corr 0.87", (168, W1_SHARPE),
               xytext=(205, 0.10), textcoords="data", fontsize=8.5, color=INK,
               arrowprops=dict(arrowstyle="-", color=INK2, lw=1))
    p.set_xscale("log"); p.set_xlim(20, 3400); p.set_ylim(-0.95, 2.05)
    p.set_xticks([24, 48, 96, 168, 336, 720, 1440, 2160])
    p.set_xticklabels(["24", "48", "96", "168", "336", "720", "1440", "2160"])
    p.set_xlabel("等效回看時數 L*（小時，log 軸；MACD 以一致率對映）", fontsize=10, color=INK)
    p.set_ylabel("net maker Sharpe（2020–24，U9 basket）", fontsize=10, color=INK)
    title(p, "甜蜜點是高原不是點：60–800h 內五個家族差 ≤ 0.4 ≈ null 帶寬")
    p.legend(frameon=False, fontsize=8.5, loc="lower right", labelcolor=INK, handletextpad=0.4, borderaxespad=0.9)

    plateau_band(q, label=False)
    for fam, lab, c in FAM:
        g = D[D.family == fam]
        q.plot(g.hours, g.corr_w1, color=c, lw=2, marker="o", ms=5, mec="#fcfcfb", mew=1.3, zorder=3)
    q.axvline(168, color=INK2, lw=1.2, ls=(0, (5, 3)), zorder=1)
    q.text(180, 0.955, "W1 自己的 L = 168h", fontsize=8.5, color=INK2)
    q.axhline(0.5, color=INK2, lw=1, ls=(0, (2, 3)), zorder=1)
    q.text(26, 0.525, "P1–P5 的 indep 門檻 corr < 0.5", fontsize=8.5, color=INK2)
    q.set_xscale("log"); q.set_xlim(20, 2600); q.set_ylim(-0.16, 1.0)
    q.set_xticks([24, 48, 96, 168, 336, 720, 1440, 2160])
    q.set_xticklabels(["24", "48", "96", "168", "336", "720", "1440", "2160"])
    q.set_xlabel("等效回看時數 L*（小時，log 軸）", fontsize=10, color=INK)
    q.set_ylabel("與 W1 的日損益相關（ts+1 日對齊）", fontsize=10, color=INK)
    title(q, "相關以 168h 為峰向兩側遞減 —— 但尾部共現全程 7–13×")
    q.text(0.02, 0.04, "相關低 ≠ 獨立：全表最差 5% 日共現 7–13×，56 格全部冗餘（配色同左圖）", transform=q.transAxes, fontsize=8.5, color=INK2)

    save(f, REP / "rl1_p3_sweetspot.png")


if __name__ == "__main__":
    main()
