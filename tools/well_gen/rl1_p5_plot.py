"""rulelib_htf1 P5 figure (rebuilt 2026-09-17 from the committed tsv). Left: the conventional bar parameters RSI(14) /
SMA20 / Bollinger(20,2) plotted at the equivalent lookback L* they actually imply on each clock — they only survive
where L* lands in the 60-800h plateau (1D / 4h), which is claim (a). Right: the refutation of claim (b) — after
scaling every arm so that L* = 168h, the return-EMA and SMA-distance kernels turn over like the boxcar kernel
(4,698 / 4,238 vs 4,992 legs at 1min) while Bollinger BREAKOUT stays at 60-82 legs, because it is a hysteresis state
machine, not a smooth kernel (L-RL1-03)."""
from __future__ import annotations
import sys
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.well_gen.rl1_common import REP                                             # noqa: E402
from tools.well_gen.rl1_plotlib import fig, title, plateau_band, save, PAL, INK, INK2, GRID   # noqa: E402

FREQS = ["1min", "15m", "1h", "4h", "1D"]
TREND = [("rsi_trend", "RSI(14)：報酬 EMA", PAL[0]), ("boll_trend", "SMA20 距離", PAL[1]),
         ("boll_breakout", "布林突破(20,2)：遲滯", PAL[2])]


def main():
    D = pd.read_csv(REP / "rl1_p5_retail_kernel.tsv", sep="\t")
    P4 = pd.read_csv(REP / "rl1_p4_freqgrid.tsv", sep="\t")
    f, (p, q) = fig(2, w=13.2, h=5.3, ratios=[1.05, 1.0], wspace=0.25)
    x = range(len(FREQS))

    plateau_band(p, y=1.80)
    p.axhline(0, color=INK2, lw=1, zorder=1)
    for arm, lab, c in TREND:
        g = D[(D.family == "fixed") & (D.arm == arm)].set_index("freq").loc[FREQS]
        p.plot(g.eq_hours, g.sharpe_gross, color=c, lw=2, zorder=3, label=lab)
        for fq, r in g.iterrows():
            filled = bool(r.econ_gate)
            p.scatter([r.eq_hours], [r.sharpe_gross], s=78, c=c if filled else "#fcfcfb",
                      edgecolors=c, linewidths=1.8, zorder=4)
            if arm == "boll_breakout" and fq in ("1min", "1D"):
                p.annotate(fq, (r.eq_hours, r.sharpe_gross), xytext=(0, -17) if fq == "1min" else (11, 0),
                           textcoords="offset points", ha="center" if fq == "1min" else "left",
                           va="center", fontsize=8.5, color=INK2)
    p.set_xscale("log"); p.set_xlim(0.15, 1400); p.set_ylim(-4.6, 2.35)
    p.set_xticks([0.25, 1, 4, 18, 76, 168, 432]); p.set_xticklabels(["0.25", "1", "4", "18", "76", "168", "432"])
    p.set_xlabel("該時鐘上實際的等效回看 L*（小時，log 軸；每條線由左至右 = 1min → 1D）", fontsize=10, color=INK)
    p.set_ylabel("gross Sharpe（2020–24，U9 basket）", fontsize=10, color=INK)
    title(p, "(a) 成立：常規參數只在 L* 落進高原時存活")
    p.text(0.17, 1.90, "實心 = 過 econ gate（僅 1D / 4h 的六格）\n1min 落圖外：RSI −8.3、SMA20 −6.8\n散戶反轉方向 rsi_mr / boll_mr 沒有 L*，五週期 0/10", fontsize=8.5, color=INK2, va="top")
    p.legend(frameon=False, fontsize=8.5, loc="lower right", labelcolor=INK, handletextpad=0.4)

    for key, lab in ((("TSMOM", "L=168h"), "TSMOM 168h（矩形核，P4）"), (("MACD_scaled", "zero->168h"), "MACD 零軸 →168h（EMA 差核，P4）")):
        g = P4[(P4.family == key[0]) & (P4.arm == key[1])].set_index("freq").loc[FREQS]
        q.plot(x, g.legs_per_year, color=GRID, lw=2.4, ls=(0, (4, 2)), zorder=2)
        q.annotate(lab, (0, g.legs_per_year.iloc[0]), xytext=(6, 10), textcoords="offset points", fontsize=8.5, color=INK2)
    for arm, lab, c in TREND:
        g = D[(D.family == "scaled168h") & (D.arm == arm)].set_index("freq").loc[FREQS]
        q.plot(x, g.legs_per_year, color=c, lw=2.2, marker="o", ms=6.5, mec="#fcfcfb", mew=1.4, zorder=3, label=lab)
        q.annotate(f"{g.legs_per_year.iloc[0]:,.0f}", (0, g.legs_per_year.iloc[0]), xytext=(-8, 0),
                   textcoords="offset points", ha="right", va="center", fontsize=8.5, color=c)
    q.set_yscale("log"); q.set_xticks(list(x)); q.set_xticklabels(FREQS)
    q.set_xlim(-0.75, len(FREQS) - 0.7); q.set_ylim(20, 30000)
    q.set_xlabel("決策時鐘（三條臂都已縮放到 L* = 168h）", fontsize=10, color=INK)
    q.set_ylabel("每年換手腿數（log 軸）", fontsize=10, color=INK)
    title(q, "(b) 推翻：常規參數不等於時鐘不敏感核")
    q.legend(frameon=False, fontsize=8.5, loc="lower left", labelcolor=INK, handletextpad=0.4)

    save(f, REP / "rl1_p5_retail_kernel.png")


if __name__ == "__main__":
    main()
