"""HH-830 (TWD-DAT-004): the three standard figures, drawn from T0 only.

    fig_nav.png      cumulative inner-val NAV: old / full seed P10-P90 band + seed median vs 0050
    fig_folds.png    per-fold seed median (error bar P25-P75) x 3 pools, plus the per-seed fold-Q1 group
    fig_verdict.png  M seed distribution vs D1 thresholds; paired delta vs old with Delta_B and +-5 pp band

Run `summarize.py` first (reads `t0/summary.json`).

    uv run python autoresearch/hh830_e1_seed_noise/tools/figures.py
"""
from __future__ import annotations

import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
T0 = os.path.join(HERE, "..", "t0")
REP = os.path.join(HERE, "..", "reports")
POOLS = ("old", "full", "lock")
COLOR = {"old": "#2a78d6", "full": "#eb6834", "lock": "#1baf7a"}   # categorical, fixed order
LABEL = {"old": "舊池 old", "full": "修正池 full", "lock": "lock 對照"}
INK, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e3"

plt.rcParams.update({
    "font.family": ["Heiti TC", "Arial Unicode MS", "sans-serif"], "axes.unicode_minus": False,
    "font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
    "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb", "savefig.dpi": 150,
})


def fig_nav(S: dict) -> None:
    r = pd.read_csv(os.path.join(T0, "nav_daily_rank.csv.gz"), index_col="date", parse_dates=True)
    nav = (1 + r.fillna(0)).cumprod()
    fig, ax = plt.subplots(figsize=(9.5, 5))
    for p in ("old", "full"):
        cols = [c for c in nav.columns if c.startswith(f"{p}_s")]
        x = nav[cols].to_numpy()
        lo, med, hi = (np.percentile(x, q, axis=1) for q in (10, 50, 90))
        ax.fill_between(nav.index, lo, hi, color=COLOR[p], alpha=0.16, linewidth=0)
        ax.plot(nav.index, med, color=COLOR[p], lw=2)
        ax.annotate(f"{LABEL[p]} 種子中位 ×{med[-1]:.2f}（P10–P90 {lo[-1]:.2f}–{hi[-1]:.2f}）",
                    (nav.index[-1], med[-1]), xytext=(6, 8 if p == "full" else -12),
                    textcoords="offset points", color=INK, fontsize=9)
    ax.plot(nav.index, nav["bench_0050"], color=MUTED, lw=2, ls=(0, (4, 2)))
    ax.annotate(f"0050 次日 ×{nav['bench_0050'].iloc[-1]:.2f}", (nav.index[-1], nav["bench_0050"].iloc[-1]),
                xytext=(6, -4), textcoords="offset points", color=INK, fontsize=9)
    for f in S["pools"]["old"]["per_fold"][1:]:
        ax.axvline(pd.Timestamp(f["iv_dates"][0]), color=GRID, lw=1.5, zorder=0)
    for i, f in enumerate(S["pools"]["old"]["per_fold"]):
        a, b = (pd.Timestamp(d) for d in f["iv_dates"])
        ax.text(a + (b - a) / 2, 0.98, f"fold {i + 1}", transform=ax.get_xaxis_transform(),
                ha="center", va="top", color=MUTED, fontsize=9)
    ax.set_yscale("log")
    ax.set_ylabel("累積淨值（log，@58.5 bps，rank 臂 k=5）")
    ax.set_title("E1 inner-val 累積淨值：20 種子 P10–P90 帶（作為 null 帶）＋種子中位 vs 0050", loc="left", color=INK)
    ax.set_xlim(nav.index[0], nav.index[-1] + pd.Timedelta(days=260))
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=COLOR["old"], alpha=0.4),
                       plt.Rectangle((0, 0), 1, 1, color=COLOR["full"], alpha=0.4),
                       plt.Line2D([], [], color=MUTED, lw=2, ls=(0, (4, 2)))],
              labels=[LABEL["old"], LABEL["full"], "0050"], frameon=False, ncol=3,
              loc="upper left", bbox_to_anchor=(0, -0.08))
    fig.text(0.01, 0.01, "四折各自 refit、首尾相接；淨值為逐日報酬連乘（nav_daily_rank.csv.gz）。", color=MUTED, fontsize=8)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(os.path.join(REP, "fig_nav.png"), bbox_inches="tight")
    plt.close(fig)


def fig_folds(S: dict) -> None:
    groups = [f"fold {i + 1}\n{f['iv_dates'][0][:7]}～{f['iv_dates'][1][:7]}"
              for i, f in enumerate(S["pools"]["old"]["per_fold"])] + ["逐折 Q1\n（每種子四折 P25）"]
    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    w = 0.26
    xs = np.r_[np.arange(4), 4.45]
    for j, p in enumerate(POOLS):
        P = S["pools"][p]
        st = P["per_fold"] + [P["fold_q1_dist"]]
        med = np.array([s["median"] for s in st])
        err = np.array([[s["median"] - s["p25"] for s in st], [s["p75"] - s["median"] for s in st]])
        x = xs + (j - 1) * w
        ax.bar(x, med, w - 0.03, color=COLOR[p], label=LABEL[p], edgecolor="#fcfcfb", linewidth=1)
        ax.errorbar(x, med, yerr=err, fmt="none", ecolor=INK, elinewidth=1, capsize=2.5)
        ax.text(x[-1], med[-1] + err[1, -1] + 2, f"{med[-1]:+.1f}", ha="center", color=INK, fontsize=8)
        ax.text(x[1], med[1] + err[1, 1] + 2, f"{med[1]:+.1f}", ha="center", color=INK, fontsize=8)
    ax.axvline(3.73, color=GRID, lw=1.5)
    ax.axhline(0, color=MUTED, lw=1)
    ax.set_xticks(xs, groups)
    ax.set_ylabel("hold f=0 年化 %（種子中位；誤差棒 P25–P75）")
    ax.set_title("逐折讀數：三池 × 四折的 20 種子中位；右組＝D1(c) 的逐折 Q1", loc="left", color=INK)
    ax.legend(frameon=False, ncol=3, loc="upper center")
    fig.tight_layout()
    fig.savefig(os.path.join(REP, "fig_folds.png"))
    plt.close(fig)


def _strip_box(ax, data: list, colors: list, rng) -> None:
    ax.boxplot(data, positions=range(len(data)), widths=0.45, showfliers=False, whis=(10, 90),
               medianprops=dict(color=INK, lw=2), boxprops=dict(color=MUTED), whiskerprops=dict(color=MUTED),
               capprops=dict(color=MUTED))
    for i, (d, c) in enumerate(zip(data, colors)):
        ax.scatter(i + rng.uniform(-0.15, 0.15, len(d)), d, s=28, color=c, edgecolor="#fcfcfb", linewidth=1, zorder=3)


def fig_verdict(S: dict) -> None:
    rng = np.random.default_rng(0)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 5), gridspec_kw=dict(width_ratios=[3, 2]))
    _strip_box(a1, [S["pools"][p]["M"] for p in POOLS], [COLOR[p] for p in POOLS], rng)
    for y, t in ((18.1, "D1(a) 種子中位門檻 +18.1（0050 24h）"), (-8.5, "D1(b) P10 門檻 −8.5（sticky-rnd p95）")):
        a1.axhline(y, color=MUTED, lw=1.2, ls=(0, (4, 2)))
        a1.text(2.45, y + 1.2, t, ha="right", color=INK, fontsize=8.5)
    a1.axhline(49.56846, color=COLOR["old"], lw=1, ls=":")
    a1.annotate("seed 0 舊池 +49.57（原錨點）", (-0.38, 49.57), xytext=(-0.45, 30), color=INK, fontsize=8.5,
                arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8))
    for i, p in enumerate(POOLS):
        a1.scatter(i + 0.33, S["pools"][p]["B_M"], marker="D", s=46, color="#fcfcfb", edgecolor=COLOR[p], lw=2, zorder=4)
        d = S["pools"][p]["M_dist"]
        a1.text(i, d["p90"] + 9, f"中位 {d['median']:+.1f}\nP10 {d['p10']:+.1f}", ha="center", color=INK, fontsize=8.5)
    a1.set_xticks(range(3), [LABEL[p] for p in POOLS])
    a1.set_ylim(-15, 92)
    a1.set_ylabel("M＝rank 臂 hold f=0 四折中位，年化 %")
    a1.set_title("M 的 20 種子分布（點＋箱：P25–P75，鬚 P10–P90；◇＝B 組凍結配方）", loc="left", color=INK, fontsize=10)

    pv = S["paired_vs_old"]
    _strip_box(a2, [pv["full"]["delta"], pv["lock"]["delta"]], [COLOR["full"], COLOR["lock"]], rng)
    a2.axhspan(-5, 5, color=GRID, alpha=0.8, zorder=0)
    a2.axhline(0, color=MUTED, lw=1)
    for i, (p, k) in enumerate((("full", "delta_full"), ("lock", "delta_lock"))):
        v = S["B"][k]
        a2.scatter(i + 0.33, v, marker="D", s=52, color="#fcfcfb", edgecolor=COLOR[p], lw=2, zorder=4)
        a2.annotate(f"Δ_B {v:+.1f}", (i + 0.33, v), xytext=(0, 9), textcoords="offset points", ha="center", color=INK, fontsize=8.5)
        d = pv[p]
        a2.text(i, d["min"] - 4.5, f"中位 {d['median']:+.1f}  同號 {d['same_sign']}/20", ha="center", color=INK, fontsize=8.5)
    a2.set_xticks(range(2), ["Δ full − old", "Δ lock − old"])
    a2.set_ylim(-28, 30)
    a2.set_ylabel("配對 Δ_s（同種子），pp")
    a2.set_title("配對 Δ（點＋箱）、B 組 Δ_B（◇）；灰帶＝±5 pp（P3 門檻）", loc="left", color=INK, fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(REP, "fig_verdict.png"))
    plt.close(fig)


def main() -> None:
    os.makedirs(REP, exist_ok=True)
    with open(os.path.join(T0, "summary.json")) as f:
        S = json.load(f)
    fig_nav(S)
    fig_folds(S)
    fig_verdict(S)
    print("wrote", sorted(x for x in os.listdir(REP) if x.startswith("fig_")))


if __name__ == "__main__":
    main()
