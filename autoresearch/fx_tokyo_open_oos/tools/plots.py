"""FX1H-EVT-002 standard figures (DoD 6). Reads runs/days.csv.gz written by analyze.py and the t0/*.tsv tables.

fig1  cumulative net of the descriptive fade trade (top-20% gap -1 adj drift days, executable bid/ask, P(h) -> P(h+3h))
      vs a permutation null: the same days and the same count of shorts/longs, direction shuffled across days (1000 draws)
fig2  per-year gap -1 adj corr (P3) with the median and Q1 across the 9 years
fig3  verdict diagnostic: corr and t for gap -3 .. 1, both pairs, adj and raw, with the frozen P1 / not-holding lines
Descriptive only; nothing here feeds predictions.tsv.
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze import ROOT, T0, RUNS, GAPS, cols, top20

OUT = ROOT / "reports"
PAIRS = ("EURUSD", "GBPUSD")
COLOR = {"EURUSD": "#1f5fa8", "GBPUSD": "#c0392b"}
NPERM = 1000
RNG = np.random.default_rng(20261105)


def fade_paths(df):
    """Fade P&L per top-20% gap -1 adj day (date-ordered) and NPERM null paths with the direction vector permuted."""
    dcol, ccol = cols(-1, "adj")
    top, _, _ = top20(df, dcol, ccol)
    top = top.sort_values("h_utc")
    short = (top[dcol] > 0).to_numpy()
    ls, ss = top.long_net0.to_numpy(), top.short_net0.to_numpy()
    ok = np.isfinite(ls) & np.isfinite(ss)
    short, ls, ss, dates = short[ok], ls[ok], ss[ok], top.h_utc.to_numpy()[ok]
    real = np.where(short, ss, ls)
    null = np.array([np.where(p, ss, ls) for p in (RNG.permutation(short) for _ in range(NPERM))])
    return dates, real, null


def fig1(days):
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.2), sharey=True)
    rows = []
    for ax, pair in zip(axs, PAIRS):
        dates, real, null = fade_paths(days[days.pair == pair])
        cr, cn = real.cumsum(), null.cumsum(axis=1)
        lo, mid, hi = np.percentile(cn, [5, 50, 95], axis=0)
        ax.fill_between(dates, lo, hi, color="0.85", label="null p5–p95 (direction permuted)")
        ax.plot(dates, mid, color="0.45", lw=.8, label="null median")
        ax.plot(dates, cr, color=COLOR[pair], lw=1.4, label=f"fade, top-20% gap −1 days (n={len(real)})")
        ax.axhline(0, color="k", lw=.5)
        rank = (cn[:, -1] >= cr[-1]).mean()
        ax.set_title(f"{pair}: final {cr[-1]:+.0f} bp, mean {real.mean():+.2f} bp/trade, null ≥ real {rank:.0%}", fontsize=9)
        ax.legend(fontsize=7, loc="upper left")
        rows.append(dict(pair=pair, n=len(real), mean_bp=real.mean(), final_bp=cr[-1], null_p5=lo[-1], null_p50=mid[-1],
                         null_p95=hi[-1], null_ge_real=rank))
    axs[0].set_ylabel("cumulative net bp (bid/ask, entry P(h), exit P(h+3h))")
    fig.suptitle("Fig 1 · Tokyo-open fade on top-20% drift days vs permutation null, Dukascopy 1h 2015–2023 (descriptive, not a strategy)",
                 fontsize=10)
    fig.savefig(OUT / "fig1_fade_vs_null.png", dpi=130, bbox_inches="tight")
    return pd.DataFrame(rows)


def fig2():
    y = pd.read_csv(T0 / "p3_years.tsv", sep="\t")
    y = y[y.variant == "adj"]
    years = sorted(y.year.unique())
    x = np.arange(len(years))
    fig, ax = plt.subplots(figsize=(10, 4))
    for k, pair in enumerate(PAIRS):
        s = y[y.pair == pair].set_index("year").loc[years, "corr"]
        ax.bar(x + (k - .5) * .38, s, width=.38, color=COLOR[pair], alpha=.85,
               label=f"{pair} (negative {int((s < 0).sum())}/9)")
        for q, ls, name in ((.5, "-", "median"), (.25, ":", "Q1")):
            v = s.quantile(q)
            ax.hlines(v, -.6, len(years) - .5, color=COLOR[pair], ls=ls, lw=1)
            ax.text(len(years) - .4, v, f"{pair[:3]} {name} {v:+.3f}", fontsize=7, color=COLOR[pair], va="center",
                    bbox=dict(fc="white", ec="none", pad=.5), zorder=3)
    ax.axhline(0, color="k", lw=.6)
    ax.set_xticks(x, years)
    ax.set_xlim(-.6, len(years) + 1.2)
    ax.set_ylabel("corr(drift gap −1, next 3h), adj")
    ax.set_title("Fig 2 · Per-year corr (P3: ≥ 7/9 negative years; not-holding: ≤ 5)", fontsize=10)
    ax.legend(fontsize=8, loc="lower left")
    fig.savefig(OUT / "fig2_years.png", dpi=130, bbox_inches="tight")


def fig3():
    c = pd.read_csv(T0 / "p1_cells.tsv", sep="\t")
    fig, axs = plt.subplots(1, 2, figsize=(12, 4))
    for ax, col, lines in ((axs[0], "corr", ((-.08, "P1: corr ≤ −0.08"), (-.03, "not holding: g−1 corr > −0.03"))),
                           (axs[1], "t", ((-2.5, "P1: t ≤ −2.5"),))):
        for k, pair in enumerate(PAIRS):
            for v, mk in (("adj", "o"), ("raw", "s")):
                s = c[(c.pair == pair) & (c.variant == v)].set_index("gap").loc[list(GAPS), col]
                xs = np.arange(len(GAPS)) + (k - .5) * .2
                ax.plot(xs, s, marker=mk, ls="-" if v == "adj" else "--", lw=1, ms=5, color=COLOR[pair],
                        mfc=COLOR[pair] if v == "adj" else "white", label=f"{pair} {v}")
        for val, txt in lines:
            ax.axhline(val, color="0.3", ls="--" if "P1" in txt else ":", lw=.9)
            ax.text(-.45, val, txt, fontsize=7, va="bottom", color="0.25")
        ax.axhline(0, color="k", lw=.5)
        for g in (-3, -1):   # the two gaps P1 tests
            ax.axvspan(GAPS.index(g) - .35, GAPS.index(g) + .35, color="#f4d03f", alpha=.15, lw=0)
        ax.set_xticks(range(len(GAPS)), [f"gap {g:+d}" if g else "gap 0" for g in GAPS])
        ax.set_ylabel(f"{col} (all valid days, n=1865)")
    axs[0].legend(fontsize=7, ncol=2, loc="upper left")
    axs[0].set_title("corr(drift, correction); shaded = gaps tested by P1", fontsize=9)
    axs[1].set_title("t of corr; P2 wants |corr| < 0.05 at gap +1", fontsize=9)
    fig.suptitle("Fig 3 · Verdict diagnostic: neither pair clears P1 at both gap −1 and gap −3", fontsize=10)
    fig.savefig(OUT / "fig3_diagnostic.png", dpi=130, bbox_inches="tight")


def main():
    src = RUNS / "days.csv.gz"
    if not src.exists():
        sys.exit(f"{src} missing: run tools/analyze.py first")
    days = pd.read_csv(src, parse_dates=["h_utc"])
    OUT.mkdir(exist_ok=True)
    f1 = fig1(days)
    f1.to_csv(OUT / "fig1_fade_vs_null.csv", index=False, float_format="%.4f")
    fig2()
    fig3()
    print(f1.to_string(index=False))


if __name__ == "__main__":
    main()
