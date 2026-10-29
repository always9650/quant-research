"""Figures for the FX1H-EVT-001 brief: handoff t-stat heatmaps and exit-poll follow returns vs null band."""
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
RUNS, OUT = ROOT / "runs", ROOT / "reports"
HO = ["asia_open", "tpe14_ils_eu", "europe_open", "ny_open", "us_equity_open"]
PR = ["EURUSD", "GBPUSD", "JPY", "ILS", "KRW", "MXN"]
EXCLUDE = {"IDR", "BRL"}   # stale yfinance quotes around the events


def heatmap():
    c = pd.read_csv(RUNS / "t0_cells.tsv", sep="\t")
    c = c[c.variant == "adj"]
    titles = {0: "gap 0: drift→P(h)→+3h", -1: "drift ends h−1h (no shared quote)", 1: "skip first hour (h+1h→h+3h)"}
    fig, axs = plt.subplots(1, 3, figsize=(13, 3.6), sharey=True)
    for ax, gap in zip(axs, (0, -1, 1)):
        m = c[c.gap == gap].pivot(index="pair", columns="handoff", values="t").loc[PR, HO]
        im = ax.imshow(m.values, cmap="RdBu", vmin=-4.5, vmax=4.5)
        for i in range(len(PR)):
            for j in range(len(HO)):
                v = m.values[i, j]
                ax.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=8, color="white" if abs(v) > 3 else "black")
        ax.set_xticks(range(len(HO)), [h.replace("_", "\n") for h in HO], fontsize=7)
        ax.set_yticks(range(len(PR)), PR, fontsize=8)
        ax.set_title(titles[gap], fontsize=9)
    fig.colorbar(im, ax=axs, shrink=.8, label="t of corr(drift, next 3h)  (red = reversal)")
    fig.suptitle("Session-handoff reversal, 2024-01 → 2026-10, yfinance 1h, rollover-hour demeaned", fontsize=10)
    fig.savefig(OUT / "fig1_handoff_t.png", dpi=130, bbox_inches="tight")


def events():
    e = pd.read_csv(RUNS / "q3_events_1h.tsv", sep="\t")
    e = e[~e.pair.isin(EXCLUDE) & e.ev_bp.notna()]
    q = pd.read_csv(RUNS / "q3_null_quantiles.tsv", sep="\t", index_col=0)
    hz = ["f1h", "f3h", "f6h", "f24h", "f48h"]
    x = np.arange(len(hz))
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.fill_between(x, q.loc[.05, hz], q.loc[.95, hz], color="0.85", label="null: any 1h move >3× normal, p5–p95")
    ax.fill_between(x, q.loc[.25, hz], q.loc[.75, hz], color="0.65", label="null p25–p75")
    ax.plot(x, q.loc[.5, hz], color="0.3", lw=1, label="null median")
    for kind, mk in (("open", "o"), ("weekend", "s")):
        s = e[(e.kind == kind) & (e.signal == 1)]
        for _, r in s.iterrows():
            ax.plot(x, r[hz].astype(float), marker=mk, ms=4, lw=.8, alpha=.8,
                    color="#c0392b" if kind == "open" else "#2471a3")
        ax.plot([], [], marker=mk, color="#c0392b" if kind == "open" else "#2471a3",
                label=f"signal fired, {'FX open' if kind == 'open' else 'weekend gap'} (n={len(s)})")
    ns = e[e.signal == 0]
    ax.scatter(np.tile(x, len(ns)), ns[hz].astype(float).values.ravel(), s=8, color="0.45", marker="x", label=f"no signal (n={len(ns)})")
    ax.axhline(0, color="k", lw=.5)
    ax.set_xticks(x, ["+1h", "+3h", "+6h", "+24h", "+48h"])
    ax.set_ylim(-280, 380)
    ax.set_ylabel("follow-direction return after entry, bp")
    ax.set_title("Election exit polls / first results: follow the first move? (hand-picked events, see caveats)", fontsize=9)
    ax.legend(fontsize=7, loc="upper left")
    fig.savefig(OUT / "fig2_exitpoll_follow.png", dpi=130, bbox_inches="tight")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    heatmap()
    events()
