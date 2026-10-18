"""Three standard figures for the gap v3 rerun (HH-1213, design §8); reads gap_v3.py's outputs.

    uv run python -m autoresearch.tw_stock_daytrading_operator.tools.gap_v3_figs

1. cumulative net (census pool, k=10, 58.5 bps, zero slip): v1 / v3 / v3_daily vs random-10 null band p5-p95
2. per-fold bars (v1 / v3_daily / v3) with Q1 and median lines
3. verdict diagnostic: v3 per-fold vs gate 0 (both pools, both cost lines) + short gross per holding,
   v1 event-day holdings vs non-event holdings (recomputed from the same cache as gap_v3.py)
"""
from __future__ import annotations

import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from autoresearch.tw_stock_daytrading_operator.tools.gap_v3 import (CACHE, CAMPAIGN, event_mask,  # noqa: E402
                                                                    gap_v1, topk_mask)
from tools.tw_strong_move.g3_intraday_census import MIN_NAMES, am_pool, legs, load  # noqa: E402
from tools.tw_xsec.common import LEGACY_POOL, PROJECT_ROOT  # noqa: E402
from tools.tw_xsec.folds import dev_index  # noqa: E402

C1, C3, CD, CN = "#7a7a7a", "#1f6fb4", "#9ecae1", "#d9d9d9"
GAPS = (("v1", C1), ("v3_daily", CD), ("v3", C3))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=os.path.join(CAMPAIGN, "reports", "gap_v3"))
    d = ap.parse_args().dir
    daily = pd.read_pickle(os.path.join(d, "daily_zero_slip.pkl"))
    res = pd.read_csv(os.path.join(d, "gap_v3_results.tsv"), sep="\t")
    nul = np.load(os.path.join(d, "null_census_k10_58.5.npy"))
    ndays = pd.to_datetime(pd.read_csv(os.path.join(d, "null_days.tsv"), sep="\t").iloc[:, 0])

    # 1. cumulative net vs null band
    fig, ax = plt.subplots(figsize=(9, 4.5))
    cn = np.nancumsum(nul, axis=1) / 1e4
    ax.fill_between(ndays, np.percentile(cn, 5, axis=0), np.percentile(cn, 95, axis=0), color=CN,
                    label="random 10 names, p5-p95 (200 draws)")
    for g, c in GAPS:
        s = daily[f"{g}|census|10|58.5"].reindex(ndays.values).fillna(0.0)
        ax.plot(ndays, s.cumsum().to_numpy(), color=c, lw=1.4 if g != "v3_daily" else 1.0,
                ls="-" if g != "v3_daily" else "--", label=f"gap {g} top-10")
    ax.axhline(0, color="k", lw=0.6)
    ax.set_title("Short am leg, census pool, k=10, 58.5 bps, zero slip -- cumulative (sum of daily returns)")
    ax.set_ylabel("cumulative return (sum)")
    ax.legend(loc="upper left", frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(d, "fig1_cum_vs_null.png"), dpi=130)
    plt.close(fig)

    # 2. per-fold bars, Q1 / median
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.3), sharey=True)
    for ax, col, ttl in ((axes[0], "folds_zero_slip_bps", "zero slip"), (axes[1], "folds_with_slip_bps", "with slip")):
        x = np.arange(4)
        for i, (g, c) in enumerate(GAPS):
            r = res.query("gap == @g and pool == 'census' and k == 10 and cost_bps == 58.5").iloc[0]
            f = np.array([float(v) for v in r[col].split(",")])
            ax.bar(x + (i - 1) * 0.27, f, width=0.27, color=c, label=f"gap {g}")
            for q, ls in ((np.percentile(f, 25), ":"), (np.median(f), "--")):
                ax.axhline(q, color=c, ls=ls, lw=1)
        ax.axhline(0, color="k", lw=0.6)
        ax.set_xticks(x, [f"fold {i + 1}" for i in x])
        ax.set_title(ttl)
    axes[0].set_ylabel("bps / session")
    axes[0].legend(frameon=False)
    fig.suptitle("census pool, k=10, 58.5 bps per fold (dashed = median, dotted = Q1)")
    fig.tight_layout()
    fig.savefig(os.path.join(d, "fig2_folds.png"), dpi=130)
    plt.close(fig)

    # 3. verdict diagnostic
    p, ex = load(os.path.join(PROJECT_ROOT, "Datas", "tw_xsec_exec.pkl"), CACHE)
    ok = am_pool(p, ex, fixes=LEGACY_POOL)
    days = dev_index(p.adj_close.index)
    days = days[ok.sum(axis=1).ge(MIN_NAMES).reindex(days).fillna(False).to_numpy()]
    m1 = topk_mask(gap_v1(p), ok, 10).loc[days]
    ev = event_mask(p).loc[days]
    r = -legs(p, ex)["am"].loc[days] * 1e4
    h_ev, h_non = r.where(m1 & ev).stack().to_numpy(), r.where(m1 & ~ev).stack().to_numpy()

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={"width_ratios": [1.2, 1]})
    ax = axes[0]
    combos = [(pn, c) for pn in ("census", "double_sided") for c in (43.5, 58.5)]
    for j, (pn, c) in enumerate(combos):
        r3 = res.query("gap == 'v3' and pool == @pn and k == 10 and cost_bps == @c").iloc[0]
        f = np.array([float(v) for v in r3.folds_zero_slip_bps.split(",")])
        ax.scatter(np.full(4, j), f, color=C3, s=22, zorder=3)
        ax.scatter([j], [np.median(f)], marker="_", s=600, color="k", zorder=4)
    ax.axhline(0, color="#b40000", lw=1, label="gate: four-fold median > 0")
    ax.set_xticks(range(len(combos)), [f"{pn}\n@{c}" for pn, c in combos])
    ax.set_ylabel("bps / session, zero slip")
    ax.set_title("gap v3, k=10: folds (dots) and median (bar) vs gate")
    ax.legend(frameon=False, loc="lower right")
    ax = axes[1]
    bins = np.linspace(-1500, 1500, 61)
    ax.hist(np.clip(h_non, bins[0], bins[-1]), bins=bins, density=True, color=CN, label=f"non-event (n={len(h_non)})")
    ax.hist(np.clip(h_ev, bins[0], bins[-1]), bins=bins, density=True, color=C3, alpha=0.8,
            label=f"event day (n={len(h_ev)})")
    for v, c in ((h_non.mean(), C1), (h_ev.mean(), C3)):
        ax.axvline(v, color=c, ls="--", lw=1)
    ax.set_xlabel("short gross per holding, bps (clipped at +-1500)")
    ax.set_title("v1 top-10 holdings, census pool (dashed = mean)")
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(os.path.join(d, "fig3_verdict_diag.png"), dpi=130)
    plt.close(fig)
    print(f"event n={len(h_ev)} mean {h_ev.mean():+.1f} | non-event n={len(h_non)} mean {h_non.mean():+.1f} | wrote {d}")


if __name__ == "__main__":
    main()
