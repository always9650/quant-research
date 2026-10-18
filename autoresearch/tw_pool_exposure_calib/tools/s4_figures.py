"""TWD-DAT-002 closure figures (the three standard plots).

fig1 cumulative book equity of mom20 on the orig vs the fixB pool, against the
     random k=10 null band. The book is the parent campaign's own overlapping-cohort
     construction, lifted verbatim from g1_rules.py:195-202 -- weight 1/(k*H) per
     open cohort, daily adj-close returns, entry cost charged on the non-rolled leg.
fig2 per-fold bars (median / Q1 marked) for orig / fixA / fixB, from stageB_raw.json.
fig3 verdict diagnostic: |displacement| per fold against the frozen B1 / B2 thresholds.

fig2 and fig3 are pure re-plots of Stage B's json and recompute nothing. fig1 needs
the daily series, which Stage B did not persist, so it re-derives it from the same
cached panels with the same seed.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from tools.tw_strong_move.common import (MIN_NAMES, PRIMARY_COST_BPS, fwd_ret,
                                         load_panels, signals, top_k)
from tools.tw_strong_move.g1_rules import MAIN_H, MAIN_K, PURGE, cohort_frames, day_net
from tools.tw_xsec.common import COST_TIERS, get_engine
from tools.tw_xsec.folds import dev_index, folds

sys.path.insert(0, os.path.dirname(__file__))
from s3_displacement import pool_variant, raw_close_panel  # noqa: E402

CAMP = os.path.join(PROJECT_ROOT, "autoresearch", "tw_pool_exposure_calib")
REPORTS = os.path.join(CAMP, "reports")
FIGS = os.path.join(CAMP, "reports", "figs")

C_ORIG, C_FIX, C_NULL = "#1f3b73", "#c2410c", "#9ca3af"


def book_equity(M: pd.DataFrame, cf: dict, ac: pd.DataFrame, k: int, H: int,
                days: pd.DatetimeIndex) -> pd.Series:
    """g1_rules.py:195-202 verbatim: overlapping-cohort day portfolio."""
    W = sum(M.shift(j).fillna(False).astype(float) for j in range(H)) / (k * H)
    book = (W.shift(1) * ac.pct_change()).sum(axis=1).reindex(days)
    entry_cost = ((COST_TIERS["no_discount"] / 1e4 + cf["slip"])
                  * (1.0 - cf["roll"].astype(float))).sum(axis=1).reindex(days).fillna(0) / (k * H)
    return (1 + (book - entry_cost).fillna(0)).cumprod()


def null_band(R: pd.DataFrame, ok: pd.DataFrame, ac: pd.DataFrame, rspc: pd.DataFrame,
              unbuy: pd.DataFrame, k: int, H: int, days: pd.DatetimeIndex,
              draws: int, seed: int) -> dict:
    """Same book construction, but the k names are drawn uniformly from the pool.

    Returns the cross-draw percentile envelope at every date. The null is drawn on
    the SAME pool as the carrier it is compared against, so the band answers "what
    would a coin flip have made on this pool", not "on some other pool".
    """
    rng = np.random.default_rng(seed)
    okv = ok.to_numpy()
    curves = np.empty((draws, len(days)))
    for i in range(draws):
        u = rng.random(okv.shape)
        u[~okv] = -1.0
        kth = -np.sort(-u, axis=1)[:, k - 1:k]
        Mi = pd.DataFrame(u >= kth, index=ok.index, columns=ok.columns) & ok
        cfi = cohort_frames(R, Mi, H, rspc, unbuy)
        curves[i] = book_equity(Mi, cfi, ac, k, H, days).to_numpy()
        if (i + 1) % 25 == 0:
            print(f"    null draw {i+1}/{draws}", flush=True)
    return {q: pd.Series(np.percentile(curves, q, axis=0), index=days) for q in (5, 50, 95)}


def fig1(eq: dict, band: dict, fold_days: list, out: str) -> None:
    fig, ax = plt.subplots(figsize=(11, 5.2))
    ax.fill_between(band[5].index, band[5], band[95], color=C_NULL, alpha=0.35,
                    lw=0, label="random k=10 null, 5–95% of draws")
    ax.plot(band[50].index, band[50], color=C_NULL, lw=1.2, ls=":", label="null median draw")
    ax.plot(eq["orig"].index, eq["orig"], color=C_ORIG, lw=1.9,
            label="mom20 on orig pool (adjusted-price ≥5 filter)")
    ax.plot(eq["fixB"].index, eq["fixB"], color=C_FIX, lw=1.4, ls="--",
            label="mom20 on fixB pool (raw prev-close ≥5 filter)")
    for d in fold_days[1:]:
        ax.axvline(d[0], color="#d1d5db", lw=0.8, zorder=0)
    for i, d in enumerate(fold_days):
        ax.text(d[len(d) // 2], ax.get_ylim()[1], f"f{i+1}", ha="center", va="top",
                fontsize=8, color="#6b7280")
    ax.set_yscale("log")
    ax.set_ylabel("cumulative book equity (log, 1.0 = start)")
    ax.set_title("TWD-DAT-002 fig1 — the two pools' equity curves are visually one line\n"
                 "mom20 k=10 H=20, sticky + slippage, 58.5 bps; overlapping-cohort book",
                 fontsize=10.5)
    ax.legend(loc="upper left", fontsize=8.5, framealpha=0.9)
    ax.grid(alpha=0.25, which="both")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def fig2(raw: dict, out: str) -> None:
    pools = ["orig", "fixA", "fixB"]
    cols = {"orig": C_ORIG, "fixA": "#0f766e", "fixB": C_FIX}
    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(4)
    w = 0.26
    for j, pl in enumerate(pools):
        v = raw["pools"][pl]["mom20_folds"]
        ax.bar(x + (j - 1) * w, v, w, color=cols[pl], label=f"mom20 / {pl}",
               edgecolor="white", lw=0.6)
    nul = raw["pools"]["orig"]["null_p95_folds"]
    for i, v in enumerate(nul):
        ax.plot([x[i] - 1.6 * w, x[i] + 1.6 * w], [v, v], color="#111827", lw=1.6,
                ls=(0, (4, 2)), label="null p95 (per fold)" if i == 0 else None)
    med, q1 = raw["pools"]["orig"]["mom20_med"], raw["pools"]["orig"]["mom20_q1"]
    ax.axhline(med, color=C_ORIG, lw=1.1, ls="-.", label=f"median of folds {med:+.1f}")
    ax.axhline(q1, color=C_ORIG, lw=1.0, ls=":", label=f"Q1 (2nd lowest fold) {q1:+.1f}")
    ax.axhline(0, color="#374151", lw=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels([f"f{i+1}" for i in range(4)])
    ax.set_ylabel("net %/yr (sticky + slippage, 58.5 bps)")
    ax.set_title("TWD-DAT-002 fig2 — per-fold readings, three pools superimposed\n"
                 "the three bars per fold are identical to printing precision", fontsize=10.5)
    ax.legend(fontsize=8.5, ncol=2)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def fig3(raw: dict, out: str, rawC: dict | None = None) -> None:
    """The verdict figure: every measured displacement against its frozen threshold.

    Two blocks. The price-floor term is the card's pre-registered axis and passes by
    two decades. The turnover term is the axis Stage C found carries the real pool
    exposure; it is exploratory (not pre-registered) but is scored on the same
    thresholds, and it breaches both.
    """
    d = raw["displacement"]
    series = [
        ("≥5 floor · null, fixA", d["fixA"]["null_disp_bps_per_trade"], "#0f766e", 2.0, "B"),
        ("≥5 floor · null, fixB", d["fixB"]["null_disp_bps_per_trade"], C_FIX, 2.0, "B"),
        ("≥5 floor · mom20, fixA", d["fixA"]["mom20_disp_bps_per_trade"], "#0f766e", 5.0, "B"),
        ("≥5 floor · mom20, fixB", d["fixB"]["mom20_disp_bps_per_trade"], C_FIX, 5.0, "B"),
    ]
    if rawC:
        c = rawC["displacement"]
        series += [
            ("turnover · null, fixT", c["fixT"]["null_disp_bps_per_trade"], "#7c3aed", 2.0, "C"),
            ("turnover · mom20, fixT", c["fixT"]["mom20_disp_bps_per_trade"], "#7c3aed", 5.0, "C"),
        ]
    FLOOR = 1e-4            # exact zeros are plotted on the floor of the log axis
    fig, ax = plt.subplots(figsize=(10.5, 5.4))
    for row, (lab, vals, col, thr, blk) in enumerate(series):
        a = np.abs(np.asarray(vals, dtype=float))
        nz = a > 0
        ax.scatter(np.where(nz, a, FLOOR), np.full(len(a), row), s=66, color=col,
                   zorder=3, marker="o", facecolors=np.where(nz, col, "none"))
        ax.plot([thr, thr], [row - 0.32, row + 0.32], color="#b91c1c", lw=2.4, zorder=4)
        ax.text(thr * 0.82, row, f"B{1 if thr == 2.0 else 2} threshold {thr:.0f} bps  ",
                va="center", ha="right", fontsize=8.5, color="#b91c1c")
        worst = a.max()
        ax.text(22, row, "PASS" if worst < thr else "FAIL", va="center", ha="left",
                fontsize=9, fontweight="bold",
                color="#15803d" if worst < thr else "#b91c1c")
    if rawC:
        ax.axhline(3.5, color="#374151", lw=1.0, ls="--")
        ax.text(6e-5, 3.42, "pre-registered axis (card §4) — passes", fontsize=8.2,
                color="#15803d", va="bottom")
        ax.text(6e-5, 3.60, "exploratory axis (Stage C) — same thresholds, breached",
                fontsize=8.2, color="#b91c1c", va="top")
    ax.axvline(FLOOR, color="#9ca3af", lw=0.8, ls=":")
    ax.set_xscale("log")
    ax.set_xlim(5e-5, 60)
    ax.set_yticks(range(len(series)))
    ax.set_yticklabels([s[0] for s in series], fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel("|displacement| per fold, bps per H-day trade (log scale); hollow = exact 0")
    ax.set_title("TWD-DAT-002 fig3 — verdict diagnostic: displacement vs the frozen kill thresholds\n"
                 "the term the card named moves 0.02 bps; the term it did not name moves 14.4 bps",
                 fontsize=10.5)
    ax.grid(axis="x", alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exec", dest="exec_pkl", default=None)
    ap.add_argument("--cache", default=None)
    ap.add_argument("--draws", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--figs-only", action="store_true",
                    help="re-plot fig2/fig3 from the json only; fig1 needs the panels")
    a = ap.parse_args()
    os.makedirs(FIGS, exist_ok=True)
    t0 = time.time()

    raw = json.load(open(os.path.join(REPORTS, "stageB_raw.json")))
    cpath = os.path.join(REPORTS, "stageC2_raw.json")
    rawC = json.load(open(cpath)) if os.path.exists(cpath) else None
    fig2(raw, os.path.join(FIGS, "fig2_per_fold_bars.png"))
    fig3(raw, os.path.join(FIGS, "fig3_verdict_diagnostic.png"), rawC)
    print(f"fig2 + fig3 written ({time.time()-t0:.0f}s)", flush=True)
    if a.figs_only:
        return

    kw = {k: v for k, v in (("exec_pkl", a.exec_pkl), ("cache", a.cache)) if v}
    p, ex = load_panels(**kw)
    print(f"panels loaded {p.adj_close.shape} ({time.time()-t0:.0f}s)", flush=True)
    raw_px = raw_close_panel(get_engine())

    pools = {"orig": pool_variant(p, ex, None, False),
             "fixB": pool_variant(p, ex, raw_px, True)}

    dev = dev_index(p.adj_close.index)
    F = folds(len(dev), PURGE)
    fold_days = [dev[f.test] for f in F]
    H, k = MAIN_H, MAIN_K
    R = fwd_ret(ex["vwpc"], p.adj_close, H)
    ac, rspc = p.adj_close, ex["rspc"]
    from tools.tw_xsec.g1_baselines import flags
    unbuy = flags(p, ex)["unbuyable"]
    sig = signals(p, ex, same_track=False)["mom20"]
    days = dev[dev >= fold_days[0][0]]

    eq, nets = {}, {}
    for name, ok in pools.items():
        day_ok = ok.sum(axis=1).ge(MIN_NAMES)
        M = top_k(sig, ok, k) & day_ok.to_numpy()[:, None]
        cf = cohort_frames(R, M, H, rspc, unbuy)
        eq[name] = book_equity(M, cf, ac, k, H, days)
        nets[name] = day_net(cf, PRIMARY_COST_BPS, True, True).reindex(days)
        print(f"  {name}: book x{eq[name].iloc[-1]:.3f} over {len(days)}d "
              f"({time.time()-t0:.0f}s)", flush=True)

    print(f"  null band, {a.draws} draws on the orig pool...", flush=True)
    band = null_band(R, pools["orig"], ac, rspc, unbuy, k, H, days, a.draws, a.seed)

    fig1(eq, band, fold_days, os.path.join(FIGS, "fig1_equity_vs_null_band.png"))

    curves = pd.DataFrame({"eq_orig": eq["orig"], "eq_fixB": eq["fixB"],
                           "null_p05": band[5], "null_p50": band[50], "null_p95": band[95],
                           "net_orig_bps": nets["orig"] * 1e4,
                           "net_fixB_bps": nets["fixB"] * 1e4})
    curves.index.name = "date"
    curves.round(6).to_csv(os.path.join(REPORTS, "fig1_curves.tsv"), sep="\t")
    summary = {
        "eq_final_orig": float(eq["orig"].iloc[-1]), "eq_final_fixB": float(eq["fixB"].iloc[-1]),
        "eq_max_abs_rel_gap": float((eq["fixB"] / eq["orig"] - 1).abs().max()),
        "null_band_final_p05": float(band[5].iloc[-1]),
        "null_band_final_p50": float(band[50].iloc[-1]),
        "null_band_final_p95": float(band[95].iloc[-1]),
        "days": len(days), "draws": a.draws, "seed": a.seed,
    }
    with open(os.path.join(REPORTS, "fig1_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print("\n=== fig1 summary ===")
    for kk, vv in summary.items():
        print(f"  {kk}: {vv}")
    print(f"\nwrote 3 figs to {FIGS} ({time.time()-t0:.0f}s total)", flush=True)


if __name__ == "__main__":
    main()
