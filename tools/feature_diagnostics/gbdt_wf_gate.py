"""Gate evaluation for the BTC 1MIN HGB walk-forward probe.

Reads gbdt_wf_results.tsv and applies the pre-registered triple gate
(design.md §9) per (arm, horizon) cell:
  1. median(rank_ic) > median(best_single_rank_ic)   across folds
  2. per-fold (rank_ic - best_single) diff: Q1 > 0    (IQR must not cross 0)
  3. exists c in {5,7,10}: median(net_bps) > 0        across folds

Prints a markdown gate table + median/IQR summaries for the report.
"""
from __future__ import annotations

import argparse
import numpy as np
import pandas as pd


def iqr(x):
    return float(np.percentile(x, 75) - np.percentile(x, 25))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tsv", default="autoresearch/btcusdt_1min_gbdt_wf/"
                                     "gbdt_wf_results.tsv")
    args = ap.parse_args()
    df = pd.read_csv(args.tsv, sep="\t")

    print("## Gate table (per arm x horizon; pre-registered design.md §9)\n")
    print("| arm | h | off_spec | med rank_ic | med best_single | "
          "diff med | diff Q1 | best net_bps (c) | G1 | G2 | G3 | GO? |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    n_go = 0
    for (arm, h), g in df.groupby(["arm", "horizon"]):
        # rank_ic is threshold-independent (replicated) -> dedup per fold
        per_fold = g.drop_duplicates("fold").sort_values("fold")
        ric = per_fold["rank_ic"].to_numpy(float)
        bs = per_fold["best_single_rank_ic"].to_numpy(float)
        diff = ric - bs
        g1 = np.median(ric) > np.median(bs)
        g2 = np.percentile(diff, 25) > 0
        best_net, best_c = -np.inf, None
        for c, gc in g.groupby("threshold_bps"):
            m = float(np.median(gc["net_bps"].astype(float)))
            if m > best_net:
                best_net, best_c = m, c
        g3 = best_net > 0
        go = g1 and g2 and g3
        n_go += go
        off = str(g["off_spec"].iloc[0]).lower() == "true"
        print(f"| {arm} | {h} | {'⚠' if off else ''} "
              f"| {np.median(ric):+.4f} | {np.median(bs):.4f} "
              f"| {np.median(diff):+.4f} | {np.percentile(diff, 25):+.4f} "
              f"| {best_net:+.2f} (c={best_c}) "
              f"| {'✓' if g1 else '✗'} | {'✓' if g2 else '✗'} "
              f"| {'✓' if g3 else '✗'} | {'**GO**' if go else 'NoGo'} |")
    print(f"\ncells GO: {n_go}/{df.groupby(['arm','horizon']).ngroups}")

    print("\n## Median ± IQR across folds (arm x horizon, "
          "threshold-independent metrics)\n")
    print("| arm | h | rank_ic med±IQR | ic med±IQR | best_single med±IQR |")
    print("|---|---|---|---|---|")
    for (arm, h), g in df.groupby(["arm", "horizon"]):
        p = g.drop_duplicates("fold")
        ric = p["rank_ic"].astype(float)
        ic = p["ic"].astype(float)
        bs = p["best_single_rank_ic"].astype(float)
        print(f"| {arm} | {h} | {np.median(ric):+.4f}±{iqr(ric):.4f} "
              f"| {np.median(ic):+.4f}±{iqr(ic):.4f} "
              f"| {np.median(bs):.4f}±{iqr(bs):.4f} |")

    print("\n## Two-stage decomposition (median across folds, arm A)\n")
    print("| h | c | move_frac | auc_act | auc_dir | mi_act | mi_dir | "
          "mi_null_p95(dir) | net_bps | n_trades |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    a = df[df.arm == "A"]
    for (h, c), g in a.groupby(["horizon", "threshold_bps"]):
        def med(col):
            return float(np.median(g[col].astype(float)))
        print(f"| {h} | {c} | {med('move_frac'):.3f} "
              f"| {med('auc_activity'):.4f} | {med('auc_direction'):.4f} "
              f"| {med('mi_activity'):+.5f} | {med('mi_direction'):+.5f} "
              f"| {float(g['mi_null_p95'].iloc[0]):+.5f} "
              f"| {med('net_bps'):+.2f} | {int(np.median(g['n_pred_trades']))} |")


if __name__ == "__main__":
    main()
