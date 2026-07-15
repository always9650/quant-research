"""Pre-registered gate evaluator for the 3-class cost-aware label probe.

Design: autoresearch/btcusdt_1min_gbdt_3class/design.md (frozen).

Primary gates anchored at c=10bps; cell = (arm, horizon); GO needs all three:
  G1  median-across-folds score_ic (corrected) > median prior_rank_ic
      (prior-round continuous-label regressor, same folds)
  G2  Q1 of per-fold (score_ic - prior_rank_ic) > 0
  G3  median net_bps (argmax, fixed-h exit, 10bps RT) > 0; NaN = fail

Secondary (non-gate, reported): top-q same-budget net, E2 position-following
net across all c (pre-registered interpretation: E2>0 while G3<0 -> still
NoGo, auto-open an execution-layer follow-up case), Q-A recall/IC deltas,
dose-response check.

Usage:
    uv run python tools/feature_diagnostics/gbdt_3class_gate.py \
        --tsv autoresearch/btcusdt_1min_gbdt_3class/results.tsv
"""
from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd

GATE_C = 10


def q1(x):
    return float(np.percentile(np.asarray(x, dtype=float), 25))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tsv", default=os.path.join(
        "autoresearch", "btcusdt_1min_gbdt_3class", "results.tsv"))
    args = ap.parse_args()
    df = pd.read_csv(args.tsv, sep="\t")

    # ---------------- primary gates (c = 10bps) ----------------------------
    g = df[df.threshold_bps == GATE_C]
    print(f"# Gate report — {args.tsv} (anchor c={GATE_C}bps)\n")
    print("| arm | h | med score_ic | med prior | diff Q1 | med net_bps "
          "| n_tr med | G1 | G2 | G3 | GO |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    n_go = 0
    cells = 0
    for (a, h), sub in g.groupby(["arm", "horizon"]):
        sub = sub.sort_values("fold")
        sic = sub.score_ic.astype(float)
        pri = sub.prior_rank_ic.astype(float)
        diff = (sic - pri).tolist()
        net = sub.net_bps.astype(float)
        med_net = float(net.median()) if net.notna().all() else float("nan")
        g1 = float(sic.median()) > float(pri.median())
        g2 = q1(diff) > 0
        g3 = bool(np.isfinite(med_net) and med_net > 0)
        go = g1 and g2 and g3
        n_go += go
        cells += 1
        print(f"| {a} | {h} | {sic.median():+.4f} | {pri.median():+.4f} "
              f"| {q1(diff):+.4f} | {med_net:+.2f} "
              f"| {int(sub.n_trades.median())} "
              f"| {'PASS' if g1 else 'fail'} | {'PASS' if g2 else 'fail'} "
              f"| {'PASS' if g3 else 'fail'} | {'**GO**' if go else 'NoGo'} |")
    print(f"\n**Verdict: {n_go}/{cells} GO**\n")

    # ---------------- v5 campaign: junk-dimension kill criterion -----------
    # Only active when the TSV contains a JUNK arm (v5 campaign, design
    # autoresearch/btcusdt_1min_gbdt_3class_v5/design.md): the V5 gain over
    # the prior-round W0 baseline must clearly exceed the JUNK arm's gain
    # (94 real + 45 fake dims), else it is a high-dimension artifact
    # (L-KEMB-03) and the campaign closes regardless of G1/G2.
    if "JUNK" in set(df.arm):
        print("## junk-dimension control (c=10; delta = score_ic - prior "
              "per fold)\n")
        print("| h | med dV5 | med dJUNK | dV5 - dJUNK | verdict |")
        print("|---|---|---|---|---|")
        for h in sorted(g.horizon.unique()):
            v5 = g[(g.arm == "V5") & (g.horizon == h)].sort_values("fold")
            jk = g[(g.arm == "JUNK") & (g.horizon == h)].sort_values("fold")
            if not len(v5) or not len(jk):
                print(f"| {h} | n/a | n/a | n/a | (missing arm) |")
                continue
            dv5 = float((v5.score_ic - v5.prior_rank_ic).median())
            djk = float((jk.score_ic - jk.prior_rank_ic).median())
            ok = dv5 > djk
            print(f"| {h} | {dv5:+.4f} | {djk:+.4f} | {dv5 - djk:+.4f} "
                  f"| {'PASS' if ok else '**ARTIFACT**'} |")
        print()

    # ---------------- secondary: top-q same-budget -------------------------
    print("## top-q same-budget net_bps (median across folds)\n")
    piv = (g.groupby(["horizon", "arm"]).net_topq_bps.median()
             .unstack("arm").round(2))
    print(piv.to_string(), "\n")

    # ---------------- secondary: E2 across thresholds ----------------------
    print("## E2 position-following net (bps, total per test window; "
          "median across folds)\n")
    piv = (df.groupby(["horizon", "threshold_bps", "arm"]).e2_net_bps.median()
             .unstack("arm").round(0))
    print(piv.to_string(), "\n")
    pos = df.groupby(["arm", "horizon", "threshold_bps"]).e2_net_bps.median()
    pos = pos[pos > 0]
    if len(pos):
        print("E2 median > 0 cells (pre-registered rule: still NoGo, "
              "open execution-layer follow-up):")
        print(pos.round(0).to_string(), "\n")
    else:
        print("No E2 cell with median > 0 — cheapest-execution accounting "
              "also negative.\n")

    # ---------------- Q-A: recall / IC deltas vs W0 ------------------------
    print("## Q-A — recall(+1) and corrected score_ic, arm vs W0 "
          "(c=10, median across folds)\n")
    m = (g.groupby(["horizon", "arm"])
           .agg(rec_p1=("recall_p1", "median"),
                sic=("score_ic", "median"),
                mi_corr=("mi_corr", "median"),
                flat=("flat_frac_tr", "median")).round(4))
    print(m.to_string(), "\n")

    # ---------------- null / posctrl sanity ---------------------------------
    print("## probe validity (W0 x fold0 calibration)\n")
    v = (df.groupby(["horizon", "threshold_bps"])
           .agg(mi_null_p95=("mi_null_p95", "first"),
                sic_null_p95=("sic_null_p95", "first"),
                mi_posctrl=("mi_posctrl", "first")).round(5))
    print(v.to_string())


if __name__ == "__main__":
    main()
