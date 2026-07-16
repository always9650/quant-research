"""Pre-registered interaction-gate evaluator for the w1v5 campaign.

Design: autoresearch/btcusdt_1min_gbdt_3class_w1v5/design.md (frozen).

2x2 cells (anchor c=10bps; cell = horizon):
  v3xW0, v3xW1  <- prior round 1 TSV (btcusdt_1min_gbdt_3class, arms W0/W1)
  v5xW0         <- prior round 2 TSV (btcusdt_1min_gbdt_3class_v5, arm V5)
                   + this round's V5W0R metric-backfill rerun (hier columns)
  v5xW1         <- this round's V5W1 rows (the only new experiment)

Interaction per fold: dint(m) = [m(V5W1)-m(V5W0)] - [m(v3W1)-m(v3W0)],
all on prior-corrected metrics (AUCs on raw probs, rank-based).

Gates (GO on the hypothesis needs GI-1 AND GI-2 AND GI-3):
  GI-1  dint((auc_ovr_p1+auc_ovr_m1)/2) median > 0 and Q1 > 0
        (v3 side approximated by macro_auc — pre-registered, design §5.3)
  GI-2  dint(score_ic corrected) median > 0 and Q1 > 0 (all-native)
  GI-3  v5-side d(mi_lb_D corrected) median > 0 (direction-channel
        specificity; v3 side has no D-channel column, interaction carried
        by GI-2)
  G3    V5W1 median net_bps > 0 (argmax accounting, NaN = fail)
Kill criteria: K1 = recall manipulation check passes but GI-1/2/3 all fail
-> L-3C02 third confirmation, axis closed for good. K2 = GI pass, G3 dead
-> supervised-workflow-only conclusion, RL stays NoGo.

Usage:
    uv run python tools/feature_diagnostics/gbdt_3class_w1v5_gate.py
"""
from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd

GATE_C = 10
HS = [1, 5, 30, 60, 240]


def q1(x):
    return float(np.percentile(np.asarray(x, dtype=float), 25))


def med(x):
    return float(np.median(np.asarray(x, dtype=float)))


def fold_series(df, arm, h, col, c=GATE_C):
    sub = df[(df.arm == arm) & (df.horizon == h)
             & (df.threshold_bps == c)].sort_values("fold")
    assert list(sub.fold) == [0, 1, 2, 3], (arm, h, c, list(sub.fold))
    return sub[col].astype(float).to_numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tsv", default=os.path.join(
        "autoresearch", "btcusdt_1min_gbdt_3class_w1v5", "results.tsv"))
    ap.add_argument("--tsv-v3", default=os.path.join(
        "autoresearch", "btcusdt_1min_gbdt_3class", "results.tsv"))
    ap.add_argument("--tsv-v5", default=os.path.join(
        "autoresearch", "btcusdt_1min_gbdt_3class_v5", "results.tsv"))
    args = ap.parse_args()
    cur = pd.read_csv(args.tsv, sep="\t")
    dv3 = pd.read_csv(args.tsv_v3, sep="\t")
    dv5 = pd.read_csv(args.tsv_v5, sep="\t")

    print(f"# w1v5 interaction gate report (anchor c={GATE_C}bps)\n")

    # ---------- reproduction consistency assert (design §1.1) --------------
    print("## V5W0R reproduction consistency (score_ic vs prior V5, c=10)\n")
    worst = 0.0
    for h in HS:
        a = fold_series(cur, "V5W0R", h, "score_ic")
        b = fold_series(dv5, "V5", h, "score_ic")
        worst = max(worst, float(np.max(np.abs(a - b))))
    ok = worst <= 1e-5
    print(f"max |delta| across 20 cells = {worst:.2e} -> "
          f"{'PASS' if ok else '**FAIL — INVESTIGATE BEFORE READING GATES**'}\n")

    # ---------- main gate table --------------------------------------------
    print("## GI-1/2/3 + G3 (per h; dint = (v5W1-v5W0) - (v3W1-v3W0), "
          "per-fold)\n")
    print("| h | GI1 dint_auc med | Q1 | GI1 | GI2 dint_sic med | Q1 | GI2 "
          "| GI3 d_miD med | GI3 | med net_bps | n_tr med | G3 | GO |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    gi_pass, go_cells = {}, 0
    for h in HS:
        # GI-1: v5 side native per-class AUC, v3 side macro_auc approx
        auc_w1 = (fold_series(cur, "V5W1", h, "auc_ovr_p1")
                  + fold_series(cur, "V5W1", h, "auc_ovr_m1")) / 2
        auc_w0 = (fold_series(cur, "V5W0R", h, "auc_ovr_p1")
                  + fold_series(cur, "V5W0R", h, "auc_ovr_m1")) / 2
        mac_v3w1 = fold_series(dv3, "W1", h, "macro_auc")
        mac_v3w0 = fold_series(dv3, "W0", h, "macro_auc")
        dint_auc = (auc_w1 - auc_w0) - (mac_v3w1 - mac_v3w0)
        gi1 = med(dint_auc) > 0 and q1(dint_auc) > 0
        # GI-2: all-native score_ic (v5W0 canonical = prior V5 TSV)
        sic_v5w1 = fold_series(cur, "V5W1", h, "score_ic")
        sic_v5w0 = fold_series(dv5, "V5", h, "score_ic")
        sic_v3w1 = fold_series(dv3, "W1", h, "score_ic")
        sic_v3w0 = fold_series(dv3, "W0", h, "score_ic")
        dint_sic = (sic_v5w1 - sic_v5w0) - (sic_v3w1 - sic_v3w0)
        gi2 = med(dint_sic) > 0 and q1(dint_sic) > 0
        # GI-3: v5-side direction-channel MI delta
        d_mid = (fold_series(cur, "V5W1", h, "mi_lb_D")
                 - fold_series(cur, "V5W0R", h, "mi_lb_D"))
        gi3 = med(d_mid) > 0
        # G3
        net = fold_series(cur, "V5W1", h, "net_bps")
        med_net = med(net) if np.isfinite(net).all() else float("nan")
        g3 = bool(np.isfinite(med_net) and med_net > 0)
        n_tr = int(np.median(fold_series(cur, "V5W1", h, "n_trades")))
        go = gi1 and gi2 and gi3 and g3
        go_cells += go
        gi_pass[h] = gi1 and gi2 and gi3
        print(f"| {h} | {med(dint_auc):+.4f} | {q1(dint_auc):+.4f} "
              f"| {'PASS' if gi1 else 'fail'} "
              f"| {med(dint_sic):+.4f} | {q1(dint_sic):+.4f} "
              f"| {'PASS' if gi2 else 'fail'} "
              f"| {med(d_mid):+.5f} | {'PASS' if gi3 else 'fail'} "
              f"| {med_net:+.2f} | {n_tr} | {'PASS' if g3 else 'fail'} "
              f"| {'**GO**' if go else 'NoGo'} |")
    print(f"\n**Verdict: {go_cells}/{len(HS)} GO; "
          f"GI (stat interaction) pass on "
          f"{sum(gi_pass.values())}/{len(HS)} h**\n")

    # ---------- same-metric sanity: dint(macro_auc) on all four cells ------
    print("## sanity: dint(macro_auc) — same metric on all 4 cells "
          "(checks the GI-1 v3-side approximation)\n")
    print("| h | d_v5 med | d_v3 med | dint med | dint Q1 |")
    print("|---|---|---|---|---|")
    for h in HS:
        d_v5 = (fold_series(cur, "V5W1", h, "macro_auc")
                - fold_series(cur, "V5W0R", h, "macro_auc"))
        d_v3 = (fold_series(dv3, "W1", h, "macro_auc")
                - fold_series(dv3, "W0", h, "macro_auc"))
        dint = d_v5 - d_v3
        print(f"| {h} | {med(d_v5):+.4f} | {med(d_v3):+.4f} "
              f"| {med(dint):+.4f} | {q1(dint):+.4f} |")

    # ---------- channel decomposition on the v5 side ------------------------
    print("\n## v5-side channel decomposition (W1 - W0R, per-fold median, "
          "c=10)\n")
    print("| h | d mi_lb_M (magnitude) | d mi_lb_D (direction) "
          "| d mi_corr (3-class) | d auc_p1 | d auc_m1 |")
    print("|---|---|---|---|---|---|")
    for h in HS:
        dm = med(fold_series(cur, "V5W1", h, "mi_lb_M")
                 - fold_series(cur, "V5W0R", h, "mi_lb_M"))
        dd = med(fold_series(cur, "V5W1", h, "mi_lb_D")
                 - fold_series(cur, "V5W0R", h, "mi_lb_D"))
        dc = med(fold_series(cur, "V5W1", h, "mi_corr")
                 - fold_series(cur, "V5W0R", h, "mi_corr"))
        dp = med(fold_series(cur, "V5W1", h, "auc_ovr_p1")
                 - fold_series(cur, "V5W0R", h, "auc_ovr_p1"))
        dn = med(fold_series(cur, "V5W1", h, "auc_ovr_m1")
                 - fold_series(cur, "V5W0R", h, "auc_ovr_m1"))
        print(f"| {h} | {dm:+.5f} | {dd:+.5f} | {dc:+.5f} "
              f"| {dp:+.4f} | {dn:+.4f} |")

    # ---------- manipulation check + dose-response --------------------------
    print("\n## manipulation check (W1 took effect; raw operating point, "
          "c=10) + dose-response\n")
    print("| h | flat_frac_tr | rec+1 v5W0 | rec+1 v5W1 | ratio "
          "| n_tr v5W0 | n_tr v5W1 | ratio | rec+1 ratio v3 (prior) |")
    print("|---|---|---|---|---|---|---|---|---|")
    for h in HS:
        ff = med(fold_series(cur, "V5W1", h, "flat_frac_tr"))
        r0 = med(fold_series(cur, "V5W0R", h, "recall_p1"))
        r1_ = med(fold_series(cur, "V5W1", h, "recall_p1"))
        n0 = med(fold_series(cur, "V5W0R", h, "n_trades"))
        n1 = med(fold_series(cur, "V5W1", h, "n_trades"))
        p0 = med(fold_series(dv3, "W0", h, "recall_p1"))
        p1 = med(fold_series(dv3, "W1", h, "recall_p1"))
        print(f"| {h} | {ff:.3f} | {r0:.3f} | {r1_:.3f} "
              f"| {r1_ / max(r0, 1e-9):.1f}x | {int(n0)} | {int(n1)} "
              f"| {n1 / max(n0, 1):.1f}x | {p1 / max(p0, 1e-9):.1f}x |")

    # ---------- secondary economics -----------------------------------------
    print("\n## secondary economics (median across folds)\n")
    for col, ttl in [("net_topq_bps", "top-q same-budget net_bps"),
                     ("e2_net_bps", "E2 position-following net (total bps)")]:
        print(f"### {ttl}\n")
        piv = (cur.groupby(["horizon", "threshold_bps", "arm"])[col]
               .median().unstack("arm").round(2))
        print(piv.to_string(), "\n")
    pos = cur.groupby(["arm", "horizon", "threshold_bps"]).e2_net_bps.median()
    pos = pos[pos > 0]
    print("E2 median>0 cells:" if len(pos) else
          "No E2 cell with median > 0.")
    if len(pos):
        print(pos.round(0).to_string())

    # ---------- c=5/7 secondary GI-2 ----------------------------------------
    print("\n## secondary (non-gate): dint(score_ic) at c=5/7\n")
    print("| h | c | dint med | dint Q1 |")
    print("|---|---|---|---|")
    for c in (5, 7):
        for h in HS:
            dint = ((fold_series(cur, "V5W1", h, "score_ic", c)
                     - fold_series(dv5, "V5", h, "score_ic", c))
                    - (fold_series(dv3, "W1", h, "score_ic", c)
                       - fold_series(dv3, "W0", h, "score_ic", c)))
            print(f"| {h} | {c} | {med(dint):+.4f} | {q1(dint):+.4f} |")

    # ---------- verdict helper ----------------------------------------------
    any_gi = any(gi_pass.values())
    print(f"\n## kill-criteria pointer: "
          f"{'K2 candidate (GI passed somewhere — check G3)' if any_gi else 'K1 candidate (if manipulation check passed: L-3C02 third confirmation)'}")


if __name__ == "__main__":
    main()
