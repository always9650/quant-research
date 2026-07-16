"""Pre-registered gate evaluator for the gbdt_tte (time-to-extremum) round.

Design: autoresearch/btcusdt_1min_gbdt_tte/design.md (frozen).

G0 (kill switch, from results_econ.tsv FIXED/MARG/ORACLE rows):
  G0a ORACLE e2_net median > 0 (4 finite folds)
  G0b per-fold (ORACLE - FIXED) Q1 > 0
  pass if both hold at any entry_h in {30, 60}; fail on both -> K0.
Statistical gates (6 cells = channel x {(v3,60),(v3,240),(v5,60)}):
  GT1 rank_ic_tau median > ic_null_p95 and > 0
  GT2 strat_ic median > strat_null_p95 and > 0 (kills the magnitude/vol
      proxy co-sourcing; the round's primary hypothesis readout)
Economic gate:
  GT3 TAU arm e2_net median > 0 with 4 finite folds (either entry_h)
GO = (any cell GT1 and GT2) and GT3.
Kill pointers: K0 (G0 fail), K1 (GT1 0/6, or GT1 passes but GT2 0/6 ->
label-information axis terminally closed, L-TT01), K2 (GT1+GT2 pass
somewhere, GT3 dead -> statistics-alive-economics-dead).
MI columns are secondary; any negative mi_null_p95 band is flagged and the
MI reading demoted to descriptive (L-AL02).

Usage:
    uv run python tools/feature_diagnostics/gbdt_tte_gate.py
"""
from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd

DIR = os.path.join("autoresearch", "btcusdt_1min_gbdt_tte")
CELLS = [("v3", 60), ("v3", 240), ("v5", 60)]
CHANNELS = ["tau_plus", "tau_minus"]
ENTRY_HS = [30, 60]


def med(x):
    return float(np.median(np.asarray(x, dtype=float)))


def q1(x):
    return float(np.percentile(np.asarray(x, dtype=float), 25))


def folds(df, col, **sel):
    sub = df
    for k, v in sel.items():
        sub = sub[sub[k] == v]
    sub = sub.sort_values("fold")
    assert list(sub.fold) == [0, 1, 2, 3], (sel, list(sub.fold))
    return sub[col].astype(float).to_numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=DIR)
    args = ap.parse_args()
    ds = pd.read_csv(os.path.join(args.dir, "results_stat.tsv"), sep="\t")
    de = pd.read_csv(os.path.join(args.dir, "results_econ.tsv"), sep="\t")
    dc = pd.read_csv(os.path.join(args.dir, "cosource.tsv"), sep="\t")

    print("# gbdt_tte gate report (anchor c=10bps, W=60 econ face)\n")

    # ---------------- G0 ---------------------------------------------------
    print("## G0 oracle kill switch\n")
    print("| entry_h | arm | net med | rt_net med | mean_hold | n_rt med |")
    print("|---|---|---|---|---|---|")
    g0_pass = False
    for h in ENTRY_HS:
        for arm in ["FIXED", "MARG", "ORACLE"]:
            net = folds(de, "e2_net_bps", entry_h=h, arm=arm)
            rt = folds(de, "e2_rt_net", entry_h=h, arm=arm)
            mh = folds(de, "mean_hold", entry_h=h, arm=arm)
            nr = folds(de, "n_rt", entry_h=h, arm=arm)
            print(f"| {h} | {arm} | {med(net):+.0f} | {med(rt):+.2f} "
                  f"| {med(mh):.1f} | {med(nr):.0f} |")
    print()
    for h in ENTRY_HS:
        orc = folds(de, "e2_net_bps", entry_h=h, arm="ORACLE")
        fix = folds(de, "e2_net_bps", entry_h=h, arm="FIXED")
        g0a = bool(np.isfinite(orc).all() and med(orc) > 0)
        g0b = bool(np.isfinite(orc - fix).all() and q1(orc - fix) > 0)
        g0_pass |= (g0a and g0b)
        print(f"- h{h}: G0a {'PASS' if g0a else 'fail'} "
              f"(ORACLE med {med(orc):+.0f}); G0b "
              f"{'PASS' if g0b else 'fail'} (Q1 {q1(orc - fix):+.0f})")
    print(f"\n**G0: {'PASS' if g0_pass else 'FAIL -> K0'}**\n")

    # ---------------- co-source baseline -----------------------------------
    print("## co-sourcing baseline (zero-fit, median across folds)\n")
    print("| W | channel | corr |r_W| | corr r_W | corr RV | corr +/- "
          "| censor | med tau_tr |")
    print("|---|---|---|---|---|---|---|---|")
    for W in [60, 240]:
        for ch in CHANNELS:
            sub = dc[(dc.W == W) & (dc.channel == ch)]
            if len(sub) == 0:
                continue
            print(f"| {W} | {ch} | {med(sub.corr_absr):+.4f} "
                  f"| {med(sub.corr_r):+.4f} | {med(sub.corr_rv):+.4f} "
                  f"| {med(sub.corr_tau_pm):+.4f} "
                  f"| {med(sub.censor_te):.3f} "
                  f"| {med(sub.median_tau_tr):.0f} |")

    # ---------------- statistical gates ------------------------------------
    has_stat = len(ds) > 0
    gt1_cells = gt2_cells = 0
    if has_stat:
        print("\n## GT1/GT2 per (pv, W, channel)")
        print("(GT2 strata = SIGNED r_W quintiles, design addendum A1; "
              "|r_W| variant descriptive)\n")
        print("| pv | W | ch | ic med | ic_null_p95 | GT1 | strat med "
              "| strat_null_p95 | GT2 | strat_abs med (p95) "
              "| mi med | mi_null_p95 | auc med |")
        print("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        for pv, W in CELLS:
            for ch in CHANNELS:
                sub = ds[(ds.pv == pv) & (ds.W == W) & (ds.channel == ch)]
                if len(sub) == 0:
                    continue
                ic = folds(sub, "rank_ic_tau")
                si = folds(sub, "strat_ic")
                sa = folds(sub, "strat_ic_abs")

                def band(col):
                    return med(sub[col].dropna()) \
                        if sub[col].notna().any() else float("nan")
                icn, sin = band("ic_null_p95"), band("strat_null_p95")
                san, min_ = band("strat_abs_null_p95"), band("mi_null_p95")
                mi = folds(sub, "mi_lb")
                auc = folds(sub, "macro_auc")
                gt1 = bool(np.isfinite(icn) and med(ic) > icn
                           and med(ic) > 0)
                gt2 = bool(np.isfinite(sin) and med(si) > sin
                           and med(si) > 0)
                gt1_cells += gt1
                gt2_cells += (gt1 and gt2)
                warn = " (neg band!)" if np.isfinite(min_) and min_ < 0 \
                    else ""
                print(f"| {pv} | {W} | {ch} | {med(ic):+.5f} | {icn:.5f} "
                      f"| {'PASS' if gt1 else 'fail'} | {med(si):+.5f} "
                      f"| {sin:.5f} | {'PASS' if gt2 else 'fail'} "
                      f"| {med(sa):+.5f} ({san:.5f}) "
                      f"| {med(mi):+.5f} | {min_:+.5f}{warn} "
                      f"| {med(auc):.4f} |")
        print(f"\n**GT1 {gt1_cells}/6; GT1&GT2 {gt2_cells}/6**\n")

    # ---------------- GT3 + structural -------------------------------------
    gt3 = False
    if "TAU" in set(de.arm):
        print("## GT3: TAU arm economics (v3, W=60)\n")
        print("| entry_h | TAU net med | finite | GT3 | (TAU-FIXED) Q1 "
              "| structural |")
        print("|---|---|---|---|---|---|")
        for h in ENTRY_HS:
            tau = folds(de, "e2_net_bps", entry_h=h, arm="TAU")
            fix = folds(de, "e2_net_bps", entry_h=h, arm="FIXED")
            fin = bool(np.isfinite(tau).all())
            g3_ = bool(fin and med(tau) > 0)
            gt3 |= g3_
            dq1 = q1(tau - fix) if fin else float("nan")
            struct = bool(fin and dq1 > 0 and med(tau) <= 0)
            print(f"| {h} | {med(tau):+.0f} | {fin} "
                  f"| {'PASS' if g3_ else 'fail'} | {dq1:+.0f} "
                  f"| {'YES (recorded, not filed)' if struct else 'no'} |")
        print()

    # ---------------- verdict ----------------------------------------------
    if not g0_pass:
        print("## kill pointer: K0 (oracle upper bound dead — exit-timing "
              "axis economically closed at zero tau-training cost)")
    elif has_stat:
        go = (gt2_cells > 0) and gt3
        print(f"**Verdict: {'GO' if go else 'NoGo'} "
              f"(GT1&GT2 {gt2_cells}/6, GT3 {'PASS' if gt3 else 'fail'})**")
        if gt1_cells == 0 or gt2_cells == 0:
            print("## kill pointer: K1 (tau unpredictable or co-sourced "
                  "with magnitude/vol — r_h endpoint + path-timing label "
                  "axis terminally closed, L-TT01)")
        elif not gt3:
            print("## kill pointer: K2 (statistics alive, economics dead — "
                  "supervised-workflow-only conclusion, RL stays NoGo)")


if __name__ == "__main__":
    main()
