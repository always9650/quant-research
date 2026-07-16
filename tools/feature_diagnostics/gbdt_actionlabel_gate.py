"""Pre-registered gate evaluator for the actionlabel campaign.

Design: autoresearch/btcusdt_1min_gbdt_actionlabel/design.md (frozen).

Cells (anchor c=10bps): (form, pv, h) with form in {4C,5C}, pv in {V3,V5},
h in {1,5,30,60} -> 16 gate cells. 3-class baselines are never rerun:
v3 side <- gbdt_3class round TSV (arm W0), v5 side <- gbdt_3class_v5 round
TSV (arm V5); the c=20 v3 baseline comes from this round's 3CV3 backfill.

Gates (GO = G1 and G2 and GX and G3):
  G1  score_ic median (4 folds) > same-pv 3C baseline median (h, c=10)
  G2  per-fold delta (form - 3C baseline) Q1 > 0
  GX  mi_lb_X median > x_null_p95 (exit-channel info vs the recalibrated
      K-class label-roll null; the round's primary hypothesis readout)
  G3  e2_net_bps median > 0 with all 4 folds finite (E2 = primary economic
      gate carrier this round; argmax net_bps reported as bridge only)
Kill criteria: K1 = GX 0/16 and no new G1+G2 pass beyond the 3C level ->
action-type label axis closed (L-AL01). K2 = GX or G1+G2 pass somewhere,
G3 all dead -> supervised-workflow-only conclusion, RL stays NoGo.
Follow-up trigger: any anchor cell with E2 median > 0 (4 folds finite).
Structural E2 improvement (tim down >=20% vs 3C and rt_net better) with
median net <= 0 is recorded, NOT filed.

Usage:
    uv run python tools/feature_diagnostics/gbdt_actionlabel_gate.py
"""
from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd

GATE_C = 10
HS = [1, 5, 30, 60]
FORMS = ["4C", "5C"]
PVS = ["V3", "V5"]
CFACE = [5, 20]


def med(x):
    return float(np.median(np.asarray(x, dtype=float)))


def q1(x):
    return float(np.percentile(np.asarray(x, dtype=float), 25))


def fold_series(df, arm, h, col, c=GATE_C):
    sub = df[(df.arm == arm) & (df.horizon == h)
             & (df.threshold_bps == c)].sort_values("fold")
    assert list(sub.fold) == [0, 1, 2, 3], (arm, h, c, list(sub.fold))
    return sub[col].astype(float).to_numpy()


def rt_net(df, arm, h, c=GATE_C):
    """Per-round-trip E2 net for rows lacking the e2_rt_net column."""
    net = fold_series(df, arm, h, "e2_net_bps", c)
    sw = fold_series(df, arm, h, "e2_switches", c)
    return np.where(sw >= 2, net / (sw / 2.0), np.nan)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tsv", default=os.path.join(
        "autoresearch", "btcusdt_1min_gbdt_actionlabel", "results.tsv"))
    ap.add_argument("--tsv-v3", default=os.path.join(
        "autoresearch", "btcusdt_1min_gbdt_3class", "results.tsv"))
    ap.add_argument("--tsv-v5", default=os.path.join(
        "autoresearch", "btcusdt_1min_gbdt_3class_v5", "results.tsv"))
    args = ap.parse_args()
    cur = pd.read_csv(args.tsv, sep="\t")
    dv3 = pd.read_csv(args.tsv_v3, sep="\t")
    dv5 = pd.read_csv(args.tsv_v5, sep="\t")

    def base3c(pv, h, col, c=GATE_C):
        """Same-pv 3C baseline fold series (never rerun; c=20 -> 3CV3)."""
        if pv == "V3":
            if c == 20:
                return fold_series(cur, "3CV3", h, col, c)
            return fold_series(dv3, "W0", h, col, c)
        assert c == GATE_C, "v5 baseline exists at c=10 only"
        return fold_series(dv5, "V5", h, col, c)

    def base3c_rt(pv, h, c=GATE_C):
        if pv == "V3" and c == 20:
            return fold_series(cur, "3CV3", h, "e2_rt_net", c)
        df, arm = (dv3, "W0") if pv == "V3" else (dv5, "V5")
        return rt_net(df, arm, h, c)

    print(f"# actionlabel gate report (anchor c={GATE_C}bps)\n")

    # ---------------- main gate table (16 cells) ---------------------------
    print("## G1/G2/GX/G3 per (form, pv, h)\n")
    print("| form | pv | h | sic med | 3C med | G1 | dQ1 | G2 "
          "| miX med | x_null_p95 | GX | e2 med | G3 | GO |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    gx_pass = g12_pass = go_cells = 0
    followups = []
    for form in FORMS:
        for pv in PVS:
            arm = form + pv
            for h in HS:
                sic = fold_series(cur, arm, h, "score_ic")
                base = base3c(pv, h, "score_ic")
                g1 = med(sic) > med(base)
                g2 = q1(sic - base) > 0
                mix = fold_series(cur, arm, h, "mi_lb_X")
                xnull = med(fold_series(cur, arm, h, "x_null_p95"))
                gx = bool(np.isfinite(med(mix)) and np.isfinite(xnull)
                          and med(mix) > xnull)
                e2 = fold_series(cur, arm, h, "e2_net_bps")
                g3 = bool(np.isfinite(e2).all() and med(e2) > 0)
                go = g1 and g2 and gx and g3
                gx_pass += gx
                g12_pass += (g1 and g2)
                go_cells += go
                if g3:
                    followups.append((arm, h, med(e2)))
                print(f"| {form} | {pv} | {h} | {med(sic):+.4f} "
                      f"| {med(base):+.4f} | {'PASS' if g1 else 'fail'} "
                      f"| {q1(sic - base):+.4f} | {'PASS' if g2 else 'fail'} "
                      f"| {med(mix):+.5f} | {xnull:+.5f} "
                      f"| {'PASS' if gx else 'fail'} "
                      f"| {med(e2):+.0f} | {'PASS' if g3 else 'fail'} "
                      f"| {'**GO**' if go else 'NoGo'} |")
    print(f"\n**Verdict: {go_cells}/16 GO; GX {gx_pass}/16; "
          f"G1+G2 {g12_pass}/16**\n")

    # ---------------- operating-point sanity (design §5.3) -----------------
    print("## operating-point sanity: close_pred_frac (argmax exit usage)\n")
    print("| form | pv | h | close_pred_frac med | argmax exits? |")
    print("|---|---|---|---|---|")
    for form in FORMS:
        for pv in PVS:
            for h in HS:
                cpf = med(fold_series(cur, form + pv, h, "close_pred_frac"))
                print(f"| {form} | {pv} | {h} | {cpf:.5f} "
                      f"| {'yes' if cpf >= 0.005 else '**<0.5% — never**'} |")

    # ---------------- E2 structural readout vs 3C --------------------------
    print("\n## E2 structural readout vs same-pv 3C (median across folds, "
          "c=10)\n")
    print("| form | pv | h | tim | tim 3C | dtim% | rt_net | rt_net 3C "
          "| e2 net | e2 net 3C | structural |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for form in FORMS:
        for pv in PVS:
            arm = form + pv
            for h in HS:
                tim = med(fold_series(cur, arm, h, "e2_tim"))
                tim3 = med(base3c(pv, h, "e2_tim"))
                rt = med(fold_series(cur, arm, h, "e2_rt_net"))
                rt3 = med(base3c_rt(pv, h))
                net = med(fold_series(cur, arm, h, "e2_net_bps"))
                net3 = med(base3c(pv, h, "e2_net_bps"))
                dtim = (tim - tim3) / max(tim3, 1e-9)
                struct = (dtim <= -0.20) and (rt > rt3)
                print(f"| {form} | {pv} | {h} | {tim:.3f} | {tim3:.3f} "
                      f"| {100 * dtim:+.0f}% | {rt:+.2f} | {rt3:+.2f} "
                      f"| {net:+.0f} | {net3:+.0f} "
                      f"| {'YES (recorded, not filed)' if struct else 'no'} |")

    # ---------------- c-face secondary (v3 only) ---------------------------
    print("\n## secondary (non-gate): v3 c-face dose-response\n")
    print("| form | c | h | sic med | 3C med | miX med | x_null_p95 "
          "| e2 net | tim |")
    print("|---|---|---|---|---|---|---|---|---|")
    for form in FORMS:
        for c in CFACE:
            for h in HS:
                arm = form + "V3"
                sic = med(fold_series(cur, arm, h, "score_ic", c))
                base = med(base3c("V3", h, "score_ic", c))
                mix = med(fold_series(cur, arm, h, "mi_lb_X", c))
                xn = med(fold_series(cur, arm, h, "x_null_p95", c))
                e2 = med(fold_series(cur, arm, h, "e2_net_bps", c))
                tim = med(fold_series(cur, arm, h, "e2_tim", c))
                print(f"| {form} | {c} | {h} | {sic:+.4f} | {base:+.4f} "
                      f"| {mix:+.5f} | {xn:+.5f} | {e2:+.0f} | {tim:.3f} |")

    # ---------------- Q-B: 5C exit-direction increment ---------------------
    print("\n## Q-B (non-gate): 5C exit-direction channel (c=10)\n")
    print("| pv | h | mi_lb_XD med | score_ic_full med | score_ic med "
          "| full - main |")
    print("|---|---|---|---|---|---|")
    for pv in PVS:
        arm = "5C" + pv
        for h in HS:
            xd = med(fold_series(cur, arm, h, "mi_lb_XD"))
            sf = med(fold_series(cur, arm, h, "score_ic_full"))
            si = med(fold_series(cur, arm, h, "score_ic"))
            print(f"| {pv} | {h} | {xd:+.5f} | {sf:+.4f} | {si:+.4f} "
                  f"| {sf - si:+.4f} |")

    # ---------------- argmax bridge --------------------------------------
    print("\n## bridge (non-gate): argmax fixed-h net_bps (median, c=10)\n")
    print("| h | " + " | ".join(f + p for f in FORMS for p in PVS)
          + " | 3C V3 | 3C V5 |")
    print("|---|" + "---|" * 6)
    for h in HS:
        vals = [med(fold_series(cur, f + p, h, "net_bps"))
                for f in FORMS for p in PVS]
        b3 = med(base3c("V3", h, "net_bps"))
        b5 = med(base3c("V5", h, "net_bps"))
        print(f"| {h} | " + " | ".join(f"{v:+.2f}" for v in vals)
              + f" | {b3:+.2f} | {b5:+.2f} |")

    # ---------------- verdict pointer --------------------------------------
    print()
    if followups:
        print("**Follow-up trigger fired (E2 median > 0):** "
              + ", ".join(f"{a}/h{h} ({v:+.0f})" for a, h, v in followups))
    if go_cells == 0 and gx_pass == 0 and g12_pass == 0:
        print("## kill-criteria pointer: K1 (exit info co-sourced with "
              "entry; action-type label axis closes, L-AL01)")
    elif go_cells == 0 and (gx_pass or g12_pass):
        print("## kill-criteria pointer: K2 (statistical signal without "
              "economics — supervised-workflow-only conclusion)")


if __name__ == "__main__":
    main()
