"""Gate evaluation for the gbdt_hgbparam round (round 7).

Reads the four TSVs produced by gbdt_hgbparam_probe.py and prints the
pre-registered verdict (design.md sections 5-6, FROZEN 2026-07-18):

  GT-H1 (capacity gain, primary):
    1. h60: delta(score_ic) median(4 test folds) > paired delta-null p95
       AND > 0
    2. h60: per-fold delta Q1 > 0 (cross-fold consistency)
    3. h30: delta median >= 0 (transfer consistency)
  GT-H2 (qdiag wing, independent record):
    winner IQR ratio p50 < 0.90 on fold 0 AND < 0.95 on fold 1

  Decision tree: K-OF / K-R / GO-minor / GO-major (+20% relative gain on
  BOTH h -> major); the IC->bps arithmetic translation (design section 6)
  is printed alongside so the econ-immunity clause is mechanical.

Usage:
    uv run python tools/feature_diagnostics/gbdt_hgbparam_gate.py
"""
from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd

OUT_DIR = os.path.join("autoresearch", "btcusdt_1min_gbdt_hgbparam")
GTH2_F0 = 0.90
GTH2_F1 = 0.95
GO_MAJOR_REL = 0.20
PROJ_GROSS_BASE_BPS = 1.0      # gbdt_wf closure magnitude anchor
COST_BPS = 10.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=OUT_DIR)
    args = ap.parse_args()

    inner = pd.read_csv(os.path.join(args.out_dir, "results_inner.tsv"),
                        sep="\t")
    test = pd.read_csv(os.path.join(args.out_dir, "results_test.tsv"),
                       sep="\t")
    null = pd.read_csv(os.path.join(args.out_dir, "results_null.tsv"),
                       sep="\t")
    qpath = os.path.join(args.out_dir, "results_qdiag.tsv")
    qdiag = pd.read_csv(qpath, sep="\t") if os.path.exists(qpath) else None

    winner = [c for c in test.config.unique() if c != "C00"]
    assert len(winner) == 1, f"expected one winner config, got {winner}"
    winner = winner[0]

    med_inner = {c: float(inner[inner.config == c]
                          .groupby("fold")["score_ic"].first().median())
                 for c in (winner, "C00")}
    d_inner = med_inner[winner] - med_inner["C00"]

    print(f"=== gbdt_hgbparam gate (winner {winner}) ===\n")
    print(f"inner (h60, 4-fold median): winner {med_inner[winner]:+.5f} "
          f"C00 {med_inner['C00']:+.5f} delta {d_inner:+.5f}")

    deltas, meds = {}, {}
    for h in (30, 60):
        sub = test[test.horizon == h]
        w = sub[sub.config == winner].set_index("fold")["score_ic"]
        c = sub[sub.config == "C00"].set_index("fold")["score_ic"]
        d = (w - c).sort_index()
        deltas[h] = d.to_numpy(dtype=float)
        meds[h] = (float(w.median()), float(c.median()))
        print(f"test h{h}: winner med {meds[h][0]:+.5f} C00 med "
              f"{meds[h][1]:+.5f} | per-fold delta "
              + " ".join(f"{v:+.5f}" for v in deltas[h]))

    dnull = null["delta"].to_numpy(dtype=float)
    null_p95 = float(np.percentile(dnull, 95))
    null_p5 = float(np.percentile(dnull, 5))
    print(f"paired delta-null: n={len(dnull)} p5={null_p5:+.5f} "
          f"p95={null_p95:+.5f}\n")

    d60_med = float(np.median(deltas[60]))
    d60_q1 = float(np.percentile(deltas[60], 25))
    d30_med = float(np.median(deltas[30]))
    g1 = d60_med > null_p95 and d60_med > 0
    g2 = d60_q1 > 0
    g3_ = d30_med >= 0
    gth1 = g1 and g2 and g3_
    print(f"GT-H1.1 h60 delta med {d60_med:+.5f} > null p95 {null_p95:+.5f}"
          f" and > 0        : {'PASS' if g1 else 'fail'}")
    print(f"GT-H1.2 h60 per-fold delta Q1 {d60_q1:+.5f} > 0"
          f"                        : {'PASS' if g2 else 'fail'}")
    print(f"GT-H1.3 h30 delta med {d30_med:+.5f} >= 0"
          f"                            : {'PASS' if g3_ else 'fail'}")
    print(f"GT-H1 => {'PASS' if gth1 else 'FAIL'}\n")

    gth2 = None
    if qdiag is not None and (qdiag.config == winner).any():
        rw = qdiag[qdiag.config == winner].set_index("fold")["ratio_p50"]
        r0 = float(rw.get(0, np.nan))
        r1 = float(rw.get(1, np.nan))
        gth2 = (np.isfinite(r0) and r0 < GTH2_F0
                and np.isfinite(r1) and r1 < GTH2_F1)
        print(f"GT-H2 qdiag ratio: fold0 {r0:.4f} (< {GTH2_F0}) fold1 "
              f"{r1:.4f} (< {GTH2_F1}) => "
              f"{'PASS (revival condition touched — record only, tte axis '
                 'stays closed)' if gth2 else 'fail (conditional IQR not '
                 'capacity-sensitive — L-TT03 reinforced)'}\n")

    if gth1:
        rel = {h: (meds[h][0] - meds[h][1]) / abs(meds[h][1])
               for h in (30, 60)}
        major = all(r >= GO_MAJOR_REL for r in rel.values())
        verdict = "GO-major" if major else "GO-minor"
        print(f"relative gain: h30 {rel[30]:+.1%} h60 {rel[60]:+.1%} "
              f"(major threshold {GO_MAJOR_REL:.0%} on BOTH)")
        proj = PROJ_GROSS_BASE_BPS * meds[60][0] / meds[60][1]
        print(f"IC->bps translation: projected gross ~{proj:.1f}bp vs "
              f"{COST_BPS:.0f}bps cost => prior econ NoGo "
              f"{'RE-EXAMINE' if proj >= COST_BPS else 'IMMUNE'}")
        print(f"\nVERDICT: {verdict} — anchor swap per design section 7 "
              f"(HGB_KW_V2 = {winner}; historical numbers annotated "
              f"'old anchor', closed axes stay closed)")
    else:
        if d_inner <= 0:
            verdict = "K-R"
            note = ("no sampled config beats the frozen point even on "
                    "inner-val — frozen point sits on a flat region")
        else:
            verdict = "K-OF"
            note = (f"winner wins inner ({d_inner:+.5f}) but fails the "
                    f"test-side gate — overfit direction; shrinkage "
                    f"{d_inner - d60_med:+.5f}")
        print(f"VERDICT: {verdict} ({note})")
        print("=> capacity axis closed; rounds 1-6 conclusions receive "
              "the capacity-immunity endorsement (L-HP01)")


if __name__ == "__main__":
    main()
