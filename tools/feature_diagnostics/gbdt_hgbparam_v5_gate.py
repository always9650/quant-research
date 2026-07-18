"""Gate evaluation for the round-8 {HGB hyperparameter x v5} interaction
probe. Reads the four results TSVs written by gbdt_hgbparam_v5_probe.py plus
the frozen prior-round literals and prints the pre-registered verdict
(design.md sections 5-6, FROZEN 2026-07-18).

  GT-V2 (main gate, champion vs champion; GO needs all four):
    1. h60: paired delta med (v5_tuned - v3_C00, 4 test folds) > null p95
       and > 0
    2. h60: per-fold delta Q1 > 0
    3. h30: delta med >= 0
    4. selection-artifact exclusion: h60 [v5_tuned - v5_C00] med
       > [junk_tuned - junk_C00] med
  GT-V1 (interaction, record-only):
    I_k = [sic(v5, winner_v5) - sic(v5, C00)]
        - [sic(v3, H22) - sic(v3, C00)], h60 per fold.
  GT-Q (qdiag, record-only): winner-on-v5 ratio_p50 fold0 < 0.90 and
    fold1 < 0.95.
  GO tiers: relative gain = delta_med / v3_C00_med per h; minor < +20%,
    major >= +20% on both h.

Usage:
    uv run python tools/feature_diagnostics/gbdt_hgbparam_v5_gate.py
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gbdt_hgbparam_probe as h7
import gbdt_hgbparam_v5_probe as p8

OUT = p8.OUT_DIR


def _fold_map(frozen, h):
    return {k: float(frozen[(h, k)]) for k in range(4)}


def _test_map(df, pv, cid, h):
    sub = df[(df.pv == pv) & (df.config == cid) & (df.horizon == h)]
    return {int(r.fold): float(r.score_ic) for _, r in sub.iterrows()}


def main():
    inner = pd.read_csv(os.path.join(OUT, "results_inner.tsv"), sep="\t")
    test = pd.read_csv(os.path.join(OUT, "results_test.tsv"), sep="\t")
    null = pd.read_csv(os.path.join(OUT, "results_null.tsv"), sep="\t")

    win5, med5 = p8.select_winner(os.path.join(OUT, "results_inner.tsv"),
                                  "v5")
    winj, medj = p8.select_winner(os.path.join(OUT, "results_inner.tsv"),
                                  "junk")
    print(f"winners: v5={win5} (inner med {med5[win5]:+.5f} vs C00 "
          f"{med5['C00']:+.5f}), junk={winj} (inner med {medj[winj]:+.5f} "
          f"vs C00 {medj['C00']:+.5f})\n")

    # fold maps (test side); cited literals for the 0-fit faces
    v3_c00 = {h: _fold_map(h7.FROZEN_C00_TEST, h) for h in (30, 60)}
    v3_h22 = {h: _fold_map(p8.FROZEN_V3_H22_TEST, h) for h in (30, 60)}
    v5_c00 = {h: _fold_map(p8.FROZEN_V5_C00_TEST, h) for h in (30, 60)}
    jk_c00 = {h: _fold_map(p8.FROZEN_JUNK_C00_TEST, h) for h in (30, 60)}
    v5_w = {h: _test_map(test, "v5", win5, h) for h in (30, 60)}
    jk_w = {h: _test_map(test, "junk", winj, h) for h in (30, 60)}
    for h in (30, 60):
        assert len(v5_w[h]) == 4 and len(jk_w[h]) == 4, f"test face h{h}"

    null_p95 = float(np.percentile(null["delta"], 95))
    null_p5 = float(np.percentile(null["delta"], 5))
    print(f"paired cross-carrier delta-null: n={len(null)} "
          f"p5={null_p5:+.5f} p95={null_p95:+.5f}\n")

    # ---- GT-V2 -----------------------------------------------------------
    d = {h: [v5_w[h][k] - v3_c00[h][k] for k in range(4)] for h in (30, 60)}
    d60_med = float(np.median(d[60]))
    d60_q1 = float(np.percentile(d[60], 25))
    d30_med = float(np.median(d[30]))
    tune5 = float(np.median([v5_w[60][k] - v5_c00[60][k]
                             for k in range(4)]))
    tunej = float(np.median([jk_w[60][k] - jk_c00[60][k]
                             for k in range(4)]))
    c1 = d60_med > null_p95 and d60_med > 0
    c2 = d60_q1 > 0
    c3 = d30_med >= 0
    c4 = tune5 > tunej
    print("GT-V2 (main gate, v5_tuned vs v3_C00):")
    print(f"  1. h60 delta med {d60_med:+.5f} > null p95 {null_p95:+.5f} "
          f"and > 0            -> {'PASS' if c1 else 'FAIL'}")
    print(f"     per-fold: {[f'{x:+.5f}' for x in d[60]]}")
    print(f"  2. h60 delta Q1 {d60_q1:+.5f} > 0"
          f"                                     -> "
          f"{'PASS' if c2 else 'FAIL'}")
    print(f"  3. h30 delta med {d30_med:+.5f} >= 0"
          f"                                   -> "
          f"{'PASS' if c3 else 'FAIL'}")
    print(f"     per-fold: {[f'{x:+.5f}' for x in d[30]]}")
    print(f"  4. tuned-gain med h60: v5 {tune5:+.5f} > junk {tunej:+.5f}"
          f"          -> {'PASS' if c4 else 'FAIL'}")
    gtv2 = c1 and c2 and c3 and c4
    print(f"  GT-V2: {sum([c1, c2, c3, c4])}/4 "
          f"-> {'PASS' if gtv2 else 'FAIL'}\n")

    # ---- GT-V1 (record-only) --------------------------------------------
    i_k = [(v5_w[60][k] - v5_c00[60][k]) - (v3_h22[60][k] - v3_c00[60][k])
           for k in range(4)]
    i_med = float(np.median(i_k))
    i_iqr = float(np.percentile(i_k, 75) - np.percentile(i_k, 25))
    print("GT-V1 (interaction, record-only):")
    print(f"  I_k = {[f'{x:+.5f}' for x in i_k]}")
    print(f"  median {i_med:+.5f}  (fold IQR {i_iqr:.5f}; > 0 beyond IQR "
          f"= working-point mismatch exists)\n")

    # ---- GT-Q (record-only) ---------------------------------------------
    qpath = os.path.join(OUT, "results_qdiag.tsv")
    if os.path.exists(qpath):
        q = pd.read_csv(qpath, sep="\t")
        qw = q[q.config == win5].set_index("fold")["ratio_p50"]
        qc = q[(q.config == "C00") & (q.fold == 0)]["ratio_p50"]
        gtq = (0 in qw.index and 1 in qw.index
               and float(qw[0]) < 0.90 and float(qw[1]) < 0.95)
        print("GT-Q (qdiag, record-only):")
        print(f"  winner-on-v5 ratio_p50: f0 {float(qw[0]):+.4f} (<0.90?) "
              f"f1 {float(qw[1]):+.4f} (<0.95?)  "
              f"C00-on-v5 f0 {float(qc.iloc[0]):+.4f}  "
              f"v3 anchor {p8.V3_QDIAG_RATIO_ANCHOR}")
        print(f"  GT-Q: {'TOUCHED (record; tte stays closed)' if gtq else 'not touched'}\n")

    # ---- shrinkage readout ----------------------------------------------
    w60_test = float(np.median(list(v5_w[60].values())))
    print("inner->test shrinkage (h60):")
    print(f"  v5 winner {med5[win5]:+.5f} -> {w60_test:+.5f} "
          f"({w60_test - med5[win5]:+.5f})")
    jk60_test = float(np.median(list(jk_w[60].values())))
    print(f"  junk winner {medj[winj]:+.5f} -> {jk60_test:+.5f} "
          f"({jk60_test - medj[winj]:+.5f})\n")

    # ---- verdict (design section 6) -------------------------------------
    if not gtv2:
        print("VERDICT: NoGo (L-HP02) — v5 representation axis doubly "
              "terminal (L-3C03 hyperparameter-invariance endorsed); "
              "interaction-null family third case; ranking baseline stays "
              "v3-94 + C00; anchor unchanged.")
        if i_med > 0 and i_med > i_iqr:
            print("  + annotation: GT-V1 positive beyond fold IQR — v5 C00 "
                  "calibration sub-optimal but ceiling unchanged.")
    else:
        rel = {h: float(np.median(d[h]))
               / float(np.median(list(v3_c00[h].values())))
               for h in (30, 60)}
        tier = "major" if min(rel.values()) >= 0.20 else "minor"
        print(f"VERDICT: GO-{tier} — relative gain h30 {rel[30]:+.1%} / "
              f"h60 {rel[60]:+.1%}; see design section 6 for the "
              f"re-calibration scope"
              + ("; rerun E2 post-pass on persisted preds." if
                 tier == "major" else "."))
        ic_ratio = w60_test / float(np.median(list(v3_c00[60].values())))
        print(f"  econ translation: projected gross ~ 1bp x {ic_ratio:.2f} "
              f"= {ic_ratio:.2f}bp vs 10bps cost -> prior econ NoGo "
              f"{'IMMUNE' if ic_ratio < 10 else 'RE-EXAMINE'}")


if __name__ == "__main__":
    sys.exit(main())
