"""Gate evaluation for the gbdt_topq round (round 9) — reads the probe's
TSVs and prints the pre-registered GT-E / GT-T verdicts + the decision-tree
row (design.md sections 3.3, 4.4, 4.5; FROZEN 2026-07-20).

GT-E (maker-domain feasibility; per carrier in {v3, v5}, C00, h60, c=10):
  E1  top-1%@maker2 per-fold net Q1 > 0            (4 test folds, 25th pct)
  E2  top-5%@maker2 4-fold median > 0
  E3  real fold-0 top-5%@maker2 net > label-roll null p95 (per carrier)
  E4  top-1% cluster-deduped net@maker2 4-fold median > 0
All four pass on either carrier -> maker-domain feasibility FILED (not
crowned). Any fail -> record item.

GT-T (selection-criterion axis, v5 winner vs v5 C00; all four must pass):
  T1  h60 winner test net(top5%@mk2) med > C00 med AND v5 tuned-gain med >
      junk tuned-gain med (symmetric-protocol empirical null)
  T2  h60 per-fold delta Q1 > 0
  T3  h60 delta med under net@taker10 > 0 (same sign; maker-only wins fail)
  T4  h30 delta med >= 0 (transfer not reversed)

Usage:
    uv run python tools/feature_diagnostics/gbdt_topq_gate.py --phase 1
    uv run python tools/feature_diagnostics/gbdt_topq_gate.py --phase all
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gbdt_topq_probe as tq

H_MAIN, H_TRANSFER = 60, 30


def _fold_vals(df, pv, cid, h, q, col):
    sub = df[(df.pv == pv) & (df.config == cid) & (df.horizon == h)
             & (df.q == q)].sort_values("fold")
    assert list(sub.fold) == [0, 1, 2, 3], \
        f"{pv}/{cid}/h{h}/q{q}: folds {list(sub.fold)}"
    return sub[col].astype(float).to_numpy()


def _fmt(v):
    return "nan" if not np.isfinite(v) else f"{v:+.2f}"


def gate_e(out_dir):
    topq = pd.read_csv(os.path.join(out_dir, "results_topq.tsv"), sep="\t")
    null = pd.read_csv(os.path.join(out_dir, "results_null.tsv"), sep="\t")
    verdicts = {}
    for pv in ("v3", "v5"):
        n1 = _fold_vals(topq, pv, "C00", H_MAIN, tq.GATE_Q_TAIL,
                        "net_maker2")
        n5 = _fold_vals(topq, pv, "C00", H_MAIN, tq.GATE_Q_SEL,
                        "net_maker2")
        nc = _fold_vals(topq, pv, "C00", H_MAIN, tq.GATE_Q_TAIL,
                        "net_clu_maker2")
        nb = null[null.carrier == pv]["net5_maker2"].astype(float)
        nb = nb[np.isfinite(nb)].to_numpy()
        assert len(nb) >= 15, f"{pv}: null wing too thin ({len(nb)})"
        p95 = float(np.percentile(nb, 95))
        e1 = bool(np.isfinite(n1).all() and np.percentile(n1, 25) > 0)
        e2 = bool(np.isfinite(n5).all() and np.median(n5) > 0)
        e3 = bool(np.isfinite(n5[0]) and n5[0] > p95)
        e4 = bool(np.isfinite(nc).all() and np.median(nc) > 0)
        verdicts[pv] = (e1, e2, e3, e4)
        print(f"\n[GT-E {pv}_C00 h{H_MAIN}]")
        print(f"  E1 top1%@mk2 per-fold {[_fmt(v) for v in n1]} "
              f"Q1={_fmt(np.percentile(n1, 25))} > 0  -> "
              f"{'PASS' if e1 else 'FAIL'}")
        print(f"  E2 top5%@mk2 per-fold {[_fmt(v) for v in n5]} "
              f"med={_fmt(np.median(n5))} > 0  -> "
              f"{'PASS' if e2 else 'FAIL'}")
        print(f"  E3 fold-0 top5%@mk2 {_fmt(n5[0])} > null p95 {_fmt(p95)} "
              f"(n={len(nb)})  -> {'PASS' if e3 else 'FAIL'}")
        print(f"  E4 top1% clu-dedup@mk2 {[_fmt(v) for v in nc]} "
              f"med={_fmt(np.median(nc))} > 0  -> "
              f"{'PASS' if e4 else 'FAIL'}")
        print(f"  => GT-E({pv}) {sum(verdicts[pv])}/4 "
              f"{'PASS' if all(verdicts[pv]) else 'FAIL'}")
        f1_row = topq[(topq.pv == pv) & (topq.config == "C00")
                      & (topq.horizon == H_MAIN)
                      & (topq.q == tq.GATE_Q_TAIL) & (topq.fold == 1)]
        print(f"  [f1 observation cell] top1%: "
              f"hit={f1_row.iloc[0]['hit']} "
              f"net@mk2={f1_row.iloc[0]['net_maker2']} "
              f"net_clu={f1_row.iloc[0]['net_clu_maker2']}")
    filed = [pv for pv in verdicts if all(verdicts[pv])]
    print(f"\n[GT-E verdict] "
          + (f"maker-domain feasibility FILED on {filed} (filed, not "
             f"crowned; capacity/slippage/queue risk remain open)"
             if filed else
             "FAIL on both carriers -> record item: 'tail is dead' now "
             "measured at per-fold robustness level under maker2"))
    return bool(filed)


def gate_t(out_dir):
    topq = pd.read_csv(os.path.join(out_dir, "results_topq.tsv"), sep="\t")
    p2t = pd.read_csv(os.path.join(out_dir, "results_p2_test.tsv"),
                      sep="\t")
    inner_tsv = os.path.join(out_dir, "results_p2_inner.tsv")
    w5, med5, _ = tq.p2_select_winner(inner_tsv, "v5")
    wj, medj, _ = tq.p2_select_winner(inner_tsv, "junk")
    print(f"\n[GT-T] v5 winner = {w5} (inner net5 med {_fmt(med5[w5])} "
          f"vs C00 {_fmt(med5['C00'])}); junk winner = {wj} "
          f"(inner {_fmt(medj[wj])} vs C00 {_fmt(medj['C00'])})")

    def d(df_w, df_c, h, col):
        w = _fold_vals(df_w[0], df_w[1], df_w[2], h, tq.GATE_Q_SEL, col)
        c = _fold_vals(df_c[0], df_c[1], df_c[2], h, tq.GATE_Q_SEL, col)
        return w, c, w - c

    w60, c60, d60 = d((p2t, "v5", w5), (topq, "v5", "C00"), H_MAIN,
                      "net_maker2")
    _, _, d60j = d((p2t, "junk", wj), (p2t, "junk", "C00"), H_MAIN,
                   "net_maker2")
    _, _, d60t = d((p2t, "v5", w5), (topq, "v5", "C00"), H_MAIN,
                   "net_taker10")
    _, _, d30 = d((p2t, "v5", w5), (topq, "v5", "C00"), H_TRANSFER,
                  "net_maker2")
    t1 = bool(np.median(w60) > np.median(c60)
              and np.median(d60) > np.median(d60j))
    t2 = bool(np.isfinite(d60).all() and np.percentile(d60, 25) > 0)
    t3 = bool(np.median(d60t) > 0)
    t4 = bool(np.median(d30) >= 0)
    print(f"  T1 h60 winner med {_fmt(np.median(w60))} > C00 "
          f"{_fmt(np.median(c60))} AND tuned-gain {_fmt(np.median(d60))} > "
          f"junk band {_fmt(np.median(d60j))}  -> "
          f"{'PASS' if t1 else 'FAIL'}")
    print(f"  T2 h60 per-fold delta {[_fmt(v) for v in d60]} "
          f"Q1={_fmt(np.percentile(d60, 25))} > 0  -> "
          f"{'PASS' if t2 else 'FAIL'}")
    print(f"  T3 h60 delta med @taker10 {_fmt(np.median(d60t))} > 0  -> "
          f"{'PASS' if t3 else 'FAIL'}")
    print(f"  T4 h30 delta med {_fmt(np.median(d30))} >= 0  -> "
          f"{'PASS' if t4 else 'FAIL'}")
    ok = t1 and t2 and t3 and t4
    print(f"  => GT-T {sum([t1, t2, t3, t4])}/4 {'PASS' if ok else 'FAIL'}")
    print(f"  [curse readout] junk tuned-gain: inner "
          f"{_fmt(medj[wj] - medj['C00'])} -> test "
          f"{_fmt(np.median(d60j))} bps (tail-selection curse band; "
          f"L-HP02 score_ic band was inner +0.0045 / test +0.0020)")
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", default="all", choices=["1", "2", "all"])
    ap.add_argument("--out-dir", default=tq.OUT_DIR)
    args = ap.parse_args()
    e = t = None
    if args.phase in ("1", "all"):
        e = gate_e(args.out_dir)
    if args.phase in ("2", "all"):
        t = gate_t(args.out_dir)
    if e is not None and t is not None:
        row = {(False, False): "NoGo (L-TQ01): tail dead + selection axis "
                               "null; curse band -> baseline; anchor stays "
                               "v3-94 + C00 + score_ic",
               (True, False): "Record + NoGo(selection): maker-domain "
                              "feasibility filed on C00; tuning adds "
                              "nothing",
               (False, True): "GO-minor (conditional): register winner as "
                              "HGB_KW_TQ (no anchor swap); GT-E retest on "
                              "the winner cell is a separate case",
               (True, True): "GO: maker-domain + selection criterion both "
                             "filed; HGB_KW_TQ named; NOT crowned, no RL "
                             "re-open (capacity/slippage/queue unresolved)"}
        print(f"\n[decision tree] GT-E={'pass' if e else 'fail'} "
              f"GT-T={'pass' if t else 'fail'} -> {row[(e, t)]}")


if __name__ == "__main__":
    sys.exit(main())
