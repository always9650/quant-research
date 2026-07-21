"""Verdict printer for the exit_oracle campaign (design section 7).

Reads results_oracle.tsv / results_rules.tsv / results_null.tsv (and, when
present, the reports/ readouts) written by gbdt_exitoracle_probe.py and
prints the frozen verdict tree — zero computation beyond aggregation:

  guard      optimistic U60 oracle premium med4 (B face) <= vol-matched
             null p95  ->  exit axis paper-dead (third RL NoGo, zero
             training compute spent).
  main gate  G_g = oracle prem med4 - rule_best prem med4 (B face, per
             grid); B_w = |G_opt - G_pess|;
             min(G_opt, G_pess) > B_w  AND  each G_g > that grid's
             vol-matched null gap p95  ->  RL exit agent case OPEN.
  else       rule-win branch: rule_best premium (B, opt, med4) > 0 and >
             the vol-matched rule_prem null p95 -> rule upgrades to the
             new exit baseline; otherwise frozen (h60 Close) stands.

Capture ratio R and the 70% reference line are narrative only (frozen
decision 3). U240 is a sensitivity mirror, never gating.

Usage:
    uv run python tools/feature_diagnostics/gbdt_exitoracle_gate.py
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gbdt_3class_probe as g3
import gbdt_exitoracle_probe as xo

OUT_DIR = xo.OUT_DIR


def med4(vals):
    v = np.asarray(vals, dtype=float)
    return float(np.median(v)) if np.isfinite(v).all() else float("nan")


def fold_col(df, col):
    return [float(df[df.fold == k][col].iloc[0]) for k in g3.FOLDS]


def null_val(nu, arm, st, uni, grid, col="p95", level="comb"):
    r = nu[(nu.null_type == arm) & (nu.statistic == st)
           & (nu.universe == uni) & (nu.grid == grid)
           & (nu.level == level)]
    assert len(r) == 1, (arm, st, uni, grid, level)
    return float(r[col].iloc[0])


def main():
    orc = pd.read_csv(os.path.join(OUT_DIR, "results_oracle.tsv"),
                      sep="\t")
    ru = pd.read_csv(os.path.join(OUT_DIR, "results_rules.tsv"), sep="\t")
    nu = pd.read_csv(os.path.join(OUT_DIR, "results_null.tsv"), sep="\t")

    prem_A = xo.prem_A_from_tsv(os.path.join(OUT_DIR, "results_rules.tsv"))
    best = {u: xo.select_rule_best(prem_A, u) for u in xo.UNIVERSES}
    fmt = lambda v: "nan" if not np.isfinite(v) else f"{v:+.2f}"

    print("=" * 72)
    print("exit_oracle verdict (design FROZEN 2026-07-21, section 7; "
          "main universe U60, B face, mk2, med4)")
    print("=" * 72)

    G, orp, rbp = {}, {}, {}
    for uni in xo.UNIVERSES:
        rid = best[uni][0]
        for grid in ("opt", "pess"):
            o = orc[(orc.universe == uni) & (orc.grid == grid)
                    & (orc.half == "B")]
            r = ru[(ru.rule_id == rid) & (ru.grid == grid)
                   & (ru.half == "B")]
            orp[(uni, grid)] = med4(fold_col(o, "prem_med"))
            rbp[(uni, grid)] = med4(fold_col(r, "prem_med"))
            G[(uni, grid)] = orp[(uni, grid)] - rbp[(uni, grid)]

    for uni in xo.UNIVERSES:
        tag = "MAIN" if uni == "U60" else "sensitivity (record only)"
        rid, a_med, a_q1 = best[uni]
        print(f"\n[{uni}] {tag}")
        print(f"  rule_best = {rid} (A-face opt prem med4 {a_med:+.2f}, "
              f"Q14 {a_q1:+.2f})")
        for grid in ("opt", "pess"):
            print(f"  {grid:4s}: oracle_prem med4 {fmt(orp[(uni, grid)])}"
                  f"  rule_prem med4 {fmt(rbp[(uni, grid)])}"
                  f"  G {fmt(G[(uni, grid)])}")
        ro = rbp[(uni, "opt")] / orp[(uni, "opt")] \
            if orp[(uni, "opt")] else float("nan")
        print(f"  capture R (opt) = {ro:.2f} (70% reference line, "
              "narrative only)")

    uni = "U60"
    rid = best[uni][0]
    print("\n" + "-" * 72)
    print("[guard] exit axis paper-dead check")
    g_or = orp[(uni, "opt")]
    g_p95 = null_val(nu, "volmatch", "oracle_prem", uni, "opt")
    dead = bool(g_or <= g_p95)
    print(f"  oracle_prem opt med4 {fmt(g_or)} vs volmatch null p95 "
          f"{fmt(g_p95)} -> {'DEAD (RL third NoGo)' if dead else 'alive'}")

    print("\n[main gate] absolute-gap double condition")
    g_opt, g_pess = G[(uni, "opt")], G[(uni, "pess")]
    bw = abs(g_opt - g_pess)
    gmin = min(g_opt, g_pess)
    c1 = bool(gmin > bw)
    p95s = {g: null_val(nu, "volmatch", "gap", uni, g)
            for g in ("opt", "pess")}
    c2 = bool(g_opt > p95s["opt"] and g_pess > p95s["pess"])
    print(f"  G_opt {fmt(g_opt)}  G_pess {fmt(g_pess)}  "
          f"B_w=|G_opt-G_pess| {fmt(bw)}")
    print(f"  cond 1: min(G) {fmt(gmin)} > B_w {fmt(bw)} -> "
          f"{'PASS' if c1 else 'FAIL'}")
    print(f"  cond 2: G > null gap p95 per grid "
          f"(opt {fmt(p95s['opt'])} / pess {fmt(p95s['pess'])}) -> "
          f"{'PASS' if c2 else 'FAIL'}")

    print("\n[rule-win branch] baseline-upgrade check")
    rp = rbp[(uni, "opt")]
    rp95 = null_val(nu, "volmatch", "rule_prem", uni, "opt")
    r_b = ru[(ru.rule_id == rid) & (ru.grid == "opt") & (ru.half == "B")]
    tk10 = med4(fold_col(r_b, "net_tk10_med"))
    up = bool(rp > 0 and rp > rp95)
    print(f"  rule_best prem med4 {fmt(rp)} > 0 and > volmatch "
          f"rule_prem p95 {fmt(rp95)} -> "
          f"{'UPGRADE' if up else 'no upgrade'}"
          f"  (abs net@tk10 med4 {fmt(tk10)}, record)")

    print("\n" + "=" * 72)
    if dead:
        verdict = ("EXIT AXIS PAPER-DEAD — even the perfect-hindsight "
                   "exit sits inside the noise band; RL third NoGo at "
                   "zero training compute.")
    elif c1 and c2:
        verdict = ("RL EXIT AGENT CASE OPEN — the oracle-rule gap "
                   "clears both the pricing bracket and the null band; "
                   "proceed to the gated-episode env design round.")
    elif up:
        verdict = (f"RULE WINS — {rid} upgrades to the new exit "
                   "baseline (frozen h60 Close retires to control); RL "
                   "has no territory yet.")
    else:
        verdict = ("NO TERRITORY — gap fails the double condition and "
                   "rule_best does not beat frozen/null; frozen h60 "
                   "Close stands (record item).")
    print(f"VERDICT: {verdict}")
    print("=" * 72)

    print("\n[per-fold decomposition] U60 B face (oracle_prem / "
          "rule_prem, opt|pess)")
    o60 = orc[(orc.universe == uni) & (orc.half == "B")]
    r60 = ru[(ru.rule_id == rid) & (ru.half == "B")]
    for k in g3.FOLDS:
        oo = {g: float(o60[(o60.grid == g)
                           & (o60.fold == k)].prem_med.iloc[0])
              for g in ("opt", "pess")}
        rr = {g: float(r60[(r60.grid == g)
                           & (r60.fold == k)].prem_med.iloc[0])
              for g in ("opt", "pess")}
        print(f"  f{k}: oracle {fmt(oo['opt'])}|{fmt(oo['pess'])}  "
              f"rule {fmt(rr['opt'])}|{fmt(rr['pess'])}  "
              f"gap {fmt(oo['opt'] - rr['opt'])}|"
              f"{fmt(oo['pess'] - rr['pess'])}")

    print("\n[null bands] comb p95 (volmatch main / capacity control)")
    for st in ("oracle_prem", "rule_prem", "gap"):
        for grid in ("opt", "pess"):
            vm = null_val(nu, "volmatch", st, uni, grid)
            cp = null_val(nu, "capacity", st, uni, grid)
            rl = null_val(nu, "volmatch", st, uni, grid, col="real")
            print(f"  {st:12s} {grid:4s}: real {fmt(rl)}  "
                  f"volmatch p95 {fmt(vm)}  capacity p95 {fmt(cp)}  "
                  f"(vol-selection premium {fmt(vm - cp)})")

    sz = os.path.join(OUT_DIR, "reports", "sizing_readout.tsv")
    if os.path.exists(sz):
        df = pd.read_csv(sz, sep="\t")
        print("\n[sizing readout] (info only, never gates)")
        for r in df.itertuples():
            print(f"  f{r.fold}: n={r.n} rho={r.spearman_rho:+.3f} "
                  f"dbps(w-eq)={r.dbps_w_minus_eq:+.2f}")

    sf = os.path.join(OUT_DIR, "reports", "slf1_test_decomposition.tsv")
    if os.path.exists(sf):
        df = pd.read_csv(sf, sep="\t")
        print("\n[SL-f1 named readout] (K1 read-only; test face, "
              "cluster-MEAN mk2 — comparable to R-TH01 net_clu literals)")
        fro = df[(df.rule_id == "FROZEN")]
        base = {k: float(fro[fro.fold == k].net_mk2_mean.iloc[0])
                for k in g3.FOLDS}
        print(f"  frozen: {[fmt(base[k]) for k in g3.FOLDS]}")
        slf = df[(df.family.isin(('F2_trail', 'F3_tpsl',
                                  'F4_breakeven')))
                 & (df.grid == "opt") & (df.universe == "U60")]
        slf = slf[[RULE_ok for RULE_ok in
                   (xo.RULE_BY_ID[r].get("slfam", False)
                    for r in slf.rule_id)]]
        cand = []
        for rid_ in slf.rule_id.unique():
            sub = slf[slf.rule_id == rid_]
            vals = {k: float(sub[sub.fold == k].net_mk2_mean.iloc[0])
                    for k in g3.FOLDS}
            if not all(np.isfinite(v) for v in vals.values()):
                continue
            others = min(vals[k] - base[k] for k in (0, 2, 3))
            cand.append((vals[1], others, rid_, vals))
        cand.sort(reverse=True)
        print("  top SL-subfamily configs by f1 rescue (opt, U60, "
              "clu-mean mk2; delta_other = worst f0/f2/f3 change):")
        for f1v, oth, rid_, vals in cand[:5]:
            print(f"    {rid_:18s} f1 {fmt(f1v)} (frozen {fmt(base[1])})"
                  f"  worst-other-delta {fmt(oth)}  "
                  f"all {[fmt(vals[k]) for k in g3.FOLDS]}")
        n_pos = sum(1 for f1v, *_ in cand if f1v > 0)
        print(f"  SL configs with f1 clu-mean > 0: {n_pos}/{len(cand)}")


if __name__ == "__main__":
    sys.exit(main())
