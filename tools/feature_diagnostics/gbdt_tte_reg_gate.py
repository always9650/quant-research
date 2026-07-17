"""Pre-registered gate evaluator for the gbdt_tte_reg round (round 6).

Design: autoresearch/btcusdt_1min_gbdt_tte_reg/design.md (FROZEN 2026-07-17).

G0 (kill switch, per (structure, W) on the aligned pairing h == W,
from results_econ.tsv, rt_net based):
  G0a ORACLE_{structure} e2_rt_net median > 0 (4 finite folds)
  G0b per-fold (ORACLE_{structure} - FIXED) Q1 > 0
  All four (structure x W) groups fail -> campaign K0.
Statistical gates (18 cells = pv{v3 x W{30,60}; v5 x W60} x label{tau_plus,
tau_minus, tau_u} x loss{sq, abs}):
  GT1  rank_ic median > ic_null_p95 and > 0
  GT2  BOTH signed-r_W-quintile strat_ic AND |r_W|-quintile strat_ic_abs
       medians > their null p95 and > 0 (double stratification, stricter
       than round 5's A1)
  GT-D span_ratio (p5-p95(yhat)/p5-p95(y)) median >= 0.4; if the posctrl
       span readout failed (< 0.5) the GT-D reading is frozen-pending,
       not auto-fail (design section 7)
Economic gate:
  GT3  TAU arm e2_rt_net median > 0 with 4 finite folds, aligned pairings
       (h == W) only
GO chains: dual arm = tau_plus AND tau_minus cells (v3, W, loss) pass
GT1^GT2^GT-D and TAU_dual_{loss} passes GT3 at h == W; single arm = tau_u
cell + TAU_single_{loss}. GO = any chain.
Verdict tree: K0 / K1 (GT1 or GT2 dead everywhere) / K2a (stat alive,
GT-D dead everywhere -> L-TT01 reinforced, terminal re-confirmation) /
K2b (GT-D opens somewhere, GT3 dead -> mechanism re-attribution, axis
stays closed) / GO (only outcome that overturns L-TT01).

Usage:
    uv run python tools/feature_diagnostics/gbdt_tte_reg_gate.py
"""
from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd

DIR = os.path.join("autoresearch", "btcusdt_1min_gbdt_tte_reg")
PV_CELLS = [("v3", 30), ("v3", 60), ("v5", 60)]
LABELS = ["tau_plus", "tau_minus", "tau_u"]
LOSSES = ["sq", "abs"]
WS = [30, 60]
GTD_MIN = 0.4
POSCTRL_MIN_SPAN = 0.5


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

    print("# gbdt_tte_reg gate report (c=10bps filter, aligned h == W)\n")

    # ---------------- G0 ---------------------------------------------------
    print("## G0 oracle kill switch (rt_net, aligned pairings)\n")
    print("| W | arm | rt_net med | net med | mean_hold | n_rt med |")
    print("|---|---|---|---|---|---|")
    g0 = {}
    for W in WS:
        arms = ["FIXED", "MARG_dual", "MARG_single", "ORACLE_dual",
                "ORACLE_single"]
        for arm in arms:
            sub = de[(de.entry_h == W) & (de.W == W) & (de.arm == arm)]
            if len(sub) == 0:
                continue
            rt = folds(sub, "e2_rt_net")
            net = folds(sub, "e2_net_bps")
            print(f"| {W} | {arm} | {med(rt):+.2f} | {med(net):+.0f} "
                  f"| {med(folds(sub, 'mean_hold')):.1f} "
                  f"| {med(folds(sub, 'n_rt')):.0f} |")
        fix = folds(de[(de.entry_h == W) & (de.W == W)
                       & (de.arm == "FIXED")], "e2_rt_net")
        for st in ("dual", "single"):
            sub = de[(de.entry_h == W) & (de.W == W)
                     & (de.arm == f"ORACLE_{st}")]
            if len(sub) == 0:
                continue
            orc = folds(sub, "e2_rt_net")
            g0a = bool(np.isfinite(orc).all() and med(orc) > 0)
            g0b = bool(np.isfinite(orc - fix).all() and q1(orc - fix) > 0)
            g0[(st, W)] = g0a and g0b
    print()
    for (st, W), ok in sorted(g0.items()):
        print(f"- W{W} {st}: {'PASS' if ok else 'fail'}")
    g0_pass = any(g0.values()) if g0 else False
    print(f"\n**G0: {'PASS' if g0_pass else 'FAIL all groups -> K0'}**\n")

    # ---------------- co-source ---------------------------------------------
    print("## co-sourcing baseline (zero-fit, median across folds)\n")
    print("| W | label | pop | corr |r_W| | corr r_W | corr RV | pair "
          "| cover | med tau_tr |")
    print("|---|---|---|---|---|---|---|---|---|")
    for W in WS:
        for name in LABELS + ["tau_diff"]:
            for pop in ("raw", "filt"):
                sub = dc[(dc.W == W) & (dc.label == name)
                         & (dc["pop"] == pop)]
                if len(sub) == 0:
                    continue
                def m(col):
                    v = sub[col].astype(float).dropna()
                    return f"{med(v):+.4f}" if len(v) else "—"
                print(f"| {W} | {name} | {pop} | {m('corr_absr')} "
                      f"| {m('corr_r')} | {m('corr_rv')} "
                      f"| {m('corr_pair')} | {m('cover')} "
                      f"| {m('median_tau_tr')} |")

    # ---------------- statistical gates ------------------------------------
    has_stat = len(ds) > 0
    cell_pass = {}
    gt1_n = gt12_n = gtd_n = 0
    power_warn = False
    if has_stat:
        print("\n## GT1/GT2/GT-D per (pv, W, label, loss)\n")
        print("| pv | W | label | loss | ic med (p95) | GT1 "
              "| strat med (p95) | strat_abs med (p95) | GT2 "
              "| span med | GT-D | posctrl ic/span |")
        print("|---|---|---|---|---|---|---|---|---|---|---|---|")
        for pv, W in PV_CELLS:
            for name in LABELS:
                for lk in LOSSES:
                    sub = ds[(ds.pv == pv) & (ds.W == W)
                             & (ds.label == name) & (ds.loss == lk)]
                    if len(sub) == 0:
                        continue
                    ic = folds(sub, "rank_ic")
                    si = folds(sub, "strat_ic")
                    sa = folds(sub, "strat_ic_abs")
                    spn = folds(sub, "span_ratio")
                    def band(col):
                        v = sub[col].astype(float).dropna()
                        return med(v) if len(v) else float("nan")
                    icn = band("ic_null_p95")
                    sin_ = band("strat_null_p95")
                    san = band("strat_abs_null_p95")
                    pic, psp = band("posctrl_ic"), band("posctrl_span")
                    gt1 = bool(np.isfinite(icn) and med(ic) > icn
                               and med(ic) > 0)
                    gt2 = bool(np.isfinite(sin_) and np.isfinite(san)
                               and med(si) > sin_ and med(si) > 0
                               and med(sa) > san and med(sa) > 0)
                    gtd = bool(med(spn) >= GTD_MIN)
                    if np.isfinite(psp) and psp < POSCTRL_MIN_SPAN:
                        power_warn = True
                    cell_pass[(pv, W, name, lk)] = (gt1, gt2, gtd)
                    gt1_n += gt1
                    gt12_n += (gt1 and gt2)
                    gtd_n += gtd
                    pc = f"{pic:.2f}/{psp:.2f}" \
                        if np.isfinite(pic) else "—"
                    print(f"| {pv} | {W} | {name} | {lk} "
                          f"| {med(ic):+.5f} ({icn:.5f}) "
                          f"| {'PASS' if gt1 else 'fail'} "
                          f"| {med(si):+.5f} ({sin_:.5f}) "
                          f"| {med(sa):+.5f} ({san:.5f}) "
                          f"| {'PASS' if gt2 else 'fail'} "
                          f"| {med(spn):.3f} "
                          f"| {'PASS' if gtd else 'fail'} | {pc} |")
        n_cells = len(cell_pass)
        print(f"\n**GT1 {gt1_n}/{n_cells}; GT1&GT2 {gt12_n}/{n_cells}; "
              f"GT-D {gtd_n}/{n_cells}**")
        if power_warn:
            print("\n**WARNING: a posctrl span readout is below "
                  f"{POSCTRL_MIN_SPAN} — GT-D readings are frozen-pending "
                  "(design section 7), inspect before any verdict.**")

    # ---------------- GT3 ---------------------------------------------------
    gt3 = {}
    tau_arms = sorted(a for a in set(de.arm) if a.startswith("TAU_"))
    if tau_arms:
        print("\n## GT3: TAU arms (v3, aligned h == W, rt_net)\n")
        print("| W | arm | rt_net med | finite | GT3 | (TAU-FIXED) rt Q1 "
              "| structural |")
        print("|---|---|---|---|---|---|---|")
        for W in WS:
            fixed = de[(de.entry_h == W) & (de.W == W)
                       & (de.arm == "FIXED")]
            if len(fixed) == 0:
                continue
            fix = folds(fixed, "e2_rt_net")
            for arm in tau_arms:
                sub = de[(de.entry_h == W) & (de.W == W) & (de.arm == arm)]
                if len(sub) == 0:
                    continue
                rt = folds(sub, "e2_rt_net")
                fin = bool(np.isfinite(rt).all())
                ok = bool(fin and med(rt) > 0)
                gt3[(arm, W)] = ok
                dq1 = q1(rt - fix) if fin else float("nan")
                struct = bool(fin and dq1 > 0 and med(rt) <= 0)
                print(f"| {W} | {arm} | {med(rt):+.2f} | {fin} "
                      f"| {'PASS' if ok else 'fail'} | {dq1:+.2f} "
                      f"| {'YES (recorded, not filed)' if struct else 'no'} |")

    # ---------------- GO chains + verdict tree ------------------------------
    print("\n## verdict\n")
    if not g0_pass:
        print("**K0** — oracle upper bound dead in all four (structure, W) "
              "groups; exit-timing regression axis economically closed at "
              "zero tau-training cost (L-TT01 reinforced: side-matching "
              "was the whole round-5 headroom).")
        return
    if not has_stat:
        print("(stage full not run yet — G0 verdict only)")
        return

    go_chains = []
    for W in WS:
        for lk in LOSSES:
            dual_ok = all(
                all(cell_pass.get(("v3", W, nm, lk), (False,) * 3))
                for nm in ("tau_plus", "tau_minus"))
            if dual_ok and gt3.get((f"TAU_dual_{lk}", W)):
                go_chains.append(f"dual/{lk}/W{W}")
            single_ok = all(cell_pass.get(("v3", W, "tau_u", lk),
                                          (False,) * 3))
            if single_ok and gt3.get((f"TAU_single_{lk}", W)):
                go_chains.append(f"single/{lk}/W{W}")

    stat_alive = gt12_n > 0
    gtd_alive = any(g1 and g2 and gd
                    for (g1, g2, gd) in cell_pass.values())
    if go_chains:
        print(f"**GO** — chains: {', '.join(go_chains)} — the only outcome "
              "that overturns the L-TT01 axis-terminal verdict.")
    elif not stat_alive:
        print("**K1** — GT1 or GT2 dead in every cell: the independent "
              "timing component does not survive the regression "
              "re-encoding (L-TT01 reinforced).")
    elif not gtd_alive:
        print("**K2a** — statistics alive but GT-D dead across both loss "
              "arms and both channel structures: the expectation shrinkage "
              "is NOT a label-form/channel artifact — the conditional "
              "distribution itself is high-entropy. L-TT01 reinforced; "
              "axis-terminal verdict re-confirmed (round's primary prior).")
    else:
        print("**K2b** — dispersion opens somewhere but GT3 dead: "
              "mechanism re-attribution (dispersion was not the binding "
              "constraint; entry flow has no edge / cost structure — "
              "root cause A / execution domain). 10th economic death; "
              "axis stays closed.")
    if any(gd and not (g1 and g2)
           for (g1, g2, gd) in cell_pass.values()):
        print("\n(note: some cell opens GT-D without GT1&GT2 — dispersion "
              "without information, noise not signal.)")
    # pre-registered L-TT03 candidate: absolute opens GT-D, squared doesn't
    for pv, W in PV_CELLS:
        for name in LABELS:
            a = cell_pass.get((pv, W, name, "abs"), (0, 0, False))[2]
            s = cell_pass.get((pv, W, name, "sq"), (0, 0, False))[2]
            if a and not s:
                print(f"\n(L-TT03 candidate: {pv}/W{W}/{name} — absolute "
                      "loss opens GT-D where squared does not: label form "
                      "does matter at the dispersion level.)")


if __name__ == "__main__":
    main()
