#!/usr/bin/env python
"""actionadv_confmat.py — post-closure diagnostic read for ppo_actionadv.

Confidence-stratified confusion matrices + mean advantage (bps), economics
set aside (no capacity rule, no gate): rebuilds the outer H=60 models with
the frozen literals (deterministic — same seeds), scores ALL DEV-heldout
decision events, then bins by within-fold percentile of margin_best.

Truth = frozen 3-class label sign(r_60) with the saga's 10 bps deadband.
Prediction = argmax_a of net margin (switch cost charged, stay = 0).
Purely diagnostic: DEV-heldout only, pooled reads, nothing selected on it.

Usage (repo root):  uv run python tools/feature_diagnostics/actionadv_confmat.py
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import actionadv_probe as ap
import gbdt_3class_probe as g3

OUT = os.path.join(ap.OUT_DIR, "results_confmat.tsv")
H = ap.H_MAIN
C_LABEL = 10e-4                       # frozen 3-class deadband (ENTRY_C)
BINS = [(0, 50), (50, 80), (80, 90), (90, 95), (95, 99), (99, 100)]
ACT = np.asarray(ap.ACTIONS)


def main():
    d = ap.Data()
    arms = ap.build_arms(d)
    rows, cm_rows = [], []

    for arm_name, cols in arms.items():
        per_fold = []
        for k in g3.FOLDS:
            tr, te = ap.fold_rows_pv(k)
            rot = d.train_rows(tr, H)
            x_ot = ap.arm_matrix(d, cols, rot)
            models = ap.fit_heads(x_ot, d.pos_entering[rot],
                                  d.r[H][rot], ap.ENS_SEEDS, g3.HGB_KW)
            ev = d.events(int(te[0]), int(te[-1]) + 1)
            x_ev = ap.arm_matrix(d, cols, ev)
            p = d.pos_entering[ev]
            margins, sigma = ap.score(models, x_ev, p)

            net = margins.copy()
            for ai, a in enumerate(ap.ACTIONS):
                net[:, ai] -= ap.transition_cost(a, p, ap.COST_ARMS["maker2"])
            a_pred = ACT[net.argmax(axis=1)]          # includes stay
            net_sw = net.copy()
            net_sw[np.arange(len(p)), np.searchsorted(ACT, p)] = -np.inf
            best_ai = net_sw.argmax(axis=1)
            m_best = net_sw[np.arange(len(p)), best_ai]
            lcb = m_best - ap.Z_LCB * sigma[np.arange(len(p)), best_ai]

            r = d.r[H][ev]
            y = np.zeros(len(ev), dtype=int)
            y[r > C_LABEL] = 1
            y[r < -C_LABEL] = -1
            pct = 100.0 * pd.Series(m_best).rank(pct=True).to_numpy()
            per_fold.append(dict(fold=k, p=p, a_pred=a_pred, m_best=m_best,
                                 lcb=lcb, r=r, y=y, pct=pct))

        # pooled bin table
        P = {k: np.concatenate([f[k] for f in per_fold])
             for k in ("p", "a_pred", "m_best", "lcb", "r", "y", "pct")}
        adv_g = ap.advantage(P["a_pred"], P["p"], P["r"], 0.0)
        adv_m2 = ap.advantage(P["a_pred"], P["p"], P["r"],
                              ap.COST_ARMS["maker2"])
        for lo, hi in BINS:
            m = (P["pct"] >= lo) & (P["pct"] < hi if hi < 100
                                    else P["pct"] <= hi)
            n = int(m.sum())
            sw = m & (P["a_pred"] != P["p"])
            rows.append(dict(
                arm=arm_name, bin=f"p{lo}-{hi}", n=n,
                frac_switch=float(np.mean(P["a_pred"][m] != P["p"][m])),
                frac_lcb_pos=float(np.mean(P["lcb"][m] > 0)),
                hit3=float(np.mean(P["a_pred"][m] == P["y"][m])),
                hit3_switch=float(np.mean(P["a_pred"][sw] == P["y"][sw]))
                if sw.sum() else np.nan,
                mean_margin=float(P["m_best"][m].mean()),
                gross_bps_all=float(adv_g[m].mean()),
                maker2_bps_all=float(adv_m2[m].mean()),
                gross_bps_switch=float(adv_g[sw].mean())
                if sw.sum() else np.nan,
                maker2_bps_switch=float(adv_m2[sw].mean())
                if sw.sum() else np.nan,
                n_switch=int(sw.sum())))
        # confusion matrices at three confidence cuts
        for cut_name, msk in [("all", np.ones(len(P["y"]), bool)),
                              ("top5", P["pct"] >= 95),
                              ("top1", P["pct"] >= 99)]:
            for ai in (-1, 0, 1):
                row = dict(arm=arm_name, cut=cut_name, a_pred=ai)
                for yi in (-1, 0, 1):
                    row[f"y_{yi}"] = int(np.sum(
                        (P["a_pred"] == ai) & (P["y"] == yi) & msk))
                cm_rows.append(row)
        print(f"[confmat] {arm_name} done", flush=True)

    df = pd.DataFrame(rows)
    cm = pd.DataFrame(cm_rows)
    with open(OUT, "w") as f:
        df.to_csv(f, sep="\t", index=False)
        f.write("\n")
        cm.to_csv(f, sep="\t", index=False)
    print(f"wrote {OUT}")
    pd.set_option("display.width", 220)
    for a in arms:
        print(f"\n== {a}: confidence bins (pooled 4 folds, H=60) ==")
        print(df[df.arm == a].drop(columns="arm").to_string(index=False))
        print(f"-- {a}: confusion a_pred x y (rows=pred, cols=truth) --")
        print(cm[cm.arm == a].drop(columns="arm").to_string(index=False))


if __name__ == "__main__":
    main()
