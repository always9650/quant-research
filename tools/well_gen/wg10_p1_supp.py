"""well_gen10 P1 supplement — what carries the thin csrank24 signal in S0? Permutation importance (MI-LB drop) per S0 feature, per fold."""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
from wg10_common import *                                                    # noqa

def main():
    P = load_daily(); seg = add_labels(load_segments()); folds = seg_folds(P, seg); paths = build_paths(seg); S0 = paths["S0"]; rng = np.random.default_rng(0); rows = []
    for k, (tr, va, cut, end) in enumerate(folds):
        Xtr = np.nan_to_num(np.column_stack([S0[tr], sigma_ratio(seg, tr, tr)])); Xva = np.nan_to_num(np.column_stack([S0[va], sigma_ratio(seg, tr, va)]))
        y = labels_for_fold(seg, tr, va)["csrank24"]; classes = (0, 1, 2)
        pred, _ = fit_readout(Xtr, y[0], classes, seed=k); mv = y[1] >= 0; base = mi_lb(y[1][mv], pred(Xva[mv]), classes)
        for j, f in enumerate(S0_FEATS):
            drops = []
            for _ in range(5):
                Xp = Xva.copy(); Xp[:, j] = Xp[rng.permutation(len(Xp)), j]; drops.append(base - mi_lb(y[1][mv], pred(Xp[mv]), classes))
            rows.append(dict(fold=k, feature=f, base_mi=base, drop=float(np.mean(drops))))
    d = pd.DataFrame(rows); out = OUTD / "reports" / "p1_main"; d.to_csv(out / "supp_csrank_importance.tsv", sep="\t", index=False)
    print(d.pivot_table(index="feature", columns="fold", values="drop").round(4).sort_values(0, ascending=False).to_string())
main()
