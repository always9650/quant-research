"""well_gen12 Phase 1 — marginal-MI gate of five observation modalities on W1 segments (K1 / K1+Cx / K1+all × y_net / cs24 / vs5 × 3 folds).

Readout for every arm = wg8 (xasset HGB + 85/15 chronological temperature calibration; MI-LB = H(Y) − CE).
Rows per (fold, modality x): train / valid = finite K1 ∧ finite Cx  →  K1 is REFIT on exactly those rows (K1r_x) so that
    Δ_x = MI(K1+Cx) − MI(K1r_x) is a same-row marginal (modalities have different histories: C1 2021-04, C5 2023-01).
Nulls (per fold × label × x):
    label-roll   : 20 circular label offsets, refit K1+Cx (fast)      → null_p95 of the ARM MI       (wg8 convention)
    isomorphic   : 20 draws, Cx rows circularly shifted within symbol by 30–90 segments (train+valid consistently), refit K1+Cx
                   → shift_p95 of Δ (broadcast-inflation defence, L-MG01)
Decision (design, frozen):  read-line  Δ ≥ +0.005 ∧ MI > null_p95 ∧ Δ > shift_p95  in ≥ 2 folds
                            file-line  Δ ≥ +0.010 ∧ same                            in 3/3 folds
                            primary labels y_net, cs24 (vs5 reported only).
Noise anchor N0 (--mods N0): 6 iid Gaussian columns appended to K1 → the Δ a modality would show if it carried nothing (dilution tax).
Controls (per x): P1_flat / P3_plant = known function of standardised Cx + noise written into the label; K1+Cx must solve, K1r_x must not.
"""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
sys.path.insert(0, str(Path(__file__).resolve().parent))
from wg12_common import *                                                    # noqa

def zs(x, ref): return (x - np.nanmean(ref, 0)) / (np.nanstd(ref, 0) + 1e-9)

def plant(Ctr, Cva, rng, kind):
    Ztr, Zva = zs(Ctr, Ctr), zs(Cva, Ctr); d = Ztr.shape[1]; wts = rng.normal(0, 1, d)
    def f(Z):
        if kind == "flat": return Z @ wts
        return np.tanh(Z[:, 0]) * Z[:, 1 % d] + 0.5 * Z[:, 2 % d] * (Z[:, 0] > 0) + 0.3 * np.sign(Z[:, 1 % d]) * Z[:, 3 % d]
    ftr, fva = f(Ztr), f(Zva); sd = np.nanstd(ftr); noise = 0.3 * sd if kind == "flat" else 2.5 * sd
    return (ftr + rng.normal(0, noise, len(ftr)) > 0).astype(int), (fva + rng.normal(0, noise, len(fva)) > 0).astype(int)

def auc_of(y, p, classes):
    m = y >= 0
    if len(classes) == 2: return float(roc_auc_score(y[m], p[m, 1]))
    return float(roc_auc_score(y[m], p[m], multi_class="ovr", average="macro"))

def run(a):
    t0 = time.time(); rng = np.random.default_rng(0); log = lambda s: print(s, flush=True)
    P, seg, folds, di, ai = load_base(); X, fb = build_all(seg)
    mods = list(a.mods); arms = {m: X[m][0] for m in MODALITIES}; arms["all"] = np.column_stack([X[m][0] for m in MODALITIES])
    arms["N0"] = np.random.default_rng(123).normal(size=(len(seg), 6)).astype(np.float32)          # noise anchor: 6 iid N(0,1) columns → dilution / calibration tax of adding 6 uninformative features
    rows, crows = [], []
    for k, (tr, va, cut, end) in enumerate(folds):
        if a.folds and k not in a.folds: continue
        K1tr, K1va = k1_matrix(P, seg, di, ai, tr, tr), k1_matrix(P, seg, di, ai, tr, va); labs = labels_for_fold(seg, tr, va)
        log(f"[fold{k}] cut {cut.date()} → {end.date()}  n_tr={len(tr)} n_va={len(va)}")
        for x in mods:
            C = arms[x]; Ctr, Cva = C[tr], C[va]
            ok_tr = np.isfinite(K1tr).all(1) & np.isfinite(Ctr).all(1); ok_va = np.isfinite(K1va).all(1) & np.isfinite(Cva).all(1)
            if ok_tr.sum() < 200 or ok_va.sum() < 80:
                log(f"[fold{k}] {x:4s} n/a (n_tr={int(ok_tr.sum())} n_va={int(ok_va.sum())})")
                for lab in a.labels: rows.append(dict(fold=k, x=x, label=lab, n_tr=int(ok_tr.sum()), n_va=int(ok_va.sum())))
                continue
            Xb_tr, Xb_va = np.nan_to_num(K1tr), np.nan_to_num(K1va); Xx_tr, Xx_va = np.nan_to_num(np.column_stack([K1tr, Ctr])), np.nan_to_num(np.column_stack([K1va, Cva]))
            for lab in a.labels:
                cl = classes_of(lab); ytr, yva = labs[lab]; ytr2 = np.where(ok_tr, ytr, -1); yva2 = np.where(ok_va, yva, -1)
                vb, pb = readout(Xb_tr, ytr2, Xb_va, yva2, cl, seed=k); vx, px = readout(Xx_tr, ytr2, Xx_va, yva2, cl, seed=k)
                if px is None or pb is None:
                    rows.append(dict(fold=k, x=x, label=lab, n_tr=int((ytr2 >= 0).sum()), n_va=int((yva2 >= 0).sum()))); continue
                idx = np.where(ytr2 >= 0)[0]; nb = []
                for j in range(a.null):
                    off = (j + 1) * len(idx) // (a.null + 1); yr = ytr2.copy(); yr[idx] = np.roll(ytr2[idx], off)
                    v, _ = readout(Xx_tr, yr, Xx_va, yva2, cl, seed=j, fast=True)
                    if np.isfinite(v): nb.append(v)
                ns = []
                for j in range(a.shift):
                    Cs = shift_within_sym(C, seg, rng); Xs_tr = np.nan_to_num(np.column_stack([K1tr, Cs[tr]])); Xs_va = np.nan_to_num(np.column_stack([K1va, Cs[va]]))
                    v, _ = readout(Xs_tr, ytr2, Xs_va, yva2, cl, seed=j, fast=True)
                    if np.isfinite(v): ns.append(v - vb)
                r = dict(fold=k, x=x, label=lab, n_tr=int((ytr2 >= 0).sum()), n_va=int((yva2 >= 0).sum()), mi_base=vb, mi_x=vx, delta=vx - vb,
                         null_p95=float(np.percentile(nb, 95)) if nb else np.nan, null_mean=float(np.mean(nb)) if nb else np.nan,
                         shift_p95=float(np.percentile(ns, 95)) if ns else np.nan, shift_mean=float(np.mean(ns)) if ns else np.nan,
                         acc_base=float((pb[yva2 >= 0].argmax(1) == yva2[yva2 >= 0]).mean()), acc_x=float((px[yva2 >= 0].argmax(1) == yva2[yva2 >= 0]).mean()),
                         auc_base=auc_of(yva2, pb, cl), auc_x=auc_of(yva2, px, cl))
                r["pass"] = bool(r["delta"] >= 0.005 and r["mi_x"] > r["null_p95"] and r["delta"] > r["shift_p95"]); r["pass10"] = bool(r["pass"] and r["delta"] >= 0.01)
                rows.append(r)
                log(f"[fold{k}] {x:4s} {lab:6s} base={vb:+.4f} x={vx:+.4f} Δ={vx-vb:+.4f} | null95={r['null_p95']:+.4f} shift95(Δ)={r['shift_p95']:+.4f} | auc {r['auc_base']:.3f}→{r['auc_x']:.3f} | {'PASS' if r['pass'] else '-'}")
            if a.posctrl and x != "all":
                for kind in ("flat", "weak"):
                    ytr_p, yva_p = plant(Ctr[ok_tr], Cva[ok_va], rng, kind); ytr2 = np.full(len(tr), -1); ytr2[ok_tr] = ytr_p; yva2 = np.full(len(va), -1); yva2[ok_va] = yva_p
                    vb, _ = readout(Xb_tr, ytr2, Xb_va, yva2, (0, 1), seed=k); vx, _ = readout(Xx_tr, ytr2, Xx_va, yva2, (0, 1), seed=k)
                    crows.append(dict(fold=k, x=x, ctrl="P1_flat" if kind == "flat" else "P3_plant", mi_base=vb, mi_x=vx, delta=vx - vb, n_va=int(ok_va.sum())))
                    log(f"[fold{k}] {x:4s} ctrl {kind:4s} base={vb:+.4f} x={vx:+.4f} Δ={vx-vb:+.4f}")
    df = pd.DataFrame(rows); out = OUTD / "reports" / f"p1_{a.tag}"; out.mkdir(parents=True, exist_ok=True); df.to_csv(out / "rows.tsv", sep="\t", index=False)
    if crows: pd.DataFrame(crows).to_csv(out / "ctrl.tsv", sep="\t", index=False)
    d = df.dropna(subset=["delta"]) if "delta" in df else df.iloc[0:0]
    if len(d):
        summ = d.groupby(["x", "label"]).agg(n_folds=("fold", "count"), delta_med=("delta", "median"), delta_min=("delta", "min"), mi_base_med=("mi_base", "median"), mi_x_med=("mi_x", "median"),
                                             null95_med=("null_p95", "median"), shift95_med=("shift_p95", "median"), folds_pass=("pass", "sum"), folds_pass10=("pass10", "sum"),
                                             auc_base_med=("auc_base", "median"), auc_x_med=("auc_x", "median")).reset_index()
        summ["read_line"] = summ.folds_pass >= 2; summ["file_line"] = (summ.folds_pass10 >= 3)
        summ.to_csv(out / "summary.tsv", sep="\t", index=False); pd.set_option("display.width", 250); print(summ.to_string())
    json.dump(dict(args=vars(a), minutes=(time.time() - t0) / 60), open(out / "meta.json", "w"), indent=1, default=str)
    print(f"done {(time.time()-t0)/60:.1f} min → {out}")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mods", nargs="+", default=MODALITIES + ["all"]); ap.add_argument("--labels", nargs="+", default=LABELS)
    ap.add_argument("--null", type=int, default=20); ap.add_argument("--shift", type=int, default=20); ap.add_argument("--folds", type=int, nargs="*", default=None)
    ap.add_argument("--posctrl", action="store_true"); ap.add_argument("--tag", default="main")
    run(ap.parse_args())
