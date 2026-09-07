"""well_gen9 Phase 1 — two-arm MI-LB probe on the first-passage labels (dev, WF K=3 expanding, label-roll null).
  arms    A (daily own feats + segment entry feats) vs Apath (A + 4h path feats); identical valid rows.
  labels  sl_hit_{1.0,1.5}_{24,72} (binary) + mae24 fold-train terciles (3-class); primary = sl_hit_1.5_24.
  strata  |r_168h| fold-train terciles (wg8: only >null stratum was r168_hi); weekend / weekday.
  Go      MI-LB > null p95 ∧ > +0.002 ∧ ≥ 2/3 folds; Apath marginal = Apath − A > +0.002.
  controls (--posctrl) P1_flat: linear function of A feats + noise (both arms must solve);
           P3_plant: hidden vol regime (dwell 30 segments, scale 0.6 / 1.0 / 2.5) multiplies the real path → label = 1[mae24·s ≥ 1.5],
           Apath feats (mae_p24, mfe_p24, hl_ratio, prev_hit) rebuilt on the planted path, A feats untouched → A ≈ null, Apath must solve.
Writes autoresearch/well_gen9/reports/p1_{tag}/{rows,strata_rows,summary,strata_summary}.tsv
"""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
sys.path.insert(0, str(Path(__file__).resolve().parent))
from wg9_common import *                                                      # noqa

PATH_IDX = {f: len(PRICE_FEATS) + len(A_SEG_FEATS) + i for i, f in enumerate(PATH_FEATS)}

def zs(x, ref): return (x - np.nanmean(ref, 0)) / (np.nanstd(ref, 0) + 1e-9)

def plant_flat(A_tr, A_va, rng):
    w = rng.normal(0, 1, A_tr.shape[1]); Ztr, Zva = np.nan_to_num(zs(A_tr, A_tr)), np.nan_to_num(zs(A_va, A_tr))
    ftr, fva = Ztr @ w, Zva @ w; sd = np.std(ftr)
    return (ftr + rng.normal(0, 0.3 * sd, len(ftr)) > 0).astype(int), (fva + rng.normal(0, 0.3 * sd, len(fva)) > 0).astype(int)

def plant_regime(seg, rng, dwell=30, sc=(0.6, 1.0, 2.5)):
    """Per-symbol hidden regime with geometric dwell; returns (scale_t, scale_prev_t)."""
    scale = np.ones(len(seg)); prev = np.ones(len(seg))
    for s, g in seg.groupby("sym"):
        n = len(g); st = np.zeros(n, int); cur = rng.integers(3); i = 0
        while i < n:
            d = int(rng.geometric(1.0 / dwell)); st[i:i + d] = cur; i += d; cur = rng.integers(3)
        sca = np.array(sc)[st]; scale[g.index] = sca; prev[g.index] = np.r_[sca[0], sca[:-1]]
    return scale, prev

def plant_apply(seg, Ap, scale, scale_prev):
    """Planted label and planted Apath feature matrix (A columns untouched)."""
    y = np.where(np.isfinite(seg.mae24), (seg.mae24.to_numpy() * scale >= 1.5).astype(int), -1)
    X = Ap.copy()
    for f in ("mae_p24", "mfe_p24", "hl_ratio"): X[:, PATH_IDX[f]] = Ap[:, PATH_IDX[f]] * scale_prev
    prev_mae = seg.groupby("sym").mae24.shift(1).to_numpy()
    X[:, PATH_IDX["prev_hit"]] = np.where(np.isfinite(prev_mae), (prev_mae * scale_prev >= 1.5).astype(float), np.nan)
    return y, X

def strata_stats(y, p, strata, classes):
    out = {}
    for name, m in strata.items():
        m = m & (y >= 0)
        if m.sum() < 30 or len(np.unique(y[m])) < 2: out[name] = (np.nan, np.nan, np.nan, int(m.sum())); continue
        pr, yy = p[m], y[m]; mi = mi_lb(yy, pr, classes); acc = float((pr.argmax(1) == yy).mean())
        auc = float(roc_auc_score(yy, pr[:, 1])) if len(classes) == 2 else float(roc_auc_score((yy == 2).astype(int), pr[:, 2]))   # 3-class: top tercile vs rest
        out[name] = (mi, acc, auc, int(m.sum()))
    return out

def run(a):
    t0 = time.time(); rng = np.random.default_rng(0); log = lambda s: print(s, flush=True)
    P = load_daily(); seg = load_segments_path(); folds = seg_folds_h(P, seg); F, di = arm_feats(P, seg)
    scale, scale_prev = plant_regime(seg, rng); y_pl, Ap_pl = plant_apply(seg, F["Apath"], scale, scale_prev)
    rows, srows = [], []
    for k, (tr, va, cut, end) in enumerate(folds):
        if a.folds and k not in a.folds: continue
        va_ok = np.isfinite(F["Apath"][va]).all(1) & (seg.sig1.to_numpy()[va] != 0)
        tr_ok = {arm: np.isfinite(F[arm][tr]).all(1) for arm in F}
        labs = labels_for_fold(seg, tr, va)
        if a.posctrl:
            labs["P1_flat"] = plant_flat(F["A"][tr], F["A"][va], rng); labs["P3_plant"] = (y_pl[tr], y_pl[va])
        strata, q = r168_strata(seg, tr, va); wk = seg.weekend.to_numpy()[va] == 1; strata.update({"weekend": wk, "weekday": ~wk})
        log(f"[fold{k}] cut {cut.date()} → {end.date()}  n_tr A/Apath = {tr_ok['A'].sum()}/{tr_ok['Apath'].sum()}  n_va(common) = {va_ok.sum()}  r168 q = {np.round(q, 3)}")
        for lab, (ytr, yva) in labs.items():
            classes = (0, 1, 2) if lab == "mae24" else (0, 1)
            for arm in a.arms:
                Xtr, Xva = (Ap_pl[tr], Ap_pl[va]) if (lab == "P3_plant" and arm == "Apath") else (F[arm][tr], F[arm][va])
                ytr2 = np.where(tr_ok[arm], ytr, -1); yva2 = np.where(va_ok, yva, -1); Xtr2, Xva2 = np.nan_to_num(Xtr), np.nan_to_num(Xva)
                v, p = readout(Xtr2, ytr2, Xva2, yva2, classes, seed=k)
                if p is None:
                    rows.append(dict(fold=k, arm=arm, label=lab, mi_lb=np.nan, null_p95=np.nan, null_mean=np.nan, n_tr=int((ytr2 >= 0).sum()), n_va=int((yva2 >= 0).sum()), acc=np.nan, auc=np.nan)); continue
                st = strata_stats(yva2, p, strata, classes); idx = np.where(ytr2 >= 0)[0]; nb = []; nbs = {s: [] for s in strata}
                n_null = a.null if not lab.startswith("P") else 5
                for j in range(n_null):
                    off = (j + 1) * len(idx) // (n_null + 1); yr = ytr2.copy(); yr[idx] = np.roll(ytr2[idx], off)
                    vv, pp = readout(Xtr2, yr, Xva2, yva2, classes, seed=j, fast=True)
                    if np.isfinite(vv):
                        nb.append(vv); s2 = strata_stats(yva2, pp, strata, classes)
                        for s in strata: nbs[s].append(s2[s][0])
                nb = np.array(nb); p95 = float(np.nanpercentile(nb, 95)) if len(nb) else np.nan; mv = yva2 >= 0
                auc = float(roc_auc_score(yva2[mv], p[mv, 1])) if len(classes) == 2 else float(roc_auc_score((yva2[mv] == 2).astype(int), p[mv, 2]))
                rows.append(dict(fold=k, arm=arm, label=lab, mi_lb=v, null_p95=p95, null_mean=float(np.nanmean(nb)) if len(nb) else np.nan, n_tr=int((ytr2 >= 0).sum()), n_va=int(mv.sum()),
                                 acc=float((p[mv].argmax(1) == yva2[mv]).mean()), auc=auc, base_rate=float(np.mean(yva2[mv] == (1 if len(classes) == 2 else 2)))))
                for s in strata:
                    mi, acc, au, cnt = st[s]; arr = np.array(nbs[s], float)
                    srows.append(dict(fold=k, arm=arm, label=lab, stratum=s, mi_lb=mi, null_p95=float(np.nanpercentile(arr, 95)) if np.isfinite(arr).any() else np.nan, acc=acc, auc=au, n=cnt))
                log(f"[fold{k}] {arm:5s} {lab:13s} MI={v:+.4f} null95={p95:+.4f} auc={auc:.3f} | r168 lo/mid/hi {st['r168_lo'][0]:+.4f}/{st['r168_mid'][0]:+.4f}/{st['r168_hi'][0]:+.4f} | wkend {st['weekend'][0]:+.4f} wkday {st['weekday'][0]:+.4f}")
    df = pd.DataFrame(rows); sd = pd.DataFrame(srows); out = OUTD / "reports" / f"p1_{a.tag}"; out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "rows.tsv", sep="\t", index=False); sd.to_csv(out / "strata_rows.tsv", sep="\t", index=False)
    df["pass"] = (df.mi_lb > df.null_p95) & (df.mi_lb > 0.002)
    summ = df.dropna(subset=["mi_lb"]).groupby(["arm", "label"]).agg(mi_med=("mi_lb", "median"), null95_med=("null_p95", "median"), mi_min=("mi_lb", "min"), folds_pass=("pass", "sum"), n_folds=("fold", "count"), auc_med=("auc", "median"), acc_med=("acc", "median")).reset_index()
    refA = summ[summ.arm == "A"].set_index("label").mi_med
    summ["d_vs_A"] = summ.apply(lambda r: r.mi_med - refA.get(r.label, np.nan) if r.arm == "Apath" else np.nan, axis=1)
    per_fold_d = df.pivot_table(index=["label", "fold"], columns="arm", values="mi_lb")
    if "Apath" in per_fold_d and "A" in per_fold_d:
        dd = (per_fold_d["Apath"] - per_fold_d["A"]).groupby("label").agg(["median", "min", lambda x: int((x > 0.002).sum())])
        dd.columns = ["dApath_med", "dApath_min", "dApath_folds_gt002"]; summ = summ.merge(dd, left_on="label", right_index=True, how="left")
    base = (summ.mi_med > summ.null95_med) & (summ.mi_med > 0.002) & (summ.folds_pass >= 2)
    summ["Go"] = np.where(summ.arm == "Apath", base & (summ.get("dApath_med", pd.Series(np.nan, index=summ.index)) > 0.002), base)
    summ["Go_any"] = base
    summ.to_csv(out / "summary.tsv", sep="\t", index=False)
    ss = sd.groupby(["arm", "label", "stratum"]).agg(mi_med=("mi_lb", "median"), null95_med=("null_p95", "median"), auc_med=("auc", "median"), n_med=("n", "median")).reset_index()
    ss.to_csv(out / "strata_summary.tsv", sep="\t", index=False)
    json.dump(dict(args=vars(a), minutes=(time.time() - t0) / 60), open(out / "meta.json", "w"), indent=1, default=str)
    pd.set_option("display.width", 260); print(summ.to_string()); print(ss[ss.label.isin([PRIMARY, "mae24"])].to_string()); print(f"done {(time.time()-t0)/60:.1f} min → {out}")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", nargs="+", default=["A", "Apath"]); ap.add_argument("--null", type=int, default=20)
    ap.add_argument("--folds", type=int, nargs="*", default=None); ap.add_argument("--posctrl", action="store_true"); ap.add_argument("--tag", default="main")
    run(ap.parse_args())
