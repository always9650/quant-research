"""well_gen8 Phase 1 — K0 / K1 / K2 × y_net / y_mag × strata (fomc in/out, |r_168h| terciles) MI-LB probe on W1 segments.

Same readout for every arm (xasset HGB + 85/15 chronological temperature calibration). Null = label-roll refit (20 offsets)
per (arm, label, fold); strata read on the same fitted probabilities (null strata from the same rolled fits).
Valid rows per fold are identical across arms (finite K1 and K2 features); train rows per arm as available
(K0: all; K1: finite daily row; K2: rows with wg7 OOS probs → fold 1, 2 only; K1r = K1 refit on K2's train rows).
Go(K0)  = mi_med > null95_med ∧ mi_med > +0.002 ∧ folds_pass ≥ 2
Go(K1)  = Go-style ∧ mi_med > K0 + 0.002 ;  Go(K2) = Go-style ∧ mi_med > K1r + 0.002
Controls (K0 features only): P1_flat = strong known function of K0 + noise (pipeline check);
                             P3_plant = weak nonlinear known function of K0 + noise (learnability at realistic MI).
"""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
sys.path.insert(0, str(Path(__file__).resolve().parent))
from wg8_common import *                                                     # noqa

def zs(x, ref): return (x - np.nanmean(ref, 0)) / (np.nanstd(ref, 0) + 1e-9)

def plant_labels(K0_tr, K0_va, rng, kind):
    """Known functions of the (train-standardised) K0 features + Gaussian noise → binary labels (train, valid)."""
    def f(Z):
        s_r, mom, tr6, br, fa = Z.T
        if kind == "flat": return 1.0 * tr6 - 0.8 * s_r + 0.6 * br + 0.4 * mom
        return np.tanh(tr6) * (br) + 0.5 * (-s_r) * (mom > 0) + 0.3 * fa * np.sign(tr6)   # weak interaction structure
    Ztr, Zva = zs(K0_tr, K0_tr), zs(K0_va, K0_tr); ftr, fva = f(Ztr), f(Zva); sd = np.nanstd(ftr)
    noise = 0.3 * sd if kind == "flat" else 2.5 * sd
    ytr = (ftr + rng.normal(0, noise, len(ftr)) > 0).astype(int); yva = (fva + rng.normal(0, noise, len(fva)) > 0).astype(int)
    return ytr, yva

def strata_stats(y, p, strata, classes):
    out = {}
    for name, m in strata.items():
        m = m & (y >= 0)
        if m.sum() < 30 or len(np.unique(y[m])) < 2: out[name] = (np.nan, np.nan, np.nan, int(m.sum())); continue
        pr, yy = p[m], y[m]; mi = mi_lb(yy, pr, classes); acc = float((pr.argmax(1) == yy).mean())
        auc = float(roc_auc_score(yy, pr[:, 1])) if len(classes) == 2 else float(roc_auc_score((yy == 0).astype(int), pr[:, 0]))   # 3-class: loss-vs-rest
        out[name] = (mi, acc, auc, int(m.sum()))
    return out

def run(a):
    t0 = time.time(); rng = np.random.default_rng(0); log = lambda s: print(s, flush=True)
    P = load_daily(); days = P["days"]; seg = load_segments(); folds = seg_folds(P, seg)
    di, ai = map_daily_rows(seg, days); Xd = daily_feats(P, di, ai); vs = seg.vol_size.to_numpy()[:, None].astype(np.float32)
    pr7 = wg7_oos_probs(P, log=log); X7 = np.full((len(seg), 5), np.nan, np.float32); m = di >= 0; X7[m] = pr7[di[m], ai[m]]
    base = seg[["mom_strength", "trend_r6", "breadth", "flip_age"]].to_numpy(np.float32)
    rows, srows = [], []
    for k, (tr, va, cut, end) in enumerate(folds):
        if a.folds and k not in a.folds: continue
        sr_tr, sr_va = sigma_ratio(seg, tr, tr), sigma_ratio(seg, tr, va)
        K0_tr = np.column_stack([sr_tr, base[tr]]); K0_va = np.column_stack([sr_va, base[va]])
        K1_tr = np.column_stack([K0_tr, Xd[tr], vs[tr]]); K1_va = np.column_stack([K0_va, Xd[va], vs[va]])
        K2_tr = np.column_stack([K1_tr, X7[tr]]); K2_va = np.column_stack([K1_va, X7[va]])
        va_ok = np.isfinite(K2_va).all(1)                                   # identical valid rows for every arm
        tr_ok = {"K0": np.isfinite(K0_tr).all(1), "K1": np.isfinite(K1_tr).all(1), "K2": np.isfinite(K2_tr).all(1)}; tr_ok["K1r"] = tr_ok["K2"]
        feats = {"K0": (K0_tr, K0_va), "K1": (K1_tr, K1_va), "K1r": (K1_tr, K1_va), "K2": (K2_tr, K2_va)}
        labs = labels_for_fold(seg, tr, va)
        if a.posctrl:
            labs["P1_flat"] = plant_labels(K0_tr, K0_va, rng, "flat"); labs["P3_plant"] = plant_labels(K0_tr, K0_va, rng, "weak")
        # strata on valid rows
        fin = np.asarray(fomc_window_mask(pd.DatetimeIndex(seg.day.iloc[va]), P["cal"]))
        q = np.nanquantile(seg.abs_r168.to_numpy()[tr], [1/3, 2/3]); t3 = np.digitize(seg.abs_r168.to_numpy()[va], q)
        strata = {"fomc_in": fin, "fomc_out": ~fin, "r168_lo": t3 == 0, "r168_mid": t3 == 1, "r168_hi": t3 == 2}
        log(f"[fold{k}] cut {cut.date()} → {end.date()}  n_tr K0/K1/K2 = {tr_ok['K0'].sum()}/{tr_ok['K1'].sum()}/{tr_ok['K2'].sum()}  n_va(common) = {va_ok.sum()}")
        for lab, (ytr, yva) in labs.items():
            classes = (0, 1, 2) if lab == "y_mag" else (0, 1)
            for arm in a.arms:
                if lab.startswith("P") and arm != "K0": continue           # controls on K0 only
                Xtr, Xva = feats[arm]; ytr2 = np.where(tr_ok[arm], ytr, -1); yva2 = np.where(va_ok, yva, -1)
                Xtr2, Xva2 = np.nan_to_num(Xtr), np.nan_to_num(Xva)
                v, p = readout(Xtr2, ytr2, Xva2, yva2, classes, seed=k)
                if p is None:
                    rows.append(dict(fold=k, arm=arm, label=lab, mi_lb=np.nan, null_p95=np.nan, null_mean=np.nan, n_tr=int((ytr2 >= 0).sum()), n_va=int((yva2 >= 0).sum()), acc=np.nan)); log(f"[fold{k}] {arm:4s} {lab:8s} n/a (n_tr={int((ytr2>=0).sum())})"); continue
                st = strata_stats(yva2, p, strata, classes)
                idx = np.where(ytr2 >= 0)[0]; nb = []; nbs = {s: [] for s in strata}
                for j in range(a.null):
                    off = (j + 1) * len(idx) // (a.null + 1); yr = ytr2.copy(); yr[idx] = np.roll(ytr2[idx], off)
                    vv, pp = readout(Xtr2, yr, Xva2, yva2, classes, seed=j, fast=True)
                    if np.isfinite(vv):
                        nb.append(vv); s2 = strata_stats(yva2, pp, strata, classes)
                        for s in strata: nbs[s].append(s2[s][0])
                nb = np.array(nb); p95 = float(np.nanpercentile(nb, 95)) if len(nb) else np.nan
                mv = yva2 >= 0
                rows.append(dict(fold=k, arm=arm, label=lab, mi_lb=v, null_p95=p95, null_mean=float(np.nanmean(nb)) if len(nb) else np.nan, n_tr=int((ytr2 >= 0).sum()), n_va=int(mv.sum()),
                                 acc=float((p[mv].argmax(1) == yva2[mv]).mean()), auc=float(roc_auc_score(yva2[mv], p[mv, 1])) if len(classes) == 2 else float(roc_auc_score((yva2[mv] == 0).astype(int), p[mv, 0]))))
                for s in strata:
                    mi, acc, auc, cnt = st[s]; arr = np.array(nbs[s], float)
                    srows.append(dict(fold=k, arm=arm, label=lab, stratum=s, mi_lb=mi, null_p95=float(np.nanpercentile(arr, 95)) if np.isfinite(arr).any() else np.nan, acc=acc, auc=auc, n=cnt))
                log(f"[fold{k}] {arm:4s} {lab:8s} MI={v:+.4f} null95={p95:+.4f} acc={rows[-1]['acc']:.3f} auc={rows[-1]['auc']:.3f} | fomc_in {st['fomc_in'][0]:+.4f} out {st['fomc_out'][0]:+.4f} | r168 lo/mid/hi {st['r168_lo'][0]:+.4f}/{st['r168_mid'][0]:+.4f}/{st['r168_hi'][0]:+.4f}")
    df = pd.DataFrame(rows); sd = pd.DataFrame(srows); out = OUTD / "reports" / f"p1_{a.tag}"; out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "rows.tsv", sep="\t", index=False); sd.to_csv(out / "strata_rows.tsv", sep="\t", index=False)
    df["pass"] = (df.mi_lb > df.null_p95) & (df.mi_lb > 0.002)
    summ = df.dropna(subset=["mi_lb"]).groupby(["arm", "label"]).agg(mi_med=("mi_lb", "median"), null95_med=("null_p95", "median"), mi_min=("mi_lb", "min"), folds_pass=("pass", "sum"), n_folds=("fold", "count"), acc_med=("acc", "median"), auc_med=("auc", "median")).reset_index()
    ref = {arm: summ[summ.arm == arm].set_index("label").mi_med for arm in ("K0", "K1", "K1r") if arm in set(summ.arm)}
    # K0 / K1 medians restricted to folds where K2 exists, for the fair K2 comparison
    k2f = sorted(df[(df.arm == "K2") & df.mi_lb.notna()].fold.unique()); sub = df[df.fold.isin(k2f)].groupby(["arm", "label"]).mi_lb.median()
    summ["d_vs_K0"] = summ.apply(lambda r: r.mi_med - ref.get("K0", pd.Series(dtype=float)).get(r.label, np.nan), axis=1)
    summ["d_vs_K1r"] = summ.apply(lambda r: (sub.get(("K2", r.label), np.nan) - sub.get(("K1r", r.label), np.nan)) if r.arm == "K2" else np.nan, axis=1)
    summ["d_vs_K1"] = summ.apply(lambda r: (sub.get(("K2", r.label), np.nan) - sub.get(("K1", r.label), np.nan)) if r.arm == "K2" else np.nan, axis=1)
    base = (summ.mi_med > summ.null95_med) & (summ.mi_med > 0.002) & (summ.folds_pass >= 2)
    summ["Go"] = np.where(summ.arm == "K1", base & (summ.d_vs_K0 > 0.002), np.where(summ.arm == "K2", base & (summ.d_vs_K1r > 0.002), base))
    summ.to_csv(out / "summary.tsv", sep="\t", index=False)
    ss = sd.groupby(["arm", "label", "stratum"]).agg(mi_med=("mi_lb", "median"), null95_med=("null_p95", "median"), acc_med=("acc", "median"), auc_med=("auc", "median"), n_med=("n", "median")).reset_index()
    ss.to_csv(out / "strata_summary.tsv", sep="\t", index=False)
    json.dump(dict(args=vars(a), minutes=(time.time() - t0) / 60), open(out / "meta.json", "w"), indent=1, default=str)
    pd.set_option("display.width", 250); print(summ.to_string()); print(ss.to_string()); print(f"done {(time.time()-t0)/60:.1f} min → {out}")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", nargs="+", default=["K0", "K1", "K1r", "K2"]); ap.add_argument("--null", type=int, default=20)
    ap.add_argument("--folds", type=int, nargs="*", default=None); ap.add_argument("--posctrl", action="store_true"); ap.add_argument("--tag", default="main")
    run(ap.parse_args())
