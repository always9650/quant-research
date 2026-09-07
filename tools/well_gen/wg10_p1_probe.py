"""well_gen10 Phase 1 — S0 / SIG / SIG+S0 × cs24 / ll24 / csrank24 / dir24 × strata (|r_168h| terciles, BTC shock) MI-LB probe.
Same readout (HGB + temperature calibration), label-roll null 20, wg8 segment folds; valid rows identical across arms.
Controls (S0 vs SIG): P1_flat (linear in S0 + noise), P3_plant = 1[Lévy area(asset, BTC) > train median] + noise (order structure).
Go = mi_med > null95 ∧ > +0.002 ∧ folds_pass ≥ 2 ; SIG marginal = (SIG+S0) − S0 > +0.002 in ≥ 2 folds.
"""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
sys.path.insert(0, str(Path(__file__).resolve().parent))
from wg10_common import *                                                    # noqa

def zs(x, ref): return (x - np.nanmean(ref, 0)) / (np.nanstd(ref, 0) + 1e-9)

def strata_stats(y, p, strata, classes):
    out = {}
    for name, m in strata.items():
        m = m & (y >= 0)
        if m.sum() < 30 or len(np.unique(y[m])) < 2: out[name] = (np.nan, np.nan, np.nan, int(m.sum())); continue
        pr, yy = p[m], y[m]; mi = mi_lb(yy, pr, classes); acc = float((pr.argmax(1) == yy).mean())
        auc = float(roc_auc_score(yy, pr[:, 1])) if len(classes) == 2 else float(roc_auc_score((yy == 2).astype(int), pr[:, 2]))
        out[name] = (mi, acc, auc, int(m.sum()))
    return out

def run(a):
    t0 = time.time(); rng = np.random.default_rng(0); log = lambda s: print(s, flush=True)
    P = load_daily(); seg = add_labels(load_segments()); folds = seg_folds(P, seg); paths = build_paths(seg); XS = sig_feats(paths); S0 = paths["S0"]
    la_all = np.full(len(seg), np.nan); okp = np.isfinite(paths["dX"]).all((1, 2)); la_all[okp] = levy_area(paths["dX"][okp])
    rows, srows = [], []
    for k, (tr, va, cut, end) in enumerate(folds):
        if a.folds and k not in a.folds: continue
        S0_tr = np.column_stack([S0[tr], sigma_ratio(seg, tr, tr)]); S0_va = np.column_stack([S0[va], sigma_ratio(seg, tr, va)])
        feats = {"S0": (S0_tr, S0_va), "SIG": (XS[tr], XS[va]), "SIGS0": (np.column_stack([XS[tr], S0_tr]), np.column_stack([XS[va], S0_va]))}
        va_ok = np.isfinite(feats["SIGS0"][1]).all(1); tr_ok = {arm: np.isfinite(feats[arm][0]).all(1) for arm in feats}
        labs = labels_for_fold(seg, tr, va)
        if a.posctrl:
            Ztr, Zva = zs(np.nan_to_num(S0_tr), np.nan_to_num(S0_tr)), zs(np.nan_to_num(S0_va), np.nan_to_num(S0_tr))
            f = lambda Z: 1.0 * Z[:, 2] - 0.8 * Z[:, 9] + 0.6 * Z[:, 13] + 0.5 * Z[:, 8]; ftr, fva = f(Ztr), f(Zva); sd = np.nanstd(ftr)
            labs["P1_flat"] = ((ftr + rng.normal(0, 0.3 * sd, len(ftr)) > 0).astype(int), (fva + rng.normal(0, 0.3 * sd, len(fva)) > 0).astype(int))
            med = np.nanmedian(la_all[tr]); sdl = np.nanstd(la_all[tr])
            ptr = np.where(np.isfinite(la_all[tr]), (la_all[tr] - med + rng.normal(0, 0.5 * sdl, len(tr)) > 0).astype(int), -1)
            pva = np.where(np.isfinite(la_all[va]), (la_all[va] - med + rng.normal(0, 0.5 * sdl, len(va)) > 0).astype(int), -1)
            labs["P3_levy"] = (ptr, pva)
        q = np.nanquantile(seg.abs_r168.to_numpy()[tr], [1/3, 2/3]); t3 = np.digitize(seg.abs_r168.to_numpy()[va], q); sh = paths["shock"][va]
        strata = {"r168_lo": t3 == 0, "r168_mid": t3 == 1, "r168_hi": t3 == 2, "btc_shock": sh, "no_shock": ~sh}
        log(f"[fold{k}] {cut.date()}→{end.date()} n_tr S0/SIG = {tr_ok['S0'].sum()}/{tr_ok['SIG'].sum()} n_va(common) = {va_ok.sum()}")
        for lab, (ytr, yva) in labs.items():
            classes = (0, 1, 2) if lab == "csrank24" else (0, 1)
            for arm in a.arms:
                Xtr, Xva = feats[arm]; ytr2 = np.where(tr_ok[arm], ytr, -1); yva2 = np.where(va_ok, yva, -1); Xtr2, Xva2 = np.nan_to_num(Xtr), np.nan_to_num(Xva)
                v, p = readout(Xtr2, ytr2, Xva2, yva2, classes, seed=k)
                if p is None: rows.append(dict(fold=k, arm=arm, label=lab, mi_lb=np.nan, null_p95=np.nan, n_tr=int((ytr2 >= 0).sum()), n_va=int((yva2 >= 0).sum()))); continue
                st = strata_stats(yva2, p, strata, classes); idx = np.where(ytr2 >= 0)[0]; nb = []; nbs = {s: [] for s in strata}
                for j in range(a.null):
                    off = (j + 1) * len(idx) // (a.null + 1); yr = ytr2.copy(); yr[idx] = np.roll(ytr2[idx], off)
                    vv, pp = readout(Xtr2, yr, Xva2, yva2, classes, seed=j, fast=True)
                    if np.isfinite(vv):
                        nb.append(vv); s2 = strata_stats(yva2, pp, strata, classes)
                        for s in strata: nbs[s].append(s2[s][0])
                nb = np.array(nb); p95 = float(np.nanpercentile(nb, 95)) if len(nb) else np.nan; mv = yva2 >= 0
                auc = float(roc_auc_score(yva2[mv], p[mv, 1])) if len(classes) == 2 else float(roc_auc_score((yva2[mv] == 2).astype(int), p[mv, 2]))
                rows.append(dict(fold=k, arm=arm, label=lab, mi_lb=v, null_p95=p95, null_mean=float(np.nanmean(nb)) if len(nb) else np.nan, n_tr=int((ytr2 >= 0).sum()), n_va=int(mv.sum()), acc=float((p[mv].argmax(1) == yva2[mv]).mean()), auc=auc))
                for s in strata:
                    mi, acc, au, cnt = st[s]; arr = np.array(nbs[s], float)
                    srows.append(dict(fold=k, arm=arm, label=lab, stratum=s, mi_lb=mi, null_p95=float(np.nanpercentile(arr, 95)) if np.isfinite(arr).any() else np.nan, acc=acc, auc=au, n=cnt))
                log(f"[fold{k}] {arm:5s} {lab:9s} MI={v:+.4f} null95={p95:+.4f} auc={auc:.3f} | r168 lo/mid/hi {st['r168_lo'][0]:+.4f}/{st['r168_mid'][0]:+.4f}/{st['r168_hi'][0]:+.4f} | shock {st['btc_shock'][0]:+.4f} (n={st['btc_shock'][3]})")
    df = pd.DataFrame(rows); sd = pd.DataFrame(srows); out = OUTD / "reports" / f"p1_{a.tag}"; out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "rows.tsv", sep="\t", index=False); sd.to_csv(out / "strata_rows.tsv", sep="\t", index=False)
    df["pass"] = (df.mi_lb > df.null_p95) & (df.mi_lb > 0.002)
    summ = df.dropna(subset=["mi_lb"]).groupby(["arm", "label"]).agg(mi_med=("mi_lb", "median"), null95_med=("null_p95", "median"), mi_min=("mi_lb", "min"), folds_pass=("pass", "sum"), n_folds=("fold", "count"), acc_med=("acc", "median"), auc_med=("auc", "median")).reset_index()
    piv = df.pivot_table(index=["label", "fold"], columns="arm", values="mi_lb")
    marg = (piv["SIGS0"] - piv["S0"]).groupby("label").agg(marg_med="median", marg_folds=lambda x: int((x > 0.002).sum())) if "SIGS0" in piv and "S0" in piv else None
    summ["d_vs_S0"] = summ.apply(lambda r: r.mi_med - summ[(summ.arm == "S0") & (summ.label == r.label)].mi_med.iloc[0] if (summ.arm == "S0").any() else np.nan, axis=1)
    if marg is not None:
        summ["sig_marg_med"] = summ.apply(lambda r: marg.loc[r.label, "marg_med"] if r.arm == "SIGS0" else np.nan, axis=1)
        summ["sig_marg_folds"] = summ.apply(lambda r: marg.loc[r.label, "marg_folds"] if r.arm == "SIGS0" else np.nan, axis=1)
    base = (summ.mi_med > summ.null95_med) & (summ.mi_med > 0.002) & (summ.folds_pass >= 2)
    summ["Go"] = np.where(summ.arm == "SIGS0", base & (summ.get("sig_marg_folds", 0) >= 2), base)
    summ.to_csv(out / "summary.tsv", sep="\t", index=False)
    ss = sd.groupby(["arm", "label", "stratum"]).agg(mi_med=("mi_lb", "median"), null95_med=("null_p95", "median"), auc_med=("auc", "median"), n_med=("n", "median")).reset_index(); ss.to_csv(out / "strata_summary.tsv", sep="\t", index=False)
    json.dump(dict(args=vars(a), minutes=(time.time() - t0) / 60), open(out / "meta.json", "w"), indent=1, default=str)
    pd.set_option("display.width", 250); print(summ.to_string()); print(ss.to_string()); print(f"done {(time.time()-t0)/60:.1f} min → {out}")

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--arms", nargs="+", default=["S0", "SIG", "SIGS0"]); ap.add_argument("--null", type=int, default=20)
    ap.add_argument("--folds", type=int, nargs="*", default=None); ap.add_argument("--posctrl", action="store_true"); ap.add_argument("--tag", default="main"); run(ap.parse_args())
