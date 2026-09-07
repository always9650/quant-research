"""well_gen7 Phase 1 — three-arm same-readout MI-LB probe on vol-state labels (spec design.md, frozen b261ee0).

Arms (all → the xasset HGB readout with 85/15 chronological temperature calibration, imported not copied):
  A     : 14 own daily feats (incl. vol20/vol60/hl20/carry7) + asset one-hot
  Aplus : A + ex-ante scheduled flags (FLAG_NAMES; no surprise — P0)
  S     : ssl S1 frozen embedding (cached per-fold encoders, T=60 4h bars) + one-hot + flags   (control, expected <= A+)
Labels: vs5 (fold-train per-asset terciles, 3-class) [primary]; rev24 / rev72 (binary) [secondary].
Controls: P1_flat (xasset tabular positive control, terciles); plant_vol (P3-type learnability: hidden 3-state Markov vol
          regime planted into the price path, features rebuilt on the planted path, label = regime over D+1..D+5; arm A must solve).
Null: label-roll refit, 20 offsets, per (arm, label, fold). Strata: fomc_window in / out (D−E ∈ {−1,0}) MI-LB + accuracy on
the same fitted probabilities (null strata from the same rolled fits).
Go(A)     = mi_med > null95_med ∧ mi_med > +0.002 ∧ folds_pass ≥ 2
Go(Aplus) = Go(A-style) ∧ mi_med > A + 0.002        (flag marginal)
Go(S)     = Go(A-style) ∧ mi_med > Aplus + 0.002     (design: > A+ + 0.002)
"""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
sys.path.insert(0, str(Path(__file__).resolve().parent))
from wg7_common import *                                                      # noqa
from build_panel import crypto_close, price_feats
from probe_three_arm import readout, wf_folds, tercile, build_A, entropy, mi_lb, posctrl_labels
from probe_ssl import corpus_index, day_ends, embed_days
import pretrain as PT

def plant_vol(P, days, rng, dwell=30, sc=(0.6, 1.0, 1.6), h=5):
    """Hidden Markov vol regime g per asset re-shapes the daily path (pure vol scaling, zero drift). Returns (X_plant (n,NC,14), g_label (n,NC))."""
    n = len(days); Xp = np.full((n, NC, len(PRICE_FEATS)), np.nan, np.float32); G = np.full((n, NC), -1, int)
    for a, s in enumerate(CRYPTO):
        px = crypto_close(s, days, "7d"); c = px.Close.values; ok = np.isfinite(c)
        g = np.zeros(n, int); stay = 1 - 1 / dwell
        for t in range(1, n): g[t] = g[t - 1] if rng.random() < stay else rng.integers(0, 3)
        lr = np.log(px.Close).diff().fillna(0.0).values * np.array(sc)[g]
        c2 = np.exp(np.log(np.nanmax([c[ok][0], 1e-9])) + np.cumsum(lr)); ratio = c2 / np.where(ok, c, np.nan)
        px2 = px.copy()
        for col in ("Open", "High", "Low", "Close"): px2[col] = px[col].values * ratio
        Xp[:, a] = price_feats(px2).values
        for t in range(n - h):
            v, cnt = np.unique(g[t + 1:t + 1 + h], return_counts=True); G[t, a] = v[np.argmax(cnt)]
        G[~ok, a] = -1
    return Xp, G

def strata_stats(y, p, mask, classes):
    out = {}
    for name, m in (("in", mask), ("out", ~mask)):
        m = m & (y >= 0)
        if m.sum() < 30 or len(np.unique(y[m])) < 2: out[name] = (np.nan, np.nan, np.nan, int(m.sum())); continue
        pr = p[m]; yy = y[m]
        mi = mi_lb(yy, pr, classes); acc = float((pr.argmax(1) == yy).mean())
        auc = float(roc_auc_score(yy, pr[:, 1])) if len(classes) == 2 else float(roc_auc_score((yy == 2).astype(int), pr[:, 2]))
        out[name] = (mi, acc, auc, int(m.sum()))
    return out

def run(a):
    t0 = time.time(); rng = np.random.default_rng(0); log = lambda s: print(s, flush=True)
    P = load_daily(); days = P["days"]; n = len(days); dev_idx = np.where(days <= DEV_END)[0]; nd = len(dev_idx)
    C = PT.load_corpus(); look = corpus_index(C); E = day_ends(C, look, days, a.T)
    # labels (continuous / raw), discretised per fold
    labels = {"vs5": ("terc", P["vs5"]), "rev24": ("bin", P["rev24"]), "rev72": ("bin", P["rev72"])}
    if a.posctrl:
        pc = posctrl_labels(P, 20, rng); labels["P1_flat"] = ("terc", pc["P1_flat"])
        Xp, G = plant_vol(P, days, rng, sc=tuple(a.plant_sc)); labels["plant_vol"] = ("cls", G)
    if a.only_labels: labels = {k: v for k, v in labels.items() if k in a.only_labels}
    rows, srows = [], []
    for k, (tr_d, va_d) in enumerate(wf_folds(nd, a.K, 5)):
        if a.folds and k not in a.folds: continue
        tr_days, va_days = dev_idx[tr_d], dev_idx[va_d]
        cut_ts = int((days[tr_days[-1]] + pd.Timedelta(days=1)).timestamp())
        log(f"[fold{k}] train →{days[tr_days[-1]].date()} valid {days[va_days[0]].date()}→{days[va_days[-1]].date()} cut={cut_ts}")
        di_tr, ai_tr, A_tr = build_A(P, tr_days); di_va, ai_va, A_va = build_A(P, va_days)
        fl_tr, fl_va = P["flags"][di_tr], P["flags"][di_va]
        feats = {}
        if "A" in a.arms: feats["A"] = (A_tr, A_va)
        if "Aplus" in a.arms: feats["Aplus"] = (np.concatenate([A_tr, fl_tr], 1), np.concatenate([A_va, fl_va], 1))
        if "S" in a.arms:
            embed, info, _ = PT.pretrain("S1", cut_ts, C=C, T=a.T, seed=k, tag="main", log=log)
            Emb = embed_days(embed, E, np.concatenate([tr_days, va_days]))
            feats["S"] = (np.concatenate([Emb[di_tr, ai_tr], np.eye(NC)[ai_tr], fl_tr], 1), np.concatenate([Emb[di_va, ai_va], np.eye(NC)[ai_va], fl_va], 1))
        if a.posctrl and "A" in a.arms:                                       # plant control: arm A on features rebuilt from the planted path
            feats["A_plant"] = (np.concatenate([Xp[di_tr, ai_tr], np.eye(NC)[ai_tr]], 1), np.concatenate([Xp[di_va, ai_va], np.eye(NC)[ai_va]], 1))
        fin_tr, fin_va = P["fomc_in"][di_tr], P["fomc_in"][di_va]
        for lab, (kind, tg) in labels.items():
            classes = (0, 1, 2) if kind in ("terc", "cls") else (0, 1)
            ytr = np.full(len(di_tr), -1, int); yva = np.full(len(di_va), -1, int)
            for asset in range(NC):
                mtr, mva = ai_tr == asset, ai_va == asset
                if kind == "terc": ytr[mtr] = tercile(tg[tr_days, asset], tg[di_tr[mtr], asset]); yva[mva] = tercile(tg[tr_days, asset], tg[di_va[mva], asset])
                elif kind == "bin":
                    v1, v2 = tg[di_tr[mtr], asset], tg[di_va[mva], asset]
                    ytr[mtr] = np.where(np.isfinite(v1), v1, -1).astype(int); yva[mva] = np.where(np.isfinite(v2), v2, -1).astype(int)
                else: ytr[mtr] = tg[di_tr[mtr], asset]; yva[mva] = tg[di_va[mva], asset]
            for arm, (Xtr, Xva) in feats.items():
                if (arm == "A_plant") != (lab == "plant_vol"): continue           # plant label only with plant features (arm A)
                ytr2 = np.where(np.isfinite(Xtr).all(1), ytr, -1); yva2 = np.where(np.isfinite(Xva).all(1), yva, -1)
                Xtr2, Xva2 = np.nan_to_num(Xtr), np.nan_to_num(Xva)
                v, p = readout(Xtr2, ytr2, Xva2, yva2, classes, seed=k)
                st = strata_stats(yva2, p, fin_va, classes) if p is not None else {"in": (np.nan,) * 4, "out": (np.nan,) * 4}
                # null: label-roll refit (train labels rolled inside valid-label rows), same strata read
                idx = np.where(ytr2 >= 0)[0]; nb, nb_in, nb_out = [], [], []
                for j in range(a.null):
                    off = (j + 1) * len(idx) // (a.null + 1); yr = ytr2.copy(); yr[idx] = np.roll(ytr2[idx], off)
                    vv, pp = readout(Xtr2, yr, Xva2, yva2, classes, seed=j, fast=True)
                    if np.isfinite(vv):
                        nb.append(vv); s2 = strata_stats(yva2, pp, fin_va, classes); nb_in.append(s2["in"][0]); nb_out.append(s2["out"][0])
                nb = np.array(nb); p95 = float(np.nanpercentile(nb, 95)) if len(nb) else np.nan
                rows.append(dict(fold=k, arm=arm, label=lab, mi_lb=v, null_p95=p95, null_mean=float(np.nanmean(nb)) if len(nb) else np.nan,
                                 n_tr=int((ytr2 >= 0).sum()), n_va=int((yva2 >= 0).sum()),
                                 acc=float((p[yva2 >= 0].argmax(1) == yva2[yva2 >= 0]).mean()) if p is not None else np.nan))
                for nm in ("in", "out"):
                    mi, acc, auc, cnt = st[nm]; nbs = np.array(nb_in if nm == "in" else nb_out)
                    srows.append(dict(fold=k, arm=arm, label=lab, stratum=f"fomc_{nm}", mi_lb=mi, null_p95=float(np.nanpercentile(nbs, 95)) if len(nbs) else np.nan, acc=acc, auc=auc, n=cnt))
                log(f"[fold{k}] {arm:8s} {lab:10s} MI={v:+.4f} null95={p95:+.4f} acc={rows[-1]['acc']:.3f} | in MI={st['in'][0]:+.4f} (n={st['in'][3]}) out MI={st['out'][0]:+.4f}")
    df = pd.DataFrame(rows); sd = pd.DataFrame(srows); out = OUTD / "reports" / f"p1_{a.tag}_T{a.T}"; out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "rows.tsv", sep="\t", index=False); sd.to_csv(out / "strata_rows.tsv", sep="\t", index=False)
    df["pass"] = (df.mi_lb > df.null_p95) & (df.mi_lb > 0.002)
    summ = df.groupby(["arm", "label"]).agg(mi_med=("mi_lb", "median"), null95_med=("null_p95", "median"), mi_min=("mi_lb", "min"), folds_pass=("pass", "sum"), acc_med=("acc", "median")).reset_index()
    ref = {arm: summ[summ.arm == arm].set_index("label").mi_med for arm in ("A", "Aplus") if arm in set(summ.arm)}
    summ["d_vs_A"] = summ.apply(lambda r: r.mi_med - ref.get("A", pd.Series(dtype=float)).get(r.label, np.nan), axis=1)
    summ["d_vs_Aplus"] = summ.apply(lambda r: r.mi_med - ref.get("Aplus", pd.Series(dtype=float)).get(r.label, np.nan), axis=1)
    base = (summ.mi_med > summ.null95_med) & (summ.mi_med > 0.002) & (summ.folds_pass >= 2)
    summ["Go"] = np.where(summ.arm == "Aplus", base & (summ.d_vs_A > 0.002), np.where(summ.arm == "S", base & (summ.d_vs_Aplus > 0.002), base))
    summ.to_csv(out / "summary.tsv", sep="\t", index=False)
    ss = sd.groupby(["arm", "label", "stratum"]).agg(mi_med=("mi_lb", "median"), null95_med=("null_p95", "median"), acc_med=("acc", "median"), auc_med=("auc", "median"), n_med=("n", "median")).reset_index()
    ss.to_csv(out / "strata_summary.tsv", sep="\t", index=False)
    json.dump(dict(args=vars(a), minutes=(time.time() - t0) / 60), open(out / "meta.json", "w"), indent=1, default=str)
    print(summ.to_string()); print(ss.to_string()); print(f"done {(time.time()-t0)/60:.1f} min → {out}")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", nargs="+", default=["A", "Aplus", "S"]); ap.add_argument("--T", type=int, default=PT.T_DEFAULT)
    ap.add_argument("--K", type=int, default=3); ap.add_argument("--null", type=int, default=20); ap.add_argument("--folds", type=int, nargs="*", default=None)
    ap.add_argument("--posctrl", action="store_true"); ap.add_argument("--only-labels", nargs="*", default=None); ap.add_argument("--tag", default="main"); ap.add_argument("--plant-sc", type=float, nargs=3, default=[0.6, 1.0, 1.6], help="P3 plant vol scale per hidden state")
    run(ap.parse_args())
