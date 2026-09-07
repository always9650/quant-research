"""well_gen8 P2 supplement — (A) procedure ablation: why does wg2 meta-keep (same 5 features) pass the gate on W1v2 (+0.27)
while the generalised second model on y_net (K0, calibrated readout, cal-slice τ) is ≈ null (+0.02)?  Axes (one at a time,
all on the same K=3 segment folds and the same valid segments as P2):
    model  : wg2 HGB (default params, 200 iter) vs readout HGB (150 iter, lr .06, 15 leaves, min_leaf 60, l2 1) + temperature
    τ src  : in-sample train probs (wg2) vs calibration-slice probs (P2)
    label  : y_wg2 (gross − Δpos·maker) vs y_net (+ funding)
    folds  : K=3 (P2) vs yearly walk-forward (wg2, reference row)
(B) carrier attribution for the y_mag abstain: overlay on w1v2 / w1v2_agree / w1v2 × wg2keep / w1v2_full.
(C) seed robustness (HGB seeds 0..4) of abst_mag_q0.2 on w1v2 and on w1v2_full.
"""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
sys.path.insert(0, str(Path(__file__).resolve().parent))
from wg8_common import *                                                     # noqa

def wg2_model(seed=0): return HistGradientBoostingClassifier(random_state=seed, max_iter=200)

def keep_from(seg, folds, feats, label, model, tau_src, q=0.2, seed=0, kind="bin"):
    """→ keep multiplier on all segments (NaN outside valid rows)."""
    keep = np.full(len(seg), np.nan)
    for k, (tr, va, cut, end) in enumerate(folds):
        Xtr, Xva = feats[k]; ytr, yva = labels_for_fold(seg, tr, va)[label] if label in ("y_net", "y_mag") else (seg[label].to_numpy()[tr], seg[label].to_numpy()[va])
        ok = np.isfinite(Xtr).all(1) & (ytr >= 0); Xtr2, Xva2 = np.nan_to_num(Xtr), np.nan_to_num(Xva)
        col = 1 if kind == "bin" else 0                                    # P(y=1) or P(loss)
        if model == "wg2":
            m = wg2_model(seed).fit(Xtr2[ok], ytr[ok]); ptr = m.predict_proba(Xtr2[ok])[:, col]; pva = m.predict_proba(Xva2)[:, col]
            if tau_src == "cal":
                idx = np.where(ok)[0]; cut_i = int(len(idx) * 0.85); ptr = m.predict_proba(Xtr2[idx[cut_i:]])[:, col]
        else:
            classes = (0, 1) if kind == "bin" else (0, 1, 2); pred, pcal = fit_readout(Xtr2, np.where(ok, ytr, -1), classes, seed=seed)
            ptr = pcal[:, col] if tau_src == "cal" else pred(Xtr2[ok])[:, col]; pva = pred(Xva2)[:, col]
        if kind == "bin": tau = float(np.quantile(ptr, q)); keep[va] = (pva >= tau).astype(float)
        else: tau = float(np.quantile(ptr, 1 - q)); keep[va] = (pva <= tau).astype(float)
    return keep

def delta_row(S, name, bpos, mult, ref, n_null, rng):
    o, _ = basket(S, bpos * mult, MAKER); b, _ = basket(S, bpos, MAKER); nb, nb21 = shuffle_null(S, bpos, mult, n_null, rng)
    m21 = b.index.year != 2021; yd = {int(y): round(sharpe(o[o.index.year == y]) - sharpe(b[b.index.year == y]), 3) for y in sorted(set(b.index.year))}
    d = sharpe(o) - sharpe(b); d21 = sharpe(o[m21]) - sharpe(b[m21]); p95, p95_21 = float(np.percentile(nb, 95)), float(np.percentile(nb21, 95))
    return dict(arm=name, ref=ref, sharpe_mf=sharpe(o), dSharpe_mf=d, null_p95=p95, ex2021_d=d21, null21_p95=p95_21, yearly_d=yd, years_improved=int(sum(v > 0 for v in yd.values())),
                keep_rate=float(mult.mean()), gate=bool(d > p95 and d21 > p95_21 and sum(v > 0 for v in yd.values()) * 2 > len(yd)))

def run(a):
    t0 = time.time(); rng = np.random.default_rng(1); log = lambda s: print(s, flush=True)
    P = load_daily(); seg = load_segments(); folds = seg_folds(P, seg)
    base = seg[["mom_strength", "trend_r6", "breadth", "flip_age"]].to_numpy(np.float32)
    feats = {k: (np.column_stack([sigma_ratio(seg, tr, tr), base[tr]]), np.column_stack([sigma_ratio(seg, tr, va), base[va]])) for k, (tr, va, cut, end) in enumerate(folds)}
    kw_all = np.nan_to_num(wg2_keep(seg), nan=1.0)
    va_all = np.concatenate([f[1] for f in folds]); ok = np.zeros(len(seg), bool); ok[va_all] = True; ok &= (seg.sig1 != 0).to_numpy()
    S = seg[ok].reset_index(drop=True); sig, vs = S.sig1.to_numpy().astype(float), S.vol_size.to_numpy(); agree = (S.sig1 == S.sig7).to_numpy().astype(float); kw = kw_all[ok]
    w1v2 = sig * vs; carriers = {"w1v2": w1v2, "w1v2_agree": w1v2 * agree, "w1v2_keep": w1v2 * kw, "w1v2_full": w1v2 * agree * kw}
    rows = []
    # (A) procedure ablation, y_net / y_wg2 on w1v2
    log("(A) procedure ablation @w1v2"); rows.append(dict(delta_row(S, "wg2keep_yearlyWF(ref)", w1v2, kw, "w1v2", a.null, rng), section="A", model="wg2", tau_src="train", label="y_wg2", folds="yearly"))
    for label in ("y_wg2", "y_net"):
        for model in ("wg2", "readout"):
            for tau_src in ("train", "cal"):
                kp = keep_from(seg, folds, feats, label, model, tau_src, q=0.2)[ok]
                r = delta_row(S, f"{label}/{model}/τ{tau_src}", w1v2, kp, "w1v2", a.null, rng); r.update(section="A", model=model, tau_src=tau_src, label=label, folds="K3"); rows.append(r)
                log(f"  {r['arm']:26s} Δ={r['dSharpe_mf']:+.3f} null95={r['null_p95']:+.3f} ex21Δ={r['ex2021_d']:+.3f} ({r['null21_p95']:+.3f}) yrs {r['years_improved']}/4 keep={r['keep_rate']:.3f} gate={r['gate']}")
    # (B) carrier attribution for y_mag abstain (readout, cal τ) and for wg2-procedure y_wg2 keep
    log("(B) carrier attribution")
    kp_mag = {q: keep_from(seg, folds, feats, "y_mag", "readout", "cal", q=q, kind="terc")[ok] for q in (0.1, 0.2, 0.3)}
    kp_wg2k3 = keep_from(seg, folds, feats, "y_wg2", "wg2", "train", q=0.2)[ok]
    for cname, cpos in carriers.items():
        for q, kp in kp_mag.items():
            r = delta_row(S, f"abst_mag_q{q}@{cname}", cpos, kp, cname, a.null, rng); r.update(section="B"); rows.append(r)
            log(f"  {r['arm']:28s} Δ={r['dSharpe_mf']:+.3f} null95={r['null_p95']:+.3f} ex21Δ={r['ex2021_d']:+.3f} ({r['null21_p95']:+.3f}) yrs {r['years_improved']}/4 gate={r['gate']}")
        if cname != "w1v2_keep" and cname != "w1v2_full":
            r = delta_row(S, f"wg2proc_y_wg2_K3@{cname}", cpos, kp_wg2k3, cname, a.null, rng); r.update(section="B"); rows.append(r)
            log(f"  {r['arm']:28s} Δ={r['dSharpe_mf']:+.3f} null95={r['null_p95']:+.3f} ex21Δ={r['ex2021_d']:+.3f} ({r['null21_p95']:+.3f}) yrs {r['years_improved']}/4 gate={r['gate']}")
    # (C) seeds
    log("(C) seeds abst_mag_q0.2")
    for seed in range(5):
        kp = keep_from(seg, folds, feats, "y_mag", "readout", "cal", q=0.2, seed=seed, kind="terc")[ok]
        for cname in ("w1v2", "w1v2_full"):
            r = delta_row(S, f"abst_mag_q0.2@{cname}/seed{seed}", carriers[cname], kp, cname, 100, rng); r.update(section="C", seed=seed); rows.append(r)
            log(f"  {r['arm']:32s} Δ={r['dSharpe_mf']:+.3f} null95={r['null_p95']:+.3f} ex21Δ={r['ex2021_d']:+.3f} gate={r['gate']}")
    # (D) dispersion of the wg2 yearly-WF keep itself across HGB seeds (early-stopping validation split is seeded when n > 10k)
    log("(D) wg2 yearly-WF keep seeds")
    from tools.well_gen.wg2_run import FEATS as WG2_FEATS
    d2 = seg[seg.sig1 != 0][["sym", "ts", "sig1", "seg_fwd", "sigma_t", "mom_strength", "trend_r6", "breadth", "flip_age"]].copy()
    prev = d2.groupby("sym").sig1.shift(1).fillna(0.0); d2["y"] = ((d2.sig1 * d2.seg_fwd - (d2.sig1 - prev).abs() * MAKER) > 0).astype(int)
    for seed in range(5):
        d2["keep"] = np.nan
        for yr in (2021, 2022, 2023, 2024):
            tr_m = d2.ts < pd.Timestamp(f"{yr}-01-01"); te_m = (d2.ts >= pd.Timestamp(f"{yr}-01-01")) & (d2.ts < pd.Timestamp(f"{yr + 1}-01-01"))
            sstar = d2[tr_m].groupby("sym").sigma_t.median()
            for part in (tr_m, te_m): d2.loc[part, "sigma_ratio"] = d2.loc[part, "sigma_t"] / d2.loc[part, "sym"].map(sstar)
            m = HistGradientBoostingClassifier(random_state=seed, max_iter=200).fit(d2.loc[tr_m, WG2_FEATS], d2.loc[tr_m, "y"])
            tau = float(np.quantile(m.predict_proba(d2.loc[tr_m, WG2_FEATS])[:, 1], 0.2)); d2.loc[te_m, "keep"] = (m.predict_proba(d2.loc[te_m, WG2_FEATS])[:, 1] >= tau).astype(float)
        kws = seg.merge(d2[["sym", "ts", "keep"]], on=["sym", "ts"], how="left").keep.fillna(1.0).to_numpy()[ok]
        r = delta_row(S, f"wg2keep_yearlyWF/seed{seed}", w1v2, kws, "w1v2", 100, rng); r.update(section="D", seed=seed); rows.append(r)
        log(f"  {r['arm']:28s} Δ={r['dSharpe_mf']:+.3f} null95={r['null_p95']:+.3f} ex21Δ={r['ex2021_d']:+.3f} ({r['null21_p95']:+.3f}) yrs {r['years_improved']}/4 keep={r['keep_rate']:.3f} gate={r['gate']}")
    # what does the y_mag abstain select? feature means of abstained vs kept, and their realised P&L
    kp = kp_mag[0.2]; sr_full = np.full(len(seg), np.nan)
    for (tr, va, cut, end) in folds: sr_full[va] = sigma_ratio(seg, tr, va)
    sr_ok = sr_full[ok]
    prof = pd.DataFrame(dict(kept=kp, sigma_ratio=sr_ok, mom_strength=S.mom_strength, trend_r6=S.trend_r6, breadth=S.breadth, flip_age=S.flip_age, vol_size=vs, agree=agree, wg2keep=kw,
                             net_mf_bps=S.net_mf * 1e4, gross_bps=S.gross * 1e4)).groupby("kept").mean().T
    out = OUTD / "reports" / f"p2_{a.tag}"; out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out / "supp.tsv", sep="\t", index=False); prof.to_csv(out / "supp_profile_mag_q0.2.tsv", sep="\t")
    pd.set_option("display.width", 250); print(prof.round(3).to_string()); print(f"done {(time.time()-t0)/60:.1f} min → {out}")

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--null", type=int, default=300); ap.add_argument("--tag", default="main"); run(ap.parse_args())
