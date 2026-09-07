"""well_gen9 Phase 2 — economic gate: SL-only first-passage second model as overlay on W1v2 / W1v2_nokeep / W1v2_full (dev, WF valid windows).
  second model  Apath (primary) and A (reference) OOS P(sl_hit_1.5_24) per fold; fit_readout (HGB + cal-slice temperature), seeds 0..4.
  overlays      abst   : m = 1[P <= τ_q], τ_q = q-quantile of calibration-slice P (q = 0.8 primary; 0.9 reported)
                size   : m = clip(P̄_cal / P, 0.25, 1.5)                 (wg7 sizing form)
                maesz  : m = clip(mae_bar_train / mae_hat, 0.25, 1.5)   (HGB regressor on mae24)
                inter  : abstain only when P > τ_0.8 AND |r_168h| in the fold-train top tercile
                mech   : execution-layer stop at −1.5·σ_d (zero model), basket_stop; null = shuffled-hit within symbol
  carriers      w1v2 = sig × vol_size ; nokeep = sig × agree × vol_size ; full = sig × agree × keep_wg2 × vol_size
  gate          ΔSharpe(maker+funding) > shuffled-multiplier null p95 ∧ ex-2021 Δ > its null p95 ∧ yearly majority
                ∧ Δ > mech Δ (same carrier) ∧ keep rate >= 0.75 ; filing decision on `full` only (L-WG8-01).
  attribution   worst-5% segments (carrier mf) : share with P in the top decile (>= 0.5 required for any tail claim, L-TM01).
Writes autoresearch/well_gen9/reports/p2_{tag}/{arms,seeds,msp_bands,p_deciles,importance}.tsv + diag.json
"""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
sys.path.insert(0, str(Path(__file__).resolve().parent))
from wg9_common import *                                                      # noqa

def oos_probs(seg, folds, X, seed, log=None):
    """→ P(sl_hit) (NaN outside valid rows), fold id, per-fold cal-slice thresholds / MSP quantiles / P̄."""
    y = seg[PRIMARY].to_numpy(); prob = np.full(len(seg), np.nan); fold_of = np.full(len(seg), -1); th = {}
    for k, (tr, va, cut, end) in enumerate(folds):
        ytr = np.where(np.isfinite(X[tr]).all(1) & np.isfinite(y[tr]), np.nan_to_num(y[tr]), -1).astype(int); okva = np.isfinite(X[va]).all(1)
        pred, pcal = fit_readout(np.nan_to_num(X[tr]), ytr, (0, 1), seed=seed); pv = pred(np.nan_to_num(X[va][okva]))[:, 1]
        prob[va[okva]] = pv; fold_of[va] = k; pc = pcal[:, 1]; msp = np.maximum(pc, 1 - pc)
        th[k] = dict(tau={q: float(np.quantile(pc, q)) for q in (0.8, 0.9)}, p_bar=float(pc.mean()), msp50=float(np.quantile(msp, .5)), msp95=float(np.quantile(msp, .95)), msp99=float(np.quantile(msp, .99)), n_tr=int((ytr >= 0).sum()), n_cal=len(pc))
        if log: log(f"  [seed{seed} fold{k}] n_tr={th[k]['n_tr']} τ0.8={th[k]['tau'][0.8]:.3f} τ0.9={th[k]['tau'][0.9]:.3f} p̄={th[k]['p_bar']:.3f}")
    return prob, fold_of, th

def oos_mae(seg, folds, X, seed):
    mae = seg.mae24.to_numpy(); out = np.full(len(seg), np.nan); mbar = np.full(len(seg), np.nan)
    for k, (tr, va, cut, end) in enumerate(folds):
        ok = np.isfinite(X[tr]).all(1) & np.isfinite(mae[tr]); okva = np.isfinite(X[va]).all(1)
        m = HistGradientBoostingRegressor(max_iter=150, learning_rate=0.06, max_leaf_nodes=15, l2_regularization=1.0, min_samples_leaf=60, random_state=seed).fit(np.nan_to_num(X[tr][ok]), mae[tr][ok])
        out[va[okva]] = m.predict(np.nan_to_num(X[va][okva])); mbar[va] = mae[tr][ok].mean()
    return out, mbar

def shuffle_hit_null(S, pos, k, n_draw, rng):
    b, _ = basket(S, pos, MAKER); sb = sharpe(b); m21 = b.index.year != 2021; sb21 = sharpe(b[m21])
    hit = (S[f"sl_hit_{k}_24"].to_numpy() == 1.0); sym = S.sym.to_numpy(); groups = {s: np.where(sym == s)[0] for s in np.unique(sym)}; out, out21 = [], []
    for _ in range(n_draw):
        h2 = hit.copy()
        for s, ix in groups.items(): h2[ix] = hit[ix][rng.permutation(len(ix))]
        o = basket_stop(S, pos, k, hit=h2); out.append(sharpe(o) - sb); out21.append(sharpe(o[m21]) - sb21)
    return np.array(out), np.array(out21)

def eval_overlay(S, name, carrier_name, cpos, mult, null_fn, rng, n_null, log, base_daily, extra=None):
    pos = cpos * mult; r, d = stats_block(S, pos, name, base_daily=base_daily)
    refd = basket(S, cpos, MAKER)[0]; r["carrier"] = carrier_name; r["dSharpe_mf"] = r["sharpe_mf"] - sharpe(refd)
    nb, nb21 = null_fn(); r["null_p95"] = float(np.percentile(nb, 95)); r["null_p5"] = float(np.percentile(nb, 5)); r["null_mean"] = float(nb.mean()); r["null21_p95"] = float(np.percentile(nb21, 95))
    ry = {int(y): round(sharpe(s), 3) for y, s in refd.groupby(refd.index.year)}
    r["yearly_d"] = {y: round(r["yearly"][y] - ry[y], 3) for y in r["yearly"]}; r["years_improved"] = int(sum(v > 0 for v in r["yearly_d"].values()))
    r["ex2021_d"] = r["sharpe_mf_ex2021"] - sharpe(refd[refd.index.year != 2021]); r["keep_rate"] = float((mult > 0).mean()); r["mult_mean"] = float(mult.mean())
    r["gate_core"] = bool(r["dSharpe_mf"] > r["null_p95"] and r["ex2021_d"] > r["null21_p95"] and r["years_improved"] * 2 > len(r["yearly_d"]))
    if extra: r.update(extra)
    log(f"{name:26s}@{carrier_name:6s} mf {r['sharpe_mf']:+.3f} Δ={r['dSharpe_mf']:+.3f} null95={r['null_p95']:+.3f} ex21Δ={r['ex2021_d']:+.3f} (null95 {r['null21_p95']:+.3f}) yrs {r['years_improved']}/{len(r['yearly_d'])} keep={r['keep_rate']:.3f} core={r['gate_core']}")
    return r

def run(a):
    t0 = time.time(); rng = np.random.default_rng(0); log = lambda s: print(s, flush=True)
    P = load_daily(); seg = load_segments_path(); folds = seg_folds_h(P, seg); F, di = arm_feats(P, seg)
    probs = {arm: oos_probs(seg, folds, F[arm], seed=0, log=log) for arm in ("Apath", "A")}
    mae_hat, mae_bar = oos_mae(seg, folds, F["Apath"], seed=0)
    ok = np.isfinite(probs["Apath"][0]) & np.isfinite(probs["A"][0]) & np.isfinite(mae_hat) & (seg.sig1 != 0).to_numpy() & np.isfinite(seg[PRIMARY].to_numpy())
    kw_all = np.nan_to_num(wg2_keep(seg), nan=1.0)
    S = seg[ok].reset_index(drop=True); fo = probs["Apath"][1][ok]; kw = kw_all[ok]
    sig, vs = S.sig1.to_numpy().astype(float), S.vol_size.to_numpy(); agree = (S.sig1 == S.sig7).to_numpy().astype(float)
    carriers = {"w1v2": sig * vs, "nokeep": sig * agree * vs, "full": sig * agree * kw * vs}
    log(f"segments in WF valid windows: {len(S)} ({S.ts.min().date()} → {S.ts.max().date()}); keep_wg2 rate {kw.mean():.3f}; hit rate {S[PRIMARY].mean():.3f}")
    # r168 top tercile (fold-train thresholds) for the intersection arm
    r168_hi = np.zeros(len(S), bool)
    for k, (tr, va, cut, end) in enumerate(folds):
        q = np.nanquantile(seg.abs_r168.to_numpy()[tr], 2 / 3); r168_hi[fo == k] = S.abs_r168.to_numpy()[fo == k] >= q
    def multipliers(pr, th):
        p = pr[0][ok]; tau8 = np.array([th[k]["tau"][0.8] for k in fo]); tau9 = np.array([th[k]["tau"][0.9] for k in fo]); pbar = np.array([th[k]["p_bar"] for k in fo])
        return {"abst_q0.8": (p <= tau8).astype(float), "abst_q0.9": (p <= tau9).astype(float), "size": np.clip(pbar / np.maximum(p, 1e-6), 0.25, 1.5),
                "inter_q0.8_r168hi": 1.0 - ((p > tau8) & r168_hi).astype(float)}, p
    mults, p_ap = multipliers(probs["Apath"], probs["Apath"][2]); mA, p_a = multipliers(probs["A"], probs["A"][2])
    mults = {f"Apath_{k}": v for k, v in mults.items()}; mults.update({f"A_{k}": v for k, v in mA.items() if k in ("abst_q0.8", "size")})
    mults["Apath_maesz"] = np.clip(mae_bar[ok] / np.maximum(mae_hat[ok], 1e-6), 0.25, 1.5)
    rows = []; base_d = {c: stats_block(S, carriers[c], c)[1] for c in carriers}
    for c, cpos in carriers.items():
        r, _ = stats_block(S, cpos, c); r["carrier"] = c; rows.append(r); log(f"{c:33s} gross {r['sharpe_gross']:+.3f} maker {r['sharpe_maker']:+.3f} taker {r['sharpe_taker']:+.3f} mf {r['sharpe_mf']:+.3f}")
    mech = {}
    for c, cpos in carriers.items():
        d = basket_stop(S, cpos, 1.5); r = dict(arm="mech_stop_1.5", carrier=c, sharpe_mf=sharpe(d), dSharpe_mf=sharpe(d) - sharpe(base_d[c]), ann_mf_pct=float(d.mean() * 365 * 100), cvar5=float(d[d <= d.quantile(.05)].mean() * 1e4))
        nb, nb21 = shuffle_hit_null(S, cpos, 1.5, a.null, rng); r["null_p95"] = float(np.percentile(nb, 95)); r["null_p5"] = float(np.percentile(nb, 5)); r["ex2021_d"] = sharpe(d[d.index.year != 2021]) - sharpe(base_d[c][base_d[c].index.year != 2021]); r["null21_p95"] = float(np.percentile(nb21, 95))
        r["yearly_d"] = {int(y): round(sharpe(s) - sharpe(base_d[c][base_d[c].index.year == y]), 3) for y, s in d.groupby(d.index.year)}; r["years_improved"] = int(sum(v > 0 for v in r["yearly_d"].values()))
        r["stop_rate"] = float((S[PRIMARY].to_numpy() == 1)[cpos != 0].mean()); mech[c] = r["dSharpe_mf"]; rows.append(r)
        log(f"{'mech_stop_1.5':26s}@{c:6s} mf {r['sharpe_mf']:+.3f} Δ={r['dSharpe_mf']:+.3f} null95={r['null_p95']:+.3f} (p5 {r['null_p5']:+.3f}) ex21Δ={r['ex2021_d']:+.3f} yrs {r['years_improved']}/{len(r['yearly_d'])} stop_rate={r['stop_rate']:.3f}")
    for name, m in mults.items():
        for c, cpos in carriers.items():
            r = eval_overlay(S, name, c, cpos, m, lambda: shuffle_null(S, cpos, m, a.null, rng), rng, a.null, log, base_d[c])
            # attribution: worst-5% segments of the carrier vs P top decile (P of the arm that built the multiplier)
            pp = p_a if name.startswith("A_") else p_ap; act = cpos != 0
            prev = pd.Series(cpos, index=S.index).groupby(S.sym).shift(1).fillna(0.0).to_numpy(); smf = cpos * S.seg_fwd.to_numpy() - np.abs(cpos - prev) * MAKER - cpos * S.fund_sum.to_numpy()
            w5 = act & (smf <= np.quantile(smf[act], 0.05)); top = pp >= np.quantile(pp[act], 0.9)
            r["worst5_in_Ptop10"] = float(top[w5].mean()); r["worst5_n"] = int(w5.sum()); r["gate_vs_mech"] = bool(r["dSharpe_mf"] > mech[c])
            r["gate"] = bool(r["gate_core"] and r["gate_vs_mech"] and r["keep_rate"] >= 0.75); rows.append(r)
    arms = pd.DataFrame(rows); out = OUTD / "reports" / f"p2_{a.tag}"; out.mkdir(parents=True, exist_ok=True); arms.to_csv(out / "arms.tsv", sep="\t", index=False)
    # 5-seed robustness of the primary overlay (Apath abst q0.8) on every carrier
    srows = []
    for sd in range(a.seeds):
        pr = probs["Apath"] if sd == 0 else oos_probs(seg, folds, F["Apath"], seed=sd); mm, _ = multipliers(pr, pr[2]); m = mm["abst_q0.8"]
        for c, cpos in carriers.items():
            r = eval_overlay(S, f"Apath_abst_q0.8_seed{sd}", c, cpos, m, lambda: shuffle_null(S, cpos, m, max(a.null // 3, 50), rng), rng, a.null, log, base_d[c])
            r["gate"] = bool(r["gate_core"] and r["dSharpe_mf"] > mech[c] and r["keep_rate"] >= 0.75); r["seed"] = sd; srows.append(r)
    seeds = pd.DataFrame(srows); seeds.to_csv(out / "seeds.tsv", sep="\t", index=False)
    # MSP bands / P deciles (Apath, seed 0): realised hit rate and segment P&L by band under each carrier
    prevs = {c: pd.Series(carriers[c], index=S.index).groupby(S.sym).shift(1).fillna(0.0).to_numpy() for c in carriers}
    seg_mf = {c: carriers[c] * S.seg_fwd.to_numpy() - np.abs(carriers[c] - prevs[c]) * MAKER - carriers[c] * S.fund_sum.to_numpy() for c in carriers}
    msp = np.maximum(p_ap, 1 - p_ap); b50 = np.array([probs["Apath"][2][k]["msp50"] for k in fo]); b95 = np.array([probs["Apath"][2][k]["msp95"] for k in fo]); b99 = np.array([probs["Apath"][2][k]["msp99"] for k in fo])
    band = np.where(msp >= b99, "top1", np.where(msp >= b95, "p95-99", np.where(msp >= b50, "p50-95", "p0-50"))); yv = S[PRIMARY].to_numpy()
    bd = pd.DataFrame([dict(band=b, n=int((band == b).sum()), hit_rate=float(yv[band == b].mean()), p_mean=float(p_ap[band == b].mean()), **{f"mf_{c}_mean_bps": float(seg_mf[c][band == b].mean() * 1e4) for c in carriers}) for b in ("p0-50", "p50-95", "p95-99", "top1")])
    bd.to_csv(out / "msp_bands.tsv", sep="\t", index=False)
    dec = pd.qcut(p_ap, 10, labels=False, duplicates="drop")
    dd = pd.DataFrame(dict(dec=dec, y=yv, p=p_ap, vs=vs, **{f"mf_{c}": seg_mf[c] * 1e4 for c in carriers})).groupby("dec").agg(n=("y", "size"), p_mean=("p", "mean"), hit_rate=("y", "mean"), vol_size_mean=("vs", "mean"), **{f"mf_{c}_mean_bps": (f"mf_{c}", "mean") for c in carriers}, **{f"mf_{c}_med_bps": (f"mf_{c}", "median") for c in carriers}).reset_index()
    dd.to_csv(out / "p_deciles.tsv", sep="\t", index=False)
    # permutation importance of the Apath model (fold 2, valid rows): drop in MI-LB when one feature is shuffled
    tr, va, cut, end = folds[2]; X = F["Apath"]; y = seg[PRIMARY].to_numpy()
    ytr = np.where(np.isfinite(X[tr]).all(1) & np.isfinite(y[tr]), np.nan_to_num(y[tr]), -1).astype(int); okva = np.isfinite(X[va]).all(1) & np.isfinite(y[va])
    pred, _ = fit_readout(np.nan_to_num(X[tr]), ytr, (0, 1), seed=0); Xv = np.nan_to_num(X[va][okva]); yva = y[va][okva].astype(int); base_mi = mi_lb(yva, pred(Xv), (0, 1))
    names = list(PRICE_FEATS) + A_SEG_FEATS + PATH_FEATS; imp = []
    for j, nm in enumerate(names):
        drops = []
        for rep in range(3):
            Xp = Xv.copy(); Xp[:, j] = rng.permutation(Xp[:, j]); drops.append(base_mi - mi_lb(yva, pred(Xp), (0, 1)))
        imp.append(dict(feature=nm, mi_drop=float(np.mean(drops))))
    imp = pd.DataFrame(imp).sort_values("mi_drop", ascending=False); imp.to_csv(out / "importance.tsv", sep="\t", index=False)
    diag = dict(n_seg=len(S), base_mi_fold2=float(base_mi), hit_rate=float(yv.mean()), keep_rate={k: float((v > 0).mean()) for k, v in mults.items()},
                corr_P_sigfwd=float(pd.Series(p_ap).corr(pd.Series(sig * S.seg_fwd.to_numpy() / S.sigma_d.to_numpy()), method="spearman")),
                corr_P_absfwd=float(pd.Series(p_ap).corr(pd.Series(np.abs(S.seg_fwd.to_numpy()) / S.sigma_d.to_numpy()), method="spearman")),
                corr_P_volsize=float(pd.Series(p_ap).corr(pd.Series(vs), method="spearman")), corr_P_keepwg2=float(pd.Series(p_ap).corr(pd.Series(kw), method="spearman")),
                corr_P_agree=float(pd.Series(p_ap).corr(pd.Series(agree), method="spearman")), corr_PA_PApath=float(pd.Series(p_a).corr(pd.Series(p_ap), method="spearman")),
                p_q=[float(x) for x in np.quantile(p_ap, [.1, .5, .9])], fold_th=probs["Apath"][2], mech_d=mech, minutes=(time.time() - t0) / 60, args=vars(a))
    json.dump(diag, open(out / "diag.json", "w"), indent=1, default=str)
    pd.set_option("display.width", 260); print(json.dumps({k: v for k, v in diag.items() if k != "fold_th"}, indent=1, default=str)); print(bd.to_string()); print(dd.round(3).to_string()); print(imp.round(4).to_string())
    print(seeds.groupby("carrier").agg(gate_n=("gate", "sum"), d_med=("dSharpe_mf", "median"), d_min=("dSharpe_mf", "min"), d_max=("dSharpe_mf", "max")).to_string())

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--null", type=int, default=300); ap.add_argument("--seeds", type=int, default=5); ap.add_argument("--tag", default="main")
    run(ap.parse_args())
