"""well_gen8 Phase 2 — economic gate: generalised abstain overlay on W1v2 and W1v2_full (dev, WF valid windows only).

Second model = P1 readout (HGB + temperature calibration) refit per segment WF fold on arm K0 (default) with label
y_net (primary) and y_mag (secondary); OOS probabilities on valid segments only; τ_q and MSP bands are set on the
fold-train *calibration slice* (last 15% of train rows) — never on valid data.
  abstain rule  y_net : keep = 1[P(y_net=1) >= τ_q],  τ_q = q-quantile of cal-slice P(y_net=1)
                y_mag : keep = 1[P(loss)  <= τ'_q],  τ'_q = (1−q)-quantile of cal-slice P(loss)
                msp   : keep = 1[MSP < msp_99] (abstain top 1% most-confident; R-CT01 band check)
  carriers      w1v2      = sig1 × vol_size                              (wg2 arm 2)
                w1v2_full = sig1 × 1[sig1 == sig7] × keep_wg2 × vol_size  (wg2 arm 8; keep_wg2 = wg2_run.fit_keep yearly WF)
  null          shuffled-keep within symbol (300 draws) for ΔSharpe(maker+funding) on the full window and ex-2021
  gate          Δ > null p95 ∧ ex-2021 Δ > ex-2021 null p95 ∧ majority of years improved
Also reports: cost decoupling (gross / maker / taker / mf), median daily net, %pos, CVaR5, tail co-occurrence,
exposure / turnover, keep rate, overlap with keep_wg2, and MSP bands (p50–95 / p95–99 / top 1%) segment P&L.
"""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
from wg8_common import *                                                     # noqa

def oos_second_model(seg, folds, feats_tr_va, label, log):
    """→ prob (n_seg, C) NaN outside valid rows, fold id, per-fold cal-slice thresholds."""
    C = 3 if label == "y_mag" else 2; classes = tuple(range(C)); prob = np.full((len(seg), C), np.nan); fold_of = np.full(len(seg), -1); th = {}
    for k, (tr, va, cut, end) in enumerate(folds):
        Xtr, Xva = feats_tr_va[k]; y = labels_for_fold(seg, tr, va)[label]; ytr = np.where(np.isfinite(Xtr).all(1), y[0], -1); okva = np.isfinite(Xva).all(1)
        pred, pcal = fit_readout(np.nan_to_num(Xtr), ytr, classes, seed=k); pv = pred(np.nan_to_num(Xva[okva]))
        prob[va[okva]] = pv; fold_of[va] = k; msp = pcal.max(1)
        th[k] = dict(n_tr=int((ytr >= 0).sum()), n_cal=int(len(pcal)),
                     tau={q: float(np.quantile(pcal[:, 1] if C == 2 else pcal[:, 0], q if C == 2 else 1 - q)) for q in (0.1, 0.2, 0.3)},
                     msp50=float(np.quantile(msp, 0.5)), msp95=float(np.quantile(msp, 0.95)), msp99=float(np.quantile(msp, 0.99)), p_bar=float(pcal[:, 1].mean() if C == 2 else pcal[:, 0].mean()))
        log(f"  [{label} fold{k}] n_tr={th[k]['n_tr']} cal={th[k]['n_cal']} τ={ {q: round(v, 3) for q, v in th[k]['tau'].items()} } msp95/99={th[k]['msp95']:.3f}/{th[k]['msp99']:.3f}")
    return prob, fold_of, th

def run(a):
    t0 = time.time(); rng = np.random.default_rng(0); log = lambda s: print(s, flush=True)
    P = load_daily(); days = P["days"]; seg = load_segments(); folds = seg_folds(P, seg)
    di, ai = map_daily_rows(seg, days); Xd = daily_feats(P, di, ai); vs_col = seg.vol_size.to_numpy()[:, None].astype(np.float32)
    base = seg[["mom_strength", "trend_r6", "breadth", "flip_age"]].to_numpy(np.float32)
    feats = {}
    for k, (tr, va, cut, end) in enumerate(folds):
        K0_tr = np.column_stack([sigma_ratio(seg, tr, tr), base[tr]]); K0_va = np.column_stack([sigma_ratio(seg, tr, va), base[va]])
        feats[k] = (K0_tr, K0_va) if a.arm == "K0" else (np.column_stack([K0_tr, Xd[tr], vs_col[tr]]), np.column_stack([K0_va, Xd[va], vs_col[va]]))
    probs = {lab: oos_second_model(seg, folds, feats, lab, log) for lab in ("y_net", "y_mag")}
    ok = np.isfinite(probs["y_net"][0]).all(1) & np.isfinite(probs["y_mag"][0]).all(1) & (seg.sig1 != 0).to_numpy()
    keep_wg2 = np.nan_to_num(wg2_keep(seg), nan=1.0)
    S = seg[ok].reset_index(drop=True); fo = probs["y_net"][1][ok]; kw = keep_wg2[ok]
    log(f"segments in WF valid windows: {len(S)} ({S.ts.min().date()} → {S.ts.max().date()}); keep_wg2 rate {kw.mean():.3f}")
    sig, vs = S.sig1.to_numpy().astype(float), S.vol_size.to_numpy(); agree = (S.sig1 == S.sig7).to_numpy().astype(float)
    p1 = probs["y_net"][0][ok][:, 1]; pl = probs["y_mag"][0][ok][:, 0]; msp_net = probs["y_net"][0][ok].max(1)
    keep = {}
    for q in (0.1, 0.2, 0.3):
        keep[f"net_q{q}"] = (p1 >= np.array([probs["y_net"][2][k]["tau"][q] for k in fo])).astype(float)
        keep[f"mag_q{q}"] = (pl <= np.array([probs["y_mag"][2][k]["tau"][q] for k in fo])).astype(float)
    keep["msp_top1"] = (msp_net < np.array([probs["y_net"][2][k]["msp99"] for k in fo])).astype(float)
    keep["wg2"] = kw
    carriers = {"w1v2": sig * vs, "w1v2_full": sig * agree * kw * vs, "w1v2_agree": sig * agree * vs}
    arms = {"base": (sig, None, None, None), "w1v2": (carriers["w1v2"], None, None, None), "w1v2_agree": (carriers["w1v2_agree"], None, None, None), "w1v2_full": (carriers["w1v2_full"], None, None, None),
            "w1v2_x_wg2keep": (carriers["w1v2"] * kw, carriers["w1v2"], kw, "w1v2")}
    for nm, m in keep.items():
        if nm == "wg2": continue
        arms[f"abst_{nm}@w1v2"] = (carriers["w1v2"] * m, carriers["w1v2"], m, "w1v2")
        arms[f"abst_{nm}@full"] = (carriers["w1v2_full"] * m, carriers["w1v2_full"], m, "w1v2_full")
    rows = []; _, w1v2_d = stats_block(S, carriers["w1v2"], "w1v2"); _, full_d = stats_block(S, carriers["w1v2_full"], "w1v2_full")
    for name, (pos, bpos, mult, ref) in arms.items():
        r, d = stats_block(S, pos, name, base_daily=(full_d if ref == "w1v2_full" else w1v2_d) if name != "base" else None)
        if bpos is not None:
            refd = basket(S, bpos, MAKER)[0]; rb = sharpe(refd); r["ref"] = ref; r["dSharpe_mf"] = r["sharpe_mf"] - rb
            nb, nb21 = shuffle_null(S, bpos, mult, a.null, rng)
            r["null_p95"] = float(np.percentile(nb, 95)); r["null_p5"] = float(np.percentile(nb, 5)); r["null_mean"] = float(nb.mean()); r["null21_p95"] = float(np.percentile(nb21, 95))
            ry = {int(y): round(sharpe(s), 3) for y, s in refd.groupby(refd.index.year)}
            r["yearly_d"] = {y: round(r["yearly"][y] - ry[y], 3) for y in r["yearly"]}; r["years_improved"] = int(sum(v > 0 for v in r["yearly_d"].values()))
            r["ex2021_d"] = r["sharpe_mf_ex2021"] - sharpe(refd[refd.index.year != 2021]); r["keep_rate"] = float(mult.mean())
            r["overlap_wg2"] = float((mult == kw).mean()); r["abst_both"] = float(((mult == 0) & (kw == 0)).sum() / max((mult == 0).sum(), 1))
            r["gate"] = bool(r["dSharpe_mf"] > r["null_p95"] and r["ex2021_d"] > r["null21_p95"] and r["years_improved"] * 2 > len(r["yearly_d"]))
            log(f"{name:20s} mf {r['sharpe_mf']:+.3f} Δ={r['dSharpe_mf']:+.3f} null95={r['null_p95']:+.3f} ex21Δ={r['ex2021_d']:+.3f} (null95 {r['null21_p95']:+.3f}) yrs {r['years_improved']}/{len(r['yearly_d'])} keep={r['keep_rate']:.3f} gate={r['gate']}")
        else: log(f"{name:20s} gross {r['sharpe_gross']:+.3f} maker {r['sharpe_maker']:+.3f} taker {r['sharpe_taker']:+.3f} mf {r['sharpe_mf']:+.3f}")
        rows.append(r)
    out = OUTD / "reports" / f"p2_{a.tag}"; out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out / "arms.tsv", sep="\t", index=False)
    # MSP bands (y_net second model) — segment P&L (mf, bps) under sig-only, w1v2, w1v2_full positions; accuracy of the argmax
    prevs = {c: pd.Series(carriers[c], index=S.index).groupby(S.sym).shift(1).fillna(0.0).to_numpy() for c in carriers}
    seg_mf = {c: carriers[c] * S.seg_fwd.to_numpy() - np.abs(carriers[c] - prevs[c]) * MAKER - carriers[c] * S.fund_sum.to_numpy() for c in carriers}
    b50 = np.array([probs["y_net"][2][k]["msp50"] for k in fo]); b95 = np.array([probs["y_net"][2][k]["msp95"] for k in fo]); b99 = np.array([probs["y_net"][2][k]["msp99"] for k in fo])
    band = np.where(msp_net >= b99, "top1", np.where(msp_net >= b95, "p95-99", np.where(msp_net >= b50, "p50-95", "p0-50")))
    yv = S.y_net.to_numpy(); pred = (p1 >= 0.5).astype(int); brows = []
    for b in ("p0-50", "p50-95", "p95-99", "top1"):
        m = band == b
        brows.append(dict(band=b, n=int(m.sum()), frac=float(m.mean()), acc=float((pred[m] == yv[m]).mean()), p1_mean=float(p1[m].mean()), y_rate=float(yv[m].mean()),
                          **{f"mf_{c}_mean_bps": float(seg_mf[c][m].mean() * 1e4) for c in carriers}, **{f"mf_{c}_med_bps": float(np.median(seg_mf[c][m]) * 1e4) for c in carriers},
                          net_mf_sig_mean_bps=float(S.net_mf.to_numpy()[m].mean() * 1e4)))
    bd = pd.DataFrame(brows); bd.to_csv(out / "msp_bands.tsv", sep="\t", index=False)
    # P(y_net=1) deciles vs realised P&L (calibration-in-economics view)
    dec = pd.qcut(p1, 10, labels=False, duplicates="drop"); dd = pd.DataFrame(dict(dec=dec, y=yv, mf=S.net_mf.to_numpy() * 1e4, p1=p1)).groupby("dec").agg(n=("y", "size"), p1_mean=("p1", "mean"), y_rate=("y", "mean"), mf_mean_bps=("mf", "mean"), mf_med_bps=("mf", "median")).reset_index()
    dd.to_csv(out / "p1_deciles.tsv", sep="\t", index=False)
    diag = dict(n_seg=len(S), keep_rate={k: float(v.mean()) for k, v in keep.items()}, corr_p1_kw=float(np.corrcoef(p1, kw)[0, 1]), corr_p1_ploss=float(np.corrcoef(p1, pl)[0, 1]),
                p1_q=[float(x) for x in np.quantile(p1, [.1, .5, .9])], msp_q=[float(x) for x in np.quantile(msp_net, [.5, .95, .99])],
                fold_th={lab: probs[lab][2] for lab in probs}, minutes=(time.time() - t0) / 60, args=vars(a))
    json.dump(diag, open(out / "diag.json", "w"), indent=1, default=str)
    pd.set_option("display.width", 250); print(json.dumps(diag, indent=1, default=str)); print(bd.to_string()); print(dd.to_string())

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--arm", default="K0", choices=["K0", "K1"]); ap.add_argument("--null", type=int, default=300); ap.add_argument("--tag", default="main")
    run(ap.parse_args())
