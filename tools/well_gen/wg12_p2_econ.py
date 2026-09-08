"""well_gen12 Phase 2 — economic gate for a modality that passed the P1 file-line (design: only opened for filed modalities).

Second model = P1 readout (K1 + Cx, wg8 HGB + temperature) refit per wg8 fold; OOS probabilities on valid segments only;
τ_q and MSP bands set on the fold-train calibration slice (never on valid rows).
  overlays on W1v2_full (= sig1 × agree720 × keep_wg2 × vol_size; wg11 'full' carrier)
      size_p   : mult = clip(P / P̄_cal, 0.25, 1.5)                     (P = P(y=1) of the label; P̄_cal = cal-slice mean)
      abst_q   : mult = 1[P >= τ_q], τ_q = q-quantile of cal-slice P       q ∈ {0.1, 0.2, 0.3}  (neighbourhood check)
      msp_top1 : mult = 1[MSP < msp_99] (R-CT01 band check)
  nulls (Δ vs the same W1v2_full reference; 300 draws; ex-2021 versions)
      shuffled : mult permuted within symbol × agree720 group                 (wg11 conditional shuffle, keeps the carrier's filter structure)
      shifted  : OOS P series circularly rolled within symbol by 30–90 segments, overlay recomputed (modality-sequence shift proxy)
  gate : Δ > both null p95 ∧ ex-2021 Δ > both ∧ years majority ∧ exposure ≥ 0.35 ∧ per-symbol Δ ≥ 6/9 ∧ q-neighbourhood same sign
Usage: python tools/well_gen/wg12_p2_econ.py --mod C1 --label y_net
"""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
from wg12_common import *                                                    # noqa
from wg11_run import add_signs, delta_stats                                  # noqa

def oos_probs(P, seg, folds, di, ai, C, label, log):
    cl = classes_of(label); prob = np.full((len(seg), len(cl)), np.nan); fold_of = np.full(len(seg), -1); th = {}
    for k, (tr, va, cut, end) in enumerate(folds):
        K1tr, K1va = k1_matrix(P, seg, di, ai, tr, tr), k1_matrix(P, seg, di, ai, tr, va); Xtr = np.column_stack([K1tr, C[tr]]); Xva = np.column_stack([K1va, C[va]])
        ytr = labels_for_fold(seg, tr, va)[label][0]; ytr2 = np.where(np.isfinite(Xtr).all(1), ytr, -1); okva = np.isfinite(Xva).all(1)
        if (ytr2 >= 0).sum() < 200 or okva.sum() < 80: log(f"  [fold{k}] n/a"); continue
        pred, pcal = fit_readout(np.nan_to_num(Xtr), ytr2, cl, seed=k); prob[va[okva]] = pred(np.nan_to_num(Xva[okva])); fold_of[va[okva]] = k
        p1 = pcal[:, 1]; th[k] = dict(p_bar=float(p1.mean()), tau={q: float(np.quantile(p1, q)) for q in (0.1, 0.2, 0.3)}, msp99=float(np.quantile(pcal.max(1), 0.99)), n_cal=len(pcal))
        log(f"  [fold{k}] n_tr={int((ytr2>=0).sum())} n_va={int(okva.sum())} p_bar={th[k]['p_bar']:.3f} tau={th[k]['tau']}")
    return prob, fold_of, th

def run(a):
    t0 = time.time(); rng = np.random.default_rng(0); L = []; log = lambda s="": (L.append(s), print(s, flush=True))
    P, seg, folds, di, ai = load_base(); X, fb = build_all(seg); C = X[a.mod][0]; seg = add_signs(seg)
    log(f"# P2 — {a.mod} × {a.label} 經濟 gate（well_gen12；W1v2_full 基準）\n")
    prob, fold_of, th = oos_probs(P, seg, folds, di, ai, C, a.label, log)
    ok = np.isfinite(prob).all(1) & (seg.sig1 != 0).to_numpy() & np.isfinite(seg.s720).to_numpy()
    kw = np.nan_to_num(wg2_keep(seg), nan=1.0); S = seg[ok].reset_index(drop=True); S["keep_wg2"] = kw[ok]; pr = prob[ok]; fo = fold_of[ok]
    sig, vs = S.sig1.to_numpy().astype(float), S.vol_size.to_numpy(); a720 = (S.s720 == S.s168).to_numpy().astype(float); full = sig * vs * a720 * S.keep_wg2.to_numpy()
    p1 = pr[:, 1]; pbar = np.array([th[k]["p_bar"] for k in fo]); msp = pr.max(1)
    mults = {"size_p": np.clip(p1 / pbar, 0.25, 1.5)}
    for q in (0.1, 0.2, 0.3): mults[f"abst_q{q}"] = (p1 >= np.array([th[k]["tau"][q] for k in fo])).astype(float)
    mults["msp_top1"] = (msp < np.array([th[k]["msp99"] for k in fo])).astype(float)
    def shifted(mult_fn):
        def fn(rng):
            p2 = p1.copy(); sym = S.sym.to_numpy()
            for s in np.unique(sym): ix = np.where(sym == s)[0]; p2[ix] = np.roll(p1[ix], int(rng.integers(30, 91)))
            return mult_fn(p2)
        return fn
    fns = {"size_p": lambda p: np.clip(p / pbar, 0.25, 1.5), "msp_top1": lambda p: (np.maximum(p, 1 - p) < np.array([th[k]["msp99"] for k in fo])).astype(float)}
    for q in (0.1, 0.2, 0.3): fns[f"abst_q{q}"] = (lambda q: lambda p: (p >= np.array([th[k]["tau"][q] for k in fo])).astype(float))(q)
    base_r, _ = stats_block(S, full, "W1v2_full"); log(f"比較窗 {len(S)} 段（{S.ts.min().date()} → {S.ts.max().date()}）；W1v2_full Sharpe_mf {base_r['sharpe_mf']:+.3f}、曝險 {base_r['expo']:.3f}。\n")
    log("| overlay | keep/mult 均值 | 曝險 | Sharpe_mf | ΔSharpe | shuffled p95 | shifted p95 | ex-2021 Δ（p95 / p95） | 逐年 | 年數 | 逐幣正 | gate |"); log("|---|---|---|---|---|---|---|---|---|---|---|---|")
    rows = []
    for name, m in mults.items():
        r = delta_stats(S, full, m, a.null, rng, shifted_fn=shifted(fns[name]), ref_pos=full, cond=a720); r["overlay"] = name
        r["gate"] = bool(r["dSharpe"] > max(r["null_p95"], r["shift_p95"]) and r["ex2021_d"] > max(r["null21_p95"], r["shift21_p95"]) and r["years_improved"] * 2 > len(r["yearly_d"]) and r["expo"] >= 0.35 and r["sym_pos"] >= 6)
        rows.append(r); log(f"| {name} | {r['keep_rate']:.3f} | {r['expo']:.3f} | {r['sharpe_mf']:+.3f} | **{r['dSharpe']:+.3f}** | {r['null_p95']:+.3f} | {r['shift_p95']:+.3f} | {r['ex2021_d']:+.3f}（{r['null21_p95']:+.3f} / {r['shift21_p95']:+.3f}） | {r['yearly_d']} | {r['years_improved']}/{len(r['yearly_d'])} | {r['sym_pos']}/9 | {'**True**' if r['gate'] else 'False'} |")
    ab = [r for r in rows if r["overlay"].startswith("abst")]; same = all(np.sign(r["dSharpe"]) == np.sign(ab[0]["dSharpe"]) for r in ab)
    log(f"\nq 鄰域（0.1 / 0.2 / 0.3）同號：{same}。MSP 帶（cal-slice p99 以上棄權）Δ = {[r for r in rows if r['overlay']=='msp_top1'][0]['dSharpe']:+.3f}。")
    out = OUTD / "reports" / f"p2_{a.mod}_{a.label}"; out.mkdir(parents=True, exist_ok=True); pd.DataFrame(rows).to_csv(out / "arms.tsv", sep="\t", index=False)
    json.dump(dict(args=vars(a), th=th, minutes=(time.time() - t0) / 60), open(out / "meta.json", "w"), indent=1, default=str); (out / "tables.md").write_text("\n".join(L))
    print(f"done {(time.time()-t0)/60:.1f} min → {out}")

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--mod", required=True); ap.add_argument("--label", default="y_net"); ap.add_argument("--null", type=int, default=300)
    run(ap.parse_args())
