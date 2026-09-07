"""well_gen7 Phase 2 — economic gate on the W1 carrier (dev only; run only if P1 passed Go on some label).

Overlay probabilities come from the *same* readout as P1 (HGB + 85/15 temperature calibration), refit per WF fold on the chosen
arm; segments are scored with the last daily row whose decision point (D+1 00:00 UTC) <= segment decision time (ts + 4h).
Only segments inside the WF valid windows (2021-01 → 2024-12-10) are compared, identically for every arm.
Arms (positions on U9 W1 segments, equal-weight calendar-day basket, 365 d/yr Sharpe):
  base      : sig1                                   W1 sign-only
  w1v2      : sig1 × clip(σ*/σ, .25, 1.5)            W1v2 vol sizing (reference, wf1_run.vol_size)
  size_p    : sig1 × f(P_high),  f = clip(P̄_train / P_high, .25, 1.5)      (i) sizing overlay from P(vs5 = high)
  w1v2xp    : sig1 × vol_size × f(P_high)                                   (i') on top of W1v2
  abst_rev24/72 : sig1 × vol_size × 1[P(rev) <= τ], τ = fold-train calibration-slice quantile 0.8   (ii) abstain
  abst_fomc : sig1 × vol_size × 1[D − E ∉ {−1, 0}]  (calendar only; record's adverse window)
  abst_rev24_fomc : both
Readouts per arm: Sharpe gross / maker / taker / maker+funding; ΔSharpe(maker+funding) vs base-of-overlay against a
shuffled-multiplier null (multiplier permuted within symbol, 300 draws, p95); four checks (median daily net, %pos, ex-2021,
per-year ΔSharpe); left tail (CVaR5, worst-5% co-occurrence with base); exposure and turnover.
"""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import log_loss
sys.path.insert(0, str(Path(__file__).resolve().parent))
from wg7_common import *                                                     # noqa
from probe_three_arm import wf_folds, tercile, build_A, hgb
from probe_ssl import corpus_index, day_ends, embed_days
import pretrain as PT
from tools.well_gen.wf1_run import MAKER, TAKER, sharpe

def fit_readout(Xtr, ytr, classes, seed=0):
    """Same as probe_three_arm.readout but returns (predict_proba_fn, cal-slice probs) so τ can be set on the calibration slice."""
    m = ytr >= 0; idx = np.where(m)[0]; cut = int(len(idx) * 0.85); fit_i, cal_i = idx[:cut], idx[cut:]
    clf = hgb(seed).fit(Xtr[fit_i], ytr[fit_i])
    def proba(X):
        p = np.full((len(X), len(classes)), 1e-9); pp = clf.predict_proba(X)
        for j, c in enumerate(clf.classes_): p[:, list(classes).index(c)] = pp[:, j]
        return p
    lp_cal = np.log(np.clip(proba(Xtr[cal_i]), 1e-9, None)); ycal = ytr[cal_i]
    def soft(lp, tau):
        z = lp / tau; z -= z.max(1, keepdims=True); q = np.exp(z); return q / q.sum(1, keepdims=True)
    taus = np.exp(np.linspace(np.log(0.5), np.log(20.0), 25)); tau = taus[int(np.argmin([log_loss(ycal, soft(lp_cal, t), labels=list(classes)) for t in taus]))]
    pred = lambda X: soft(np.log(np.clip(proba(X), 1e-9, None)), tau)
    return pred, pred(Xtr[cal_i])

def oos_probs(P, arm, label, kind, K, T, log):
    """→ dict (day_idx, asset) → prob vector, plus per-fold train stats (P̄_high on cal slice, τ_rev)."""
    days = P["days"]; n = len(days); dev_idx = np.where(days <= DEV_END)[0]; nd = len(dev_idx)
    classes = (0, 1, 2) if kind == "terc" else (0, 1); tg = P[label]
    C = look = E = None
    if arm == "S": C = PT.load_corpus(); look = corpus_index(C); E = day_ends(C, look, days, T)
    prob = np.full((n, NC, len(classes)), np.nan); fold_of = np.full((n,), -1); stats = {}
    for k, (tr_d, va_d) in enumerate(wf_folds(nd, K, 5)):
        tr_days, va_days = dev_idx[tr_d], dev_idx[va_d]; cut_ts = int((days[tr_days[-1]] + pd.Timedelta(days=1)).timestamp())
        di_tr, ai_tr, A_tr = build_A(P, tr_days); di_va, ai_va, A_va = build_A(P, va_days)
        fl_tr, fl_va = P["flags"][di_tr], P["flags"][di_va]
        if arm == "A": Xtr, Xva = A_tr, A_va
        elif arm == "Aplus": Xtr, Xva = np.concatenate([A_tr, fl_tr], 1), np.concatenate([A_va, fl_va], 1)
        else:
            embed, _, _ = PT.pretrain("S1", cut_ts, C=C, T=T, seed=k, tag="main", log=log); Emb = embed_days(embed, E, np.concatenate([tr_days, va_days]))
            Xtr = np.concatenate([Emb[di_tr, ai_tr], np.eye(NC)[ai_tr], fl_tr], 1); Xva = np.concatenate([Emb[di_va, ai_va], np.eye(NC)[ai_va], fl_va], 1)
        ytr = np.full(len(di_tr), -1, int)
        for asset in range(NC):
            mtr = ai_tr == asset
            if kind == "terc": ytr[mtr] = tercile(tg[tr_days, asset], tg[di_tr[mtr], asset])
            else: v1 = tg[di_tr[mtr], asset]; ytr[mtr] = np.where(np.isfinite(v1), v1, -1).astype(int)
        ytr = np.where(np.isfinite(Xtr).all(1), ytr, -1); okva = np.isfinite(Xva).all(1)
        pred, pcal = fit_readout(np.nan_to_num(Xtr), ytr, classes, seed=k)
        pv = pred(np.nan_to_num(Xva[okva])); prob[di_va[okva], ai_va[okva]] = pv; fold_of[va_days] = k
        stats[k] = dict(p_bar=float(pcal[:, -1].mean()), tau80=float(np.quantile(pcal[:, -1], 0.8)), n_tr=int((ytr >= 0).sum()))
        log(f"  [{arm}/{label} fold{k}] p̄={stats[k]['p_bar']:.3f} τ80={stats[k]['tau80']:.3f}")
    return prob, fold_of, stats

def map_to_segments(seg, days, prob, fold_of):
    """segment decision time = ts + 4h; daily row D with D+1 00:00 <= decision time → D = (ts+4h).normalize() − 1d."""
    d_naive = pd.DatetimeIndex(days).tz_localize(None); pos = {d: i for i, d in enumerate(d_naive)}
    D = (seg.ts + pd.Timedelta(hours=4)).dt.normalize() - pd.Timedelta(days=1)
    di = np.array([pos.get(d, -1) for d in D]); ai = np.array([CRYPTO.index(s) for s in seg.sym])
    ok = di >= 0; out = np.full((len(seg), prob.shape[2]), np.nan); out[ok] = prob[di[ok], ai[ok]]
    fo = np.full(len(seg), -1); fo[ok] = fold_of[di[ok]]
    return out, fo, di

def basket(seg, pos, cost, funding=True):
    prev = pd.Series(pos, index=seg.index).groupby(seg.sym).shift(1).fillna(0.0).to_numpy()
    net = pos * seg.seg_fwd.to_numpy() - np.abs(pos - prev) * cost - (pos * seg.fund_sum.to_numpy() if funding else 0.0)
    return pd.Series(net, index=seg.index).groupby(seg.day).mean(), np.abs(pos - prev)

def stats_block(seg, pos, name, base_daily=None):
    g, _ = basket(seg, pos, 0.0, funding=False); mk, _ = basket(seg, pos, MAKER, funding=False); tk, _ = basket(seg, pos, TAKER, funding=False); mf, turn = basket(seg, pos, MAKER, funding=True)
    r = dict(arm=name, sharpe_gross=sharpe(g), sharpe_maker=sharpe(mk), sharpe_taker=sharpe(tk), sharpe_mf=sharpe(mf), ann_mf_pct=float(mf.mean() * 365 * 100),
             median_bps=float(mf.median() * 1e4), pos_frac=float((mf > 0).mean()), sharpe_mf_ex2021=sharpe(mf[mf.index.year != 2021]),
             expo=float((pos != 0).mean()), abs_pos=float(np.abs(pos).mean()), turn=float(turn.mean() * 365 / 1), cvar5=float(mf[mf <= mf.quantile(0.05)].mean() * 1e4),
             yearly={int(y): round(sharpe(s), 3) for y, s in mf.groupby(mf.index.year)})
    if base_daily is not None:
        j = pd.concat([base_daily, mf], axis=1, keys=["b", "o"]).dropna(); wb = j.b <= j.b.quantile(0.05)
        r["tail_cooccur"] = float((j.o[wb] <= j.o.quantile(0.05)).mean()); r["tail_mean_on_base_worst5_bps"] = float(j.o[wb].mean() * 1e4); r["base_tail_bps"] = float(j.b[wb].mean() * 1e4)
    return r, mf

def shuffle_null(seg, base_pos, mult, n_draw, rng):
    """ΔSharpe(maker+funding) null: multiplier permuted within symbol (destroys timing, keeps marginal distribution)."""
    b, _ = basket(seg, base_pos, MAKER); sb = sharpe(b); out = []
    sym = seg.sym.to_numpy(); groups = {s: np.where(sym == s)[0] for s in np.unique(sym)}
    for _ in range(n_draw):
        m2 = mult.copy()
        for s, ix in groups.items(): m2[ix] = mult[ix][rng.permutation(len(ix))]
        o, _ = basket(seg, base_pos * m2, MAKER); out.append(sharpe(o) - sb)
    return np.array(out)

def run(a):
    t0 = time.time(); rng = np.random.default_rng(0); log = lambda s: print(s, flush=True)
    P = load_daily(); days = P["days"]; seg = load_w1_segments()
    probs = {}
    for lab, kind in (("vs5", "terc"), ("rev24", "bin"), ("rev72", "bin")):
        arm = a.arm_vs5 if lab == "vs5" else a.arm_rev
        pr, fo, st = oos_probs(P, arm, lab, kind, a.K, a.T, log); ps, fs, di = map_to_segments(seg, days, pr, fo); probs[lab] = (ps, fs, st)
    ok = np.isfinite(probs["vs5"][0]).all(1) & np.isfinite(probs["rev24"][0]).all(1) & np.isfinite(probs["rev72"][0]).all(1)
    S = seg[ok].reset_index(drop=True); fs = probs["vs5"][1][ok]
    log(f"segments in WF valid windows: {len(S)} ({S.ts.min().date()} → {S.ts.max().date()}), all arms compared on these")
    p_high = probs["vs5"][0][ok][:, 2]; p_bar = np.array([probs["vs5"][2][k]["p_bar"] for k in fs])
    f_size = np.clip(p_bar / np.maximum(p_high, 1e-6), 0.25, 1.5)
    keep = {}
    for lab in ("rev24", "rev72"):
        pr = probs[lab][0][ok][:, 1]; tau = np.array([probs[lab][2][k]["tau80"] for k in fs]); keep[lab] = (pr <= tau).astype(float)
    fomc_in = np.asarray(fomc_window_mask(pd.DatetimeIndex(S.day), P["cal"])); keep["fomc"] = (~fomc_in).astype(float)
    sig, vs = S.sig1.to_numpy().astype(float), S.vol_size.to_numpy()
    arms = {"base": (sig, None, None), "w1v2": (sig * vs, None, None),
            "size_p": (sig * f_size, sig, f_size), "w1v2xp": (sig * vs * f_size, sig * vs, f_size),
            "abst_rev24": (sig * vs * keep["rev24"], sig * vs, keep["rev24"]), "abst_rev72": (sig * vs * keep["rev72"], sig * vs, keep["rev72"]),
            "abst_fomc": (sig * vs * keep["fomc"], sig * vs, keep["fomc"]), "abst_rev24_fomc": (sig * vs * keep["rev24"] * keep["fomc"], sig * vs, keep["rev24"] * keep["fomc"]),
            "base_abst_fomc": (sig * keep["fomc"], sig, keep["fomc"])}
    rows = []; _, base_d = stats_block(S, sig, "base"); _, w1v2_d = stats_block(S, sig * vs, "w1v2")
    for name, (pos, bpos, mult) in arms.items():
        r, d = stats_block(S, pos, name, base_daily=w1v2_d if name != "base" else None)
        if bpos is not None:
            ref = "w1v2" if name.startswith(("w1v2", "abst")) and not name.startswith("base_") else "base"
            rb = sharpe(basket(S, bpos, MAKER)[0]); r["ref"] = ref; r["dSharpe_mf"] = r["sharpe_mf"] - rb
            nb = shuffle_null(S, bpos, mult, a.null, rng); r["null_p95"] = float(np.percentile(nb, 95)); r["null_p5"] = float(np.percentile(nb, 5)); r["null_mean"] = float(nb.mean())
            refd = basket(S, bpos, MAKER)[0]; ry = {int(y): round(sharpe(s), 3) for y, s in refd.groupby(refd.index.year)}
            r["yearly_d"] = {y: round(r["yearly"][y] - ry[y], 3) for y in r["yearly"]}; r["years_improved"] = int(sum(v > 0 for v in r["yearly_d"].values()))
            r["ex2021_d"] = r["sharpe_mf_ex2021"] - sharpe(refd[refd.index.year != 2021])
            r["gate"] = bool(r["dSharpe_mf"] > r["null_p95"] and r["ex2021_d"] > 0 and r["years_improved"] * 2 > len(r["yearly_d"]))
        rows.append(r); log(f"{name:16s} gross {r['sharpe_gross']:+.3f} maker {r['sharpe_maker']:+.3f} taker {r['sharpe_taker']:+.3f} mf {r['sharpe_mf']:+.3f} " + (f"Δ={r['dSharpe_mf']:+.3f} null95={r['null_p95']:+.3f} ex21Δ={r['ex2021_d']:+.3f} yrs {r['years_improved']}/{len(r['yearly_d'])} gate={r['gate']}" if bpos is not None else ""))
    out = OUTD / "reports" / f"p2_{a.tag}"; out.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows); df.to_csv(out / "arms.tsv", sep="\t", index=False)
    # diagnostics: P_high vs realised |seg_fwd| and vs next-24h RV proxy; keep-rate; fomc coverage
    diag = dict(n_seg=len(S), corr_phigh_absfwd=float(np.corrcoef(p_high, np.abs(S.seg_fwd))[0, 1]), corr_fsize_volsize=float(np.corrcoef(f_size, vs)[0, 1]),
                keep_rate={k: float(v.mean()) for k, v in keep.items()}, p_high_q=[float(x) for x in np.quantile(p_high, [.1, .5, .9])], f_size_q=[float(x) for x in np.quantile(f_size, [.1, .5, .9])],
                fold_stats={lab: probs[lab][2] for lab in probs}, minutes=(time.time() - t0) / 60, args=vars(a))
    json.dump(diag, open(out / "diag.json", "w"), indent=1, default=str); print(json.dumps(diag, indent=1, default=str)); print(df.to_string())

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm-vs5", default="A"); ap.add_argument("--arm-rev", default="A"); ap.add_argument("--K", type=int, default=3); ap.add_argument("--T", type=int, default=PT.T_DEFAULT)
    ap.add_argument("--null", type=int, default=300); ap.add_argument("--tag", default="main")
    run(ap.parse_args())
