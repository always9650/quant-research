"""BTC 1MIN x HGB time-to-extremum (tau) probe — gbdt series round 5.

Pre-registered design: autoresearch/btcusdt_1min_gbdt_tte/design.md (frozen
before first run — tau definition, bins, gates, fold geometry, hyperparams
and E2 exit semantics must NOT be changed here without re-registration).

tau*_+(t) = earliest argmax_{1<=k<=W} C[t+k] (long-side extremum position),
tau*_-(t) = earliest argmin (short side); unconditional dual channel, close-
based, c-decoupled. Labels are 5 ordinal bins (edge bin = right-censored);
ordinal score = sum p_k * mid_k. Model / fold geometry / frozen HGB params
are imported from gbdt_3class_probe (that tool is NOT modified — legacy
paths stay byte-identical by construction).

Stages:
  --stage g0    G0 oracle kill switch (design section 4): refit the 3C W0
                entry model (v3, c=10, h in {30,60}), run the FIXED / MARG /
                ORACLE exit arms of the signal-isolated E2 (section 6) plus
                the zero-fit co-sourcing baseline table. No tau fits.
                G0a: ORACLE e2_net median > 0 (4 finite folds);
                G0b: per-fold (ORACLE - FIXED) Q1 > 0. Fail on both h -> K0.
  --stage full  tau statistical grid (channel x {(v3,W60),(v3,W240),
                (v5,W60)} x 4 folds), label-roll nulls + 5-quantile posctrl,
                then the TAU exit arm of E2 (v3, W60, entry h in {30,60}).

Outputs: results_stat.tsv, results_econ.tsv, cosource.tsv under
autoresearch/btcusdt_1min_gbdt_tte/.

Usage:
    uv run python tools/feature_diagnostics/gbdt_tte_probe.py --stage g0
    uv run python tools/feature_diagnostics/gbdt_tte_probe.py --stage full
    # smoke: --stage full --folds 0 --max-iter 40 --skip-null --pvs v3 --ws 60
"""
from __future__ import annotations

import argparse
import os
import sys
import time
import warnings

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingClassifier

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gbdt_3class_probe as g3  # frozen: load_dev, fold_rows, HGB_KW, ...

OUT_DIR = os.path.join("autoresearch", "btcusdt_1min_gbdt_tte")

WINDOWS = [60, 240]
CHANNELS = ["tau_plus", "tau_minus"]
ENTRY_HS = [30, 60]
ENTRY_C = 10                     # anchor, the only c face (design section 5)
BIN_EDGES = {60: [2, 12, 36, 58], 240: [8, 48, 144, 232]}
BIN_MIDS = {60: np.array([1.5, 7.5, 24.5, 47.5, 59.5]),
            240: np.array([4.5, 28.5, 96.5, 188.5, 236.5])}
K_BINS = 5
KCL = np.arange(K_BINS)
MIN_RT = 50                      # econ guard, same spirit as MIN_TRADES

STAT_COLUMNS = ["pv", "channel", "W", "fold", "n_train", "n_test",
                "censor_tr", "censor_te",
                "b0_te", "b1_te", "b2_te", "b3_te", "b4_te",
                "rank_ic_tau", "strat_ic", "strat_ic_abs",
                "mi_lb", "h_y", "macro_auc",
                "ic_null_p95", "strat_null_p95", "strat_abs_null_p95",
                "mi_null_p95", "mi_posctrl"]
ECON_COLUMNS = ["pv", "entry_h", "c", "arm", "fold", "n_rt", "mean_hold",
                "e2_gross_bps", "e2_cost_bps", "e2_net_bps", "e2_rt_net",
                "e2_tim"]
COSOURCE_COLUMNS = ["W", "channel", "fold", "corr_absr", "corr_r",
                    "corr_rv", "corr_tau_pm", "censor_te", "median_tau_tr"]


# ---------------------------------------------------------------- tau labels
def tau_extremum(close: np.ndarray, W: int):
    """tau*_+ / tau*_- in 1..W (earliest extremum of C[t+1..t+W]); trailing
    rows without a full window -> 0 (invalid, mask with tau > 0)."""
    n = len(close)
    sw = sliding_window_view(close, W)          # row i = close[i .. i+W-1]
    tp = np.zeros(n, dtype=np.int32)
    tm = np.zeros(n, dtype=np.int32)
    tp[: n - W] = np.argmax(sw[1:], axis=1).astype(np.int32) + 1
    tm[: n - W] = np.argmin(sw[1:], axis=1).astype(np.int32) + 1
    return tp, tm


def tau_bins(tau: np.ndarray, W: int) -> np.ndarray:
    """5 ordinal bins (design section 2); bin 4 = window edge (censored)."""
    return np.searchsorted(BIN_EDGES[W], tau, side="left").astype(np.int64)


def trailing_rv(r1: np.ndarray, W: int) -> np.ndarray:
    """Trailing W-bar std of the 1-bar return stream, strictly past-only
    (r1[t] is forward-looking, so shift by 1)."""
    s = pd.Series(r1).rolling(W).std().shift(1)
    return s.to_numpy()


# ---------------------------------------------------------------- E2 engine
def e2_exit_timed(pred: np.ndarray, hold_of: np.ndarray, r1_seg: np.ndarray):
    """Signal-isolated E2 (design section 6): flat + pred!=0 -> open; while
    in position ignore every signal until the scheduled exit bar
    t_e = t_entry + hold_of[t_entry]; flat at t_e, re-entry earliest t_e+1.
    5bps per side on |dpos|, PnL over the r_1 stream, forced flat at end."""
    n = len(pred)
    pos = np.zeros(n, dtype=np.float64)
    holds = []
    t = 0
    while t < n:
        p = pred[t]
        if p != 0:
            side = 1.0 if p > 0 else -1.0
            hold = int(hold_of[t])
            if hold < 1:
                hold = 1
            te_ = min(t + hold, n)
            pos[t:te_] = side
            holds.append(te_ - t)
            t = te_ + 1                      # exit bar stays flat
        else:
            t += 1
    r1 = np.nan_to_num(r1_seg, nan=0.0)
    gross = float(np.sum(pos * r1) * 1e4)
    dpos = np.abs(np.diff(np.concatenate([[0.0], pos, [0.0]])))
    switches = float(dpos.sum())
    cost = float(g3.E2_SIDE_BPS * switches)
    net = gross - cost
    n_rt = len(holds)
    rt_net = net / (switches / 2.0) if switches >= 2 else float("nan")
    tim = float(np.mean(pos != 0))
    mean_hold = float(np.mean(holds)) if holds else float("nan")
    if n_rt < MIN_RT:
        net = rt_net = float("nan")
    return n_rt, mean_hold, gross, cost, net, rt_net, tim


def fit_entry_model(feats, close, tr, te, h: int, max_iter: int):
    """3C W0 entry model (v3, c=ENTRY_C), argmax pred stream on the test
    segment — same frozen spec as round 1 (never tuned)."""
    r = g3.forward_return(close, h)
    vtr = np.isfinite(r[tr])
    ytr = g3.label_3class(r[tr][vtr], ENTRY_C)
    kw = dict(g3.HGB_KW)
    kw["max_iter"] = max_iter
    clf = HistGradientBoostingClassifier(**kw)
    clf.fit(feats[tr][vtr], ytr)
    p = g3.proba_full(clf, feats[te], g3.CLASSES)
    return g3.CLASSES[np.argmax(p, axis=1)]


# ---------------------------------------------------------------- stat cell
def strat_ic(score: np.ndarray, tau: np.ndarray, strat_var: np.ndarray
             ) -> float:
    """Median within-quintile Spearman IC (design section 3 GT2).

    Stratification variable (design addendum A1, amended BEFORE any tau
    fit): SIGNED r_W quintiles — the pre-registered stage-0 co-sourcing
    baseline measured corr(tau*_+, r_W) = +0.70 vs corr(tau*_+, |r_W|) ~ 0,
    i.e. the co-sourcing channel is direction, not magnitude. Within a
    signed-r_W quintile neither a direction nor a magnitude proxy can
    produce IC. The |r_W|-stratified variant is kept as a secondary
    descriptive column (strat_ic_abs)."""
    qs = np.quantile(strat_var, [0.2, 0.4, 0.6, 0.8])
    grp = np.searchsorted(qs, strat_var, side="left")
    vals = []
    for q in range(5):
        m = grp == q
        if m.sum() >= 100 and np.std(score[m]) > 0 and np.std(tau[m]) > 0:
            vals.append(float(spearmanr(score[m], tau[m])[0]))
    return float(np.median(vals)) if vals else float("nan")


def null_bands_tau(Xtr, ytr_bins, Xte, tau_te, rW_te, W, rng, tag=""):
    """Label-roll null x NULL_OFFSETS on the 5-bin tau label (fast-HGB,
    cap 120k). Returns p95 of |rank_ic|, |strat_ic| (signed-r_W strata),
    |strat_ic_abs| (|r_W| strata), and mi (signed — L-AL02: the band sign
    must be inspected before any MI-based reading)."""
    def sub(X, y):
        if len(X) > g3.NULL_CAP:
            s = rng.choice(len(X), size=g3.NULL_CAP, replace=False)
            s.sort()
            return X[s], y[s]
        return X, y
    Xtr_s, ytr_s = sub(Xtr, ytr_bins)
    n = len(ytr_s)
    mids = BIN_MIDS[W]
    ics, sics, sabs, mis = [], [], [], []
    for j in range(g3.NULL_OFFSETS):
        off = (j + 1) * n // (g3.NULL_OFFSETS + 1)
        yroll = np.roll(ytr_s, off)
        if len(np.unique(yroll)) < 2:
            continue
        clf = HistGradientBoostingClassifier(random_state=j, **g3.FAST_KW)
        clf.fit(Xtr_s, yroll)
        p = g3.proba_full(clf, Xte, KCL)
        sc = p @ mids
        if np.std(sc) > 0:
            ics.append(abs(float(spearmanr(sc, tau_te)[0])))
            si = strat_ic(sc, tau_te, rW_te)
            if np.isfinite(si):
                sics.append(abs(si))
            sa = strat_ic(sc, tau_te, np.abs(rW_te))
            if np.isfinite(sa):
                sabs.append(abs(sa))
        mis.append(g3.mi_lb_3class(tau_bins(tau_te, W), p, KCL))
    def p95(v):
        return float(np.percentile(v, 95)) if v else float("nan")
    ic95, si95, sa95, mi95 = p95(ics), p95(sics), p95(sabs), p95(mis)
    print(f"    null[{tag}] n={len(ics)} ic_p95={ic95:.5f} "
          f"strat_p95={si95:.5f} strat_abs_p95={sa95:.5f} "
          f"mi_p95={mi95:+.5f}", flush=True)
    return ic95, si95, sa95, mi95


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["g0", "full"])
    ap.add_argument("--out-dir", default=OUT_DIR)
    ap.add_argument("--pvs", default="v3,v5",
                    help="stat-grid feature sets (econ face is v3-only)")
    ap.add_argument("--ws", default=",".join(map(str, WINDOWS)))
    ap.add_argument("--folds", default=",".join(map(str, g3.FOLDS)))
    ap.add_argument("--entry-hs", default=",".join(map(str, ENTRY_HS)))
    ap.add_argument("--max-iter", type=int, default=g3.HGB_KW["max_iter"],
                    help="override for smoke tests ONLY (frozen spec = 400)")
    ap.add_argument("--skip-null", action="store_true",
                    help="skip null/posctrl phase (smoke tests only)")
    args = ap.parse_args()

    pvs = args.pvs.split(",")
    ws = [int(x) for x in args.ws.split(",")]
    folds = [int(x) for x in args.folds.split(",")]
    entry_hs = [int(x) for x in args.entry_hs.split(",")]
    if args.max_iter != g3.HGB_KW["max_iter"]:
        print(f"[WARN] max_iter={args.max_iter} != frozen 400 — smoke only",
              flush=True)
    os.makedirs(args.out_dir, exist_ok=True)
    stat_tsv = os.path.join(args.out_dir, "results_stat.tsv")
    econ_tsv = os.path.join(args.out_dir, "results_econ.tsv")
    cos_tsv = os.path.join(args.out_dir, "cosource.tsv")
    for path, cols in ((stat_tsv, STAT_COLUMNS), (econ_tsv, ECON_COLUMNS),
                       (cos_tsv, COSOURCE_COLUMNS)):
        if not os.path.exists(path):
            with open(path, "w") as fh:
                fh.write("\t".join(cols) + "\n")

    t0 = time.time()
    feat_names, close, feats = g3.load_dev("v3")
    print(f"[load] v3 dev feats {feats.shape} ({time.time()-t0:.0f}s)",
          flush=True)
    r1 = g3.forward_return(close, 1)
    taus = {W: tau_extremum(close, W) for W in ws}

    # ---------------- stage g0 ---------------------------------------------
    if args.stage == "g0":
        print("\n[g0] co-sourcing baseline (zero-fit)", flush=True)
        for W in ws:
            tp, tm = taus[W]
            rW = g3.forward_return(close, W)
            rv = trailing_rv(r1, W)
            for ch, tau in (("tau_plus", tp), ("tau_minus", tm)):
                for k in folds:
                    tr, te = g3.fold_rows(k)
                    vte = (tau[te] > 0) & np.isfinite(rW[te]) \
                        & np.isfinite(rv[te])
                    t_te, r_te = tau[te][vte], rW[te][vte]
                    rv_te = rv[te][vte]
                    other = (tm if ch == "tau_plus" else tp)[te][vte]
                    c_absr = float(spearmanr(t_te, np.abs(r_te))[0])
                    c_r = float(spearmanr(t_te, r_te)[0])
                    c_rv = float(spearmanr(t_te, rv_te)[0])
                    c_pm = float(spearmanr(t_te, other)[0])
                    cens = float((t_te > BIN_EDGES[W][-1]).mean())
                    med_tr = float(np.median(tau[tr][tau[tr] > 0]))
                    with open(cos_tsv, "a") as fh:
                        fh.write("\t".join(map(str, [
                            W, ch, k, g3._f(c_absr), g3._f(c_r),
                            g3._f(c_rv), g3._f(c_pm), g3._f(cens),
                            f"{med_tr:.1f}"])) + "\n")
                    print(f"    [cos W{W} {ch} f{k}] |r|={c_absr:+.4f} "
                          f"r={c_r:+.4f} rv={c_rv:+.4f} pm={c_pm:+.4f} "
                          f"cens={cens:.3f} medtau_tr={med_tr:.0f}",
                          flush=True)

        print("\n[g0] entry refits + FIXED/MARG/ORACLE arms (W=60)",
              flush=True)
        W = 60
        tp, tm = taus[W]
        for h in entry_hs:
            rh = g3.forward_return(close, h)
            for k in folds:
                tr, te = g3.fold_rows(k)
                t1 = time.time()
                pred = fit_entry_model(feats, close, tr, te, h,
                                       args.max_iter)
                nv = int(np.minimum(
                    np.isfinite(rh[te]),
                    (tp[te] > 0) & (tm[te] > 0)).sum())
                pred_s = pred[:nv]
                r1_s = r1[te][:nv]
                tp_s, tm_s = tp[te][:nv], tm[te][:nv]
                med_p = float(np.median(tp[tr][tp[tr] > 0]))
                med_m = float(np.median(tm[tr][tm[tr] > 0]))
                side_pick = lambda a, b: np.where(pred_s > 0, a, b)
                arms = {
                    "FIXED": np.full(nv, h, dtype=np.int32),
                    "MARG": side_pick(med_p, med_m).astype(np.int32),
                    "ORACLE": side_pick(tp_s, tm_s).astype(np.int32),
                }
                for arm, hold in arms.items():
                    n_rt, mh, gr, co, net, rtn, tim = e2_exit_timed(
                        pred_s, hold, r1_s)
                    with open(econ_tsv, "a") as fh:
                        fh.write("\t".join(map(str, [
                            "v3", h, ENTRY_C, arm, k, n_rt,
                            g3._f(mh, 1), g3._f(gr, 1), g3._f(co, 1),
                            g3._f(net, 1), g3._f(rtn, 2),
                            g3._f(tim, 4)])) + "\n")
                    print(f"    [h{h} f{k} {arm:6s}] n_rt={n_rt} "
                          f"hold={mh:.1f} net={net:+.0f}bps "
                          f"rt={rtn:+.2f} tim={tim:.3f}", flush=True)
                print(f"    [h{h} f{k}] entry fit+arms "
                      f"({time.time()-t1:.0f}s)", flush=True)

        # G0 verdict (design section 4)
        df = pd.read_csv(econ_tsv, sep="\t")
        print("\n[g0 verdict]")
        any_pass = False
        for h in entry_hs:
            sub = df[(df.entry_h == h)]
            orc = sub[sub.arm == "ORACLE"].sort_values("fold")[
                "e2_net_bps"].to_numpy(dtype=float)
            fix = sub[sub.arm == "FIXED"].sort_values("fold")[
                "e2_net_bps"].to_numpy(dtype=float)
            g0a = bool(np.isfinite(orc).all() and np.median(orc) > 0)
            d = orc - fix
            g0b = bool(np.isfinite(d).all() and np.percentile(d, 25) > 0)
            any_pass |= (g0a and g0b)
            print(f"    h{h}: ORACLE med={np.median(orc):+.0f} "
                  f"G0a={'PASS' if g0a else 'fail'}  "
                  f"(ORC-FIX) Q1={np.percentile(d, 25):+.0f} "
                  f"G0b={'PASS' if g0b else 'fail'}")
        print(f"    => G0 {'PASS — proceed to --stage full' if any_pass else 'FAIL — K0, campaign closes at zero tau-training cost'}")
        print(f"\n[done] g0 total {(time.time()-t0)/60:.1f} min", flush=True)
        return

    # ---------------- stage full -------------------------------------------
    tau_hat_cache = {}      # (channel, fold) -> tau_hat stream on test rows
    for pv in pvs:
        if pv == "v3":
            f_names, cl, X = feat_names, close, feats
            pv_ws = ws
        else:
            f_names, cl, X = g3.load_dev(pv)
            pv_ws = [60]
            print(f"[load] {pv} dev feats {X.shape}", flush=True)
        head = g3.PV_CFG[pv]["head_drop"]
        pv_taus = {W: tau_extremum(cl, W) for W in pv_ws}
        r1_pv = g3.forward_return(cl, 1)
        for W in pv_ws:
            tp, tm = pv_taus[W]
            rW = g3.forward_return(cl, W)
            mids = BIN_MIDS[W]
            pos_mi = float("nan")
            if not args.skip_null and 0 in folds:
                rng = np.random.default_rng(g3.SEED + W)
                tr0, te0 = g3.fold_rows(0, head)
                pos_mi = g3.posctrl_mi(X[tr0], X[te0], rng, args.max_iter,
                                       f"{pv} W{W}", strict=True,
                                       n_classes=K_BINS)
            for ch, tau in (("tau_plus", tp), ("tau_minus", tm)):
                nulls = (float("nan"),) * 4
                if not args.skip_null and 0 in folds:
                    tr0, te0 = g3.fold_rows(0, head)
                    vtr0 = tau[tr0] > 0
                    vte0 = (tau[te0] > 0) & np.isfinite(rW[te0])
                    rng = np.random.default_rng(g3.SEED + W * 10
                                                + (ch == "tau_minus"))
                    nulls = null_bands_tau(
                        X[tr0][vtr0], tau_bins(tau[tr0][vtr0], W),
                        X[te0][vte0], tau[te0][vte0],
                        rW[te0][vte0], W, rng, f"{pv} W{W} {ch}")
                for k in folds:
                    tr, te = g3.fold_rows(k, head)
                    vtr = tau[tr] > 0
                    vte = (tau[te] > 0) & np.isfinite(rW[te])
                    ytr = tau_bins(tau[tr][vtr], W)
                    tau_te = tau[te][vte]
                    yte = tau_bins(tau_te, W)
                    rW_te = rW[te][vte]
                    t1 = time.time()
                    kw = dict(g3.HGB_KW)
                    kw["max_iter"] = args.max_iter
                    clf = HistGradientBoostingClassifier(**kw)
                    clf.fit(X[tr][vtr], ytr)
                    p = g3.proba_full(clf, X[te][vte], KCL)
                    score = p @ mids
                    ic = float(spearmanr(score, tau_te)[0])
                    sic = strat_ic(score, tau_te, rW_te)
                    sic_a = strat_ic(score, tau_te, np.abs(rW_te))
                    mi = g3.mi_lb_3class(yte, p, KCL)
                    hy = g3.entropy_nats(yte)
                    auc = g3.macro_auc_ovr(yte, p, KCL)
                    bfrac = [float((yte == b).mean()) for b in range(K_BINS)]
                    row = [pv, ch, W, k, int(vtr.sum()), int(vte.sum()),
                           g3._f(float((ytr == 4).mean())),
                           g3._f(bfrac[4]),
                           *[g3._f(b) for b in bfrac],
                           g3._f(ic, 5), g3._f(sic, 5), g3._f(sic_a, 5),
                           g3._f(mi, 5), f"{hy:.5f}", g3._f(auc),
                           g3._f(nulls[0], 5), g3._f(nulls[1], 5),
                           g3._f(nulls[2], 5), g3._f(nulls[3], 5),
                           g3._f(pos_mi, 5)]
                    with open(stat_tsv, "a") as fh:
                        fh.write("\t".join(map(str, row)) + "\n")
                    print(f"    [{pv} W{W} {ch} f{k}] ic={ic:+.5f} "
                          f"strat={sic:+.5f} strat_abs={sic_a:+.5f} "
                          f"mi={mi:+.5f} auc={auc:.4f} "
                          f"({time.time()-t1:.0f}s)", flush=True)
                    if pv == "v3" and W == 60:
                        p_all = g3.proba_full(clf, X[te], KCL)
                        th = np.clip(np.round(p_all @ mids), 1, W)
                        tau_hat_cache[(ch, k)] = th.astype(np.int32)

    # TAU econ arm (v3, W=60) — needs the cached tau_hat streams
    if "v3" in pvs and 60 in ws:
        print("\n[econ] TAU arm (v3, W=60)", flush=True)
        W = 60
        tp, tm = taus[W]
        for h in entry_hs:
            rh = g3.forward_return(close, h)
            for k in folds:
                if ("tau_plus", k) not in tau_hat_cache:
                    continue
                tr, te = g3.fold_rows(k)
                pred = fit_entry_model(feats, close, tr, te, h,
                                       args.max_iter)
                nv = int(np.minimum(
                    np.isfinite(rh[te]),
                    (tp[te] > 0) & (tm[te] > 0)).sum())
                pred_s = pred[:nv]
                thp = tau_hat_cache[("tau_plus", k)][:nv]
                thm = tau_hat_cache[("tau_minus", k)][:nv]
                hold = np.where(pred_s > 0, thp, thm).astype(np.int32)
                n_rt, mh, gr, co, net, rtn, tim = e2_exit_timed(
                    pred_s, hold, r1[te][:nv])
                with open(econ_tsv, "a") as fh:
                    fh.write("\t".join(map(str, [
                        "v3", h, ENTRY_C, "TAU", k, n_rt, g3._f(mh, 1),
                        g3._f(gr, 1), g3._f(co, 1), g3._f(net, 1),
                        g3._f(rtn, 2), g3._f(tim, 4)])) + "\n")
                print(f"    [h{h} f{k} TAU   ] n_rt={n_rt} hold={mh:.1f} "
                      f"net={net:+.0f}bps rt={rtn:+.2f} tim={tim:.3f}",
                      flush=True)
    print(f"\n[done] full total {(time.time()-t0)/60:.1f} min", flush=True)


if __name__ == "__main__":
    sys.exit(main())
