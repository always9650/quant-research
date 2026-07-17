"""BTC 1MIN x HGB time-to-extremum REGRESSION probe — gbdt series round 6.

Pre-registered design: autoresearch/btcusdt_1min_gbdt_tte_reg/design.md
(FROZEN 2026-07-17 — label definitions, c-filter, loss arms, gates, fold
geometry, hyperparams and E2 exit semantics must NOT change here without
re-registration).

Round-6 changes vs round 5 (gbdt_tte, NoGo K2 / L-TT01):
  * label form: 5-bin ordinal classification -> regression on y = tau/W
    in (0, 1], HistGradientBoostingRegressor, loss in {squared_error,
    absolute_error} (both arms ARE the hypothesis: squared = L-TT01
    replication control, absolute = the only dispersion-unlock mechanism)
  * channel structure: dual side-matched (tau_plus / tau_minus, two
    independent regressions) vs NEW single direction-agnostic channel
    tau_u = earliest argmax_k |C[t+k] - C[t]| (dominant-extremum clock)
  * c-filter: tau labels defined/trained ONLY on bars with
    |ln(C[t+W]/C[t])| > c = 10 bps (same threshold arithmetic as the 3C
    entry label; amplitude-event conditioning, NOT direction conditioning)
  * W in {30, 60} (W240 cut); GT-D decision-dispersion is a formal gate
    (span ratio p5-p95(yhat)/p5-p95(y) >= 0.4)

Everything else (fold geometry, frozen HGB params, E2 signal-isolated exit
engine, entry flow 3C v3 c=10 h in {30,60}) is imported/reused from
gbdt_3class_probe / gbdt_tte_probe — those tools are NOT modified.

Stages:
  --stage smoke  zero-data sanity: hand-built label checks, RW marginal
                 geometry (arcsine reference + tau_u shape), E2 hand-cal
                 assert, posctrl_reg power self-check. No repo data needed.
  --stage g0     co-sourcing table (filtered + raw populations, incl. the
                 tau_diff rejection-evidence rows) + entry refits + G0 arms
                 FIXED / MARG_dual / MARG_single / ORACLE_dual /
                 ORACLE_single per (h, W). Verdict per (structure, W) on the
                 aligned pairing h == W. All-fail -> campaign K0.
  --stage full   stat grid (pv x W x label x loss x folds) + label-roll
                 nulls (label and c-filter mask rolled JOINTLY) + posctrl_reg
                 (4 pre-registered combos, dual readout) + quantile IQR
                 diagnostic + E2 TAU arms.

Outputs under autoresearch/btcusdt_1min_gbdt_tte_reg/:
  results_stat.tsv, results_econ.tsv, cosource.tsv, results_qdiag.tsv

Usage:
    uv run python tools/feature_diagnostics/gbdt_tte_reg_probe.py --stage smoke
    uv run python tools/feature_diagnostics/gbdt_tte_reg_probe.py --stage g0
    uv run python tools/feature_diagnostics/gbdt_tte_reg_probe.py --stage full
    # data smoke: --stage full --folds 0 --max-iter 40 --skip-null \
    #             --pvs v3 --ws 60 --losses sq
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
from scipy.stats import rankdata, spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gbdt_3class_probe as g3  # frozen: load_dev, fold_rows, HGB_KW, ...
import gbdt_tte_probe as t5     # frozen: tau_extremum, strat_ic, e2 engine

OUT_DIR = os.path.join("autoresearch", "btcusdt_1min_gbdt_tte_reg")

WINDOWS = [30, 60]
LABELS = ["tau_plus", "tau_minus", "tau_u"]
LOSSES = {"sq": "squared_error", "abs": "absolute_error"}
ENTRY_HS = [30, 60]
ENTRY_C = 10
C_THR = ENTRY_C * 1e-4          # same arithmetic as g3.label_3class
GTD_MIN = 0.4                   # frozen GT-D span-ratio threshold
POSCTRL_MIN_IC = 0.5            # posctrl dual readout (design section 3)
POSCTRL_MIN_SPAN = 0.5
# descriptive 5-bin strata (round-5 cutpoints; W30 = W60 edges halved)
BIN_EDGES = {30: [1, 6, 18, 29], 60: [2, 12, 36, 58]}
# posctrl combos frozen in design section 3: (pv, W, loss_key)
POSCTRL_COMBOS = [("v3", 60, "sq"), ("v3", 60, "abs"),
                  ("v3", 30, "sq"), ("v5", 60, "sq")]

REG_KW = {k: v for k, v in g3.HGB_KW.items()}          # frozen hyperparams
FAST_REG_KW = {k: v for k, v in g3.FAST_KW.items()}    # null refits

STAT_COLUMNS = ["pv", "label", "W", "loss", "fold", "n_train", "n_test",
                "cover_tr", "cover_te",
                "rank_ic", "strat_ic", "strat_ic_abs",
                "span_ratio", "std_ratio",
                "y_p5", "y_p95", "yhat_p5", "yhat_p95",
                "mean_pred", "med_pred",
                "bhat0", "bhat1", "bhat2", "bhat3", "bhat4",
                "ic_null_p95", "strat_null_p95", "strat_abs_null_p95",
                "posctrl_ic", "posctrl_span"]
ECON_COLUMNS = ["pv", "entry_h", "W", "c", "arm", "fold", "aligned",
                "n_rt", "mean_hold", "e2_gross_bps", "e2_cost_bps",
                "e2_net_bps", "e2_rt_net", "e2_tim", "entry_prec"]
COSOURCE_COLUMNS = ["W", "label", "pop", "fold", "corr_absr", "corr_r",
                    "corr_rv", "corr_pair", "cover", "median_tau_tr",
                    "y_p5", "y_p95"]
QDIAG_COLUMNS = ["pv", "W", "label", "fold", "iqr_marg", "iqrp_p5",
                 "iqrp_p50", "iqrp_p95", "frac_lt_half"]


# ---------------------------------------------------------------- tau labels
def tau_dominant(close: np.ndarray, W: int, chunk: int = 200_000
                 ) -> np.ndarray:
    """tau_u in 1..W: earliest argmax_{1<=k<=W} |C[t+k] - C[t]| (the
    direction-agnostic dominant-extremum clock, design section 1); trailing
    rows without a full window -> 0 (invalid, mask with tau > 0)."""
    n = len(close)
    sw = sliding_window_view(close, W)          # row i = close[i .. i+W-1]
    tu = np.zeros(n, dtype=np.int32)
    for s in range(0, n - W, chunk):
        e = min(s + chunk, n - W)
        dev = np.abs(sw[1 + s: 1 + e] - close[s:e, None])
        tu[s:e] = np.argmax(dev, axis=1).astype(np.int32) + 1
    return tu


def all_labels(close: np.ndarray, W: int):
    """(tau_plus, tau_minus, tau_u) in bars; 0 = invalid tail."""
    tp, tm = t5.tau_extremum(close, W)
    tu = tau_dominant(close, W)
    return {"tau_plus": tp, "tau_minus": tm, "tau_u": tu}


def c_filter(rW: np.ndarray) -> np.ndarray:
    """Amplitude-event filter |ln(C[t+W]/C[t])| > c (== 3C label y != 0);
    NaN tail compares False and is dropped anyway."""
    with np.errstate(invalid="ignore"):
        return np.abs(rW) > C_THR


def span(x: np.ndarray) -> float:
    return float(np.percentile(x, 95) - np.percentile(x, 5))


# ---------------------------------------------------------------- null/posctrl
def null_bands_reg(Xtr_v, ytr_cont, filt_tr, Xte_f, y_te, rW_te,
                   loss_full, rng, tag=""):
    """Label-roll null x NULL_OFFSETS on the continuous normalized tau.
    The label and the c-filter mask are rolled JOINTLY by the same offset
    (design section 3) so the label<->mask correspondence survives; the
    test-side evaluation population stays the real filtered one.
    Returns p95 of |rank_ic|, |strat_ic| (signed r_W), |strat_ic_abs|."""
    if len(Xtr_v) > g3.NULL_CAP:
        s = rng.choice(len(Xtr_v), size=g3.NULL_CAP, replace=False)
        s.sort()
        Xs, ys, fs = Xtr_v[s], ytr_cont[s], filt_tr[s]
    else:
        Xs, ys, fs = Xtr_v, ytr_cont, filt_tr
    n = len(ys)
    ics, sics, sabs = [], [], []
    for j in range(g3.NULL_OFFSETS):
        off = (j + 1) * n // (g3.NULL_OFFSETS + 1)
        yroll = np.roll(ys, off)
        froll = np.roll(fs, off)
        if froll.sum() < 1000:
            continue
        kw = dict(FAST_REG_KW)
        reg = HistGradientBoostingRegressor(loss=loss_full, random_state=j,
                                            **kw)
        reg.fit(Xs[froll], yroll[froll])
        sc = reg.predict(Xte_f)
        if np.std(sc) > 0:
            ics.append(abs(float(spearmanr(sc, y_te)[0])))
            si = t5.strat_ic(sc, y_te, rW_te)
            if np.isfinite(si):
                sics.append(abs(si))
            sa = t5.strat_ic(sc, y_te, np.abs(rW_te))
            if np.isfinite(sa):
                sabs.append(abs(sa))
    def p95(v):
        return float(np.percentile(v, 95)) if v else float("nan")
    ic95, si95, sa95 = p95(ics), p95(sics), p95(sabs)
    print(f"    null[{tag}] n={len(ics)} ic_p95={ic95:.5f} "
          f"strat_p95={si95:.5f} strat_abs_p95={sa95:.5f}", flush=True)
    return ic95, si95, sa95


def posctrl_reg(ytr: np.ndarray, yte: np.ndarray, rng, loss_full: str,
                max_iter: int, tag=""):
    """Regression positive control (design section 3, dual readout):
    strict random-feature matrix (19 noise cols) + one leaked column
    z-scored rank(y) + 1.0*eps. Full-spec model must recover
    (i) rank IC >= 0.5 (probe powered) and (ii) prediction span ratio
    >= 0.5 (the GT-D dispersion readout CAN open when signal exists —
    round 5 lacked this power check)."""
    def zrank(y):
        r = rankdata(y)
        return (r - r.mean()) / (r.std() + 1e-12)
    ntr, nte = len(ytr), len(yte)
    Xtr = np.column_stack([
        rng.standard_normal((ntr, 19)),
        zrank(ytr) + rng.standard_normal(ntr)]).astype(np.float32)
    Xte = np.column_stack([
        rng.standard_normal((nte, 19)),
        zrank(yte) + rng.standard_normal(nte)]).astype(np.float32)
    kw = dict(REG_KW)
    kw["max_iter"] = max_iter
    reg = HistGradientBoostingRegressor(loss=loss_full, **kw)
    reg.fit(Xtr, ytr)
    pred = reg.predict(Xte)
    ic = float(spearmanr(pred, yte)[0])
    sp = span(pred) / span(yte) if span(yte) > 0 else float("nan")
    ok = ic >= POSCTRL_MIN_IC and sp >= POSCTRL_MIN_SPAN
    print(f"    posctrl_reg[{tag}] ic={ic:+.4f} (>= {POSCTRL_MIN_IC}) "
          f"span={sp:.3f} (>= {POSCTRL_MIN_SPAN}) "
          f"{'OK' if ok else '** POWER FAIL — GT-D reading frozen-pending **'}",
          flush=True)
    return ic, sp


# ---------------------------------------------------------------- stages
def stage_smoke():
    """Zero-data sanity battery (design section 9). Asserts, then prints
    RW marginal geometry for the labels (arcsine reference for tau_plus,
    new tau_u shape) and a posctrl_reg power self-check."""
    print("[smoke 1] hand-built label checks", flush=True)
    close = np.array([100.0, 101.0, 99.0, 102.0, 98.0, 100.5])
    labs = all_labels(close, 3)
    # t=0 window [101,99,102]: max@3, min@2, |dev| (1,1,2) -> tau_u=3
    assert labs["tau_plus"][0] == 3 and labs["tau_minus"][0] == 2 \
        and labs["tau_u"][0] == 3, labs
    # t=1 window [99,102,98] vs 101: max@2, min@3, |dev| (2,1,3) -> tau_u=3
    assert labs["tau_plus"][1] == 2 and labs["tau_minus"][1] == 3 \
        and labs["tau_u"][1] == 3, labs
    # t=2 window [102,98,100.5] vs 99: max@1, min@2, |dev| (3,1,1.5) -> 1
    assert labs["tau_plus"][2] == 1 and labs["tau_minus"][2] == 2 \
        and labs["tau_u"][2] == 1, labs
    # tail rows have no full window
    assert labs["tau_u"][3] == 0 and labs["tau_u"][5] == 0
    # earliest-tie convention: flat-top window
    close2 = np.array([100.0, 101.0, 101.0, 101.0, 100.0])
    l2 = all_labels(close2, 3)
    assert l2["tau_plus"][0] == 1 and l2["tau_u"][0] == 1, l2
    # normalization lands in (0, 1]
    v = labs["tau_u"][:3] / 3.0
    assert np.all((v > 0) & (v <= 1))
    print("    labels OK (dual + tau_u + ties + tail + normalization)")

    print("[smoke 2] c-filter arithmetic == 3C label y != 0", flush=True)
    r = np.array([0.0009, 0.0011, -0.0011, -0.0009, np.nan])
    y3 = g3.label_3class(np.nan_to_num(r), ENTRY_C)
    assert np.array_equal(c_filter(r)[:4], (y3 != 0)[:4]) \
        and not c_filter(r)[4]
    print("    filter OK (10bps threshold, NaN tail dropped)")

    print("[smoke 3] E2 hand calculation", flush=True)
    pred = np.array([1, 0, 0, -1, 0, 0])
    hold = np.full(6, 2, dtype=np.int32)
    r1 = np.array([0.001, 0.002, -0.001, -0.003, 0.001, 0.0])
    n_rt, mh, gross, cost, net, rtn, tim = t5.e2_exit_timed(pred, hold, r1)
    # long over bars 0-1: +0.003; exit bar 2 flat; short over bars 3-4:
    # +0.002 -> gross 50 bps; 4 switches x 5 bps = 20 bps cost; n_rt=2
    # is below the frozen MIN_RT=50 guard, so net/rt_net -> NaN (expected)
    assert n_rt == 2 and abs(gross - 50.0) < 1e-9 \
        and abs(cost - 20.0) < 1e-9 and abs(mh - 2.0) < 1e-9 \
        and not np.isfinite(rtn), (n_rt, gross, cost, mh, rtn)
    print(f"    E2 OK (gross {gross:.0f} cost {cost:.0f}; MIN_RT guard "
          f"nulls rt_net at n_rt={n_rt})")

    print("[smoke 4] RW marginal geometry (n=200k, W=60)", flush=True)
    rng = np.random.default_rng(g3.SEED)
    rw_close = 100.0 * np.exp(np.cumsum(rng.standard_normal(200_000)) * 6e-4)
    labs = all_labels(rw_close, 60)
    rW = g3.forward_return(rw_close, 60)
    filt = c_filter(rW)
    arcsine_ref = [0.112, 0.185, 0.268, 0.324, 0.111]  # round-5 RW bins
    for name in LABELS:
        tau = labs[name]
        vraw = tau > 0
        vfil = vraw & filt
        for pop, m in (("raw", vraw), ("filt", vfil)):
            t = tau[m]
            frac = [float(np.mean((np.searchsorted(BIN_EDGES[60], t,
                                                   side="left")) == b))
                    for b in range(5)]
            print(f"    {name:9s} {pop:4s} bins="
                  + "/".join(f"{f:.3f}" for f in frac)
                  + f" p5-p95={np.percentile(t, 5):.0f}-"
                  f"{np.percentile(t, 95):.0f} med={np.median(t):.0f} "
                  f"cover={m.mean() / vraw.mean():.3f}")
    print(f"    arcsine ref (tau_plus raw): "
          + "/".join(f"{f:.3f}" for f in arcsine_ref))

    print("[smoke 5] posctrl_reg power self-check (synthetic)", flush=True)
    ysyn = labs["tau_plus"]
    m = ysyn > 0
    ytr, yte = ysyn[m][:100_000] / 60.0, ysyn[m][100_000:150_000] / 60.0
    ic, sp = posctrl_reg(ytr, yte, np.random.default_rng(g3.SEED),
                         "squared_error", 200, "smoke")
    assert ic >= POSCTRL_MIN_IC and sp >= POSCTRL_MIN_SPAN, (ic, sp)
    print("\n[smoke] ALL PASS", flush=True)


def write_row(path, vals):
    with open(path, "a") as fh:
        fh.write("\t".join(map(str, vals)) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["smoke", "g0", "full"])
    ap.add_argument("--out-dir", default=OUT_DIR)
    ap.add_argument("--pvs", default="v3,v5",
                    help="stat-grid feature sets (econ face is v3-only)")
    ap.add_argument("--ws", default=",".join(map(str, WINDOWS)))
    ap.add_argument("--losses", default="sq,abs")
    ap.add_argument("--folds", default=",".join(map(str, g3.FOLDS)))
    ap.add_argument("--entry-hs", default=",".join(map(str, ENTRY_HS)))
    ap.add_argument("--max-iter", type=int, default=g3.HGB_KW["max_iter"],
                    help="override for smoke tests ONLY (frozen spec = 400)")
    ap.add_argument("--skip-null", action="store_true",
                    help="skip null/posctrl phase (smoke tests only)")
    ap.add_argument("--skip-qdiag", action="store_true")
    args = ap.parse_args()

    if args.stage == "smoke":
        stage_smoke()
        return

    pvs = args.pvs.split(",")
    ws = [int(x) for x in args.ws.split(",")]
    loss_keys = args.losses.split(",")
    folds = [int(x) for x in args.folds.split(",")]
    entry_hs = [int(x) for x in args.entry_hs.split(",")]
    if args.max_iter != g3.HGB_KW["max_iter"]:
        print(f"[WARN] max_iter={args.max_iter} != frozen 400 — smoke only",
              flush=True)
    os.makedirs(args.out_dir, exist_ok=True)
    stat_tsv = os.path.join(args.out_dir, "results_stat.tsv")
    econ_tsv = os.path.join(args.out_dir, "results_econ.tsv")
    cos_tsv = os.path.join(args.out_dir, "cosource.tsv")
    qdg_tsv = os.path.join(args.out_dir, "results_qdiag.tsv")
    for path, cols in ((stat_tsv, STAT_COLUMNS), (econ_tsv, ECON_COLUMNS),
                       (cos_tsv, COSOURCE_COLUMNS), (qdg_tsv, QDIAG_COLUMNS)):
        if not os.path.exists(path):
            with open(path, "w") as fh:
                fh.write("\t".join(cols) + "\n")

    t0 = time.time()
    feat_names, close, feats = g3.load_dev("v3")
    print(f"[load] v3 dev feats {feats.shape} ({time.time()-t0:.0f}s)",
          flush=True)
    r1 = g3.forward_return(close, 1)
    labs = {W: all_labels(close, W) for W in ws}
    rWs = {W: g3.forward_return(close, W) for W in ws}
    filts = {W: c_filter(rWs[W]) for W in ws}

    # ---------------- stage g0 ---------------------------------------------
    if args.stage == "g0":
        print("\n[g0] co-sourcing baselines (zero-fit, filt + raw pops)",
              flush=True)
        for W in ws:
            rW, filt = rWs[W], filts[W]
            rv = t5.trailing_rv(r1, W)
            pair_of = {"tau_plus": "tau_minus", "tau_minus": "tau_plus",
                       "tau_u": "tau_plus"}
            for name in LABELS:
                tau = labs[W][name]
                other = labs[W][pair_of[name]]
                for k in folds:
                    tr, te = g3.fold_rows(k)
                    vraw = (tau[te] > 0) & np.isfinite(rW[te]) \
                        & np.isfinite(rv[te])
                    for pop in ("raw", "filt"):
                        m = vraw & filt[te] if pop == "filt" else vraw
                        t_te, r_te = tau[te][m], rW[te][m]
                        c_absr = float(spearmanr(t_te, np.abs(r_te))[0])
                        c_r = float(spearmanr(t_te, r_te)[0])
                        c_rv = float(spearmanr(t_te, rv[te][m])[0])
                        c_pm = float(spearmanr(t_te, other[te][m])[0])
                        mtr = (tau[tr] > 0) & (filt[tr] if pop == "filt"
                                               else np.ones_like(filt[tr]))
                        med_tr = float(np.median(tau[tr][mtr]))
                        cov = float(m.sum() / max(vraw.sum(), 1))
                        write_row(cos_tsv, [
                            W, name, pop, k, g3._f(c_absr), g3._f(c_r),
                            g3._f(c_rv), g3._f(c_pm), g3._f(cov),
                            f"{med_tr:.1f}",
                            g3._f(np.percentile(t_te, 5) / W),
                            g3._f(np.percentile(t_te, 95) / W)])
                        print(f"    [cos W{W} {name} {pop} f{k}] "
                              f"|r|={c_absr:+.4f} r={c_r:+.4f} "
                              f"rv={c_rv:+.4f} pair={c_pm:+.4f} "
                              f"cover={cov:.3f} med={med_tr:.0f}",
                              flush=True)
                    # tau_diff rejection-evidence row (raw pop), once per
                    # (W, fold): corr((tau+ - tau-)/W, signed r_W)
                    if name == "tau_u":
                        tp = labs[W]["tau_plus"][te][vraw]
                        tm = labs[W]["tau_minus"][te][vraw]
                        dif = (tp - tm) / W
                        c_dr = float(spearmanr(dif, rW[te][vraw])[0])
                        write_row(cos_tsv, [
                            W, "tau_diff", "raw", k, "nan", g3._f(c_dr),
                            "nan", "nan", "nan", "nan", "nan", "nan"])
                        print(f"    [cos W{W} tau_diff raw f{k}] "
                              f"r={c_dr:+.4f}  (rejection evidence, "
                              f"predict |corr|~0.8+)", flush=True)

        print("\n[g0] entry refits + FIXED/MARG/ORACLE arms", flush=True)
        for h in entry_hs:
            rh = g3.forward_return(close, h)
            for k in folds:
                tr, te = g3.fold_rows(k)
                t1 = time.time()
                pred = t5.fit_entry_model(feats, close, tr, te, h,
                                          args.max_iter)
                for W in ws:
                    L, filt = labs[W], filts[W]
                    tp, tm, tu = L["tau_plus"], L["tau_minus"], L["tau_u"]
                    nv = int((np.isfinite(rh[te]) & (tp[te] > 0)
                              & (tm[te] > 0) & (tu[te] > 0)).sum())
                    pred_s = pred[:nv]
                    r1_s = r1[te][:nv]
                    y3 = g3.label_3class(np.nan_to_num(rh[te][:nv]), ENTRY_C)
                    nz = pred_s != 0
                    prec = float((y3[nz] != 0).mean()) if nz.any() \
                        else float("nan")
                    def medf(tau):
                        m = (tau[tr] > 0) & filt[tr]
                        return float(np.median(tau[tr][m]))
                    med_p, med_m, med_u = medf(tp), medf(tm), medf(tu)
                    sp_ = lambda a, b: np.where(pred_s > 0, a, b)
                    arms = {
                        "FIXED": np.full(nv, h, dtype=np.int32),
                        "MARG_dual": sp_(med_p, med_m).astype(np.int32),
                        "MARG_single": np.full(nv, int(round(med_u)),
                                               dtype=np.int32),
                        "ORACLE_dual": sp_(tp[te][:nv], tm[te][:nv]
                                           ).astype(np.int32),
                        "ORACLE_single": tu[te][:nv].astype(np.int32),
                    }
                    for arm, hold in arms.items():
                        n_rt, mh, gr, co, net, rtn, tim = t5.e2_exit_timed(
                            pred_s, hold, r1_s)
                        write_row(econ_tsv, [
                            "v3", h, W, ENTRY_C, arm, k, int(h == W),
                            n_rt, g3._f(mh, 1), g3._f(gr, 1), g3._f(co, 1),
                            g3._f(net, 1), g3._f(rtn, 2), g3._f(tim, 4),
                            g3._f(prec, 4)])
                        print(f"    [h{h} W{W} f{k} {arm:13s}] n_rt={n_rt} "
                              f"hold={mh:.1f} net={net:+.0f} rt={rtn:+.2f}",
                              flush=True)
                print(f"    [h{h} f{k}] entry fit + arms "
                      f"({time.time()-t1:.0f}s, prec={prec:.3f})",
                      flush=True)

        # G0 verdict per (structure, W) on the aligned pairing h == W
        df = pd.read_csv(econ_tsv, sep="\t")
        print("\n[g0 verdict] (rt_net based, aligned h == W)")
        any_pass = False
        for W in ws:
            if W not in entry_hs:
                continue
            sub = df[(df.entry_h == W) & (df.W == W)]
            fix = sub[sub.arm == "FIXED"].sort_values("fold")[
                "e2_rt_net"].to_numpy(dtype=float)
            for struct in ("dual", "single"):
                orc = sub[sub.arm == f"ORACLE_{struct}"].sort_values(
                    "fold")["e2_rt_net"].to_numpy(dtype=float)
                g0a = bool(np.isfinite(orc).all() and np.median(orc) > 0)
                d = orc - fix
                g0b = bool(np.isfinite(d).all()
                           and np.percentile(d, 25) > 0)
                any_pass |= (g0a and g0b)
                print(f"    W{W} {struct:6s}: ORACLE rt med="
                      f"{np.median(orc):+.2f} G0a={'PASS' if g0a else 'fail'}"
                      f"  (ORC-FIX) Q1={np.percentile(d, 25):+.2f} "
                      f"G0b={'PASS' if g0b else 'fail'}")
        print(f"    => G0 {'PASS — proceed to --stage full' if any_pass else 'FAIL all 4 groups — campaign K0 at zero tau-training cost'}")
        print(f"\n[done] g0 total {(time.time()-t0)/60:.1f} min", flush=True)
        return

    # ---------------- stage full -------------------------------------------
    tau_hat_cache = {}   # (label, W, loss_key, fold) -> exit bars, test rows
    for pv in pvs:
        if pv == "v3":
            cl, X = close, feats
            pv_ws = ws
            pv_labs, pv_rWs, pv_filts = labs, rWs, filts
        else:
            _, cl, X = g3.load_dev(pv)
            pv_ws = [60] if 60 in ws else []
            print(f"[load] {pv} dev feats {X.shape}", flush=True)
            pv_labs = {W: all_labels(cl, W) for W in pv_ws}
            pv_rWs = {W: g3.forward_return(cl, W) for W in pv_ws}
            pv_filts = {W: c_filter(pv_rWs[W]) for W in pv_ws}
        head = g3.PV_CFG[pv]["head_drop"]
        for W in pv_ws:
            rW, filt = pv_rWs[W], pv_filts[W]
            for name in LABELS:
                tau = pv_labs[W][name]
                for lk in loss_keys:
                    loss_full = LOSSES[lk]
                    nulls = (float("nan"),) * 3
                    pos_ic = pos_sp = float("nan")
                    if not args.skip_null and 0 in folds:
                        tr0, te0 = g3.fold_rows(0, head)
                        v_tr = tau[tr0] > 0
                        v_te = (tau[te0] > 0) & filt[te0]
                        rng = np.random.default_rng(
                            g3.SEED + W * 100 + LABELS.index(name) * 10
                            + loss_keys.index(lk))
                        nulls = null_bands_reg(
                            X[tr0][v_tr], tau[tr0][v_tr] / W,
                            filt[tr0][v_tr], X[te0][v_te],
                            tau[te0][v_te] / W, rW[te0][v_te],
                            loss_full, rng, f"{pv} W{W} {name} {lk}")
                        if (pv, W, lk) in POSCTRL_COMBOS \
                                and name == "tau_plus":
                            vf_tr = v_tr & filt[tr0]
                            pos_ic, pos_sp = posctrl_reg(
                                tau[tr0][vf_tr] / W, tau[te0][v_te] / W,
                                np.random.default_rng(g3.SEED + W),
                                loss_full, args.max_iter,
                                f"{pv} W{W} {lk}")
                    for k in folds:
                        tr, te = g3.fold_rows(k, head)
                        vtr = (tau[tr] > 0) & filt[tr]
                        vte = (tau[te] > 0) & filt[te]
                        cov_tr = float(vtr.sum() / max((tau[tr] > 0).sum(),
                                                       1))
                        cov_te = float(vte.sum() / max((tau[te] > 0).sum(),
                                                       1))
                        ytr = tau[tr][vtr] / W
                        y_te = tau[te][vte] / W
                        rW_te = rW[te][vte]
                        t1 = time.time()
                        kw = dict(REG_KW)
                        kw["max_iter"] = args.max_iter
                        reg = HistGradientBoostingRegressor(loss=loss_full,
                                                            **kw)
                        reg.fit(X[tr][vtr], ytr)
                        yhat = reg.predict(X[te][vte])
                        ic = float(spearmanr(yhat, y_te)[0])
                        sic = t5.strat_ic(yhat, y_te, rW_te)
                        sica = t5.strat_ic(yhat, y_te, np.abs(rW_te))
                        sp_r = span(yhat) / span(y_te) if span(y_te) > 0 \
                            else float("nan")
                        sd_r = float(np.std(yhat) / np.std(y_te)) \
                            if np.std(y_te) > 0 else float("nan")
                        th = np.clip(np.round(yhat * W), 1, W)
                        bh = [float((np.searchsorted(BIN_EDGES[W], th,
                                                     side="left") == b
                                     ).mean()) for b in range(5)]
                        write_row(stat_tsv, [
                            pv, name, W, lk, k, int(vtr.sum()),
                            int(vte.sum()), g3._f(cov_tr), g3._f(cov_te),
                            g3._f(ic, 5), g3._f(sic, 5), g3._f(sica, 5),
                            g3._f(sp_r, 4), g3._f(sd_r, 4),
                            g3._f(np.percentile(y_te, 5)),
                            g3._f(np.percentile(y_te, 95)),
                            g3._f(np.percentile(yhat, 5)),
                            g3._f(np.percentile(yhat, 95)),
                            g3._f(float(np.mean(yhat))),
                            g3._f(float(np.median(yhat))),
                            *[g3._f(b) for b in bh],
                            g3._f(nulls[0], 5), g3._f(nulls[1], 5),
                            g3._f(nulls[2], 5),
                            g3._f(pos_ic, 4), g3._f(pos_sp, 4)])
                        print(f"    [{pv} W{W} {name} {lk} f{k}] "
                              f"ic={ic:+.5f} strat={sic:+.5f} "
                              f"strat_abs={sica:+.5f} span={sp_r:.3f} "
                              f"({time.time()-t1:.0f}s)", flush=True)
                        if pv == "v3":
                            yh_all = reg.predict(X[te])
                            th_all = np.clip(np.round(yh_all * W), 1, W)
                            tau_hat_cache[(name, W, lk, k)] = \
                                th_all.astype(np.int32)

    # quantile IQR diagnostic (design section 2: (v3, W60, tau_plus, f0))
    if not args.skip_qdiag and "v3" in pvs and 60 in ws and 0 in folds:
        print("\n[qdiag] quantile IQR (v3, W60, tau_plus, fold 0)",
              flush=True)
        W = 60
        tau, filt = labs[W]["tau_plus"], filts[W]
        tr, te = g3.fold_rows(0)
        vtr = (tau[tr] > 0) & filt[tr]
        vte = (tau[te] > 0) & filt[te]
        preds = {}
        for q in (0.25, 0.75):
            kw = dict(REG_KW)
            kw["max_iter"] = args.max_iter
            reg = HistGradientBoostingRegressor(loss="quantile", quantile=q,
                                                **kw)
            reg.fit(feats[tr][vtr], tau[tr][vtr] / W)
            preds[q] = reg.predict(feats[te][vte])
        iqr_p = np.maximum(preds[0.75] - preds[0.25], 0.0)
        y_te = tau[te][vte] / W
        iqr_m = float(np.percentile(y_te, 75) - np.percentile(y_te, 25))
        frac = float((iqr_p < 0.5 * iqr_m).mean())
        write_row(qdg_tsv, ["v3", W, "tau_plus", 0, g3._f(iqr_m),
                            g3._f(np.percentile(iqr_p, 5)),
                            g3._f(np.percentile(iqr_p, 50)),
                            g3._f(np.percentile(iqr_p, 95)), g3._f(frac)])
        print(f"    marg IQR={iqr_m:.4f} pred IQR p5/p50/p95="
              f"{np.percentile(iqr_p, 5):.4f}/"
              f"{np.percentile(iqr_p, 50):.4f}/"
              f"{np.percentile(iqr_p, 95):.4f} frac<{0.5}marg={frac:.3f}",
              flush=True)

    # TAU econ arms (v3) — needs the cached tau_hat streams
    if "v3" in pvs:
        print("\n[econ] TAU arms (v3)", flush=True)
        for h in entry_hs:
            rh = g3.forward_return(close, h)
            for k in folds:
                if not any((nm, W_, lk, k) in tau_hat_cache
                           for nm in LABELS for W_ in ws
                           for lk in loss_keys):
                    continue
                tr, te = g3.fold_rows(k)
                pred = t5.fit_entry_model(feats, close, tr, te, h,
                                          args.max_iter)
                for W in ws:
                    L = labs[W]
                    tp, tm, tu = L["tau_plus"], L["tau_minus"], L["tau_u"]
                    nv = int((np.isfinite(rh[te]) & (tp[te] > 0)
                              & (tm[te] > 0) & (tu[te] > 0)).sum())
                    pred_s = pred[:nv]
                    r1_s = r1[te][:nv]
                    y3 = g3.label_3class(np.nan_to_num(rh[te][:nv]),
                                         ENTRY_C)
                    nz = pred_s != 0
                    prec = float((y3[nz] != 0).mean()) if nz.any() \
                        else float("nan")
                    for lk in loss_keys:
                        if ("tau_plus", W, lk, k) not in tau_hat_cache:
                            continue
                        thp = tau_hat_cache[("tau_plus", W, lk, k)][:nv]
                        thm = tau_hat_cache[("tau_minus", W, lk, k)][:nv]
                        thu = tau_hat_cache[("tau_u", W, lk, k)][:nv]
                        arms = {
                            f"TAU_dual_{lk}": np.where(pred_s > 0, thp,
                                                       thm),
                            f"TAU_single_{lk}": thu,
                        }
                        for arm, hold in arms.items():
                            n_rt, mh, gr, co, net, rtn, tim = \
                                t5.e2_exit_timed(pred_s,
                                                 hold.astype(np.int32),
                                                 r1_s)
                            write_row(econ_tsv, [
                                "v3", h, W, ENTRY_C, arm, k, int(h == W),
                                n_rt, g3._f(mh, 1), g3._f(gr, 1),
                                g3._f(co, 1), g3._f(net, 1), g3._f(rtn, 2),
                                g3._f(tim, 4), g3._f(prec, 4)])
                            print(f"    [h{h} W{W} f{k} {arm:14s}] "
                                  f"n_rt={n_rt} hold={mh:.1f} "
                                  f"net={net:+.0f} rt={rtn:+.2f}",
                                  flush=True)
    print(f"\n[done] full total {(time.time()-t0)/60:.1f} min", flush=True)


if __name__ == "__main__":
    sys.exit(main())
