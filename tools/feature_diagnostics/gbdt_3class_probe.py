"""BTC 1MIN x HGB walk-forward 3-class cost-aware label + oversampling probe.

Pre-registered design: autoresearch/btcusdt_1min_gbdt_3class/design.md (frozen
before first run — gates, fold geometry, hyperparams and metric definitions
must NOT be changed here without re-registration).

Grid: arm{W0,W1,W2} x horizon{1,5,30,60,240} x threshold{5,7,10}bps x
fold{0..3} rolling walk-forward on the dev segment of
``Datas/BTCUSDT_1min_v3.npy``. Frozen test (rows >= DEV_END) is never read.

Label: y in {-1,0,+1}; +1 if r_h > +c, -1 if r_h < -c, else 0 (ties -> 0).
Arms:  W0 natural / W1 balanced sample_weight / W2 random oversampling
       (train-only; test always natural distribution).

Per cell:
  * score = P(+1) - P(-1) on prior-corrected probabilities -> Spearman rank IC
    vs r_h (bridge metric vs prior-round regressor rank_ic, same folds).
  * MI_LB (3-class, Barber-Agakov H(y)-CE) raw AND prior-corrected.
  * macro-AUC (ovr, raw probs) + per-class precision/recall (argmax raw).
  * economics: G3 argmax trades (fixed-h exit, 10bps RT, n_trades>=50 guard),
    top-q same-budget readout, E2 position-following readout (hysteresis,
    5bps per side on |dpos|, PnL over the r_1 stream).

Null (3-class label-roll x 20, fast-HGB, cap 120k) and positive control
(random-feature tercile leak, full HGB, expect MI_LB ~ ln3) on W0 x fold 0.

--pv flag (v5 follow-up campaign, design:
autoresearch/btcusdt_1min_gbdt_3class_v5/design.md; default v3 = frozen
prior-round behavior, unchanged):
  * --pv v5    feature set = Datas/BTCUSDT_1min_v5.npy (139 features after
               the 2026-07-15 MTF dead-spec removal + residual rewiring).
               Fold geometry is Date-realigned (v5 warmup trims 1440 rows vs
               v3's 100 -> constant row offset 1340); calendar windows are
               asserted identical to the prior round at load time.
               Prior baseline = prior-round W0 per-(h,c,fold) score_ic from
               autoresearch/btcusdt_1min_gbdt_3class/results.tsv (the
               prior_rank_ic TSV column then holds that score_ic).
  * --pv junk  junk-dimension control: v3 94 features + 45 roll/shuffle fake
               columns (dims = 139, zero new information), v3 geometry, same
               prior baseline as v5. v5 gains must clearly exceed this arm,
               else they are a high-dimension artifact (L-KEMB-03).
  Arms other than W0 are refused for --pv v5/junk (L-3C02 closed that axis);
  output arm label becomes V5 / JUNK.

w1v5 interaction campaign flags (design:
autoresearch/btcusdt_1min_gbdt_3class_w1v5/design.md; ALL default-off,
--pv v3 default behavior stays byte-identical):
  * --allow-w1      relax the --pv v5/junk arm assert to {W0, W1}; output arm
                    labels become V5W0R (metric-backfill rerun) / V5W1.
  * --hier-metrics  append 4 hierarchical-decomposition columns to the TSV
                    (mi_lb_M, mi_lb_D on corrected probs; auc_ovr_p1,
                    auc_ovr_m1 on raw probs). M = 1{y!=0} magnitude channel,
                    D = sign(y)|move direction channel. Zero extra fits.
  * --posctrl-strict posctrl column retry additionally requires the TEST fold
                    to keep all 3 tercile classes (fixes the v5 round's
                    residual 3/15 NaN cells from test-side class dropout).
  * --posctrl-only  run only the phase-1 posctrl calibration (no null bands,
                    no main grid) — tool-validation runs.

actionlabel campaign flag (design:
autoresearch/btcusdt_1min_gbdt_actionlabel/design.md; default-off, legacy
paths stay byte-identical):
  * --label-form {3c,4c,5c}  action-type labels via leakage-free r_h
    double-threshold quantization (inner threshold eps = c/2, ties inward):
      5c: -2 open-short (r<-c) / -1 close-long (-c<=r<-c/2) / 0 hold
          (|r|<=c/2) / +1 close-short (c/2<r<=c) / +2 open-long (r>c)
      4c: close classes merged into one direction-agnostic code 1
      3c: explicit 3-class (backfill rows in the new schema, e.g. c=20)
    Outer (entry) bins are literally identical to the 3-class +-1 bins.
    When the flag is given (any value) the TSV gains the AL columns
    (mi_lb_X exit-channel MI, x_null_p95 band, auc_cl, score_ic_full,
    recall/prec_cl, close_pred_frac, e2_rt_net), arm labels become
    {FORM}{V3|V5}, prior column = same-pv 3-class baseline score_ic
    (v3 -> gbdt_3class W0, v5 -> gbdt_3class_v5 V5), econ uses |pred|=2
    entries and the E2 close-class mapping (close only fires on a matching
    position, else treated as hold; flat close = free no-op).
    Requires --hier-metrics and arms=W0.

Usage:
    uv run python tools/feature_diagnostics/gbdt_3class_probe.py \
        --out autoresearch/btcusdt_1min_gbdt_3class/results.tsv
    # v5 campaign:
    #   --pv v5 --arms W0 --out autoresearch/btcusdt_1min_gbdt_3class_v5/results.tsv
    # w1v5 interaction campaign:
    #   --pv v5 --arms W0,W1 --allow-w1 --hier-metrics --skip-null \
    #   --out autoresearch/btcusdt_1min_gbdt_3class_w1v5/results.tsv
    # smoke: --arms W0 --horizons 30 --thresholds 10 --folds 0 \
    #        --max-iter 40 --skip-null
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
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.utils.class_weight import compute_sample_weight

# Re-exported so existing imports keep working.
from gbdt_3class_core import (  # noqa: E402
    NPY,
    TXT,
    PRIOR_TSV,
    PRIOR_3C_TSV,
    HEAD_DROP,
    DEV_END,
    TRAIN_LEN,
    PURGE,
    TEST_LEN,
    STRIDE,
    FOLDS,
    V5_ROW_OFFSET,
    PV_CFG,
    UTC_2022,
    HORIZONS,
    THRESHOLDS_BPS,
    EXEC_COST_BPS,
    E2_SIDE_BPS,
    MIN_TRADES,
    CLASSES,
    HGB_KW,
    FAST_KW,
    NULL_OFFSETS,
    NULL_CAP,
    SEED,
    FORM_CFG,
    PRIOR_V5_TSV,
    ps,
    COLUMNS,
    HIER_COLUMNS,
    AL_COLUMNS,
    load_dev,
    fold_rows,
    forward_return,
    label_3class,
    label_form,
    _anchor_round_no_prior,
    load_prior_baseline_v5_3c,
    load_prior_baseline,
    load_prior_baseline_3c,
    fit_arm,
    proba_full,
    prior_correct,
    entropy_nats,
    mi_lb_3class,
    macro_auc_ovr,
    hier_metrics,
    _bin_mi,
    hier_metrics_k,
    _close_cols,
    mi_x_channel,
    mi_xd_channel,
    auc_close,
    prec_recall_al,
    prec_recall,
    econ_argmax,
    econ_topq,
    econ_e2,
    econ_argmax_al,
    econ_e2_form,
    null_bands,
    posctrl_mi,
    _f,
)

# ---------------------------------------------------------------- main loop
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=(os.path.join(
        "autoresearch", "btcusdt_1min_gbdt_3class", "results.tsv")
        if ps.SPEC is None
        else os.path.join(ps.SPEC.out_dir("3class"), "results.tsv")))
    ap.add_argument("--symbol", default=ps.PROBE_SYMBOL,
                    help="probe symbol (default btcusdt_1min keeps every "
                         "frozen literal; non-default loads "
                         "probe_symbols/{symbol}.yaml at import time)")
    ap.add_argument("--arms", default="W0,W1,W2")
    ap.add_argument("--horizons", default=",".join(map(str, HORIZONS)))
    ap.add_argument("--thresholds", default=",".join(map(str, THRESHOLDS_BPS)))
    ap.add_argument("--folds", default=",".join(map(str, FOLDS)))
    ap.add_argument("--max-iter", type=int, default=HGB_KW["max_iter"],
                    help="override for smoke tests ONLY (frozen spec = 400)")
    ap.add_argument("--skip-null", action="store_true",
                    help="skip null/posctrl phase (smoke tests only)")
    ap.add_argument("--resume", action="store_true",
                    help="skip (arm,h,c,fold) rows already present in --out")
    ap.add_argument("--pv", default="v3", choices=list(PV_CFG),
                    help="feature-set variant (default v3 = frozen prior-"
                         "round behavior; v5/junk = 3class_v5 campaign)")
    ap.add_argument("--allow-w1", action="store_true",
                    help="w1v5 campaign: relax the --pv v5/junk arm assert "
                         "to {W0,W1}; arm labels become V5W0R / V5W1")
    ap.add_argument("--hier-metrics", action="store_true",
                    help="append hierarchical-decomposition columns "
                         "(mi_lb_M, mi_lb_D, auc_ovr_p1, auc_ovr_m1)")
    ap.add_argument("--posctrl-strict", action="store_true",
                    help="posctrl column retry also requires test-side "
                         "tercile non-degeneracy (w1v5 design §3 P2)")
    ap.add_argument("--posctrl-only", action="store_true",
                    help="run only the phase-1 posctrl calibration, then "
                         "exit (tool-validation runs; no TSV rows written)")
    ap.add_argument("--label-form", default=None, choices=list(FORM_CFG),
                    help="actionlabel campaign: 4c/5c action-type labels "
                         "(3c = explicit backfill rows in the new schema). "
                         "Default None = frozen legacy behavior, "
                         "byte-identical")
    args = ap.parse_args()

    arms = args.arms.split(",")
    cfg = PV_CFG[args.pv]
    form = args.label_form
    al = form is not None
    if al:
        assert args.hier_metrics, "--label-form requires --hier-metrics"
        assert args.pv in ("v3", "v5"), "--label-form supports pv v3/v5 only"
        assert arms == ["W0"], "--label-form is W0-only (L-3C05)"
    classes_arr = FORM_CFG[form]["classes"] if al else CLASSES
    close_codes = FORM_CFG[form]["close"] if al else ()
    if args.pv != "v3" and not al:
        allowed = ["W0", "W1"] if args.allow_w1 else ["W0"]
        assert all(a in allowed for a in arms), \
            (f"--pv {args.pv} only supports {allowed} "
             f"(L-3C02 closed W1/W2; --allow-w1 = w1v5 interaction campaign)")
    horizons = [int(x) for x in args.horizons.split(",")]
    thresholds = [int(x) for x in args.thresholds.split(",")]
    folds = [int(x) for x in args.folds.split(",")]
    hgb_kw = dict(HGB_KW)
    hgb_kw["max_iter"] = args.max_iter
    if args.max_iter != HGB_KW["max_iter"]:
        print(f"[WARN] max_iter={args.max_iter} != frozen 400 — smoke only",
              flush=True)

    t0 = time.time()
    feat_names, close, feats = load_dev(args.pv)
    print(f"[load] pv={args.pv} dev feats {feats.shape} close {close.shape} "
          f"({time.time()-t0:.0f}s)", flush=True)
    if al:
        # bridge baseline = same-pv 3-class score_ic (design §7 G1/G2);
        # cells absent from the prior TSVs (e.g. c=20) -> nan
        prior = (load_prior_baseline_3c() if args.pv == "v3"
                 else load_prior_baseline_v5_3c())
    else:
        prior = (load_prior_baseline() if cfg["prior"] == "wf"
                 else load_prior_baseline_3c())
    r1 = forward_return(close, 1)

    out_columns = (COLUMNS + (HIER_COLUMNS if args.hier_metrics else [])
                   + (AL_COLUMNS if al else []))
    done = set()
    if args.resume and os.path.exists(args.out):
        prev = pd.read_csv(args.out, sep="\t")
        done = {(r.arm, int(r.horizon), int(r.threshold_bps), int(r.fold))
                for r in prev.itertuples()}
        print(f"[resume] {len(done)} rows already present", flush=True)
    if not args.posctrl_only and not os.path.exists(args.out):
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        with open(args.out, "w") as fh:
            fh.write("\t".join(out_columns) + "\n")

    # -------- phase 1: null + posctrl calibration (W0, fold 0) -------------
    null_tab, pos_tab = {}, {}          # (h, c) -> value
    if (args.posctrl_only or not args.skip_null) and 0 in folds:
        print("\n[phase 1] null / posctrl on W0 x fold 0", flush=True)
        tr, te = fold_rows(0, cfg["head_drop"])
        Xtr_full = feats[tr]
        Xte_full = feats[te]
        for h in horizons:
            r = forward_return(close, h)
            rtr, rte = r[tr], r[te]
            vtr, vte = np.isfinite(rtr), np.isfinite(rte)
            for c in thresholds:
                rng = np.random.default_rng(SEED + h * 100 + c)
                if al:
                    ytr = label_form(rtr[vtr], c, form)
                    yte = label_form(rte[vte], c, form)
                else:
                    ytr = label_3class(rtr[vtr], c)
                    yte = label_3class(rte[vte], c)
                if not args.posctrl_only:
                    null_tab[(h, c)] = null_bands(
                        Xtr_full[vtr], ytr, Xte_full[vte], yte, rte[vte],
                        rng, f"h{h} c{c}",
                        classes=classes_arr, close_codes=close_codes)
                pos_tab[(h, c)] = posctrl_mi(
                    Xtr_full[vtr], Xte_full[vte], rng, args.max_iter,
                    f"h{h} c{c}", strict=args.posctrl_strict,
                    n_classes=len(classes_arr))
    if args.posctrl_only:
        print(f"\n[done] posctrl-only, total {(time.time()-t0)/60:.1f} min",
              flush=True)
        return

    # -------- phase 2: main grid -------------------------------------------
    print("\n[phase 2] main grid", flush=True)
    for h in horizons:
        r = forward_return(close, h)
        for k in folds:
            tr, te = fold_rows(k, cfg["head_drop"])
            rtr, rte = r[tr], r[te]
            vtr, vte = np.isfinite(rtr), np.isfinite(rte)
            y_rtr, y_rte = rtr[vtr], rte[vte]
            Xtr = feats[tr][vtr]
            Xte = feats[te][vte]
            r1_te = r1[te][vte]
            for c in thresholds:
                if al:
                    pr_ic = prior.get((h, c, k), float("nan"))
                    ytr = label_form(y_rtr, c, form)
                    yte = label_form(y_rte, c, form)
                else:
                    pr_ic = (prior.get((h, k), float("nan"))
                             if cfg["prior"] == "wf"
                             else prior.get((h, c, k), float("nan")))
                    ytr = label_3class(y_rtr, c)
                    yte = label_3class(y_rte, c)
                flat_tr = float((ytr == 0).mean())
                lo, hi = int(classes_arr[0]), int(classes_arr[-1])
                move_te = float(np.isin(yte, [lo, hi]).mean())
                cnt = np.array([(ytr == cc).sum() for cc in classes_arr],
                               dtype=np.float64)
                pi_ref = cnt / cnt.sum()
                for a in arms:
                    if al:
                        a_out = form.upper() + \
                            ("V5" if args.pv == "v5" else "V3")
                    elif args.allow_w1 and cfg["arm_label"]:
                        # w1v5 campaign labels: V5W0R (backfill rerun) / V5W1
                        a_out = cfg["arm_label"] + ("W0R" if a == "W0" else a)
                    else:
                        a_out = cfg["arm_label"] or a
                    if (a_out, h, c, k) in done:
                        continue
                    t1 = time.time()
                    rng = np.random.default_rng(SEED)
                    clf, n_eff = fit_arm(a, Xtr, ytr, hgb_kw, rng)
                    p_raw = proba_full(clf, Xte, classes_arr)
                    p_cor = prior_correct(p_raw, a, pi_ref)
                    score = p_cor[:, -1] - p_cor[:, 0]
                    score_raw = p_raw[:, -1] - p_raw[:, 0]
                    sic = float(spearmanr(score, y_rte)[0])
                    sic_raw = float(spearmanr(score_raw, y_rte)[0])
                    mi_r = mi_lb_3class(yte, p_raw, classes_arr)
                    mi_c = mi_lb_3class(yte, p_cor, classes_arr)
                    hy = entropy_nats(yte)
                    auc = macro_auc_ovr(yte, p_raw, classes_arr)
                    pred = classes_arr[np.argmax(p_raw, axis=1)]
                    if al:
                        pr = prec_recall_al(yte, pred, classes_arr,
                                            close_codes)
                        n_tr, net = econ_argmax_al(pred, y_rte, abs(hi))
                        n_top, net_q = econ_topq(
                            score, y_rte, np.isin(yte, [lo, hi]).astype(int))
                        g, co, net2, sw, tim, rt_net = econ_e2_form(
                            pred, r1_te, form)
                    else:
                        pr = prec_recall(yte, pred)
                        n_tr, net = econ_argmax(pred, y_rte)
                        n_top, net_q = econ_topq(score, y_rte, yte)
                        g, co, net2, sw, tim = econ_e2(pred, r1_te)
                    row = [a_out, h, c, k,
                           f"{flat_tr:.4f}", f"{move_te:.4f}", n_eff,
                           _f(sic, 5), _f(sic_raw, 5), _f(pr_ic, 5),
                           _f(mi_r, 5), _f(mi_c, 5), f"{hy:.5f}",
                           _f(100 * mi_c / hy if hy > 0 else float("nan"), 3),
                           _f(auc), _f(pr["recall_-1"]), _f(pr["recall_0"]),
                           _f(pr["recall_1"]), _f(pr["prec_-1"]),
                           _f(pr["prec_1"]),
                           n_tr, _f(net, 3), n_top, _f(net_q, 3),
                           _f(g, 1), _f(co, 1), _f(net2, 1),
                           int(sw), _f(tim, 4),
                           _f(null_tab.get((h, c), (float("nan"),) * 2)[0], 5),
                           _f(null_tab.get((h, c), (float("nan"),) * 2)[1], 5),
                           _f(pos_tab.get((h, c), float("nan")), 5)]
                    if args.hier_metrics:
                        if al:
                            mi_m, mi_d, auc_p1, auc_m1 = hier_metrics_k(
                                yte, p_cor, p_raw, classes_arr)
                        else:
                            mi_m, mi_d, auc_p1, auc_m1 = hier_metrics(
                                yte, p_cor, p_raw)
                        row += [_f(mi_m, 5), _f(mi_d, 5),
                                _f(auc_p1, 5), _f(auc_m1, 5)]
                    if al:
                        mi_x = mi_x_channel(yte, p_cor, classes_arr,
                                            close_codes)
                        mi_xd = mi_xd_channel(yte, p_cor, classes_arr,
                                              close_codes)
                        acl = auc_close(yte, p_raw, classes_arr, close_codes)
                        if form == "5c":
                            sf = p_cor @ (classes_arr / 2.0)
                            sic_full = float(spearmanr(sf, y_rte)[0])
                        else:
                            sic_full = float("nan")
                        cpf = (float(np.isin(pred, close_codes).mean())
                               if close_codes else 0.0)
                        row += [_f(mi_x, 5), _f(mi_xd, 5), _f(acl, 5),
                                _f(sic_full, 5), _f(pr["recall_cl"]),
                                _f(pr["prec_cl"]), _f(cpf, 5),
                                _f(rt_net, 2),
                                _f(null_tab.get(
                                    (h, c), (float("nan"),) * 3)[2], 5)]
                    with open(args.out, "a") as fh:
                        fh.write("\t".join(map(str, row)) + "\n")
                    print(f"    [{a_out} h{h} c{c} f{k}] sic={sic:+.4f} "
                          f"(prior {pr_ic:+.4f}) miC={mi_c:+.5f} "
                          f"rec+1={pr['recall_1']:.3f} n={n_tr} "
                          f"net={net:+.2f} topq={net_q:+.2f} "
                          f"e2net={net2:+.0f}bps tim={tim:.2f} "
                          f"({time.time()-t1:.0f}s)", flush=True)
    print(f"\n[done] total {(time.time()-t0)/60:.1f} min", flush=True)


if __name__ == "__main__":
    sys.exit(main())
