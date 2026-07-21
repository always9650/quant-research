"""BTC 1MIN top-q economic-tail probe — gbdt series round 9.

Pre-registered design: autoresearch/btcusdt_1min_gbdt_topq/design.md
(FROZEN 2026-07-20 — q grid, accounting definitions, GT-E/GT-T gates,
selection criterion and anchor-swap rules must NOT change here without
re-registration).

This round does NOT touch the carrier, the label or the statistical basis
of score_ic. Two things only:

Phase 1 (criterion unchanged): the deep-tail top-q battery becomes a
  standard post-selection readout. Test-cell fits are REGENERATED (v5 side
  bit-identical vs the round-8 TSV, v3 side vs the round-7 TSV) and, under
  --topq-metrics, per-(config, h, fold, q) tail readouts are appended and
  anchor proba streams persisted as npz. GT-E (maker-domain feasibility,
  design section 3.3) is the pre-registered economic gate; the label-roll
  null wing (20 offsets x {v3_C00, v5_C00}, fold 0, cap 120k) is the only
  genuinely new fit surface.

Phase 2 (selection-criterion axis, first test): the round-7/8 selection
  protocol is re-run on the v5-139 carrier with the selection statistic
  replaced by inner net(top-5%@maker2) — the frozen H01-H30 + S31-S36
  config lists are reused verbatim (0 new samples). The junk-139 arm runs
  the FULL symmetric protocol first (red line): junk tuned-gain under the
  tail criterion = the direct empirical null for GT-T and the first
  measurement of tail-selection curse (vs the L-HP02 score_ic band).

Accounting (design section 2, frozen):
  * thresholds are DEPLOY-HONEST: tau_q = (1-q) quantile of |score| taken
    from the fitting model's own scores on the tail 115,000 rows of its
    training window (test quantiles are forbidden; smoke quantifies the
    train-vs-test-quantile difference as a calibration readout).
  * per-cell battery: hit (move-only), hit_c (|r|>=c), gross bps,
    net@taker10 / net@maker2 / net@maker4 (round-trip), cluster count /
    median length (maximal runs of consecutive selected bars) and the
    E2-style cluster-deduped net (first bar of each cluster, maker2).

Stages (run sequentially; later stages read earlier stages' TSVs):
  --stage smoke                 battery unit self-check + sampler double
                                reproduction + prior-TSV citation asserts +
                                v5/junk C00 fold-0 bit-identical fits +
                                threshold calibration readout + posctrl.
  --stage regen --pv v3|v5      Phase 1 regeneration: v5 C00+S36 x 4 folds
                                x h{30,60} (16 fits) / v3 C00 x 8; all
                                score_ic asserted vs frozen literals;
                                battery + anchor npz under --topq-metrics.
  --stage null                  GT-E condition-3 wing: 20 label-roll
                                offsets x {v3_C00, v5_C00}, fold 0, h60,
                                cap 120k, statistic = top-5%@maker2 net.
  --stage p2a --pv v5|junk      Phase 2 Stage A: 37 configs x fold-0
                                inner, ranked by inner net(top5%@maker2).
  --stage p2b --pv v5|junk      Phase 2 Stage B: top-8 + C00 x folds 1-3
                                inner; winner; posctrl (v5 arm only).
  --stage p2test --pv v5|junk   winner (+ junk C00) x 4 folds x h{30,60},
                                full TRAIN -> TEST with battery readouts.

Outputs under autoresearch/btcusdt_1min_gbdt_topq/:
  results_topq.tsv, results_null.tsv, results_p2_inner.tsv,
  results_p2_test.tsv, preds/ (anchor npz only)

Usage:
    uv run python tools/feature_diagnostics/gbdt_topq_probe.py --stage smoke
    uv run python tools/feature_diagnostics/gbdt_topq_probe.py --stage regen --pv v5 --topq-metrics
    ...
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

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gbdt_3class_probe as g3     # frozen: load_dev, folds, labels, score
import gbdt_hgbparam_probe as h7   # frozen: CONFIGS, inner split, fit path
import gbdt_hgbparam_v5_probe as h8  # frozen: S31-S36, pv geometry, kwargs

OUT_DIR = os.path.join("autoresearch", "btcusdt_1min_gbdt_topq")
PRIOR_R8_TEST = os.path.join("autoresearch", "btcusdt_1min_gbdt_hgbparam_v5",
                             "results_test.tsv")

Q_GRID = (0.01, 0.05, 0.20)        # design decision A: pre-registered, no scan
TAKER_BPS = 10.0                   # round-trip (== g3.EXEC_COST_BPS)
MAKER_BPS = 2.0                    # design decision C: gate cost
MAKER_ALT_BPS = 4.0                # sensitivity column, never gates
TAIL_LEN = 115_000                 # deploy-honest threshold segment
C_THR = h7.ENTRY_C * 1e-4          # hit_c cut = the label threshold c
GATE_Q_SEL = 0.05                  # Phase 2 selection q (design decision E)
GATE_Q_TAIL = 0.01                 # readout-only q (f1-grade fold variance)

# frozen S36 test face (round-8 results_test.tsv, printed 5-decimal strings;
# regeneration must reproduce them exactly — same code path as C00).
FROZEN_V5_S36_TEST = {
    (30, 0): "+0.12918", (30, 1): "+0.12404",
    (30, 2): "+0.11222", (30, 3): "+0.04507",
    (60, 0): "+0.13479", (60, 1): "+0.13441",
    (60, 2): "+0.09097", (60, 3): "+0.02068",
}
REGEN_PLAN = {"v3": ["C00"], "v5": ["C00", "S36"]}
FROZEN_TEST = {("v3", "C00"): h7.FROZEN_C00_TEST,
               ("v5", "C00"): h8.FROZEN_V5_C00_TEST,
               ("v5", "S36"): FROZEN_V5_S36_TEST,
               ("junk", "C00"): h8.FROZEN_JUNK_C00_TEST}
ANCHOR_CELLS = {("v3", "C00"), ("v5", "C00")}   # design decision G: npz set

# symbol-generalization override (see g3; default symbol = no-op). Non-
# default symbols run the v3-carrier minimal chain only: v5/junk regen
# plans and their BTC FROZEN anchors are dropped; the v3 C00 anchor comes
# from h7 (redirected there to the symbol's anchors file when present).
if g3.ps.SPEC is not None:
    OUT_DIR = g3.ps.SPEC.out_dir("topq")
    PRIOR_R8_TEST = os.path.join(g3.ps.SPEC.out_dir("hgbparam_v5"),
                                 "results_test.tsv")
    TAIL_LEN = g3.ps.SPEC.tail_len
    REGEN_PLAN = {"v3": ["C00"]}
    FROZEN_TEST = {("v3", "C00"): h7.FROZEN_C00_TEST}
    ANCHOR_CELLS = {("v3", "C00")}

TOPQ_COLUMNS = ["pv", "config", "horizon", "fold", "q", "tau", "n_sel",
                "n_live", "hit", "hit_c", "gross_bps", "net_taker10",
                "net_maker2", "net_maker4", "n_clu", "clu_med_len",
                "net_clu_maker2", "score_ic", "frozen_ref", "fit_s"]
NULL_COLUMNS = ["carrier", "offset", "sic", "tau5", "n5",
                "net5_maker2", "net1_maker2"]
P2_INNER_COLUMNS = ["pv", "stage", "config", "fold", "n_train", "n_val",
                    "score_ic", "tau5", "n5", "net5_maker2", "net1_maker2",
                    "cost_mult", "fit_s"]


# ---------------------------------------------------------------- battery
def battery(score, r_te, pos_te, tau, min_trades=g3.MIN_TRADES):
    """Frozen tail accounting (design section 2) for one (cell, q).

    score/r_te/pos_te are aligned streams over the finite-return test bars
    (pos_te = absolute row ids, so cluster runs survive the NaN filter).
    Returns a dict of the TOPQ battery columns (NaN-guarded)."""
    nan = float("nan")
    out = dict(n_sel=0, n_live=0, hit=nan, hit_c=nan, gross_bps=nan,
               net_taker10=nan, net_maker2=nan, net_maker4=nan,
               n_clu=0, clu_med_len=nan, net_clu_maker2=nan)
    sel = np.abs(score) >= tau
    sgn = np.sign(score)
    live = sel & (sgn != 0)
    out["n_sel"] = int(sel.sum())
    out["n_live"] = int(live.sum())
    if out["n_live"] == 0:
        return out
    s_l, r_l, p_l = sgn[live], r_te[live], pos_te[live]
    mv = np.sign(r_l) != 0
    if mv.any():
        out["hit"] = float((s_l[mv] == np.sign(r_l[mv])).mean())
    big = np.abs(r_l) >= C_THR
    if big.any():
        out["hit_c"] = float((s_l[big] == np.sign(r_l[big])).mean())
    if out["n_live"] >= min_trades:
        gross = float(np.mean(s_l * r_l) * 1e4)
        out["gross_bps"] = gross
        out["net_taker10"] = gross - TAKER_BPS
        out["net_maker2"] = gross - MAKER_BPS
        out["net_maker4"] = gross - MAKER_ALT_BPS
    breaks = np.diff(p_l) > 1
    n_clu = int(breaks.sum()) + 1
    out["n_clu"] = n_clu
    clu_id = np.concatenate([[0], np.cumsum(breaks)])
    out["clu_med_len"] = float(np.median(np.bincount(clu_id)))
    first = np.concatenate([[True], breaks])
    if n_clu >= min_trades:
        out["net_clu_maker2"] = float(
            np.mean(s_l[first] * r_l[first]) * 1e4 - MAKER_BPS)
    return out


def fit_full(feats, r, rows_tr, rows_te, kw):
    """One W0-natural fit, replicating h7.fit_score's code path exactly
    (bit-identical score_ic guaranteed by the shared g3.fit_arm/proba_full
    reuse) but returning the fitted clf + full proba stream so the tail
    threshold and the anchor npz need no second fit."""
    rtr, rte = r[rows_tr], r[rows_te]
    vtr, vte = np.isfinite(rtr), np.isfinite(rte)
    y_rte = rte[vte]
    ytr = g3.label_3class(rtr[vtr], h7.ENTRY_C)
    t1 = time.time()
    clf, _ = g3.fit_arm("W0", feats[rows_tr][vtr], ytr, kw,
                        np.random.default_rng(g3.SEED))
    p = g3.proba_full(clf, feats[rows_te][vte])
    score = p[:, -1] - p[:, 0]
    sic = float(spearmanr(score, y_rte)[0])
    return dict(clf=clf, p=p, score=score, sic=sic, r_te=y_rte,
                pos_te=rows_te[vte], n_tr=int(vtr.sum()),
                n_te=int(vte.sum()), secs=time.time() - t1)


def tail_taus(clf, feats, r, rows_tr):
    """Deploy-honest thresholds (design decision B): |score| quantiles from
    the fitted model's own scores on the tail TAIL_LEN rows of its training
    window. In-sample bias only tightens the gate (|score| inflated ->
    higher tau -> n_sel <= nominal q), never injects label information."""
    seg = rows_tr[-TAIL_LEN:]
    vseg = np.isfinite(r[seg])
    p = g3.proba_full(clf, feats[seg][vseg])
    s = np.abs(p[:, -1] - p[:, 0])
    return {q: float(np.quantile(s, 1.0 - q)) for q in Q_GRID}


def write_battery_rows(tsv, pv, cid, h, k, fit, taus, ref):
    for q in Q_GRID:
        b = battery(fit["score"], fit["r_te"], fit["pos_te"], taus[q])
        h7.write_row(tsv, [
            pv, cid, h, k, q, g3._f(taus[q]), b["n_sel"], b["n_live"],
            g3._f(b["hit"]), g3._f(b["hit_c"]), g3._f(b["gross_bps"], 2),
            g3._f(b["net_taker10"], 2), g3._f(b["net_maker2"], 2),
            g3._f(b["net_maker4"], 2), b["n_clu"],
            g3._f(b["clu_med_len"], 1), g3._f(b["net_clu_maker2"], 2),
            g3._f(fit["sic"], 5), ref, f"{fit['secs']:.0f}"])
        print(f"      q={q:.2f} tau={taus[q]:.4f} n={b['n_live']} "
              f"hit={g3._f(b['hit'])} gross={g3._f(b['gross_bps'], 2)} "
              f"net@mk2={g3._f(b['net_maker2'], 2)} "
              f"net@tk10={g3._f(b['net_taker10'], 2)} "
              f"clu={b['n_clu']}/{g3._f(b['clu_med_len'], 1)} "
              f"net_clu={g3._f(b['net_clu_maker2'], 2)}", flush=True)


def save_anchor_npz(out_dir, pv, cid, h, k, fit, taus):
    pred_dir = os.path.join(out_dir, "preds")
    os.makedirs(pred_dir, exist_ok=True)
    np.savez_compressed(
        os.path.join(pred_dir, f"{pv}_{cid}_h{h}_f{k}.npz"),
        p=fit["p"].astype(np.float32), r=fit["r_te"].astype(np.float32),
        pos=fit["pos_te"].astype(np.int64),
        q_grid=np.array(Q_GRID), tau_q=np.array([taus[q] for q in Q_GRID]),
        meta=np.array(f"pv={pv};config={cid};h={h};fold={k};"
                      f"score_ic={g3._f(fit['sic'], 5)};"
                      f"classes=[-1,0,+1];design=gbdt_topq FROZEN 2026-07-20"))


# ---------------------------------------------------------------- selection
def read_p2_inner(tsv):
    return pd.read_csv(tsv, sep="\t")


def _net5_key(row):
    v = float(row)
    return v if np.isfinite(v) else -np.inf


def p2_top8(inner_tsv, pv):
    """Phase 2 Stage A ranking: fold-0 inner net(top5%@maker2) over the 36
    sampled configs (C00 advances automatically); NaN ranks last; exact
    net ties break by inner score_ic (design section 4.2)."""
    df = read_p2_inner(inner_tsv)
    a = df[(df.pv == pv) & (df.stage == "a") & (df.config != "C00")
           & (df.fold == 0)].copy()
    assert len(a) == h8.N_ALL, f"{pv} p2a incomplete: {len(a)}/{h8.N_ALL}"
    a["key"] = a["net5_maker2"].map(_net5_key)
    a = a.sort_values(["key", "score_ic"], ascending=False)
    return list(a.head(h7.TOP_K)["config"])


def p2_select_winner(inner_tsv, pv):
    """Winner = argmax median(4 inner-fold net(top5%@maker2)) among top-8
    (train-side data only; deterministic re-derivation from the TSV)."""
    df = read_p2_inner(inner_tsv)
    adv = p2_top8(inner_tsv, pv)
    med, med_sic = {}, {}
    for cid in adv + ["C00"]:
        sub = df[(df.pv == pv) & (df.config == cid)]
        v = sub.groupby("fold")["net5_maker2"].first()
        s = sub.groupby("fold")["score_ic"].first()
        assert len(v) == 4, f"{pv}/{cid}: {len(v)}/4 inner folds"
        med[cid] = float(v.median())
        med_sic[cid] = float(s.median())
    winner = max(adv, key=lambda c: (med[c] if np.isfinite(med[c])
                                     else -np.inf, med_sic[c]))
    return winner, med, med_sic


# ---------------------------------------------------------------- stages
def stage_smoke(args):
    print("[smoke 1] battery unit self-check (hand-computed toy)",
          flush=True)
    score = np.array([+0.9, +0.8, -0.7, +0.05, -0.9, +0.6])
    r_te = np.array([+0.002, -0.0005, -0.003, +0.001, +0.0015, 0.0])
    pos = np.array([100, 101, 103, 104, 105, 200])
    b = battery(score, r_te, pos, 0.5, min_trades=1)
    assert b["n_sel"] == 5 and b["n_live"] == 5
    assert np.isclose(b["hit"], 0.5), b["hit"]
    assert np.isclose(b["hit_c"], 2 / 3), b["hit_c"]
    assert np.isclose(b["gross_bps"], 6.0), b["gross_bps"]
    assert np.isclose(b["net_maker2"], 4.0)
    assert np.isclose(b["net_taker10"], -4.0)
    assert b["n_clu"] == 4 and np.isclose(b["clu_med_len"], 1.0)
    assert np.isclose(b["net_clu_maker2"], 8.75 - 2.0), b["net_clu_maker2"]
    b2 = battery(score, r_te, pos, 0.5)          # default guard: n<50 -> NaN
    assert np.isnan(b2["gross_bps"]) and np.isnan(b2["net_clu_maker2"])
    print("    OK (hit/hit_c/gross/nets/clusters/dedup + MIN_TRADES guard)")

    print("[smoke 2] sampler double reproduction (seed 42 + seed 43)",
          flush=True)
    assert h7.sample_configs() == h7.CONFIGS, "H01-H30 reproduction FAIL"
    assert h8.sample_supp() == h8.SUPP_CONFIGS, "S31-S36 reproduction FAIL"
    print(f"    OK (30 + {h8.N_SUPP} configs)")

    print("[smoke 3] prior-TSV citation asserts (frozen literals)",
          flush=True)
    h8._assert_prior_tsv(h8.PRIOR_R7_TEST, "C00", h7.FROZEN_C00_TEST,
                         "v3 C00 (round-7)")
    for cid, frozen in (("C00", h8.FROZEN_V5_C00_TEST),
                        ("S36", FROZEN_V5_S36_TEST)):
        df = pd.read_csv(PRIOR_R8_TEST, sep="\t")
        for (h, k), ref in frozen.items():
            sub = df[(df.pv == "v5") & (df.config == cid)
                     & (df.horizon == h) & (df.fold == k)]
            assert len(sub) == 1, (cid, h, k)
            got = g3._f(float(sub.iloc[0]["score_ic"]), 5)
            assert got == ref, f"v5 {cid} h{h} f{k}: {got} != {ref}"
        print(f"    OK v5 {cid} (round-8): {len(frozen)} cells match")
    h8._assert_round3_tsv("JUNK", h8.FROZEN_JUNK_C00_TEST)

    print("[smoke 4] v5 C00 fold-0 h60 bit-identical fit + threshold "
          "calibration readout (design decision B)", flush=True)
    _, close5, feats5 = g3.load_dev("v5")
    r60 = g3.forward_return(close5, h7.TUNE_H)
    tr, te = h8.fold_rows(0, "v5")
    fit = fit_full(feats5, r60, tr, te, h8.cfg_kwargs("C00"))
    ref = h8.FROZEN_V5_C00_TEST[(h7.TUNE_H, 0)]
    assert g3._f(fit["sic"], 5) == ref, \
        f"v5 C00 h60 f0: {g3._f(fit['sic'], 5)} != {ref}"
    print(f"    OK score_ic={g3._f(fit['sic'], 5)} == frozen {ref} "
          f"({fit['secs']:.0f}s)")
    taus_tr = tail_taus(fit["clf"], feats5, r60, tr)
    s_te = np.abs(fit["score"])
    print("    train-quantile vs test-quantile calibration (record only):")
    for q in Q_GRID:
        tau_te = float(np.quantile(s_te, 1.0 - q))
        b_tr = battery(fit["score"], fit["r_te"], fit["pos_te"], taus_tr[q])
        b_te = battery(fit["score"], fit["r_te"], fit["pos_te"], tau_te)
        print(f"      q={q:.2f} tau_tr={taus_tr[q]:.4f} n={b_tr['n_live']} "
              f"net@mk2={g3._f(b_tr['net_maker2'], 2)}  |  "
              f"tau_te={tau_te:.4f} n={b_te['n_live']} "
              f"net@mk2={g3._f(b_te['net_maker2'], 2)}")
    del feats5, close5

    print("[smoke 5] junk regeneration fold-0 h60 bit-identical fit",
          flush=True)
    _, close_j, feats_j = g3.load_dev("junk")
    r60j = g3.forward_return(close_j, h7.TUNE_H)
    trj, tej = h8.fold_rows(0, "junk")
    sicj, *_ = h7.fit_score(feats_j, r60j, trj, tej, h8.cfg_kwargs("C00"))
    refj = h8.FROZEN_JUNK_C00_TEST[(h7.TUNE_H, 0)]
    assert g3._f(sicj, 5) == refj, \
        f"junk C00 h60 f0: {g3._f(sicj, 5)} != {refj}"
    print(f"    OK score_ic={g3._f(sicj, 5)} == frozen {refj}")
    del feats_j, close_j

    print("[smoke 6] synthetic posctrl power check (heaviest config)",
          flush=True)
    heavy = max(h8.ALL_IDS, key=h8.cfg_cost)
    rng = np.random.default_rng(g3.SEED)
    Xtr = rng.standard_normal((60_000, 20)).astype(np.float32)
    Xte = rng.standard_normal((30_000, 20)).astype(np.float32)
    mi = h7.posctrl_cfg(Xtr, Xte, rng, h8.cfg_kwargs(heavy),
                        tag=f"smoke {heavy}")
    assert mi > 0.5 * np.log(3), f"posctrl underpowered: {mi}"
    print("\n[smoke] ALL PASS", flush=True)


def stage_regen(args, topq_tsv):
    """Phase 1 regeneration: REGEN_PLAN[pv] configs x 4 folds x h{30,60};
    every score_ic asserted bit-identical vs its frozen literal (the
    default path IS this assert); battery rows + anchor npz only under
    --topq-metrics."""
    pv = args.pv
    assert pv in REGEN_PLAN, f"--pv {pv} not in Phase 1 plan {REGEN_PLAN}"
    _, close, feats = g3.load_dev(pv)
    done = set()
    if args.resume and os.path.exists(topq_tsv):
        df = pd.read_csv(topq_tsv, sep="\t")
        done = {(p, c, int(h), int(k)) for p, c, h, k in
                zip(df.pv, df.config, df.horizon, df.fold)}
    for h in h7.TEST_HS:
        r = g3.forward_return(close, h)
        for k in g3.FOLDS:
            tr, te = h8.fold_rows(k, pv)
            for cid in REGEN_PLAN[pv]:
                if (pv, cid, h, k) in done:
                    continue
                fit = fit_full(feats, r, tr, te, h8.cfg_kwargs(cid))
                ref = FROZEN_TEST[(pv, cid)][(h, k)]
                assert g3._f(fit["sic"], 5) == ref, \
                    (f"bit-identical FAIL {pv} {cid} h{h} f{k}: "
                     f"{g3._f(fit['sic'], 5)} != {ref}")
                print(f"    [{pv} regen {cid} h{h} f{k}] "
                      f"sic={fit['sic']:+.5f} == frozen {ref} OK "
                      f"({fit['secs']:.0f}s)", flush=True)
                if args.topq_metrics:
                    taus = tail_taus(fit["clf"], feats, r, tr)
                    write_battery_rows(topq_tsv, pv, cid, h, k, fit, taus,
                                       ref)
                    if (pv, cid) in ANCHOR_CELLS:
                        save_anchor_npz(args.out_dir, pv, cid, h, k, fit,
                                        taus)


def stage_null(args, null_tsv):
    """GT-E condition-3 wing (design section 3.3): 20 label-roll offsets,
    fold 0, h60, cap 120k on the train side, per offset one C00-kwargs fit
    per carrier on its own X; statistic = top-5%@maker2 net against the
    REAL test returns (deploy-honest threshold from the capped model's
    tail-segment scores). Band = per-carrier p95."""
    done = set()
    if args.resume and os.path.exists(null_tsv):
        df = pd.read_csv(null_tsv, sep="\t")
        done = {(c, int(o)) for c, o in zip(df.carrier, df.offset)}
    for pv in ("v3", "v5"):
        _, close, feats = g3.load_dev(pv)
        r = g3.forward_return(close, h7.TUNE_H)
        tr, te = h8.fold_rows(0, pv)
        del close
        rtr, rte = r[tr], r[te]
        vtr, vte = np.isfinite(rtr), np.isfinite(rte)
        ytr = g3.label_3class(rtr[vtr], h7.ENTRY_C)
        rng = np.random.default_rng(g3.SEED)
        n = int(vtr.sum())
        sub = rng.choice(n, size=min(n, g3.NULL_CAP), replace=False)
        sub.sort()
        Xtr_s, ytr_s = feats[tr][vtr][sub], ytr[sub]
        Xte = feats[te][vte]
        rte_v, pos_te = rte[vte], te[vte]
        seg = tr[-TAIL_LEN:]
        vseg = np.isfinite(r[seg])
        Xseg = feats[seg][vseg]
        del feats
        m = len(ytr_s)
        nets5 = []
        for j in range(g3.NULL_OFFSETS):
            off = (j + 1) * m // (g3.NULL_OFFSETS + 1)
            if (pv, off) in done:
                continue
            yroll = np.roll(ytr_s, off)
            if len(np.unique(yroll)) < 2:
                continue
            kw = h8.cfg_kwargs("C00", random_state=j)
            clf = HistGradientBoostingClassifier(**kw)
            clf.fit(Xtr_s, yroll)
            p = g3.proba_full(clf, Xte)
            sc = p[:, -1] - p[:, 0]
            sic = (float(spearmanr(sc, rte_v)[0])
                   if np.std(sc) > 0 else 0.0)
            ps = g3.proba_full(clf, Xseg)
            s_seg = np.abs(ps[:, -1] - ps[:, 0])
            taus = {q: float(np.quantile(s_seg, 1.0 - q))
                    for q in (GATE_Q_TAIL, GATE_Q_SEL)}
            b5 = battery(sc, rte_v, pos_te, taus[GATE_Q_SEL])
            b1 = battery(sc, rte_v, pos_te, taus[GATE_Q_TAIL])
            nets5.append(b5["net_maker2"])
            h7.write_row(null_tsv, [pv, off, g3._f(sic, 5),
                                    g3._f(taus[GATE_Q_SEL]),
                                    b5["n_live"],
                                    g3._f(b5["net_maker2"], 2),
                                    g3._f(b1["net_maker2"], 2)])
            print(f"    [null {pv} off={off}] sic={sic:+.5f} "
                  f"net5@mk2={g3._f(b5['net_maker2'], 2)} "
                  f"net1@mk2={g3._f(b1['net_maker2'], 2)}", flush=True)
        if nets5:
            arr = np.array([v for v in nets5 if np.isfinite(v)])
            print(f"\n[null {pv}] n={len(arr)} net5@mk2 "
                  f"p5={np.percentile(arr, 5):+.2f} "
                  f"p95={np.percentile(arr, 95):+.2f}", flush=True)


def _inner_fit_row(feats, r, k, pv, cid, inner_tsv, stage):
    itr, ival = h8.inner_rows(k, pv)
    fit = fit_full(feats, r, itr, ival, h8.cfg_kwargs(cid))
    taus = tail_taus(fit["clf"], feats, r, itr)
    b5 = battery(fit["score"], fit["r_te"], fit["pos_te"], taus[GATE_Q_SEL])
    b1 = battery(fit["score"], fit["r_te"], fit["pos_te"], taus[GATE_Q_TAIL])
    h7.write_row(inner_tsv, [pv, stage, cid, k, fit["n_tr"], fit["n_te"],
                             g3._f(fit["sic"], 5),
                             g3._f(taus[GATE_Q_SEL]), b5["n_live"],
                             g3._f(b5["net_maker2"], 2),
                             g3._f(b1["net_maker2"], 2),
                             f"{h8.cfg_cost(cid):.2f}",
                             f"{fit['secs']:.0f}"])
    print(f"    [{pv} {stage} {cid} f{k}] "
          f"net5@mk2={g3._f(b5['net_maker2'], 2)} "
          f"net1@mk2={g3._f(b1['net_maker2'], 2)} "
          f"sic={fit['sic']:+.5f} ({fit['secs']:.0f}s)", flush=True)


def stage_p2a(args, inner_tsv):
    """Phase 2 Stage A: C00 + all 36 configs on the pv's fold-0 inner,
    ranked by inner net(top5%@maker2, deploy-honest inner threshold)."""
    pv = args.pv
    _, close, feats = g3.load_dev(pv)
    r = g3.forward_return(close, h7.TUNE_H)
    done = set()
    if args.resume and os.path.exists(inner_tsv):
        df = read_p2_inner(inner_tsv)
        done = {(p, s, c, int(f)) for p, s, c, f in
                zip(df.pv, df.stage, df.config, df.fold)}
    for cid in ["C00"] + h8.ALL_IDS:
        if (pv, "a", cid, 0) in done:
            continue
        _inner_fit_row(feats, r, 0, pv, cid, inner_tsv, "a")
    df = read_p2_inner(inner_tsv)
    a = df[(df.pv == pv) & (df.stage == "a") & (df.fold == 0)].copy()
    a["key"] = a["net5_maker2"].map(_net5_key)
    a = a.sort_values(["key", "score_ic"], ascending=False)
    print(f"\n[{pv} p2a] fold-0 inner ranking (net5@mk2):")
    for _, row in a.iterrows():
        print(f"    {row.config}  net5={row.net5_maker2} "
              f"sic={row.score_ic:+.5f}"
              + ("  <- frozen point" if row.config == "C00" else ""))
    sub = a[a.config != "C00"]
    rho = spearmanr(sub["key"].rank(ascending=False),
                    sub["score_ic"].rank(ascending=False))[0]
    print(f"    net5-vs-score_ic rank Spearman (36 configs): {rho:+.3f}  "
          f"(score_ic blind-spot readout)")
    print(f"    top-{h7.TOP_K} advancing: {p2_top8(inner_tsv, pv)}",
          flush=True)


def stage_p2b(args, inner_tsv):
    """Phase 2 Stage B: top-8 + C00 on folds 1-3 inner; winner = argmax
    median(4-fold net5@mk2); fold-0 rank-stability log; posctrl (v5 only)."""
    pv = args.pv
    _, close, feats = g3.load_dev(pv)
    r = g3.forward_return(close, h7.TUNE_H)
    adv = p2_top8(inner_tsv, pv)
    done = set()
    if args.resume and os.path.exists(inner_tsv):
        df = read_p2_inner(inner_tsv)
        done = {(p, s, c, int(f)) for p, s, c, f in
                zip(df.pv, df.stage, df.config, df.fold)}
    for k in (1, 2, 3):
        for cid in adv + ["C00"]:
            if (pv, "b", cid, k) in done:
                continue
            _inner_fit_row(feats, r, k, pv, cid, inner_tsv, "b")
    winner, med, med_sic = p2_select_winner(inner_tsv, pv)
    print(f"\n[{pv} p2b] inner medians (4 folds, net5@mk2):")
    for cid in sorted(med, key=lambda c: (med[c] if np.isfinite(med[c])
                                          else -np.inf), reverse=True):
        print(f"    {cid}  med={g3._f(med[cid], 2)} "
              f"sic_med={med_sic[cid]:+.5f}"
              + ("  <- WINNER" if cid == winner else "")
              + ("  <- frozen point" if cid == "C00" else ""))
    d = med[winner] - med["C00"]
    print(f"    winner {winner} inner delta vs C00: {g3._f(d, 2)} bps"
          + ("" if np.isfinite(d) and d > 0 else
             "  (no config beats C00 train-side; winner runs for the "
             "record, design section 4.2)"), flush=True)
    df = read_p2_inner(inner_tsv)
    sub = df[(df.pv == pv) & (df.config.isin(adv))].copy()
    sub["key"] = sub["net5_maker2"].map(_net5_key)
    r0 = sub[sub.fold == 0].set_index("config")["key"].rank(ascending=False)
    r123 = sub[sub.fold > 0].groupby("config")["key"].median() \
        .rank(ascending=False)
    print(f"    fold-0 vs folds-1-3 top-8 rank (Spearman): "
          f"{spearmanr(r0[adv], r123[adv])[0]:+.3f}  "
          f"(MTF dead-zone caveat readout)", flush=True)
    if pv == "v5":
        heavy = max(adv, key=h8.cfg_cost)
        print(f"\n[{pv} p2b] posctrl on heaviest advanced config ({heavy})",
              flush=True)
        itr, ival = h8.inner_rows(0, pv)
        rng = np.random.default_rng(g3.SEED)
        sub_i = rng.choice(len(itr), size=g3.NULL_CAP, replace=False)
        sub_i.sort()
        mi = h7.posctrl_cfg(feats[itr[sub_i]], feats[ival], rng,
                            h8.cfg_kwargs(heavy), tag=heavy)
        assert np.isfinite(mi) and mi > 0.5 * np.log(3), \
            f"posctrl POWER FAIL under {heavy}: {mi}"


def stage_p2test(args, inner_tsv, p2_test_tsv):
    """Phase 2 test face: winner x 4 folds x h{30,60} with full battery.
    v5 C00 test battery is NOT refit (cited from Phase 1 results_topq.tsv
    by the gate); junk C00 IS fit here (8 cells, asserted vs the round-3
    literals) because Phase 1 regenerates no junk cell. A winner with a
    frozen literal (S36/H22...) is asserted bit-identical too."""
    pv = args.pv
    winner, med, _ = p2_select_winner(inner_tsv, pv)
    _, close, feats = g3.load_dev(pv)
    cids = [winner] + (["C00"] if pv == "junk" else [])
    done = set()
    if args.resume and os.path.exists(p2_test_tsv):
        df = pd.read_csv(p2_test_tsv, sep="\t")
        done = {(p, c, int(h), int(k)) for p, c, h, k in
                zip(df.pv, df.config, df.horizon, df.fold)}
    for h in h7.TEST_HS:
        r = g3.forward_return(close, h)
        for k in g3.FOLDS:
            tr, te = h8.fold_rows(k, pv)
            for cid in cids:
                if (pv, cid, h, k) in done:
                    continue
                fit = fit_full(feats, r, tr, te, h8.cfg_kwargs(cid))
                frozen = FROZEN_TEST.get((pv, cid))
                ref = frozen[(h, k)] if frozen else "nan"
                if frozen:
                    assert g3._f(fit["sic"], 5) == ref, \
                        (f"bit-identical FAIL {pv} {cid} h{h} f{k}: "
                         f"{g3._f(fit['sic'], 5)} != {ref}")
                print(f"    [{pv} p2test {cid} h{h} f{k}] "
                      f"sic={fit['sic']:+.5f}"
                      + (f" == frozen {ref} OK" if frozen else "")
                      + f" ({fit['secs']:.0f}s)", flush=True)
                taus = tail_taus(fit["clf"], feats, r, tr)
                write_battery_rows(p2_test_tsv, pv, cid, h, k, fit, taus,
                                   ref)


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True,
                    choices=["smoke", "regen", "null", "p2a", "p2b",
                             "p2test"])
    ap.add_argument("--pv", default="v5", choices=["v3", "v5", "junk"],
                    help="carrier for regen (v3/v5) and p2 stages "
                         "(v5/junk); smoke/null ignore this flag")
    ap.add_argument("--topq-metrics", action="store_true",
                    help="append battery rows + persist anchor npz in "
                         "regen (default path = bit-identical asserts "
                         "only, byte-identical with the prior rounds)")
    ap.add_argument("--out-dir", default=OUT_DIR)
    ap.add_argument("--symbol", default=g3.ps.PROBE_SYMBOL,
                    help="probe symbol (resolved at import; see g3)")
    ap.add_argument("--resume", action="store_true",
                    help="skip rows already present in the stage's TSV")
    args = ap.parse_args()

    topq_tsv = os.path.join(args.out_dir, "results_topq.tsv")
    null_tsv = os.path.join(args.out_dir, "results_null.tsv")
    inner_tsv = os.path.join(args.out_dir, "results_p2_inner.tsv")
    p2_test_tsv = os.path.join(args.out_dir, "results_p2_test.tsv")

    t0 = time.time()
    if args.stage == "smoke":
        stage_smoke(args)
    elif args.stage == "regen":
        if args.topq_metrics:
            h7.ensure_tsv(topq_tsv, TOPQ_COLUMNS)
        stage_regen(args, topq_tsv)
    elif args.stage == "null":
        h7.ensure_tsv(null_tsv, NULL_COLUMNS)
        stage_null(args, null_tsv)
    elif args.stage == "p2a":
        h7.ensure_tsv(inner_tsv, P2_INNER_COLUMNS)
        stage_p2a(args, inner_tsv)
    elif args.stage == "p2b":
        stage_p2b(args, inner_tsv)
    elif args.stage == "p2test":
        h7.ensure_tsv(p2_test_tsv, TOPQ_COLUMNS)
        stage_p2test(args, inner_tsv, p2_test_tsv)
    print(f"\n[done] {args.stage} total {(time.time()-t0)/60:.1f} min",
          flush=True)


if __name__ == "__main__":
    sys.exit(main())
