"""Stages s1 and s1t of gbdt_extremum_probe.

Moved verbatim out of gbdt_extremum_probe.py (file-size split, no behaviour
change); gbdt_extremum_probe re-exports every name defined here.
"""
from __future__ import annotations

import os
import time


import numpy as np
import pandas as pd

import gbdt_3class_probe as g3      # frozen: folds, purge, npy path, _f
import gbdt_hgbparam_probe as h7    # frozen: TSV helpers
import gbdt_execdom_probe as x10    # frozen: v3_arr

from gbdt_extremum_core import (  # noqa: E402
    OUT_DIR,
    THETA,
    W_GRID,
    H_FIX,
    MAKER,
    TAKER,
    N_DRAWS,
    NULL_SEED,
    build_labels,
    gross_bps,
    trailing_rv_global,
    _q,
    spearman_z,
    _null_draw_meds,
)


# -------------------------------------------------------------- stage 1
# Pre-registered BEFORE any training result (design decisions E/F/G;
# the details below are the named pinning of the frozen coarse spec):
#   * 6 distinct label problems (DEF3 labels are W-invariant -> ONE
#     model, hW economics evaluated at all three W arms): 6 x 4 folds
#     = 24 fits, exactly the frozen cap. HGB C00 (g3.HGB_KW), 3-class
#     native, NO oversampling / class weighting (L-3C01/02/05).
#   * split: inner-train 343,560 / purge 1,440 / inner-val 115,000
#     (h7 literals; R-TH01 held-out selection protocol). Label lookahead
#     and all exits stay inside the fold purge (asserted) — test face
#     zero-touch; the one-shot test verification of surviving cells is a
#     LATER named stage, not here.
#   * score s = p(min) - p(max); side = sign(s); strength = |s|.
#   * statistical GT (inner-val): rank IC(s, y) vs 200 circular
#     label-roll nulls (offset >= 1440); partial IC controlling the
#     signed r_W rank (DEF3 control W = 240, named) via the partial-corr
#     formula, same rolls; r_W-quintile stratified IC (median of bins).
#     PASS := med4(ic) > med4(roll p95) AND med4(partial) > med4(partial
#     roll p95) AND med4(strat_med) > 0.
#   * selection (L-TQ01/L-XD01 -> R-TH01 min-tau capacity-first rule,
#     held-out face): tau* = min{tau in 0.00:0.95:0.01 on |s| :
#     inner-val cluster-dedup med net@mk2 (h60 arm) >= +10 bps and
#     n_clu >= 200}; per fold; no tau -> economic FAIL for that fold.
#   * economic GT (inner-val at tau*): cluster-dedup entries, arms
#     {h60, hW} x {mk2, tk10}, vol-matched off-selected null (200 draws,
#     per-cell seeds) + capacity-only control; PRIMARY = h60@mk2;
#     PASS := real med4 > 0 AND > volmatch p99 (p95 dual-reported,
#     [p95,p99) = named grey).
S1_PROBLEMS = [("DEF1", 30), ("DEF1", 240), ("DEF1", 1440),
               ("DEF2", 30), ("DEF2", 240), ("DEF3", 0)]
S1_ECON_W = {("DEF1", 30): [30], ("DEF1", 240): [240],
             ("DEF1", 1440): [1440], ("DEF2", 30): [30],
             ("DEF2", 240): [240], ("DEF3", 0): [30, 240, 1440]}
S1_CTRL_W = 240                     # DEF3 stat-control horizon (named)
TAU_GRID = np.round(np.arange(0.0, 0.951, 0.01), 2)
TAU_NET_MIN, TAU_MIN_CLU = 10.0, 200
N_ROLLS = 200
S1_SEED = NULL_SEED + 1

S1STAT_COLS = ["def", "W", "fold", "n_iv", "ic", "ic_roll_p95",
               "partial_ic", "partial_roll_p95", "strat_med_ic",
               "ic_insample"]
S1TAU_COLS = ["def", "W", "fold", "tau_star", "n_clu", "long_frac",
              "med_net_mk2_h60", "med_lo", "med_hi"]
S1FR_COLS = ["def", "W", "fold", "tau", "n_clu", "med_net_mk2_h60",
             "long_frac"]
# S1b (named amendment, tightening only): the S1 econ readout lives on
# the same face that selected tau* (min-tau stopping rule -> med ~ +10
# by construction; L-XD01). S1b splits the inner-val with the
# exit_oracle decision-E literals — select tau on A (n_clu >= 100,
# med >= +10), verify on B (real + vol-matched off-selected null).
# Valid fold := tau_A found AND n_clu_B >= 100; gate needs >= 3 valid
# folds and comb real > 0 and > vm p99 (p95 dual, grey named).
S1B_A_LEN, S1B_PURGE = 56_780, 1_440
S1B_B0 = S1B_A_LEN + S1B_PURGE
S1B_MIN_CLU = 100
S1B_COLS = ["def", "W", "fold", "tau_A", "n_clu_A", "med_A", "arm",
            "cost", "null_type", "n_clu_B", "real_B", "p50", "p95",
            "p99", "n_draws"]
S1ECON_COLS = ["def", "W", "arm", "cost", "null_type", "level", "n_clu",
               "real", "p50", "p95", "p99", "n_draws"]


def _sel_clusters(ival0, s, tau):
    """Cluster-dedup entries on the inner-val face at |s| >= tau.
    Returns absolute rows and sides (sign of s at the cluster head)."""
    m = (np.abs(s) >= tau) & (s != 0)
    idx = np.flatnonzero(m)
    if not len(idx):
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
    first = np.concatenate([[True], np.diff(idx) > 1])
    rel = idx[first]
    return ival0 + rel, np.sign(s[rel]).astype(np.int64)


def _partial_corr(r_sy, r_sc, r_yc):
    den = np.sqrt((1.0 - r_sc ** 2) * (1.0 - r_yc ** 2))
    return (r_sy - r_sc * r_yc) / den if den > 0 else float("nan")


def stage_s1(args):
    from sklearn.ensemble import HistGradientBoostingClassifier

    fast = args.fast
    sfx = "_fast" if fast else ""
    hgb_kw = dict(g3.FAST_KW, random_state=42) if fast else dict(g3.HGB_KW)
    n_rolls = 20 if fast else N_ROLLS
    n_draws = 20 if fast else N_DRAWS
    problems = ([("DEF1", 30), ("DEF3", 0)] if fast else S1_PROBLEMS)
    folds = [0] if fast else g3.FOLDS

    p_st = os.path.join(OUT_DIR, f"results_s1_stat{sfx}.tsv")
    p_ta = os.path.join(OUT_DIR, f"results_s1_tau{sfx}.tsv")
    p_ec = os.path.join(OUT_DIR, f"results_s1_econ{sfx}.tsv")
    p_fr = os.path.join(OUT_DIR, f"results_s1_taufrontier{sfx}.tsv")
    p_sb = os.path.join(OUT_DIR, f"results_s1b{sfx}.tsv")
    for p, cols in ((p_st, S1STAT_COLS), (p_ta, S1TAU_COLS),
                    (p_ec, S1ECON_COLS), (p_fr, S1FR_COLS),
                    (p_sb, S1B_COLS)):
        if os.path.exists(p):
            os.remove(p)
        h7.ensure_tsv(p, cols)

    arr = x10.v3_arr()
    logc = np.log(np.asarray(arr[:g3.DEV_END, 4], dtype=np.float64))
    rv = trailing_rv_global(logc)
    labs = build_labels(logc, THETA)
    lab_of = {pr: labs[(pr[0], pr[1] if pr[0] != "DEF3" else 30)]
              for pr in S1_PROBLEMS}
    g_arm = {H_FIX: gross_bps(logc, H_FIX)}
    for w in W_GRID:
        g_arm[w] = gross_bps(logc, w)

    real_med = {}
    draw_med = {}
    n_clu_pf = {}
    s1b_real, s1b_draw, s1b_meta = {}, {}, {}

    for k in folds:
        tr, _ = g3.fold_rows(k)
        itr = tr[:h7.INNER_TRAIN]
        ival = tr[h7.INNER_TRAIN + g3.PURGE:]
        assert len(ival) == h7.INNER_VAL
        # every exit/lookahead from the inner-val tail stays inside the
        # fold purge -> test face zero-touch
        assert int(ival[-1]) + max(W_GRID) \
            <= int(tr[0]) + g3.TRAIN_LEN + g3.PURGE - 1
        X_itr = np.asarray(arr[itr[0]:itr[-1] + 1, 5:], dtype=np.float32)
        X_iv = np.asarray(arr[ival[0]:ival[-1] + 1, 5:], dtype=np.float32)
        iv0 = int(ival[0])
        n_iv = len(ival)

        for pr in problems:
            d, w = pr
            t_f = time.time()
            lab = lab_of[pr]
            y_itr = lab[itr[0]:itr[-1] + 1].astype(np.int64)
            y_iv = lab[iv0:iv0 + n_iv].astype(np.int64)
            clf = HistGradientBoostingClassifier(**hgb_kw)
            clf.fit(X_itr, y_itr)
            assert list(clf.classes_) == [-1, 0, 1], clf.classes_
            p_iv = clf.predict_proba(X_iv)
            s = p_iv[:, 2] - p_iv[:, 0]
            p_itr = clf.predict_proba(X_itr)
            s_itr = p_itr[:, 2] - p_itr[:, 0]

            # ---- statistical GT
            s_z = spearman_z(s)
            y_z = spearman_z(y_iv.astype(np.float64))
            w_ctrl = S1_CTRL_W if d == "DEF3" else w
            c_z = spearman_z(g_arm[w_ctrl][iv0:iv0 + n_iv])
            ic = float(s_z @ y_z) / n_iv
            r_sc = float(s_z @ c_z) / n_iv
            rng = np.random.default_rng(
                [S1_SEED, S1_PROBLEMS.index(pr), k, 99])
            offs = rng.integers(g3.PURGE, n_iv - g3.PURGE, size=n_rolls)
            ic_roll = np.empty(n_rolls)
            pic_roll = np.empty(n_rolls)
            for j, off in enumerate(offs):
                y_r = np.roll(y_z, int(off))
                r_sy = float(s_z @ y_r) / n_iv
                r_yc = float(y_r @ c_z) / n_iv
                ic_roll[j] = r_sy
                pic_roll[j] = _partial_corr(r_sy, r_sc, r_yc)
            r_yc0 = float(y_z @ c_z) / n_iv
            pic = _partial_corr(ic, r_sc, r_yc0)
            ctrl = g_arm[w_ctrl][iv0:iv0 + n_iv]
            qs = np.quantile(ctrl, [0.2, 0.4, 0.6, 0.8])
            bins = np.searchsorted(qs, ctrl)
            strat = []
            for b in range(5):
                m = bins == b
                if m.sum() > 100:
                    sz_b = spearman_z(s[m])
                    yz_b = spearman_z(y_iv[m].astype(np.float64))
                    strat.append(float(sz_b @ yz_b) / int(m.sum()))
            ic_is = float(spearman_z(s_itr)
                          @ spearman_z(y_itr.astype(np.float64))) / len(itr)
            h7.write_row(p_st, [d, w, f"f{k}", n_iv,
                                g3._f(ic, 4), g3._f(_q(ic_roll, 95), 4),
                                g3._f(pic, 4), g3._f(_q(pic_roll, 95), 4),
                                g3._f(float(np.median(strat)), 4),
                                g3._f(ic_is, 4)])

            # ---- selection: min-tau capacity-first (R-TH01 rule)
            g60 = g_arm[H_FIX]
            tau_star, med_star, n_star, lf_star = \
                float("nan"), float("nan"), 0, float("nan")
            med_by_tau = {}
            # NOTE: n_clu vs tau is hump-shaped (tau=0 selects nearly every
            # bar -> ONE giant cluster), so the grid is scanned in full;
            # the only early exit is an empty selection (monotone in tau).
            # tau* = min{tau: med >= +10 AND n_clu >= 200} — rule unchanged.
            for tau in TAU_GRID:
                pos, side = _sel_clusters(iv0, s, tau)
                if not len(pos):
                    break
                med = float(np.median(side * g60[pos])) - MAKER
                med_by_tau[tau] = (med, len(pos))
                h7.write_row(p_fr, [d, w, f"f{k}", g3._f(tau, 2),
                                    len(pos), g3._f(med, 2),
                                    g3._f(float((side > 0).mean()), 3)])
                if np.isnan(tau_star) and len(pos) >= TAU_MIN_CLU \
                        and med >= TAU_NET_MIN:
                    tau_star = float(tau)
                    med_star, n_star = med, len(pos)
                    lf_star = float((side > 0).mean())
            lo = med_by_tau.get(round(tau_star - 0.01, 2),
                                (float("nan"),))[0] \
                if np.isfinite(tau_star) else float("nan")
            hi = med_by_tau.get(round(tau_star + 0.01, 2),
                                (float("nan"),))[0] \
                if np.isfinite(tau_star) else float("nan")
            h7.write_row(p_ta, [d, w, f"f{k}",
                                g3._f(tau_star, 2), n_star,
                                g3._f(lf_star, 3), g3._f(med_star, 2),
                                g3._f(lo, 2), g3._f(hi, 2)])

            # ---- economic GT at tau* (skip if selection failed)
            if np.isfinite(tau_star):
                pos, side = _sel_clusters(iv0, s, tau_star)
            else:
                pos = np.zeros(0, dtype=np.int64)
                side = np.zeros(0, dtype=np.int64)
            n_clu_pf[(pr, k)] = len(pos)
            # off pool excludes EVERY selected bar (not just cluster heads)
            sel_rel = ((np.abs(s) >= tau_star) & (s != 0)) \
                if np.isfinite(tau_star) else np.zeros(n_iv, dtype=bool)
            off_pool = ival[(~sel_rel) & np.isfinite(rv[iv0:iv0 + n_iv])]
            arms = [(H_FIX, "h60")] + [(wx, f"hW{wx}")
                                       for wx in S1_ECON_W[pr]]
            for harm, hlab in arms:
                g_h = g_arm[harm]
                real_med.setdefault((pr, hlab), np.full(
                    len(g3.FOLDS), np.nan))[k] = \
                    float(np.median(side * g_h[pos])) if len(pos) \
                    else float("nan")
                for null_type in ("volmatch", "capacity"):
                    meds = _null_draw_meds(
                        off_pool, pos, side, rv, g_h,
                        (d, w if d != "DEF3" else harm), k, null_type,
                        n_draws=n_draws)
                    draw_med.setdefault(
                        (pr, hlab, null_type),
                        np.full((n_draws, len(g3.FOLDS)), np.nan))[:, k] \
                        = meds
            # ---- S1b: A/B hardening inside the inner-val
            sA, sB = s[:S1B_A_LEN], s[S1B_B0:]
            ivB0 = iv0 + S1B_B0
            tau_A, nA, mA = float("nan"), 0, float("nan")
            for tau in TAU_GRID:
                pA, dA = _sel_clusters(iv0, sA, tau)
                if not len(pA):
                    break
                if len(pA) < S1B_MIN_CLU:
                    continue
                mm = float(np.median(dA * g60[pA])) - MAKER
                if mm >= TAU_NET_MIN:
                    tau_A, nA, mA = float(tau), len(pA), mm
                    break
            if np.isfinite(tau_A):
                posB, sideB = _sel_clusters(ivB0, sB, tau_A)
            else:
                posB = np.zeros(0, dtype=np.int64)
                sideB = np.zeros(0, dtype=np.int64)
            s1b_meta[(pr, k)] = (tau_A, nA, mA, len(posB))
            selB = ((np.abs(sB) >= tau_A) & (sB != 0)) \
                if np.isfinite(tau_A) else np.zeros(len(sB), dtype=bool)
            rvB = rv[ivB0:iv0 + n_iv]
            offB = (ivB0 + np.flatnonzero((~selB) & np.isfinite(rvB)))
            for harm, hlab in arms:
                g_h = g_arm[harm]
                s1b_real.setdefault((pr, hlab), np.full(
                    len(g3.FOLDS), np.nan))[k] = \
                    float(np.median(sideB * g_h[posB])) \
                    if len(posB) >= S1B_MIN_CLU else float("nan")
                for null_type in ("volmatch", "capacity"):
                    meds = (_null_draw_meds(
                        offB, posB, sideB, rv, g_h,
                        (d, (w if d != "DEF3" else harm) + 7000), k,
                        null_type, n_draws=n_draws)
                        if len(posB) >= S1B_MIN_CLU
                        else np.full(n_draws, np.nan))
                    s1b_draw.setdefault(
                        (pr, hlab, null_type),
                        np.full((n_draws, len(g3.FOLDS)), np.nan))[:, k] \
                        = meds
            print(f"[s1] f{k} {d} W={w} fit+GT done "
                  f"({time.time() - t_f:.0f}s; ic {ic:+.4f}, "
                  f"tau* {tau_star}, n_clu {len(pos)}; "
                  f"s1b tauA {tau_A}, nB {len(posB)})", flush=True)
        del X_itr, X_iv

    # ---- combined econ rows
    for pr in problems:
        d, w = pr
        arms = [(H_FIX, "h60")] + [(wx, f"hW{wx}") for wx in S1_ECON_W[pr]]
        for _, hlab in arms:
            rm = real_med[(pr, hlab)]
            for null_type in ("volmatch", "capacity"):
                dm = draw_med[(pr, hlab, null_type)]
                for cost, clab in ((MAKER, "mk2"), (TAKER, "tk10")):
                    for k in folds:
                        h7.write_row(p_ec, [
                            d, w, hlab, clab, null_type, f"f{k}",
                            n_clu_pf.get((pr, k), 0),
                            g3._f(rm[k] - cost, 2),
                            g3._f(_q(dm[:, k], 50) - cost, 2),
                            g3._f(_q(dm[:, k], 95) - cost, 2),
                            g3._f(_q(dm[:, k], 99) - cost, 2), n_draws])
                    comb = np.nanmedian(dm[:, folds], axis=1)
                    fin = comb[np.isfinite(comb)]
                    h7.write_row(p_ec, [
                        d, w, hlab, clab, null_type, "comb",
                        int(np.median([n_clu_pf.get((pr, k), 0)
                                       for k in folds])),
                        g3._f(float(np.nanmedian(rm[folds])) - cost, 2),
                        g3._f(_q(fin, 50) - cost, 2),
                        g3._f(_q(fin, 95) - cost, 2),
                        g3._f(_q(fin, 99) - cost, 2), n_draws])
    # ---- S1b rows (per fold + comb; valid fold := tau_A found and
    # n_clu_B >= S1B_MIN_CLU; comb n_clu_B column = number of valid folds)
    for pr in problems:
        d, w = pr
        arms = [(H_FIX, "h60")] + [(wx, f"hW{wx}") for wx in S1_ECON_W[pr]]
        for _, hlab in arms:
            rm = s1b_real[(pr, hlab)]
            for null_type in ("volmatch", "capacity"):
                dm = s1b_draw[(pr, hlab, null_type)]
                for cost, clab in ((MAKER, "mk2"), (TAKER, "tk10")):
                    for k in folds:
                        tau_A, nA, mA, nB = s1b_meta[(pr, k)]
                        h7.write_row(p_sb, [
                            d, w, f"f{k}", g3._f(tau_A, 2), nA,
                            g3._f(mA, 2), hlab, clab, null_type, nB,
                            g3._f(rm[k] - cost, 2),
                            g3._f(_q(dm[:, k], 50) - cost, 2),
                            g3._f(_q(dm[:, k], 95) - cost, 2),
                            g3._f(_q(dm[:, k], 99) - cost, 2), n_draws])
                    valid = np.isfinite(rm[folds])
                    comb = np.nanmedian(dm[:, folds], axis=1)
                    fin = comb[np.isfinite(comb)]
                    h7.write_row(p_sb, [
                        d, w, "comb", "nan", 0, "nan", hlab, clab,
                        null_type, int(valid.sum()),
                        g3._f(float(np.nanmedian(rm[folds])) - cost, 2),
                        g3._f(_q(fin, 50) - cost, 2),
                        g3._f(_q(fin, 95) - cost, 2),
                        g3._f(_q(fin, 99) - cost, 2), n_draws])
    print(f"[s1] all TSVs written (fast={fast}) -> " + OUT_DIR, flush=True)


# ------------------------------------------------------------- stage s1t
# ONE-SHOT NAMED TEST VERIFICATION (design decision F: "test 面單點驗證,
# 消耗記名"). Pre-registered BEFORE any test row is read:
#   * problems = the S1b A/B-hardened PASS list ONLY (frozen input):
#     DEF1xW240 / DEF2xW30 / DEF2xW240.
#   * tau per fold = results_s1_tau.tsv literal (full-inner-val min-tau
#     rule; NO re-selection; folds without tau* are excluded & recorded).
#   * model = the S1 inner-train fit re-instantiated (12 fits,
#     bit-identical; anchor: the recomputed inner-val IC must equal the
#     stat-TSV literal to 5e-5, else abort).
#   * readout: |s| >= tau clusters on the test face; entries whose
#     h-exit crosses DEV_END are dropped (count recorded); arms
#     {h60, hW} x {mk2, tk10}; cluster med/Q1/mean; vol-matched +
#     capacity nulls (200 draws, fresh seed family 9000+).
#   * direction-overlap readout: spearman(s, npz direction score) on
#     inner-val and test faces (published round-9/11 streams; recorded,
#     not gated).
#   * verdict (pre-registered): per problem, folds-with-tau >= 3 AND
#     med-over-folds(test med net@mk2 h60) > 0 AND > vm p99 (p95 grey).
#   * ZERO selection feedback; the stage REFUSES to run if its output
#     TSV already exists (single-consumption enforcement).
S1T_PROBLEMS = [("DEF1", 240), ("DEF2", 30), ("DEF2", 240)]
S1T_SEED_BASE = 9000


def stage_s1t(args):
    from sklearn.ensemble import HistGradientBoostingClassifier

    p_out = os.path.join(OUT_DIR, "results_s1t.tsv")
    p_cor = os.path.join(OUT_DIR, "results_s1t_corr.tsv")
    assert not os.path.exists(p_out), \
        "results_s1t.tsv exists — one-shot test consumption already spent"

    # pre-flight (BEFORE the one-shot TSV is created): npz stream shapes,
    # tau/stat literals present for every (problem, fold)
    ta_pf = pd.read_csv(os.path.join(OUT_DIR, "results_s1_tau.tsv"),
                        sep="\t")
    st_pf = pd.read_csv(os.path.join(OUT_DIR, "results_s1_stat.tsv"),
                        sep="\t")
    for k in g3.FOLDS:
        _, te_pf = g3.fold_rows(k)
        z_pf = x10.load_npz(H_FIX, k)
        assert len(z_pf["p_iv"]) == h7.INNER_VAL, (k, len(z_pf["p_iv"]))
        # test stream keeps label-valid rows only (f3 tail short of 58);
        # aligned via pos below, so require pos-in-range + equal length
        assert len(z_pf["p"]) == len(z_pf["pos"]), k
        assert z_pf["pos"][0] >= te_pf[0] and z_pf["pos"][-1] <= te_pf[-1]
        for d_, w_ in S1T_PROBLEMS:
            assert len(ta_pf[(ta_pf["def"] == d_) & (ta_pf["W"] == w_)
                             & (ta_pf["fold"] == f"f{k}")]) == 1
            assert len(st_pf[(st_pf["def"] == d_) & (st_pf["W"] == w_)
                             & (st_pf["fold"] == f"f{k}")]) == 1

    h7.ensure_tsv(p_out, ["def", "W", "fold", "tau", "n_clu", "n_drop",
                          "arm", "cost", "null_type", "real", "p50",
                          "p95", "p99", "n_draws"])
    h7.ensure_tsv(p_cor, ["def", "W", "fold", "ic_iv_recomputed",
                          "ic_anchor_ok", "corr_dir_iv", "corr_dir_te"])

    ta = pd.read_csv(os.path.join(OUT_DIR, "results_s1_tau.tsv"),
                     sep="\t")
    st = pd.read_csv(os.path.join(OUT_DIR, "results_s1_stat.tsv"),
                     sep="\t")
    arr = x10.v3_arr()
    logc = np.log(np.asarray(arr[:g3.DEV_END, 4], dtype=np.float64))
    rv = trailing_rv_global(logc)
    labs = build_labels(logc, THETA)
    g_arm = {H_FIX: gross_bps(logc, H_FIX)}
    for w in W_GRID:
        g_arm[w] = gross_bps(logc, w)

    real_med, draw_med, n_clu_pf = {}, {}, {}
    for k in g3.FOLDS:
        tr, te = g3.fold_rows(k)
        itr = tr[:h7.INNER_TRAIN]
        ival = tr[h7.INNER_TRAIN + g3.PURGE:]
        iv0, n_iv = int(ival[0]), len(ival)
        te0, n_te = int(te[0]), len(te)
        X_itr = np.asarray(arr[itr[0]:itr[-1] + 1, 5:], dtype=np.float32)
        X_iv = np.asarray(arr[iv0:iv0 + n_iv, 5:], dtype=np.float32)
        X_te = np.asarray(arr[te0:te0 + n_te, 5:], dtype=np.float32)
        z = x10.load_npz(H_FIX, k)
        dir_iv = z["p_iv"][:, -1] - z["p_iv"][:, 0]
        # align the (label-valid-rows-only) test stream onto te via pos
        te_rel = (z["pos"] - te0).astype(np.int64)
        dir_te = np.full(n_te, np.nan)
        dir_te[te_rel] = z["p"][:, -1] - z["p"][:, 0]
        te_fin = np.isfinite(dir_te)

        for pr in S1T_PROBLEMS:
            d, w = pr
            row_t = ta[(ta["def"] == d) & (ta["W"] == w)
                       & (ta["fold"] == f"f{k}")].iloc[0]
            tau = float(row_t["tau_star"])
            lab = labs[(d, w)]
            clf = HistGradientBoostingClassifier(**g3.HGB_KW)
            clf.fit(X_itr, lab[itr[0]:itr[-1] + 1].astype(np.int64))
            p_iv = clf.predict_proba(X_iv)
            s_iv = p_iv[:, 2] - p_iv[:, 0]
            ic_re = float(spearman_z(s_iv) @ spearman_z(
                lab[iv0:iv0 + n_iv].astype(np.float64))) / n_iv
            ic_lit = float(st[(st["def"] == d) & (st["W"] == w)
                              & (st["fold"] == f"f{k}")].iloc[0]["ic"])
            ok = abs(ic_re - ic_lit) < 5e-5
            assert ok, (d, w, k, ic_re, ic_lit)
            p_te = clf.predict_proba(X_te)
            s_te = p_te[:, 2] - p_te[:, 0]
            c_iv = float(spearman_z(s_iv) @ spearman_z(dir_iv)) / n_iv
            n_fin = int(te_fin.sum())
            c_te = float(spearman_z(s_te[te_fin])
                         @ spearman_z(dir_te[te_fin])) / n_fin
            h7.write_row(p_cor, [d, w, f"f{k}", g3._f(ic_re, 4), int(ok),
                                 g3._f(c_iv, 4), g3._f(c_te, 4)])
            if not np.isfinite(tau):
                n_clu_pf[(pr, k)] = -1          # fold excluded (no tau*)
                continue
            pos, side = _sel_clusters(te0, s_te, tau)
            sel_rel = (np.abs(s_te) >= tau) & (s_te != 0)
            for harm, hlab in ((H_FIX, "h60"), (w, f"hW{w}")):
                g_h = g_arm[harm]
                keep = np.isfinite(g_h[pos])
                n_drop = int((~keep).sum())
                pk, sk = pos[keep], side[keep]
                n_clu_pf[(pr, k)] = len(pk)
                offm = (~sel_rel) & np.isfinite(rv[te0:te0 + n_te]) \
                    & np.isfinite(g_h[te0:te0 + n_te])
                off = te0 + np.flatnonzero(offm)
                real_med.setdefault((pr, hlab), np.full(
                    len(g3.FOLDS), np.nan))[k] = \
                    float(np.median(sk * g_h[pk])) if len(pk) else \
                    float("nan")
                for null_type in ("volmatch", "capacity"):
                    meds = _null_draw_meds(
                        off, pk, sk, rv, g_h,
                        (d, S1T_SEED_BASE + harm), k, null_type)
                    draw_med.setdefault(
                        (pr, hlab, null_type),
                        np.full((N_DRAWS, len(g3.FOLDS)), np.nan))[:, k] \
                        = meds
                # per-fold rows
                rm = real_med[(pr, hlab)][k]
                for null_type in ("volmatch", "capacity"):
                    dm = draw_med[(pr, hlab, null_type)][:, k]
                    for cost, clab in ((MAKER, "mk2"), (TAKER, "tk10")):
                        h7.write_row(p_out, [
                            d, w, f"f{k}", g3._f(tau, 2), len(pk),
                            n_drop, hlab, clab, null_type,
                            g3._f(rm - cost, 2),
                            g3._f(_q(dm, 50) - cost, 2),
                            g3._f(_q(dm, 95) - cost, 2),
                            g3._f(_q(dm, 99) - cost, 2), N_DRAWS])
            print(f"[s1t] f{k} {d} W={w} test read done (tau {tau}, "
                  f"n_clu {n_clu_pf[(pr, k)]})", flush=True)
        del X_itr, X_iv, X_te

    for pr in S1T_PROBLEMS:
        d, w = pr
        for hlab in ("h60", f"hW{w}"):
            if (pr, hlab) not in real_med:
                continue
            rm = real_med[(pr, hlab)]
            for null_type in ("volmatch", "capacity"):
                dm = draw_med[(pr, hlab, null_type)]
                comb = np.nanmedian(dm, axis=1)
                fin = comb[np.isfinite(comb)]
                for cost, clab in ((MAKER, "mk2"), (TAKER, "tk10")):
                    h7.write_row(p_out, [
                        d, w, "comb", "nan",
                        int(np.isfinite(rm).sum()), 0, hlab, clab,
                        null_type,
                        g3._f(float(np.nanmedian(rm)) - cost, 2),
                        g3._f(_q(fin, 50) - cost, 2),
                        g3._f(_q(fin, 95) - cost, 2),
                        g3._f(_q(fin, 99) - cost, 2), N_DRAWS])
    print("[s1t] one-shot test verification written -> " + p_out,
          flush=True)
