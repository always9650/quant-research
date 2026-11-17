"""Stages ortho and supp of gbdt_extremum_probe.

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
    build_labels,
    gross_bps,
    trailing_rv_global,
    _q,
    spearman_z,
    _null_draw_meds,
)

from gbdt_extremum_s1 import (  # noqa: E402
    _sel_clusters,
    S1T_PROBLEMS,
)


# ------------------------------------------------------------ stage ortho
# R-XT01 x R-TH01 orthogonalization round (design_ortho.md, FROZEN
# 2026-07-23). Inner-val face ONLY — zero test consumption, zero new
# selection freedom (tau_XT = results_s1_tau.tsv literal, tau_TH =
# R-TH01 literal; every subset derived deterministically). Readouts
# R1-R5 pre-registered; vol-matched nulls only; 12 anchored refits;
# s_iv streams saved under preds/ (not committed) for zero-fit reuse.
TAU_TH = {0: 0.700, 1: 0.480, 2: 0.620, 3: 0.600}   # R-TH01 literal
ORTHO_SEED_W = 8000          # seed cell code base (design_ortho, frozen)
ORTHO_SUBSETS = ["XT", "TH", "XT_and_TH", "XT_not_TH", "TH_not_XT",
                 "UNION", "RESID", "TH_capmatch"]
ORTHO_MIN_CLU = 50           # design_ortho: stats NaN below this


def _mask_clusters(iv0, m, side_bar):
    """Cluster heads of a relative bar mask; sides taken at the head."""
    idx = np.flatnonzero(m)
    if not len(idx):
        return (np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64))
    first = np.concatenate([[True], np.diff(idx) > 1])
    rel = idx[first]
    return iv0 + rel, np.sign(side_bar[rel]).astype(np.int64)


def _clu_hit_frac(m_a, m_b):
    """Fraction of m_a's clusters containing >= 1 m_b bar (runs are
    consecutive, so in-cluster bars are exactly the run's bars)."""
    idx = np.flatnonzero(m_a)
    if not len(idx):
        return float("nan")
    heads = np.flatnonzero(np.concatenate([[True], np.diff(idx) > 1]))
    hits = np.add.reduceat(m_b[idx].astype(np.int64), heads)
    return float((hits > 0).mean())


def stage_ortho(args):
    from sklearn.ensemble import HistGradientBoostingClassifier

    p_ov = os.path.join(OUT_DIR, "results_ortho_overlap.tsv")
    p_oe = os.path.join(OUT_DIR, "results_ortho_econ.tsv")
    for p, cols in ((p_ov, ["def", "W", "fold", "n_bar_xt", "n_bar_th",
                            "jaccard", "p_xt_given_th", "p_th_given_xt",
                            "n_clu_xt", "n_clu_th", "xtclu_hit_th",
                            "thclu_hit_xt", "side_agree"]),
                    (p_oe, ["def", "W", "fold", "subset", "cost",
                            "n_clu", "med", "q1", "mean", "p50", "p95",
                            "p99", "n_draws"])):
        if os.path.exists(p):
            os.remove(p)
        h7.ensure_tsv(p, cols)
    pred_dir = os.path.join(OUT_DIR, "preds")
    os.makedirs(pred_dir, exist_ok=True)

    ta = pd.read_csv(os.path.join(OUT_DIR, "results_s1_tau.tsv"),
                     sep="\t")
    st = pd.read_csv(os.path.join(OUT_DIR, "results_s1_stat.tsv"),
                     sep="\t")
    arr = x10.v3_arr()
    logc = np.log(np.asarray(arr[:g3.DEV_END, 4], dtype=np.float64))
    rv = trailing_rv_global(logc)
    labs = build_labels(logc, THETA)
    g60 = gross_bps(logc, H_FIX)

    econ_med = {}          # (pr, subset, cost) -> per-fold med
    for k in g3.FOLDS:
        tr, _ = g3.fold_rows(k)
        itr = tr[:h7.INNER_TRAIN]
        ival = tr[h7.INNER_TRAIN + g3.PURGE:]
        iv0, n_iv = int(ival[0]), len(ival)
        z = x10.load_npz(H_FIX, k)
        assert len(z["p_iv"]) == n_iv and int(z["pos_iv"][0]) == iv0
        sd = z["p_iv"][:, -1] - z["p_iv"][:, 0]
        sgn = np.sign(sd).astype(np.int64)
        p_side = np.where(sd > 0, z["p_iv"][:, -1], z["p_iv"][:, 0])
        m_th = (p_side >= TAU_TH[k]) & (sgn != 0)
        rv_iv_fin = np.isfinite(rv[iv0:iv0 + n_iv])
        X_itr = np.asarray(arr[itr[0]:itr[-1] + 1, 5:], dtype=np.float32)
        X_iv = np.asarray(arr[iv0:iv0 + n_iv, 5:], dtype=np.float32)

        for pi, pr in enumerate(S1T_PROBLEMS):
            d, w = pr
            t_f = time.time()
            lab = labs[(d, w)]
            clf = HistGradientBoostingClassifier(**g3.HGB_KW)
            clf.fit(X_itr, lab[itr[0]:itr[-1] + 1].astype(np.int64))
            p_iv = clf.predict_proba(X_iv)
            s = p_iv[:, 2] - p_iv[:, 0]
            ic_re = float(spearman_z(s) @ spearman_z(
                lab[iv0:iv0 + n_iv].astype(np.float64))) / n_iv
            ic_lit = float(st[(st["def"] == d) & (st["W"] == w)
                              & (st["fold"] == f"f{k}")].iloc[0]["ic"])
            assert abs(ic_re - ic_lit) < 5e-5, (d, w, k, ic_re, ic_lit)
            np.savez(os.path.join(pred_dir, f"xt_{d}_{w}_f{k}.npz"),
                     s_iv=s.astype(np.float32), iv0=iv0)

            tau = float(ta[(ta["def"] == d) & (ta["W"] == w)
                           & (ta["fold"] == f"f{k}")].iloc[0]["tau_star"])
            if not np.isfinite(tau):
                h7.write_row(p_ov, [d, w, f"f{k}"] + ["nan"] * 10)
                print(f"[ortho] f{k} {d} W={w}: no tau* — fold excluded",
                      flush=True)
                continue
            m_xt = (np.abs(s) >= tau) & (s != 0)

            # ---- R1 / R2
            n_xt, n_th = int(m_xt.sum()), int(m_th.sum())
            inter = m_xt & m_th
            n_in = int(inter.sum())
            uni = int((m_xt | m_th).sum())
            pos_x, _ = _mask_clusters(iv0, m_xt, s)
            pos_t, _ = _mask_clusters(iv0, m_th, sgn.astype(float))
            agree = float((np.sign(s[inter]) == sgn[inter]).mean()) \
                if n_in else float("nan")
            h7.write_row(p_ov, [
                d, w, f"f{k}", n_xt, n_th,
                g3._f(n_in / uni if uni else float("nan"), 4),
                g3._f(n_in / n_th if n_th else float("nan"), 4),
                g3._f(n_in / n_xt if n_xt else float("nan"), 4),
                len(pos_x), len(pos_t),
                g3._f(_clu_hit_frac(m_xt, m_th), 4),
                g3._f(_clu_hit_frac(m_th, m_xt), 4),
                g3._f(agree, 4)])

            # ---- R4/R5 masks (frozen capacity = XT's selected bar count)
            zs, zd = spearman_z(s), spearman_z(sd)
            beta = float(zs @ zd) / n_iv
            resid = zs - beta * zd
            kth_r = np.partition(np.abs(resid), -n_xt)[-n_xt]
            m_res = np.abs(resid) >= kth_r
            live = sgn != 0
            ps_live = np.where(live, p_side, -np.inf)
            kth_p = np.partition(ps_live, -n_xt)[-n_xt]
            m_cap = (ps_live >= kth_p)

            # ---- R3 subset economics
            side_xt = np.sign(s)
            side_un = np.where(m_xt, side_xt, sgn)
            spec = {
                "XT": (m_xt, side_xt), "TH": (m_th, sgn),
                "XT_and_TH": (inter, side_xt),
                "XT_not_TH": (m_xt & ~m_th, side_xt),
                "TH_not_XT": (m_th & ~m_xt, sgn),
                "UNION": (m_xt | m_th, side_un),
                "RESID": (m_res, np.sign(resid)),
                "TH_capmatch": (m_cap, sgn),
            }
            for si, name in enumerate(ORTHO_SUBSETS):
                m_s, sb = spec[name]
                pos, side = _mask_clusters(iv0, m_s, sb)
                keep = side != 0
                pos, side = pos[keep], side[keep]
                off = ival[(~m_s) & rv_iv_fin]
                med_g = float(np.median(side * g60[pos])) \
                    if len(pos) >= ORTHO_MIN_CLU else float("nan")
                econ_med.setdefault((pr, name), np.full(
                    len(g3.FOLDS), np.nan))[k] = med_g
                meds = _null_draw_meds(
                    off, pos, side, rv, g60,
                    (d, ORTHO_SEED_W + w + si), k, "volmatch") \
                    if len(pos) >= ORTHO_MIN_CLU else np.full(N_DRAWS, np.nan)
                v = side * g60[pos] if len(pos) else np.zeros(0)
                for cost, clab in ((MAKER, "mk2"), (TAKER, "tk10")):
                    h7.write_row(p_oe, [
                        d, w, f"f{k}", name, clab, len(pos),
                        g3._f(med_g - cost if np.isfinite(med_g)
                              else float("nan"), 2),
                        g3._f(_q(v, 25) - cost if len(v) >= ORTHO_MIN_CLU
                              else float("nan"), 2),
                        g3._f(float(np.mean(v)) - cost
                              if len(v) >= ORTHO_MIN_CLU else float("nan"), 2),
                        g3._f(_q(meds, 50) - cost, 2),
                        g3._f(_q(meds, 95) - cost, 2),
                        g3._f(_q(meds, 99) - cost, 2), N_DRAWS])
            print(f"[ortho] f{k} {d} W={w} done ({time.time() - t_f:.0f}s;"
                  f" jac {n_in / uni if uni else float('nan'):.3f})",
                  flush=True)
        del X_itr, X_iv

    for pr in S1T_PROBLEMS:
        d, w = pr
        for name in ORTHO_SUBSETS:
            if (pr, name) not in econ_med:
                continue
            rm = econ_med[(pr, name)]
            for cost, clab in ((MAKER, "mk2"), (TAKER, "tk10")):
                h7.write_row(p_oe, [
                    d, w, "comb", name, clab,
                    int(np.isfinite(rm).sum()),
                    g3._f(float(np.nanmedian(rm)) - cost, 2),
                    "nan", "nan", "nan", "nan", "nan", N_DRAWS])
    print("[ortho] TSVs written -> " + OUT_DIR, flush=True)


# ------------------------------------------------------------- stage supp
# Named supplementary round (design_supp.md FROZEN, option c).
# C1: complete the pre-registered s1t readout (Q1/mean/hit on the SAME
#     entries; n_clu + med must hit the results_s1t.tsv literals or abort).
# C2: direction-axis high-capacity operating point, one-shot test read
#     (R-DC01 candidate): capacity anchor = DEF2x240 XT bar counts per
#     fold (deterministic literals from results_ortho_overlap.tsv),
#     tau_dir_cap on inner-val p_iv, absolute-coordinate deployment on
#     the npz test stream, +/-0.01 neighbors, vol-matched null
#     (seed family 20260725). Zero fits for C2; 12 anchored refits for C1.
DC_SEED = 20_260_725
DC_CAP_LIT = {0: 7957, 1: 11405, 2: 445, 3: 1372}   # DEF2x240 n_bar_xt


def _tau_at_capacity(p_side, live, cap):
    """Smallest p_side threshold whose live selected count <= cap
    (deterministic; ties pushed to the next distinct value)."""
    v = np.sort(p_side[live])[::-1]
    if cap >= len(v):
        return float(v[-1])
    t = v[cap - 1]
    if float((p_side[live] >= t).sum()) <= cap:
        return float(t)
    uu = np.unique(v)[::-1]
    for t2 in uu:
        if float((p_side[live] >= t2).sum()) <= cap:
            return float(t2)
    return float(uu[0])


def stage_supp(args):
    from sklearn.ensemble import HistGradientBoostingClassifier

    p_q = os.path.join(OUT_DIR, "results_supp_s1tq.tsv")
    p_dc = os.path.join(OUT_DIR, "results_supp_dc.tsv")
    assert not os.path.exists(p_dc), \
        "results_supp_dc.tsv exists — supplementary consumption spent"

    # pre-flight before TSV creation
    s1t = pd.read_csv(os.path.join(OUT_DIR, "results_s1t.tsv"), sep="\t")
    ov = pd.read_csv(os.path.join(OUT_DIR, "results_ortho_overlap.tsv"),
                     sep="\t")
    ta = pd.read_csv(os.path.join(OUT_DIR, "results_s1_tau.tsv"),
                     sep="\t")
    st = pd.read_csv(os.path.join(OUT_DIR, "results_s1_stat.tsv"),
                     sep="\t")
    for k in g3.FOLDS:
        r = ov[(ov["def"] == "DEF2") & (ov["W"] == 240)
               & (ov["fold"] == f"f{k}")].iloc[0]
        assert int(r["n_bar_xt"]) == DC_CAP_LIT[k], (k, r["n_bar_xt"])

    h7.ensure_tsv(p_q, ["def", "W", "fold", "arm", "n_clu", "med_mk2",
                        "q1_mk2", "mean_mk2", "hit", "anchor_ok"])
    h7.ensure_tsv(p_dc, ["fold", "tau_cap", "n_clu", "cost",
                         "null_type", "real_med", "q1", "mean", "hit",
                         "p50", "p95", "p99", "med_lo", "med_hi",
                         "n_draws"])

    arr = x10.v3_arr()
    logc = np.log(np.asarray(arr[:g3.DEV_END, 4], dtype=np.float64))
    rv = trailing_rv_global(logc)
    labs = build_labels(logc, THETA)
    g60 = gross_bps(logc, H_FIX)
    g_arm = {H_FIX: g60}
    for w in W_GRID:
        g_arm[w] = gross_bps(logc, w)

    dc_real = {}
    dc_extra = {}
    dc_draw = {nt: np.full((N_DRAWS, len(g3.FOLDS)), np.nan)
               for nt in ("volmatch", "capacity")}

    for k in g3.FOLDS:
        tr, te = g3.fold_rows(k)
        itr = tr[:h7.INNER_TRAIN]
        ival = tr[h7.INNER_TRAIN + g3.PURGE:]
        iv0, n_iv = int(ival[0]), len(ival)
        te0, n_te = int(te[0]), len(te)
        z = x10.load_npz(H_FIX, k)

        # ---------------- C2: direction capacity point (zero fit)
        sd_iv = z["p_iv"][:, -1] - z["p_iv"][:, 0]
        sgn_iv = np.sign(sd_iv)
        ps_iv = np.where(sd_iv > 0, z["p_iv"][:, -1], z["p_iv"][:, 0])
        live_iv = sgn_iv != 0
        tau_c = _tau_at_capacity(ps_iv, live_iv, DC_CAP_LIT[k])
        pos_a = z["pos"].astype(np.int64)
        sd_te = z["p"][:, -1] - z["p"][:, 0]
        sgn_te = np.sign(sd_te).astype(np.int64)
        ps_te = np.where(sd_te > 0, z["p"][:, -1], z["p"][:, 0])

        def dc_read(tau_x):
            m = (ps_te >= tau_x) & (sgn_te != 0)
            idx = np.flatnonzero(m)
            if not len(idx):
                return (np.zeros(0, dtype=np.int64),
                        np.zeros(0, dtype=np.int64))
            first = np.concatenate(
                [[True], np.diff(pos_a[idx]) > 1])
            heads = idx[first]
            return pos_a[heads], sgn_te[heads]

        pos_e, side_e = dc_read(tau_c)
        keep = np.isfinite(g60[pos_e])
        pos_e, side_e = pos_e[keep], side_e[keep]
        v = side_e * g60[pos_e]
        mv = np.sign(g60[pos_e]) != 0
        hit = float((side_e[mv] == np.sign(g60[pos_e][mv])).mean()) \
            if mv.any() else float("nan")
        dc_real[k] = float(np.median(v)) if len(v) >= ORTHO_MIN_CLU \
            else float("nan")
        lo_p, lo_s = dc_read(round(tau_c - 0.01, 6))
        hi_p, hi_s = dc_read(round(tau_c + 0.01, 6))
        med_lo = float(np.median(lo_s * g60[lo_p])) - MAKER \
            if len(lo_p) >= ORTHO_MIN_CLU else float("nan")
        med_hi = float(np.median(hi_s * g60[hi_p])) - MAKER \
            if len(hi_p) >= ORTHO_MIN_CLU else float("nan")
        m_sel = (ps_te >= tau_c) & (sgn_te != 0)
        off = pos_a[(~m_sel) & np.isfinite(rv[pos_a])
                    & np.isfinite(g60[pos_a])]
        for ni, nt in enumerate(("volmatch", "capacity")):
            dc_draw[nt][:, k] = _null_draw_meds(
                off, pos_e, side_e, rv, g60, ("DEF1", 0), k, nt,
                seed=[DC_SEED, k, ni])
            for cost, clab in ((MAKER, "mk2"), (TAKER, "tk10")):
                dm = dc_draw[nt][:, k]
                h7.write_row(p_dc, [
                    f"f{k}", g3._f(tau_c, 3), len(pos_e), clab, nt,
                    g3._f(dc_real[k] - cost, 2),
                    g3._f(_q(v, 25) - cost if len(v) >= ORTHO_MIN_CLU
                          else float("nan"), 2),
                    g3._f(float(np.mean(v)) - cost
                          if len(v) >= ORTHO_MIN_CLU else float("nan"),
                          2),
                    g3._f(hit, 4),
                    g3._f(_q(dm, 50) - cost, 2),
                    g3._f(_q(dm, 95) - cost, 2),
                    g3._f(_q(dm, 99) - cost, 2),
                    g3._f(med_lo - (cost - MAKER), 2),
                    g3._f(med_hi - (cost - MAKER), 2), N_DRAWS])
        print(f"[supp] f{k} C2 dc: tau_cap {tau_c:.3f}, n_clu "
              f"{len(pos_e)}, med@mk2 {dc_real[k] - MAKER:+.2f}",
              flush=True)

        # ---------------- C1: s1t Q1/mean/hit completion (12 refits)
        X_itr = np.asarray(arr[itr[0]:itr[-1] + 1, 5:], dtype=np.float32)
        X_iv = np.asarray(arr[iv0:iv0 + n_iv, 5:], dtype=np.float32)
        X_te = np.asarray(arr[te0:te0 + n_te, 5:], dtype=np.float32)
        for pr in S1T_PROBLEMS:
            d, w = pr
            tau = float(ta[(ta["def"] == d) & (ta["W"] == w)
                           & (ta["fold"] == f"f{k}")].iloc[0]["tau_star"])
            if not np.isfinite(tau):
                continue
            lab = labs[(d, w)]
            clf = HistGradientBoostingClassifier(**g3.HGB_KW)
            clf.fit(X_itr, lab[itr[0]:itr[-1] + 1].astype(np.int64))
            s_iv = clf.predict_proba(X_iv)
            s_iv = s_iv[:, 2] - s_iv[:, 0]
            ic_re = float(spearman_z(s_iv) @ spearman_z(
                lab[iv0:iv0 + n_iv].astype(np.float64))) / n_iv
            ic_lit = float(st[(st["def"] == d) & (st["W"] == w)
                              & (st["fold"] == f"f{k}")].iloc[0]["ic"])
            assert abs(ic_re - ic_lit) < 5e-5, (d, w, k)
            p_te = clf.predict_proba(X_te)
            s_te = p_te[:, 2] - p_te[:, 0]
            pos, side = _sel_clusters(te0, s_te, tau)
            for harm, hlab in ((H_FIX, "h60"), (w, f"hW{w}")):
                g_h = g_arm[harm]
                kp = np.isfinite(g_h[pos])
                pk, sk = pos[kp], side[kp]
                vv = sk * g_h[pk]
                lit = s1t[(s1t["def"] == d) & (s1t["W"] == w)
                          & (s1t["fold"] == f"f{k}")
                          & (s1t["arm"] == hlab)
                          & (s1t["cost"] == "mk2")
                          & (s1t["null_type"] == "volmatch")].iloc[0]
                med_mk2 = float(np.median(vv)) - MAKER
                ok = (len(pk) == int(lit["n_clu"])
                      and abs(med_mk2 - float(lit["real"])) < 0.006)
                assert ok, (d, w, k, hlab, len(pk), med_mk2, lit["real"])
                mv2 = np.sign(g_h[pk]) != 0
                hit2 = float((sk[mv2] == np.sign(g_h[pk][mv2])).mean())
                h7.write_row(p_q, [
                    d, w, f"f{k}", hlab, len(pk), g3._f(med_mk2, 2),
                    g3._f(_q(vv, 25) - MAKER, 2),
                    g3._f(float(np.mean(vv)) - MAKER, 2),
                    g3._f(hit2, 4), int(ok)])
            print(f"[supp] f{k} C1 {d} W={w} anchored OK", flush=True)
        del X_itr, X_iv, X_te

    # ---- C2 comb rows
    rm = np.array([dc_real.get(k, np.nan) for k in g3.FOLDS])
    for nt in ("volmatch", "capacity"):
        comb = np.nanmedian(dc_draw[nt], axis=1)
        fin = comb[np.isfinite(comb)]
        for cost, clab in ((MAKER, "mk2"), (TAKER, "tk10")):
            h7.write_row(p_dc, [
                "comb", "nan", int(np.isfinite(rm).sum()), clab, nt,
                g3._f(float(np.nanmedian(rm)) - cost, 2), "nan", "nan",
                "nan", g3._f(_q(fin, 50) - cost, 2),
                g3._f(_q(fin, 95) - cost, 2),
                g3._f(_q(fin, 99) - cost, 2), "nan", "nan", N_DRAWS])
    print("[supp] TSVs written -> " + OUT_DIR, flush=True)
