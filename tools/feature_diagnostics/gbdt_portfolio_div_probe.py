"""BTCUSDT portfolio-layer cross-carrier diversification measurement.

Pre-registered design: autoresearch/btcusdt_1min_portfolio_div/design.md
(FROZEN 2026-07-24). Measurement campaign only — no new signal axis, no
deployment claim, RL NoGo loop (L-XO01) untouched.

Carriers (frozen literals, zero new selection freedom):
  TH = R-TH01 deployed point   (x10 npz p_iv/p, tau* [0.700,0.480,
       0.620,0.600])
  XT = R-XT01 DEF2x240         (preds/xt_DEF2_240_f{k}.npz s_iv; test
       face = 4 anchored refits, IC 5e-5 + s1t n_clu/med anchors)
  DC = R-DC01 high-capacity dir point (x10 npz, tau_dir_cap re-derived
       via _tau_at_capacity and asserted == results_supp_dc.tsv literal)
Accounting: cluster-dedup heads, h60 Close exit, mk2 only (cost axis is
orthogonal to the correlation question). Fold floor: n_clu < 50 -> NaN.

Stages:
  --stage smoke  zero write. npz geometry, tau_dc re-derivation ==
                 supp literal, XT/TH bar counts + jaccard bit-match the
                 ortho overlap TSV, DC-TH strict nestedness closed form,
                 day-aggregation naive check, wquant sanity, null
                 reproducibility.
  --stage iv     inner-val face (primary, zero fit): Q1 overlap/corr ->
                 results_iv_overlap.tsv, results_iv_daily.tsv; Q2
                 equal-budget portfolios -> results_iv_port.tsv; Q3
                 co-tail vs circular-shift null -> results_iv_cotail.tsv.
                 Prints the pre-registered J1/J2/J3 verdict.
  --stage test   single named consumption (refuses if
                 results_test_port.tsv exists; pre-flight before TSV
                 creation). ONLY per-carrier deepening + equal-budget
                 portfolio reweighting of the three PUBLISHED entry
                 sets; anchors: TH cluster-mean literal, DC n/med
                 literal, XT refit IC 5e-5 + s1t n/med. No overlap /
                 corr / co-tail readouts on the test face.

Usage:
    uv run python tools/feature_diagnostics/gbdt_portfolio_div_probe.py --stage smoke
    uv run python tools/feature_diagnostics/gbdt_portfolio_div_probe.py --stage iv
    uv run python tools/feature_diagnostics/gbdt_portfolio_div_probe.py --stage test
"""
from __future__ import annotations

import argparse
import os
import sys
import warnings

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gbdt_3class_probe as g3
import gbdt_hgbparam_probe as h7
import gbdt_execdom_probe as x10
from gbdt_extremum_probe import (gross_bps, build_labels, spearman_z,
                                 _q, _tau_at_capacity, THETA)

OUT_DIR = os.path.join("autoresearch", "btcusdt_1min_portfolio_div")
XT_DIR = os.path.join("autoresearch", "btcusdt_1min_gbdt_extremum")
PRED = os.path.join(XT_DIR, "preds", "xt_DEF2_240_f{k}.npz")

H, MAKER = 60, 2.0
TAU_TH = {0: 0.700, 1: 0.480, 2: 0.620, 3: 0.600}
DC_CAP_LIT = {0: 7957, 1: 11405, 2: 445, 3: 1372}
TH_NETCLU_LIT = {0: 24.72, 1: -1.45, 2: -1.97, 3: 3.04}   # R-TH01 E1 anchor
MIN_CLU = 50
MIN_PAIR_DAYS = 20
N_DRAWS, COTAIL_SEED = 200, 20_260_729
SETS = ["TH", "XT", "DC"]
PAIRS = [("XT", "DC"), ("XT", "TH"), ("DC", "TH")]
COMBOS = [("XT", "DC"), ("XT", "TH"), ("DC", "TH"), ("XT", "DC", "TH")]
ANCHOR_TOL = 0.006

OVERLAP_COLS = ["pair", "fold", "n_a", "n_b", "jaccard", "p_a_given_b",
                "p_b_given_a", "n_clu_a", "n_clu_b", "w_a_hit_b",
                "w_b_hit_a", "side_agree"]
DAILY_COLS = ["pair", "fold", "n_days", "n_act_union", "pearson_all",
              "pearson_act", "spearman_act", "pearson_wk", "lam1_share"]
PORT_COLS = ["set", "fold", "n_ev", "ess", "rho_bar", "k_eff",
             "ev_med", "ev_mean", "ev_q1", "ev_q05", "d_mean", "d_std",
             "d_worst", "cvar05", "dcvar_avg", "dcvar_best",
             "dmed_avg", "dmean_avg"]
COTAIL_COLS = ["pair", "fold", "n_days_union", "n_tail_a", "n_tail_b",
               "obs", "e_indep", "ratio", "null_p50", "null_p95",
               "null_p99", "exceed", "evtail_a_in_b", "evtail_b_in_a"]
TEST_COLS = ["set", "fold", "n_ev", "anchor_ok", "ev_med", "ev_mean",
             "ev_q1", "ev_q05", "d_mean", "d_std", "d_worst", "cvar05",
             "dcvar_avg", "dcvar_best"]


# ---------------------------------------------------------------- streams
def iv_geometry(k):
    tr, _ = g3.fold_rows(k)
    ival = tr[h7.INNER_TRAIN + g3.PURGE:]
    return int(ival[0]), len(ival)


def iv_streams(k):
    """Frozen inner-val selection masks (rel to iv0) + per-bar sides."""
    iv0, n_iv = iv_geometry(k)
    z = x10.load_npz(H, k)
    assert len(z["p_iv"]) == n_iv, (k, len(z["p_iv"]))
    sd = z["p_iv"][:, -1] - z["p_iv"][:, 0]
    sgn = np.sign(sd)
    ps = np.where(sd > 0, z["p_iv"][:, -1], z["p_iv"][:, 0])
    tau_dc = _tau_at_capacity(ps, sgn != 0, DC_CAP_LIT[k])
    zx = np.load(PRED.format(k=k))
    assert int(zx["iv0"]) == iv0, (k, int(zx["iv0"]), iv0)
    s = zx["s_iv"].astype(np.float64)
    ta = pd.read_csv(os.path.join(XT_DIR, "results_s1_tau.tsv"), sep="\t")
    tau_xt = float(ta[(ta["def"] == "DEF2") & (ta["W"] == 240)
                      & (ta["fold"] == f"f{k}")].iloc[0]["tau_star"])
    dc = pd.read_csv(os.path.join(XT_DIR, "results_supp_dc.tsv"), sep="\t")
    tau_dc_lit = float(dc[dc["fold"] == f"f{k}"].iloc[0]["tau_cap"])
    assert abs(round(tau_dc, 3) - tau_dc_lit) < 1e-9, \
        (k, tau_dc, tau_dc_lit)
    out = {}
    out["XT"] = ((np.abs(s) >= tau_xt) & (s != 0), np.sign(s))
    out["DC"] = ((ps >= tau_dc) & (sgn != 0), sgn)
    out["TH"] = ((ps >= TAU_TH[k]) & (sgn != 0), sgn)
    return iv0, n_iv, out


def mask_heads(base0, mask, side_bar):
    """Cluster heads of a relative bar mask -> absolute rows + sides."""
    idx = np.flatnonzero(mask)
    if not len(idx):
        z = np.zeros(0, dtype=np.int64)
        return z, z
    first = np.concatenate([[True], np.diff(idx) > 1])
    rel = idx[first]
    side = np.sign(side_bar[rel]).astype(np.int64)
    keep = side != 0
    return base0 + rel[keep], side[keep]


def wquant(v, w, q):
    o = np.argsort(v)
    cw = np.cumsum(w[o])
    return float(np.interp(q * cw[-1], cw, v[o]))


# ------------------------------------------------------------ aggregation
def event_nets(pos, side, g60):
    keep = np.isfinite(g60[pos])
    return pos[keep], (side[keep] * g60[pos[keep]] - MAKER)


def daily_series(pos, net, days_face, d0, n_days):
    """Sum event nets into the face day grid; active mask."""
    d = (days_face[pos] - d0).astype(np.int64)
    s = np.bincount(d, weights=net, minlength=n_days)
    act = np.zeros(n_days, dtype=bool)
    act[np.unique(d)] = True
    return s, act


def pearson(a, b):
    sa, sb = a - a.mean(), b - b.mean()
    den = np.sqrt((sa ** 2).sum() * (sb ** 2).sum())
    return float((sa * sb).sum() / den) if den > 0 else float("nan")


def cvar05(d):
    n = max(1, int(np.ceil(0.05 * len(d))))
    return float(np.sort(d)[:n].mean())


def port_stats(members, ev, day, d0, n_days, rho_bar):
    """Equal-budget portfolio rows: stake = 1/(K*N_c) per event."""
    K = len(members)
    vv, ww, dsum = [], [], np.zeros(n_days)
    n_ev = 0
    for c in members:
        pos, net = ev[c]
        stake = 1.0 / (K * len(net))
        vv.append(net)
        ww.append(np.full(len(net), stake))
        s, _ = daily_series(pos, net * stake, day, d0, n_days)
        dsum += s
        n_ev += len(net)
    v = np.concatenate(vv)
    w = np.concatenate(ww)
    ess = float(w.sum() ** 2 / (w ** 2).sum())
    k_eff = K / (1 + (K - 1) * rho_bar) if np.isfinite(rho_bar) else \
        float("nan")
    return dict(
        n_ev=n_ev, ess=ess, k_eff=k_eff,
        ev_med=wquant(v, w, 0.50), ev_mean=float(np.average(v, weights=w)),
        ev_q1=wquant(v, w, 0.25), ev_q05=wquant(v, w, 0.05),
        d_mean=float(dsum.mean()), d_std=float(dsum.std(ddof=1)),
        d_worst=float(dsum.min()), cvar05=cvar05(dsum))


def single_stats(c, ev, day, d0, n_days):
    return port_stats([c], ev, day, d0, n_days, float("nan"))


# ------------------------------------------------------------------ smoke
def stage_smoke(args):
    print("[smoke 1] iv geometry + npz asserts + tau_dc re-derivation",
          flush=True)
    for k in g3.FOLDS:
        iv_streams(k)          # asserts inside (iv0, p_iv len, tau_dc)
    print("    OK (4 folds)", flush=True)

    print("[smoke 2] XT/TH ortho overlap literal anchor + DC-TH "
          "nestedness", flush=True)
    ov = pd.read_csv(os.path.join(XT_DIR, "results_ortho_overlap.tsv"),
                     sep="\t")
    for k in g3.FOLDS:
        iv0, n_iv, st = iv_streams(k)
        m_xt, m_th, m_dc = st["XT"][0], st["TH"][0], st["DC"][0]
        r = ov[(ov["def"] == "DEF2") & (ov["W"] == 240)
               & (ov["fold"] == f"f{k}")].iloc[0]
        assert int(m_xt.sum()) == int(r["n_bar_xt"]), k
        assert int(m_th.sum()) == int(r["n_bar_th"]), k
        jac = (m_xt & m_th).sum() / max(1, (m_xt | m_th).sum())
        assert abs(jac - float(r["jaccard"])) < 5e-5, (k, jac)
        p_a, s_a = mask_heads(iv0, m_xt, st["XT"][1])
        p_b, s_b = mask_heads(iv0, m_th, st["TH"][1])
        assert len(p_a) == int(r["n_clu_xt"]), (k, len(p_a))
        assert len(p_b) == int(r["n_clu_th"]), (k, len(p_b))
        inter = int((m_dc & m_th).sum())
        assert inter == min(int(m_dc.sum()), int(m_th.sum())), \
            (k, "DC-TH not strictly nested")
    print("    OK (n_bar/jaccard/n_clu bit-match; DC-TH strictly "
          "nested all folds)", flush=True)

    print("[smoke 3] day-aggregation naive check + wquant sanity + "
          "null reproducibility", flush=True)
    arr = x10.v3_arr()
    day = (np.asarray(arr[:g3.DEV_END, 0], dtype=np.int64)) // 86400
    logc = np.log(np.asarray(arr[:g3.DEV_END, 4], dtype=np.float64))
    g60 = gross_bps(logc, H)
    iv0, n_iv, st = iv_streams(0)
    pos, side = mask_heads(iv0, st["TH"][0], st["TH"][1])
    pos, net = event_nets(pos, side, g60)
    d0 = int(day[iv0])
    n_days = int(day[iv0 + n_iv - 1]) - d0 + 1
    s, act = daily_series(pos, net, day, d0, n_days)
    for dd in np.unique(day[pos])[:5]:
        naive = net[day[pos] == dd].sum()
        assert abs(s[int(dd) - d0] - naive) < 1e-9
    assert int(act.sum()) == len(np.unique(day[pos]))
    v = np.array([3.0, 1.0, 2.0, 5.0, 4.0])
    # cumsum-interp convention (same math as tailmgmt wquant)
    assert abs(wquant(v, np.ones(5), 0.50) - 2.5) < 1e-12
    r1 = np.random.default_rng([COTAIL_SEED, 0, 0]).integers(
        7, n_days - 7 + 1, size=N_DRAWS)
    r2 = np.random.default_rng([COTAIL_SEED, 0, 0]).integers(
        7, n_days - 7 + 1, size=N_DRAWS)
    assert np.array_equal(r1, r2)
    print("    OK", flush=True)
    print("[smoke] all pass (zero write)", flush=True)


# --------------------------------------------------------------- stage iv
def stage_iv(args):
    os.makedirs(OUT_DIR, exist_ok=True)
    p_ov = os.path.join(OUT_DIR, "results_iv_overlap.tsv")
    p_dy = os.path.join(OUT_DIR, "results_iv_daily.tsv")
    p_po = os.path.join(OUT_DIR, "results_iv_port.tsv")
    p_ct = os.path.join(OUT_DIR, "results_iv_cotail.tsv")
    for p, cols in ((p_ov, OVERLAP_COLS), (p_dy, DAILY_COLS),
                    (p_po, PORT_COLS), (p_ct, COTAIL_COLS)):
        if os.path.exists(p):
            os.remove(p)
        h7.ensure_tsv(p, cols)

    arr = x10.v3_arr()
    day = (np.asarray(arr[:g3.DEV_END, 0], dtype=np.int64)) // 86400
    logc = np.log(np.asarray(arr[:g3.DEV_END, 4], dtype=np.float64))
    g60 = gross_bps(logc, H)

    comb = {}

    def keep(key, val):
        comb.setdefault(key, []).append(val)

    for k in g3.FOLDS:
        iv0, n_iv, st = iv_streams(k)
        d0 = int(day[iv0])
        n_days = int(day[iv0 + n_iv - 1]) - d0 + 1
        ev, dser, dact, valid = {}, {}, {}, {}
        for c in SETS:
            pos, side = mask_heads(iv0, st[c][0], st[c][1])
            pos, net = event_nets(pos, side, g60)
            ev[c] = (pos, net)
            valid[c] = len(net) >= MIN_CLU
            s, a = daily_series(pos, net / max(1, len(net)), day, d0,
                                n_days)
            dser[c], dact[c] = s, a          # budget-1 normalized daily

        # ---- Q1: R1/R2 overlap + R3 daily corr per pair
        rho_act = {}
        for a, b in PAIRS:
            (ma, sa), (mb, sb) = st[a], st[b]
            na, nb = int(ma.sum()), int(mb.sum())
            inter = ma & mb
            uni = ma | mb
            jac = inter.sum() / max(1, uni.sum())
            agree = float((np.sign(sa[inter]) == np.sign(sb[inter]))
                          .mean()) if inter.any() else float("nan")
            pa, _ = mask_heads(iv0, ma, sa)
            pb, _ = mask_heads(iv0, mb, sb)

            def hitfrac(x, y):
                if not len(x) or not len(y):
                    return float("nan")
                j = np.searchsorted(y, x)
                lo = np.abs(x - y[np.clip(j - 1, 0, len(y) - 1)]) <= H
                hi = np.abs(y[np.clip(j, 0, len(y) - 1)] - x) <= H
                return float((lo | hi).mean())

            h7.write_row(p_ov, [
                f"{a}-{b}", f"f{k}", na, nb, g3._f(jac, 4),
                g3._f(inter.sum() / max(1, nb), 4),
                g3._f(inter.sum() / max(1, na), 4),
                len(pa), len(pb),
                g3._f(hitfrac(pa, pb), 4), g3._f(hitfrac(pb, pa), 4),
                g3._f(agree, 4)])

            va, vb = valid[a], valid[b]
            act_u = dact[a] | dact[b]
            n_act = int(act_u.sum())
            if va and vb and n_act >= MIN_PAIR_DAYS:
                pe_all = pearson(dser[a], dser[b])
                pe_act = pearson(dser[a][act_u], dser[b][act_u])
                sp_act = float(
                    spearman_z(dser[a][act_u])
                    @ spearman_z(dser[b][act_u])) / n_act
                wk_a = np.bincount((np.arange(n_days) + d0) // 7,
                                   weights=dser[a])
                wk_b = np.bincount((np.arange(n_days) + d0) // 7,
                                   weights=dser[b])
                nz = (wk_a != 0) | (wk_b != 0)
                pe_wk = pearson(wk_a[nz], wk_b[nz])
                rho_act[(a, b)] = pe_act
                keep(("rho", a, b), pe_act)
            else:
                pe_all = pe_act = sp_act = pe_wk = float("nan")
                rho_act[(a, b)] = float("nan")
            h7.write_row(p_dy, [
                f"{a}-{b}", f"f{k}", n_days, n_act, g3._f(pe_all, 4),
                g3._f(pe_act, 4), g3._f(sp_act, 4), g3._f(pe_wk, 4),
                "nan"])

        # ---- lambda1 share on the 3-series corr matrix (union-active)
        if all(valid.values()):
            act3 = dact["TH"] | dact["XT"] | dact["DC"]
            M = np.vstack([dser[c][act3] for c in SETS])
            C = np.corrcoef(M)
            lam1 = float(np.linalg.eigvalsh(C)[-1] / 3.0)
            keep(("lam1",), lam1)
        else:
            lam1 = float("nan")
        h7.write_row(p_dy, ["ALL3", f"f{k}", n_days,
                            int((dact["TH"] | dact["XT"]
                                 | dact["DC"]).sum()),
                            "nan", "nan", "nan", "nan", g3._f(lam1, 4)])

        # ---- Q2: singles + portfolios
        singles = {}
        for c in SETS:
            if not valid[c]:
                continue
            r = single_stats(c, ev, day, d0, n_days)
            singles[c] = r
            h7.write_row(p_po, [
                c, f"f{k}", r["n_ev"], g3._f(r["ess"], 1), "nan", "nan",
                g3._f(r["ev_med"], 2), g3._f(r["ev_mean"], 2),
                g3._f(r["ev_q1"], 2), g3._f(r["ev_q05"], 2),
                g3._f(r["d_mean"], 2), g3._f(r["d_std"], 2),
                g3._f(r["d_worst"], 2), g3._f(r["cvar05"], 2),
                "nan", "nan", "nan", "nan"])
        for members in COMBOS:
            if not all(valid[c] for c in members):
                continue
            rhos = [rho_act[(a, b)] for a, b in PAIRS
                    if a in members and b in members]
            rho_bar = float(np.nanmean(rhos)) if len(rhos) else \
                float("nan")
            r = port_stats(list(members), ev, day, d0, n_days, rho_bar)
            cv_avg = float(np.mean([singles[c]["cvar05"]
                                    for c in members]))
            cv_best = float(np.max([singles[c]["cvar05"]
                                    for c in members]))
            md_avg = float(np.mean([singles[c]["ev_med"]
                                    for c in members]))
            mn_avg = float(np.mean([singles[c]["ev_mean"]
                                    for c in members]))
            name = "+".join(members)
            h7.write_row(p_po, [
                name, f"f{k}", r["n_ev"], g3._f(r["ess"], 1),
                g3._f(rho_bar, 4), g3._f(r["k_eff"], 2),
                g3._f(r["ev_med"], 2), g3._f(r["ev_mean"], 2),
                g3._f(r["ev_q1"], 2), g3._f(r["ev_q05"], 2),
                g3._f(r["d_mean"], 2), g3._f(r["d_std"], 2),
                g3._f(r["d_worst"], 2), g3._f(r["cvar05"], 2),
                g3._f(r["cvar05"] - cv_avg, 2),
                g3._f(r["cvar05"] - cv_best, 2),
                g3._f(r["ev_med"] - md_avg, 2),
                g3._f(r["ev_mean"] - mn_avg, 2)])
            if name == "XT+DC+TH":
                keep(("dcvar_avg",), r["cvar05"] - cv_avg)

        # ---- Q3: co-tail vs circular-shift null
        for pi, (a, b) in enumerate(PAIRS):
            if not (valid[a] and valid[b]):
                h7.write_row(p_ct, [f"{a}-{b}", f"f{k}"] + ["nan"] * 12)
                continue
            act_u = dact[a] | dact[b]
            n_u = int(act_u.sum())
            if n_u < MIN_PAIR_DAYS:
                h7.write_row(p_ct, [f"{a}-{b}", f"f{k}"] + ["nan"] * 12)
                continue

            def tail_days(s, act):
                di = np.flatnonzero(act)
                n_t = max(1, int(np.floor(0.10 * len(di))))
                return set(di[np.argsort(s[di])[:n_t]].tolist())

            ta_ = tail_days(dser[a], act_u)
            tb_ = tail_days(dser[b], act_u)
            obs = len(ta_ & tb_)
            e_ind = len(ta_) * len(tb_) / n_u
            rng = np.random.default_rng([COTAIL_SEED, k, pi])
            shifts = rng.integers(7, n_days - 7 + 1, size=N_DRAWS)
            null = np.empty(N_DRAWS)
            for j, sh in enumerate(shifts):
                sb_ = np.roll(dser[b], int(sh))
                ab_ = np.roll(dact[b], int(sh))
                au = dact[a] | ab_
                if int(au.sum()) < MIN_PAIR_DAYS:
                    null[j] = np.nan
                    continue
                null[j] = len(tail_days(dser[a], au)
                              & tail_days(sb_, au))
            fin = null[np.isfinite(null)]
            p95 = _q(fin, 95)
            ev_a = ev[a]
            wa = ev_a[1] <= np.quantile(ev_a[1], 0.05)
            da_ = day[ev_a[0][wa]] - d0
            fr_a = float(np.isin(da_, list(tb_)).mean()) if wa.any() \
                else float("nan")
            ev_b = ev[b]
            wb = ev_b[1] <= np.quantile(ev_b[1], 0.05)
            db_ = day[ev_b[0][wb]] - d0
            fr_b = float(np.isin(db_, list(ta_)).mean()) if wb.any() \
                else float("nan")
            exceed = int(obs > p95)
            keep(("cotail_exceed", a, b), exceed)
            keep(("cotail_ratio", a, b), obs / e_ind if e_ind > 0
                 else float("nan"))
            h7.write_row(p_ct, [
                f"{a}-{b}", f"f{k}", n_u, len(ta_), len(tb_), obs,
                g3._f(e_ind, 2),
                g3._f(obs / e_ind if e_ind > 0 else float("nan"), 2),
                g3._f(_q(fin, 50), 1), g3._f(p95, 1),
                g3._f(_q(fin, 99), 1), exceed,
                g3._f(fr_a, 3), g3._f(fr_b, 3)])
        print(f"[iv] f{k} done", flush=True)

    # -------- pre-registered verdict (J1/J2/J3, design section 6)
    print("=" * 72)
    rho_med = {p: float(np.nanmedian(comb.get(("rho",) + p, [np.nan])))
               for p in PAIRS}
    rho_bar = float(np.nanmean(list(rho_med.values())))
    lam1_c = float(np.nanmedian(comb.get(("lam1",), [np.nan])))
    dcv = np.array(comb.get(("dcvar_avg",), []), dtype=float)
    j2 = int((dcv > 0).sum())
    j3 = 0
    for p in PAIRS:
        ex = comb.get(("cotail_exceed",) + p, [])
        rt = float(np.nanmedian(comb.get(("cotail_ratio",) + p,
                                         [np.nan])))
        n_ex = int(np.nansum(ex))
        flag = n_ex >= 2                      # pair exceeds if >=2 folds
        j3 += int(flag)
        print(f"[J1 pair {p[0]}-{p[1]}] rho_med {rho_med[p]:+.3f} | "
              f"co-tail ratio med {rt:.2f}, exceed folds {n_ex}"
              f" -> {'EXCEED' if flag else 'ok'}")
    print(f"[J1] rho_bar_comb {rho_bar:+.3f} | lam1_comb {lam1_c:.3f}")
    print(f"[J2] dCVaR05_avg(XT+DC+TH) folds>0: {j2}/{len(dcv)} "
          f"({np.array2string(dcv, precision=2)})")
    print(f"[J3] pairs exceeding co-tail null p95: {j3}/3")
    if rho_bar >= 0.7 or lam1_c >= 0.8:
        v = "REDUNDANT (same signal, three copies)"
    elif rho_bar <= 0.4 and j2 >= 3 and j3 <= 1:
        v = "DIVERSIFIED"
    else:
        v = "GREY (named, per-pair detail in closure)"
    print(f"[verdict] {v}")
    print("=" * 72)
    print("[iv] -> " + OUT_DIR, flush=True)


# -------------------------------------------------------------- stage test
def stage_test(args):
    from sklearn.ensemble import HistGradientBoostingClassifier

    p_out = os.path.join(OUT_DIR, "results_test_port.tsv")
    assert not os.path.exists(p_out), \
        "results_test_port.tsv exists — single named consumption spent"

    # pre-flight (before TSV creation)
    ta = pd.read_csv(os.path.join(XT_DIR, "results_s1_tau.tsv"), sep="\t")
    st_ = pd.read_csv(os.path.join(XT_DIR, "results_s1_stat.tsv"),
                      sep="\t")
    s1t = pd.read_csv(os.path.join(XT_DIR, "results_s1t.tsv"), sep="\t")
    dc = pd.read_csv(os.path.join(XT_DIR, "results_supp_dc.tsv"),
                     sep="\t")
    for k in g3.FOLDS:
        _, te = g3.fold_rows(k)
        z = x10.load_npz(H, k)
        assert len(z["p"]) == len(z["pos"]), k
        assert z["pos"][0] >= te[0] and z["pos"][-1] <= te[-1], k
        for df_, cond in ((ta, ("DEF2", 240)), (st_, ("DEF2", 240))):
            assert len(df_[(df_["def"] == cond[0]) & (df_["W"] == cond[1])
                           & (df_["fold"] == f"f{k}")]) == 1, k
        assert len(dc[dc["fold"] == f"f{k}"]) >= 1, k

    # all rows buffered; the TSV is created only after every fold's
    # anchors passed (anchor failure => zero test consumption)
    rows = []
    arr = x10.v3_arr()
    day = (np.asarray(arr[:g3.DEV_END, 0], dtype=np.int64)) // 86400
    logc = np.log(np.asarray(arr[:g3.DEV_END, 4], dtype=np.float64))
    g60 = gross_bps(logc, H)
    labs = build_labels(logc, THETA)
    lab = labs[("DEF2", 240)]

    for k in g3.FOLDS:
        tr, te = g3.fold_rows(k)
        itr = tr[:h7.INNER_TRAIN]
        ival = tr[h7.INNER_TRAIN + g3.PURGE:]
        iv0, n_iv = int(ival[0]), len(ival)
        te0, n_te = int(te[0]), len(te)
        z = x10.load_npz(H, k)
        pos_a = z["pos"].astype(np.int64)
        sd_te = z["p"][:, -1] - z["p"][:, 0]
        sgn_te = np.sign(sd_te).astype(np.int64)
        ps_te = np.where(sd_te > 0, z["p"][:, -1], z["p"][:, 0])

        def npz_heads(tau_x):
            m = (ps_te >= tau_x) & (sgn_te != 0)
            idx = np.flatnonzero(m)
            if not len(idx):
                z0 = np.zeros(0, dtype=np.int64)
                return z0, z0
            first = np.concatenate([[True], np.diff(pos_a[idx]) > 1])
            heads = idx[first]
            return pos_a[heads], sgn_te[heads]

        ev, anchor = {}, {}
        # TH — anchor: cluster mean net@mk2 == R-TH01 net_clu literal
        pos, side = npz_heads(TAU_TH[k])
        pos, net = event_nets(pos, side, g60)
        ev["TH"] = (pos, net)
        anchor["TH"] = abs(float(np.mean(net)) - TH_NETCLU_LIT[k]) \
            < ANCHOR_TOL
        assert anchor["TH"], (k, "TH anchor", float(np.mean(net)))
        # DC — full-precision tau re-derived on p_iv (supp protocol);
        # TSV literal is 3-dp rounded. Anchor: n_clu + med vs supp.
        r_dc = dc[(dc["fold"] == f"f{k}") & (dc["cost"] == "mk2")
                  & (dc["null_type"] == "volmatch")].iloc[0]
        sd_iv = z["p_iv"][:, -1] - z["p_iv"][:, 0]
        ps_iv = np.where(sd_iv > 0, z["p_iv"][:, -1], z["p_iv"][:, 0])
        tau_c = _tau_at_capacity(ps_iv, np.sign(sd_iv) != 0,
                                 DC_CAP_LIT[k])
        assert abs(round(tau_c, 3) - float(r_dc["tau_cap"])) < 1e-9, k
        pos, side = npz_heads(tau_c)
        pos, net = event_nets(pos, side, g60)
        ev["DC"] = (pos, net)
        anchor["DC"] = (len(net) == int(r_dc["n_clu"])
                        and abs(float(np.median(net))
                                - float(r_dc["real_med"])) < ANCHOR_TOL)
        assert anchor["DC"], (k, "DC anchor", len(net),
                              float(np.median(net)))
        # XT — 1 refit; IC anchor 5e-5; s1t n_clu/med anchor
        tau_xt = float(ta[(ta["def"] == "DEF2") & (ta["W"] == 240)
                          & (ta["fold"] == f"f{k}")].iloc[0]["tau_star"])
        X_itr = np.asarray(arr[itr[0]:itr[-1] + 1, 5:], dtype=np.float32)
        X_iv = np.asarray(arr[iv0:iv0 + n_iv, 5:], dtype=np.float32)
        X_te = np.asarray(arr[te0:te0 + n_te, 5:], dtype=np.float32)
        clf = HistGradientBoostingClassifier(**g3.HGB_KW)
        clf.fit(X_itr, lab[itr[0]:itr[-1] + 1].astype(np.int64))
        s_iv = clf.predict_proba(X_iv)
        s_iv = s_iv[:, 2] - s_iv[:, 0]
        ic_re = float(spearman_z(s_iv) @ spearman_z(
            lab[iv0:iv0 + n_iv].astype(np.float64))) / n_iv
        ic_lit = float(st_[(st_["def"] == "DEF2") & (st_["W"] == 240)
                           & (st_["fold"] == f"f{k}")].iloc[0]["ic"])
        assert abs(ic_re - ic_lit) < 5e-5, (k, ic_re, ic_lit)
        p_te = clf.predict_proba(X_te)
        s_te = p_te[:, 2] - p_te[:, 0]
        m = (np.abs(s_te) >= tau_xt) & (s_te != 0)
        pos, side = mask_heads(te0, m, np.sign(s_te))
        pos, net = event_nets(pos, side, g60)
        ev["XT"] = (pos, net)
        lit = s1t[(s1t["def"] == "DEF2") & (s1t["W"] == 240)
                  & (s1t["fold"] == f"f{k}") & (s1t["arm"] == "h60")
                  & (s1t["cost"] == "mk2")
                  & (s1t["null_type"] == "volmatch")].iloc[0]
        anchor["XT"] = (len(net) == int(lit["n_clu"])
                        and abs(float(np.median(net))
                                - float(lit["real"])) < ANCHOR_TOL)
        assert anchor["XT"], (k, "XT anchor", len(net),
                              float(np.median(net)))
        del X_itr, X_iv, X_te

        d0 = int(day[te0])
        n_days = int(day[te0 + n_te - 1]) - d0 + 1
        singles = {}
        for c in SETS:
            if len(ev[c][1]) < MIN_CLU:
                continue
            r = single_stats(c, ev, day, d0, n_days)
            singles[c] = r
            rows.append([
                c, f"f{k}", r["n_ev"], int(anchor[c]),
                g3._f(r["ev_med"], 2), g3._f(r["ev_mean"], 2),
                g3._f(r["ev_q1"], 2), g3._f(r["ev_q05"], 2),
                g3._f(r["d_mean"], 2), g3._f(r["d_std"], 2),
                g3._f(r["d_worst"], 2), g3._f(r["cvar05"], 2),
                "nan", "nan"])
        for members in COMBOS:
            if not all(c in singles for c in members):
                continue
            r = port_stats(list(members), ev, day, d0, n_days,
                           float("nan"))
            cv_avg = float(np.mean([singles[c]["cvar05"]
                                    for c in members]))
            cv_best = float(np.max([singles[c]["cvar05"]
                                    for c in members]))
            rows.append([
                "+".join(members), f"f{k}", r["n_ev"], 1,
                g3._f(r["ev_med"], 2), g3._f(r["ev_mean"], 2),
                g3._f(r["ev_q1"], 2), g3._f(r["ev_q05"], 2),
                g3._f(r["d_mean"], 2), g3._f(r["d_std"], 2),
                g3._f(r["d_worst"], 2), g3._f(r["cvar05"], 2),
                g3._f(r["cvar05"] - cv_avg, 2),
                g3._f(r["cvar05"] - cv_best, 2)])
        print(f"[test] f{k} done (anchors TH/DC/XT ok)", flush=True)

    # every fold anchored -> materialize the one-shot TSV
    h7.ensure_tsv(p_out, TEST_COLS)
    for row in rows:
        h7.write_row(p_out, row)
    # comb rows: median over folds per set
    df = pd.read_csv(p_out, sep="\t")
    for name in df["set"].unique():
        g = df[df["set"] == name]
        row = [name, "comb", int(g["n_ev"].sum()),
               int(g["anchor_ok"].min())]
        for c in TEST_COLS[4:]:
            v = pd.to_numeric(g[c], errors="coerce")
            row.append(g3._f(float(np.nanmedian(v)), 2)
                       if v.notna().any() else "nan")
        h7.write_row(p_out, row)
    print("[test] single named consumption written -> " + p_out,
          flush=True)


# ------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True,
                    choices=["smoke", "iv", "test"])
    args = ap.parse_args()
    {"smoke": stage_smoke, "iv": stage_iv,
     "test": stage_test}[args.stage](args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
