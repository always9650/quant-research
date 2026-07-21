"""Round-11 verdict printer — GT-F' + mapping error + Phase-1 readouts.

Reads autoresearch/btcusdt_1min_gbdt_tau_heldout/results_frontier.tsv
(and the round-9 null TSV for the record-only reference band). Zero fit,
zero npz access; every number is a TSV cell. Pre-registered conditions:
design.md sections 2-3 (FROZEN 2026-07-21).

GT-F' (h60, p_side, tau* from the HELD-OUT face — the L-XD01 fix):
  1  tau*-point test per-fold net@maker2 Q1 > 0
  2  same-point test net@taker10 4-fold median > 0
  3  per-fold test n_live >= 50
  4  neighbor stability: the +-1-grid-step neighbors' test net@maker2
     4-fold median has the same sign as the tau*-point median (endpoint
     -> one-sided; a side with < 2 valid folds -> fail).

Fail branches (design 3.3): fail AND med|E_f| > inter-fold IQR of
tau-dagger(heldout) (range when < 3 valid folds; >= 2 test-face
no-solution folds counts as large error) -> L-XD02 (absolute-coordinate
selection axis closed). Fail with a small mapping error -> record item
(R-TQ01 boundary tightening, no new lesson).

Usage:
    uv run python tools/feature_diagnostics/gbdt_tauheldout_gate.py
"""
from __future__ import annotations

import os
import sys
import warnings

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gbdt_3class_probe as g3
import gbdt_tauheldout_probe as p11

TOPQ_NULL = os.path.join("autoresearch", "btcusdt_1min_gbdt_topq",
                         "results_null.tsv")


def grid_idx(tau):
    a = np.array(p11.TAU_GRID)
    i = int(np.argmin(np.abs(a - tau)))
    assert np.isclose(a[i], tau), tau
    return i


def neighbor_sign_ok(star, net_at, nlive_at, med_star):
    """GT-F' condition 4 (design decision D). star: fold -> tau* (NaN
    folds skipped); net_at/nlive_at: ((fold, tau)) -> value or None;
    med_star: the tau*-point cross-fold median net@maker2.

    Returns (ok, detail). detail[side] = None when that side is entirely
    off-grid (endpoint -> one-sided check)."""
    sign_star = np.sign(med_star)
    det, ok = {"lo": None, "hi": None}, True
    folds = [k for k, t in star.items() if np.isfinite(t)]
    for name, d in (("lo", -1), ("hi", +1)):
        vals, n_off = [], 0
        for k in folds:
            j = grid_idx(star[k]) + d
            if j < 0 or j >= len(p11.TAU_GRID):
                n_off += 1
                continue
            tn = p11.TAU_GRID[j]
            nl, net = nlive_at((k, tn)), net_at((k, tn))
            if nl is not None and net is not None \
                    and np.isfinite(net) and nl >= p11.MIN_TEST_N:
                vals.append(float(net))
        if n_off == len(folds):          # whole side beyond the grid
            det[name] = None
            continue
        if len(vals) < 2:                # capacity-thin side -> fail
            det[name] = ("thin", len(vals))
            ok = False
            continue
        med = float(np.median(vals))
        same = bool(np.sign(med) == sign_star)
        det[name] = ("med", med, same)
        ok = ok and same
    return ok, det


def face_col(df, h, star, face, col):
    out = {}
    for k, t in star.items():
        out[k] = float(p11.face_point(df, h, k, face, t)[col]) \
            if np.isfinite(t) else float("nan")
    return out


def tsv_lookup(df, h, face, col):
    sub = df[(df.h == h) & (df.face == face)]
    table = {(int(r.fold), round(float(r.tau), 3)):
             pd.to_numeric(pd.Series([getattr(r, col)]),
                           errors="coerce").iloc[0]
             for r in sub.itertuples()}
    return lambda key: table.get((key[0], round(key[1], 3)))


def med_q1(vals):
    a = np.array([v for v in vals if np.isfinite(v)])
    if len(a) == 0:
        return float("nan"), float("nan")
    return float(np.median(a)), float(np.percentile(a, 25))


def descriptive(df, h):
    """Phase-1 main-proposition readouts (design section 2): the minimum
    grid tau meeting each economic milestone, per face."""
    print(f"\n[Phase 1 | h{h}] economic-threshold frontier (cross-fold, "
          "net@maker2):")
    for face in p11.FACES:
        nets = {tau: [pd.to_numeric(
            df[(df.h == h) & (df.fold == k) & (df.face == face)
               & np.isclose(df.tau.astype(float), tau)]["net_maker2"],
            errors="coerce").iloc[0] for k in g3.FOLDS]
            for tau in p11.TAU_GRID}
        def first(cond):
            for tau in p11.TAU_GRID:
                m, q1 = med_q1(nets[tau])
                if np.isfinite(m) and cond(m, q1):
                    return tau
            return float("nan")
        t_med0 = first(lambda m, q1: m > 0)
        t_q10 = first(lambda m, q1: q1 > 0)
        t_med10 = first(lambda m, q1: m >= p11.SEL_NET_MIN)
        print(f"    {face:9s} min-tau: med>0 @ {g3._f(t_med0, 3)} | "
              f"Q1>0 @ {g3._f(t_q10, 3)} | med>=+10 @ {g3._f(t_med10, 3)}")
    print(f"  tau-dagger per fold (rule: net>=+{p11.SEL_NET_MIN:.0f} & "
          f"n>={p11.SEL_N_MIN}):")
    for face in p11.FACES:
        td = [p11.tau_pick(df, h, k, face) for k in g3.FOLDS]
        print(f"    {face:9s} {[g3._f(t, 3) for t in td]}")
    print("  insample-vs-heldout paired bias (same bars, "
          "delta net@maker2 med across folds):")
    for tau in p11.TAU_GRID:
        d = []
        for k in g3.FOLDS:
            a = pd.to_numeric(
                df[(df.h == h) & (df.fold == k) & (df.face == "insample")
                   & np.isclose(df.tau.astype(float), tau)]["net_maker2"],
                errors="coerce").iloc[0]
            b = pd.to_numeric(
                df[(df.h == h) & (df.fold == k) & (df.face == "heldout")
                   & np.isclose(df.tau.astype(float), tau)]["net_maker2"],
                errors="coerce").iloc[0]
            d.append(a - b)
        m, _ = med_q1(d)
        n_fin = int(np.isfinite(np.array(d)).sum())
        print(f"    tau {tau:.3f}: delta med {g3._f(m, 2)} "
              f"({n_fin}/4 folds finite)")


def main():
    df = p11.read_frontier()
    h = p11.H_MAIN

    # ---------------------------------------------------------- GT-F'
    star = {k: p11.tau_pick(df, h, k, "heldout") for k in g3.FOLDS}
    mk2 = face_col(df, h, star, "test", "net_maker2")
    tk10 = face_col(df, h, star, "test", "net_taker10")
    nlive = face_col(df, h, star, "test", "n_live")
    a_mk2 = np.array([mk2[k] for k in g3.FOLDS])
    a_tk = np.array([tk10[k] for k in g3.FOLDS])
    a_nl = np.array([nlive[k] for k in g3.FOLDS])
    c1 = bool(np.isfinite(a_mk2).all() and np.percentile(a_mk2, 25) > 0)
    fin_tk = a_tk[np.isfinite(a_tk)]
    c2 = bool(len(fin_tk) == 4 and np.median(fin_tk) > 0)
    c3 = bool(np.isfinite(a_nl).all()
              and (a_nl >= p11.MIN_TEST_N).all())
    med_star = float(np.median(a_mk2[np.isfinite(a_mk2)])) \
        if np.isfinite(a_mk2).any() else float("nan")
    c4, det = neighbor_sign_ok(star, tsv_lookup(df, h, "test",
                                                "net_maker2"),
                               tsv_lookup(df, h, "test", "n_live"),
                               med_star)
    c4 = bool(c4 and np.isfinite(med_star)
              and all(np.isfinite(star[k]) for k in g3.FOLDS))
    passed = c1 and c2 and c3 and c4

    _fmt = lambda v: "nan" if not np.isfinite(v) else f"{v:+.2f}"
    print(f"[GT-F' pside h{h}] tau* (heldout face) = "
          f"{[g3._f(star[k], 3) for k in g3.FOLDS]}")
    print(f"  1 test net@mk2 {[_fmt(v) for v in a_mk2]} "
          f"Q1={_fmt(np.percentile(a_mk2, 25) if np.isfinite(a_mk2).all() else float('nan'))}"
          f" > 0 -> {'PASS' if c1 else 'FAIL'}")
    print(f"  2 test net@tk10 {[_fmt(v) for v in a_tk]} "
          f"med={_fmt(np.median(fin_tk) if len(fin_tk) else float('nan'))}"
          f" > 0 -> {'PASS' if c2 else 'FAIL'}")
    print(f"  3 test n_live "
          f"{[int(v) if np.isfinite(v) else -1 for v in a_nl]} >= "
          f"{p11.MIN_TEST_N} -> {'PASS' if c3 else 'FAIL'}")
    print(f"  4 neighbor sign (med* {_fmt(med_star)}): lo={det['lo']} "
          f"hi={det['hi']} -> {'PASS' if c4 else 'FAIL'}")
    print(f"  => GT-F' {sum([c1, c2, c3, c4])}/4 "
          f"{'PASS' if passed else 'FAIL'}")

    # ------------------------------------------- mapping error / L-XD02
    td_ho = star
    td_te = {k: p11.tau_pick(df, h, k, "test") for k in g3.FOLDS}
    E = {k: td_te[k] - td_ho[k] for k in g3.FOLDS}
    a_E = np.array([E[k] for k in g3.FOLDS])
    fin_E = a_E[np.isfinite(a_E)]
    med_absE = float(np.median(np.abs(fin_E))) if len(fin_E) else \
        float("nan")
    a_ho = np.array([td_ho[k] for k in g3.FOLDS])
    fin_ho = a_ho[np.isfinite(a_ho)]
    if len(fin_ho) >= 3:
        spread = float(np.percentile(fin_ho, 75)
                       - np.percentile(fin_ho, 25))
        spread_kind = "IQR"
    else:
        spread = float(fin_ho.max() - fin_ho.min()) if len(fin_ho) >= 2 \
            else float("nan")
        spread_kind = "range"
    n_te_nan = int((~np.isfinite(np.array(
        [td_te[k] for k in g3.FOLDS]))).sum())
    large_err = bool((np.isfinite(med_absE) and np.isfinite(spread)
                      and med_absE > spread) or n_te_nan >= 2)
    print(f"\n[mapping] tau-dagger heldout "
          f"{[g3._f(td_ho[k], 3) for k in g3.FOLDS]} -> test "
          f"{[g3._f(td_te[k], 3) for k in g3.FOLDS]}")
    print(f"  E_f = {[g3._f(E[k], 3) for k in g3.FOLDS]}; med|E| = "
          f"{g3._f(med_absE, 3)} vs heldout inter-fold {spread_kind} "
          f"{g3._f(spread, 3)}; test-face no-solution folds = {n_te_nan}")
    print(f"  mapping error {'LARGE' if large_err else 'small'}")

    if passed:
        print("\n[verdict] GT-F' PASS -> held-out-segment selection "
              "deployable: R-TQ01 operating point upgraded to "
              "(inner-val selection, p_side absolute coordinate). "
              "No coronation; RL/sizing untouched; exit-leg L2 risk "
              "unchanged.")
    elif large_err:
        print("\n[verdict] GT-F' FAIL + mapping error LARGE -> L-XD02: "
              "the threshold coordinate itself is unstable across "
              "periods; the absolute-coordinate selection axis is "
              "closed (train-tail face L-XD01 + held-out face this "
              "round = terminal).")
    else:
        print("\n[verdict] GT-F' FAIL with small mapping error -> "
              "record item: R-TQ01 boundary tightening (margin "
              "shortfall, no new lesson).")

    # --------------------------------------- record-only reference band
    if os.path.exists(TOPQ_NULL):
        null = pd.read_csv(TOPQ_NULL, sep="\t")
        nb = null[null.carrier == "v3"]["net1_maker2"].astype(float)
        nb = nb[np.isfinite(nb)]
        print(f"\n[reference] round-9 v3 label-roll null band "
              f"(net1_maker2, record only, not gated): p95 = "
              f"{np.percentile(nb, 95):+.2f} (n={len(nb)})")

    # ------------------------------------------------- Phase-1 readouts
    descriptive(df, p11.H_MAIN)
    descriptive(df, p11.H_TRANSFER)

    # -------------------------------------------------- h30 transfer
    print(f"\n[h30 transfer] (record only, design 3.4)")
    star30 = {k: p11.tau_pick(df, 30, k, "heldout") for k in g3.FOLDS}
    mk30 = face_col(df, 30, star30, "test", "net_maker2")
    print(f"  tau*_h30 {[g3._f(star30[k], 3) for k in g3.FOLDS]} -> "
          f"test net@mk2 {[_fmt(mk30[k]) for k in g3.FOLDS]}")
    mk30x = face_col(df, 30, star, "test", "net_maker2")
    print(f"  h60 tau* applied to h30: test net@mk2 "
          f"{[_fmt(mk30x[k]) for k in g3.FOLDS]}")


if __name__ == "__main__":
    sys.exit(main())
