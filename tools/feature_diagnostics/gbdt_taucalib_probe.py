#!/usr/bin/env python
"""btcusdt_1min_tau_calib — isotonic-calibrated single threshold, test face.

Supervised-probe saga closer (design FROZEN 2026-07-27). Zero HGB fits;
consumes only the frozen npz v3_C00_h60_f{0..3} three-face streams. The
selection was fully consumed in label_redesign Phase 0 (heldout face):
    pi_bar = median(iso_f(tau*_f)) = 0.5107   (full precision, frozen rule)
    tau_f(pi_bar) = [0.605, 0.475, 0.645, 0.645]
This campaign only verifies that single named point, `calib_pi0.5107`,
on the test face (single read) with an insample bias arm. No pi_bar grid,
no re-tuning; if test fails the decision tree ends at NoGo (L-TC01).

Stages:
  smoke  S1-S5 bit-identical anchors (labelcalib A1/A2/A3/A4 re-run + the
         Phase 0 pi*/pi_bar/tau(pi_bar)/heldout-net literals), stop on fail
  read   test battery at tau_f(pi_bar) + pi_bar +/- 0.005 neighbours
         (+ tau-space +/-0.005 descriptive) + insample/heldout same-frame
         arms; writes results_test.tsv / results_insample.tsv + R1 verdict

Accounting is the frozen execdom battery (bar + cluster-dedup entry, h60
Close fixed exit, net@mk2 main / tk10 stress; MIN_CLU=50 floor via
g3.MIN_TRADES NaN guard). net_clu@tk10 = net_clu@mk2 - 8 by construction.
"""
import argparse
import os
import sys
import warnings

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gbdt_3class_probe as g3        # frozen: FOLDS, _f, MIN_TRADES
import gbdt_execdom_probe as x10      # frozen: battery, npz, r64, P_GRID
import gbdt_tauheldout_probe as th    # frozen: TAU_GRID, frontier literals
import gbdt_labelcalib_probe as lc    # frozen: fit_iso, iso_inverse, anchors

OUT_DIR = os.path.join("autoresearch", "btcusdt_1min_tau_calib")
TEST_TSV = os.path.join(OUT_DIR, "results_test.tsv")
INS_TSV = os.path.join(OUT_DIR, "results_insample.tsv")

H = 60
DELTA_PI = 0.005                       # frozen neighbour step (P_GRID step)
TAKER_EXTRA = 8.0                      # net_clu tk10 = net_clu mk2 - 8

# ---- Phase 0 frozen literals (results_phase0_calib.tsv, string-identical)
PI_STAR_LIT = {0: "+0.5902", 1: "+0.5253", 2: "+0.4942", 3: "+0.4962"}
PI_BAR_LIT = "+0.5107"
TAU_PIBAR_LIT = {0: "0.605", 1: "0.475", 2: "0.645", 3: "0.645"}
NET_PIBAR_LIT = {0: "+5.59", 1: "+11.38", 2: "+19.42", 3: "+32.73"}
NLIVE_PIBAR_LIT = {0: 10403, 1: 28246, 2: 454, 3: 866}

# ---- R-TH01 test literals at tau* (round-11 frontier, comparison targets)
TH01_CLU_MED4 = 0.795                  # med4 of [+24.72, -1.45, -1.97, +3.04]
TH01_BAR_MED4 = 10.43                  # med4 of [+30.62, -1.29, +14.39, +6.47]

BATTERY_COLS = ["n_sel", "n_live", "hit", "hit_c", "gross_bps",
                "net_taker10", "net_maker2", "net_maker4", "n_clu",
                "clu_med_len", "net_clu_maker2"]
COLUMNS = (["point", "fold", "face", "tau", "n_total"] + BATTERY_COLS
           + ["net_clu_taker10"])


def clu_tk10(b):
    v = b["net_clu_maker2"]
    return v - TAKER_EXTRA if np.isfinite(v) else float("nan")


def battery_row(point, fold, face, tau, n_total, b):
    lit = th.battery_row_literals(b, tau, n_total)
    return ([point, fold, face, lit["tau"], lit["n_total"]]
            + [lit[c] for c in BATTERY_COLS]
            + [g3._f(clu_tk10(b), 2)])


# ----------------------------------------------------------------- derive
def derive():
    """Anchors S1/S4/S5 (labelcalib A1-A4 re-run) then the frozen
    zero-freedom re-derivation of iso_f, pi*, pi_bar, tau_f(pi_bar)."""
    fr, arr = lc.anchors()             # S1=A1, S4=A2, A3, S5=A4; stop on fail
    isos, pi_star, faces = {}, {}, {}
    for k in g3.FOLDS:
        z = x10.load_npz(H, k, need_tail=True)
        r64_iv = x10.r64_at(arr, z["pos_iv"], H)
        lab = g3.label_3class(r64_iv, lc.C_BPS)
        _, sgn, p_side = x10.coord_streams(z["p_iv"])
        live0 = sgn != 0
        y = (lab[live0] == sgn[live0]).astype(np.float64)
        isos[k] = lc.fit_iso(p_side[live0].astype(np.float64), y)
        pi_star[k] = float(isos[k].predict([lc.TAU_STAR[k]])[0])
        faces[k] = z
    pi_bar = float(np.median([pi_star[k] for k in g3.FOLDS]))
    taus = {k: lc.iso_inverse(isos[k], pi_bar) for k in g3.FOLDS}
    return arr, isos, pi_star, pi_bar, taus, faces


def smoke(arr, isos, pi_star, pi_bar, taus, faces):
    print("[smoke S2] pi* / pi_bar string-identical vs Phase 0 TSV")
    for k in g3.FOLDS:
        got = g3._f(pi_star[k])
        assert got == PI_STAR_LIT[k], (k, got, PI_STAR_LIT[k])
    got = g3._f(pi_bar)
    assert got == PI_BAR_LIT, (got, PI_BAR_LIT)
    print(f"    4/4 pi* + pi_bar {got} OK")

    print("[smoke S3] tau_f(pi_bar) + heldout bar net/n_live literals")
    for k in g3.FOLDS:
        t = taus[k]
        assert f"{t:.3f}" == TAU_PIBAR_LIT[k], (k, t)
        z = faces[k]
        r64_iv = x10.r64_at(arr, z["pos_iv"], H)
        _, sgn, p_side = x10.coord_streams(z["p_iv"])
        n_c, net_c = lc.bar_net_mk2(sgn, r64_iv, p_side, t)
        assert n_c == NLIVE_PIBAR_LIT[k], (k, n_c)
        assert g3._f(net_c, 2) == NET_PIBAR_LIT[k], (k, g3._f(net_c, 2))
    print(f"    4/4 tau(pi_bar) {[taus[k] for k in g3.FOLDS]} "
          "+ net/n_live bit-identical")


# ------------------------------------------------------------------- read
def read_faces(arr, isos, pi_bar, taus, faces):
    rows_test, rows_ins = [], []
    star_clu, star_bar = {}, {}
    for k in g3.FOLDS:
        z = faces[k]
        r64_te = x10.r64_at(arr, z["pos"], H)
        d = np.nanmax(np.abs(r64_te - z["r"].astype(np.float64)))
        assert d < 1e-6, (k, d)
        n_total = len(z["pos"])

        pts = [("star", taus[k])]
        for name, tgt in (("pi_lo", pi_bar - DELTA_PI),
                          ("pi_hi", pi_bar + DELTA_PI)):
            pts.append((name, lc.iso_inverse(isos[k], tgt)))
        pts += [("tau_lo", round(taus[k] - DELTA_PI, 3)),
                ("tau_hi", round(taus[k] + DELTA_PI, 3))]
        for name, t in pts:
            if not np.isfinite(t):
                rows_test.append([name, k, "test", "nan", n_total]
                                 + ["nan"] * (len(BATTERY_COLS) + 1))
                continue
            b = x10.battery_coord(z["p"], r64_te, z["pos"], "pside", t)
            rows_test.append(battery_row(name, k, "test", t, n_total, b))
            if name == "star":
                star_clu[k] = b
                star_bar[k] = b

        # bias arms: same tau_f(pi_bar) on insample + heldout p streams
        r64_tr = x10.r64_at(arr, z["pos_tr"], H)
        for face, p, r64 in (("insample", z["p_tr"], r64_tr),
                             ("heldout", z["p_iv"], r64_tr)):
            b = x10.battery_coord(p, r64, z["pos_tr"], "pside", taus[k])
            rows_ins.append(battery_row("star", k, face, taus[k],
                                        len(z["pos_tr"]), b))
    return rows_test, rows_ins, star_clu


def med(vals):
    return float(np.nanmedian(vals)) if len(vals) else float("nan")


def verdict(rows_test, star_clu):
    df = pd.DataFrame(rows_test, columns=COLUMNS)
    num = lambda s: pd.to_numeric(s, errors="coerce")

    star = df[df.point == "star"]
    clu = num(star.net_clu_maker2).to_numpy()
    clu_tk = num(star.net_clu_taker10).to_numpy()
    bar_mk2 = num(star.net_maker2).to_numpy()
    bar_tk10 = num(star.net_taker10).to_numpy()
    n_clu = num(star.n_clu).to_numpy()

    q1 = float(np.nanquantile(clu, 0.25)) if np.isfinite(clu).any() else np.nan
    med_clu = med(clu)
    med_tk = med(clu_tk)
    caps_ok = bool((n_clu >= g3.MIN_TRADES).all())

    nb_med, nb_nval = {}, {}
    for name in ("pi_lo", "pi_hi"):
        sub = df[df.point == name]
        v = num(sub.net_clu_maker2).to_numpy()
        nc = num(sub.n_clu).to_numpy()
        ok = np.isfinite(v) & (nc >= g3.MIN_TRADES)
        nb_med[name] = med(v[ok])
        nb_nval[name] = int(ok.sum())
    same_sign = all(nb_nval[n] >= 2 and np.isfinite(nb_med[n])
                    and np.sign(nb_med[n]) == np.sign(med_clu)
                    for n in ("pi_lo", "pi_hi"))

    a1 = bool(np.isfinite(q1) and q1 > 0)
    a2 = bool(np.isfinite(med_tk) and med_tk > 0)
    a3 = caps_ok
    a4 = same_sign
    r1a = a1 and a2 and a3 and a4
    r1ap = bool(np.isfinite(med_clu) and med_clu >= TH01_CLU_MED4)

    if not r1a:
        decision = "NoGo (L-TC01)"
    elif not r1ap:
        decision = "GREY (calibration feasible, no comparative advantage)"
    else:
        decision = "R1-a + R1-a' PASS -> R1-b tape arm required"

    summary = [
        ("clu_mk2_per_fold", ",".join(g3._f(v, 2) for v in clu)),
        ("clu_mk2_q1_4", g3._f(q1, 2)),
        ("clu_mk2_med4", g3._f(med_clu, 2)),
        ("clu_tk10_med4", g3._f(med_tk, 2)),
        ("bar_mk2_per_fold", ",".join(g3._f(v, 2) for v in bar_mk2)),
        ("bar_mk2_med4", g3._f(med(bar_mk2), 2)),
        ("bar_tk10_med4", g3._f(med(bar_tk10), 2)),
        ("n_clu_per_fold", ",".join(str(int(v)) for v in n_clu)),
        ("neighbor_pi_lo_med", g3._f(nb_med["pi_lo"], 2)),
        ("neighbor_pi_hi_med", g3._f(nb_med["pi_hi"], 2)),
        ("R1a_1_q1_pos", str(a1)),
        ("R1a_2_clu_tk10_med_pos", str(a2)),
        ("R1a_3_nclu_floor_50", str(a3)),
        ("R1a_4_neighbors_same_sign", str(a4)),
        ("R1a", str(r1a)),
        ("R1a_prime_med_ge_TH01_0.795", str(r1ap)),
        ("decision", decision),
    ]
    print("\n[R1 verdict]")
    for k, v in summary:
        print(f"    {k:32s} {v}")
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all", choices=["smoke", "read", "all"])
    args = ap.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)
    arr, isos, pi_star, pi_bar, taus, faces = derive()
    smoke(arr, isos, pi_star, pi_bar, taus, faces)
    if args.stage == "smoke":
        print("[done] smoke only")
        return 0

    rows_test, rows_ins, star_clu = read_faces(arr, isos, pi_bar, taus, faces)
    summary = verdict(rows_test, star_clu)

    df_t = pd.DataFrame(rows_test, columns=COLUMNS)
    for k, v in summary:
        df_t.loc[len(df_t)] = (["summary", -1, "-", k, v]
                               + [""] * (len(BATTERY_COLS) + 1))
    df_t.to_csv(TEST_TSV, sep="\t", index=False)
    pd.DataFrame(rows_ins, columns=COLUMNS).to_csv(INS_TSV, sep="\t",
                                                   index=False)
    print(f"\n[done] wrote {TEST_TSV} + {INS_TSV}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
