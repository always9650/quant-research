"""BTCUSDT entry-layer tail-management probe — tailmgmt campaign.

Pre-registered design: autoresearch/btcusdt_1min_tailmgmt/design.md
(FROZEN 2026-07-23). Zero fit, inner-val only, test untouched.

Hard boundary: NO exit decisions (L-XO01 terminal), NO leverage
changes (user directive), p_side-sizing stays dead (exit_oracle
readout 4). Both levers act at the ENTRY layer on a vol coordinate
(trailing RV60), an untested axis for these carriers.

Event sets (frozen literals, inner-val face):
  XT = DEF2x240 extremum entries (preds/xt_DEF2_240_f{k}.npz s_iv
       stream + tau* from results_s1_tau.tsv)
  DC = direction high-capacity point (npz p_iv at tau_dir_cap from
       results_supp_dc.tsv)
  TH = R-TH01 deployed point (npz p_iv at tau* [0.700,0.480,0.620,
       0.600])
Accounting: cluster-dedup heads, h60 Close exit, mk2 (2 bps RT).

Stage attr  (A face [0, 56780)): RV60-decile net table (n/med/mean/
            q1/q05), worst-5% concentration (top-RV-decile share,
            cluster length, UTC-hour quartile), Spearman(RV, net) and
            Spearman(RV, |net|).
Stage lever (B face [58220, 115000)): exactly two pre-registered
            levers -
  L1 vol-parity weights  w_i ~ 1/RV60_i (per-fold normalized, same
     total budget); weighted vs equal mean / Q1 / med.
  L2 top-RV-decile entry exclusion; threshold = p90 of the A-FACE
     entry RVs (named pinning: identify on A, apply on B); verdict
     needs the kept-set mean to beat a 200-draw random-equal-count
     exclusion null p95 (seed 20260728).
Lever "alive" := >= 3 folds with dMean > 0 AND dQ1 > 0 AND med stays
positive (L2 additionally > random-exclusion null p95 on those
folds). Alive -> record only; a test read is a SEPARATE later
decision. Dead -> tail not manageable via the vol coordinate at the
entry layer; recorded.

Usage:
    uv run python tools/feature_diagnostics/gbdt_tailmgmt_probe.py --stage attr
    uv run python tools/feature_diagnostics/gbdt_tailmgmt_probe.py --stage lever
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
from gbdt_extremum_probe import (gross_bps, trailing_rv_global,
                                 spearman_z, _q)

OUT_DIR = os.path.join("autoresearch", "btcusdt_1min_tailmgmt")
XT_DIR = os.path.join("autoresearch", "btcusdt_1min_gbdt_extremum")
PRED = os.path.join(XT_DIR, "preds", "xt_DEF2_240_f{k}.npz")
SUPP_DC = os.path.join(XT_DIR, "results_supp_dc.tsv")
TAU_TSV = os.path.join(XT_DIR, "results_s1_tau.tsv")

H, MAKER = 60, 2.0
TAU_TH = {0: 0.700, 1: 0.480, 2: 0.620, 3: 0.600}
A_LEN, AB_PURGE = 56_780, 1_440
B0 = A_LEN + AB_PURGE
MIN_EV = 50
N_DRAWS, L2_SEED = 200, 20_260_728

ATTR_COLS = ["set", "fold", "kind", "k1", "v1", "v2", "v3", "v4", "v5"]
LEVER_COLS = ["set", "fold", "lever", "n_before", "n_after",
              "mean_b", "mean_a", "dmean", "q1_b", "q1_a", "dq1",
              "med_b", "med_a", "null_mean_p95", "null_q1_p95",
              "alive"]


def event_streams(k, arr):
    """Selection masks (rel to iv0) + sides for the three sets."""
    tr, _ = g3.fold_rows(k)
    ival = tr[h7.INNER_TRAIN + g3.PURGE:]
    iv0, n_iv = int(ival[0]), len(ival)
    z = x10.load_npz(H, k)
    sd = z["p_iv"][:, -1] - z["p_iv"][:, 0]
    sgn = np.sign(sd)
    ps = np.where(sd > 0, z["p_iv"][:, -1], z["p_iv"][:, 0])
    dc = pd.read_csv(SUPP_DC, sep="\t")
    tau_dc = float(dc[dc["fold"] == f"f{k}"].iloc[0]["tau_cap"])
    ta = pd.read_csv(TAU_TSV, sep="\t")
    tau_xt = float(ta[(ta["def"] == "DEF2") & (ta["W"] == 240)
                      & (ta["fold"] == f"f{k}")].iloc[0]["tau_star"])
    zx = np.load(PRED.format(k=k))
    assert int(zx["iv0"]) == iv0
    s = zx["s_iv"].astype(np.float64)
    out = {}
    out["XT"] = ((np.abs(s) >= tau_xt) & (s != 0), np.sign(s))
    out["DC"] = ((ps >= tau_dc) & (sgn != 0), sgn)
    out["TH"] = ((ps >= TAU_TH[k]) & (sgn != 0), sgn)
    return iv0, n_iv, out


def face_entries(iv0, mask, side_bar, lo, hi):
    """Cluster heads inside rel face [lo, hi); absolute rows + sides
    + cluster lengths."""
    m = mask.copy()
    m[:lo] = False
    m[hi:] = False
    idx = np.flatnonzero(m)
    if not len(idx):
        z = np.zeros(0, dtype=np.int64)
        return z, z, z
    first = np.concatenate([[True], np.diff(idx) > 1])
    heads = np.flatnonzero(first)
    lens = np.diff(np.append(heads, len(idx)))
    rel = idx[first]
    side = np.sign(side_bar[rel]).astype(np.int64)
    keep = side != 0
    return iv0 + rel[keep], side[keep], lens[keep]


def wquant(v, w, q):
    o = np.argsort(v)
    cw = np.cumsum(w[o])
    return float(np.interp(q * cw[-1], cw, v[o]))


def stage_attr(args):
    os.makedirs(OUT_DIR, exist_ok=True)
    p_a = os.path.join(OUT_DIR, "results_attr.tsv")
    if os.path.exists(p_a):
        os.remove(p_a)
    h7.ensure_tsv(p_a, ATTR_COLS)
    arr = x10.v3_arr()
    logc = np.log(np.asarray(arr[:g3.DEV_END, 4], dtype=np.float64))
    rv = trailing_rv_global(logc)
    g60 = gross_bps(logc, H)
    dates = arr[:, 0]
    for k in g3.FOLDS:
        iv0, n_iv, sets = event_streams(k, arr)
        for name, (m, sb) in sets.items():
            pos, side, lens = face_entries(iv0, m, sb, 0, A_LEN)
            if len(pos) < MIN_EV:
                h7.write_row(p_a, [name, f"f{k}", "skipped_lowN",
                                   len(pos), "", "", "", "", ""])
                continue
            net = side * g60[pos] - MAKER
            rvv = rv[pos]
            edges = np.quantile(rvv, np.linspace(0.1, 0.9, 9))
            dec = np.searchsorted(edges, rvv)
            for d_ in range(10):
                md = dec == d_
                if md.sum() == 0:
                    continue
                h7.write_row(p_a, [
                    name, f"f{k}", "decile", d_, int(md.sum()),
                    g3._f(float(np.median(net[md])), 2),
                    g3._f(float(np.mean(net[md])), 2),
                    g3._f(_q(net[md], 25), 2),
                    g3._f(_q(net[md], 5), 2)])
            worst = net <= np.quantile(net, 0.05)
            top2 = float((dec[worst] >= 8).mean())
            hrs = (dates[pos[worst]].astype(np.float64) // 3600) % 24
            hq = [float(((hrs >= a) & (hrs < a + 6)).mean())
                  for a in (0, 6, 12, 18)]
            h7.write_row(p_a, [
                name, f"f{k}", "worst5", int(worst.sum()),
                g3._f(top2, 3),
                g3._f(float(np.median(lens[worst])), 1),
                g3._f(hq[0], 2), g3._f(hq[1], 2),
                g3._f(hq[2] + hq[3], 2)])
            n = len(net)
            h7.write_row(p_a, [
                name, f"f{k}", "rho", "",
                g3._f(float(spearman_z(rvv) @ spearman_z(net)) / n, 4),
                g3._f(float(spearman_z(rvv)
                            @ spearman_z(np.abs(net))) / n, 4),
                g3._f(float(np.mean(net)), 2),
                g3._f(_q(net, 25), 2),
                g3._f(float(np.median(net)), 2)])
        print(f"[attr] f{k} done", flush=True)
    print("[attr] -> " + p_a, flush=True)


def stage_lever(args):
    p_l = os.path.join(OUT_DIR, "results_lever.tsv")
    if os.path.exists(p_l):
        os.remove(p_l)
    h7.ensure_tsv(p_l, LEVER_COLS)
    arr = x10.v3_arr()
    logc = np.log(np.asarray(arr[:g3.DEV_END, 4], dtype=np.float64))
    rv = trailing_rv_global(logc)
    g60 = gross_bps(logc, H)
    alive = {("L1",): 0, ("L2",): 0}
    for k in g3.FOLDS:
        iv0, n_iv, sets = event_streams(k, arr)
        for name, (m, sb) in sets.items():
            posA, sideA, _ = face_entries(iv0, m, sb, 0, A_LEN)
            posB, sideB, _ = face_entries(iv0, m, sb, B0, n_iv)
            if len(posB) < MIN_EV or len(posA) < MIN_EV:
                continue
            net = sideB * g60[posB] - MAKER
            rvv = rv[posB]
            n = len(net)
            mean_b, q1_b = float(np.mean(net)), _q(net, 25)
            med_b = float(np.median(net))

            # L1 vol-parity weights
            w = 1.0 / np.clip(rvv, 1e-12, None)
            w *= n / w.sum()
            mean_a = float(np.average(net, weights=w))
            q1_a = wquant(net, w, 0.25)
            med_a = wquant(net, w, 0.50)
            ok1 = (mean_a - mean_b > 0 and q1_a - q1_b > 0
                   and med_a > 0)
            h7.write_row(p_l, [
                name, f"f{k}", "L1", n, g3._f(float(
                    (w ** 2).sum() and n ** 2 / (w ** 2).sum()), 1),
                g3._f(mean_b, 2), g3._f(mean_a, 2),
                g3._f(mean_a - mean_b, 2), g3._f(q1_b, 2),
                g3._f(q1_a, 2), g3._f(q1_a - q1_b, 2),
                g3._f(med_b, 2), g3._f(med_a, 2), "nan", "nan",
                int(ok1)])

            # L2 top-RV-decile exclusion (threshold from A-face entries)
            thr = float(np.quantile(rv[posA], 0.90))
            keep = rvv <= thr
            n_k = int(keep.sum())
            n_x = n - n_k
            if n_k < MIN_EV or n_x == 0:
                continue
            mean_k, q1_k = float(np.mean(net[keep])), _q(net[keep], 25)
            med_k = float(np.median(net[keep]))
            rng = np.random.default_rng([L2_SEED, k,
                                         ["XT", "DC", "TH"].index(name)])
            nm = np.empty(N_DRAWS)
            nq = np.empty(N_DRAWS)
            for j in range(N_DRAWS):
                kp = np.ones(n, dtype=bool)
                kp[rng.choice(n, size=n_x, replace=False)] = False
                nm[j] = float(np.mean(net[kp]))
                nq[j] = _q(net[kp], 25)
            ok2 = (mean_k - mean_b > 0 and q1_k - q1_b > 0
                   and med_k > 0 and mean_k > _q(nm, 95))
            h7.write_row(p_l, [
                name, f"f{k}", "L2", n, n_k,
                g3._f(mean_b, 2), g3._f(mean_k, 2),
                g3._f(mean_k - mean_b, 2), g3._f(q1_b, 2),
                g3._f(q1_k, 2), g3._f(q1_k - q1_b, 2),
                g3._f(med_b, 2), g3._f(med_k, 2),
                g3._f(_q(nm, 95), 2), g3._f(_q(nq, 95), 2), int(ok2)])
        print(f"[lever] f{k} done", flush=True)

    lv = pd.read_csv(p_l, sep="\t")
    print("=" * 72)
    for name in ("XT", "DC", "TH"):
        for lever in ("L1", "L2"):
            g = lv[(lv["set"] == name) & (lv["lever"] == lever)]
            n_alive = int(g["alive"].sum())
            print(f"[{name} {lever}] alive folds {n_alive}/{len(g)} "
                  f"-> {'ALIVE' if n_alive >= 3 else 'dead'}")
    print("=" * 72)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["attr", "lever"])
    args = ap.parse_args()
    (stage_attr if args.stage == "attr" else stage_lever)(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
