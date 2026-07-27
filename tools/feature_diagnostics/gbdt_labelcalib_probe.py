#!/usr/bin/env python
"""Phase 0 of btcusdt_1min_label_redesign — isotonic calibration readout.

Zero HGB fits (design FROZEN 2026-07-27 section 2). Consumes only the four
frozen npz v3_C00_h60_f{0..3} three-face streams:
  * heldout face  p_iv/r_iv/pos_iv (round 11, fit = inner-train 343,560)
  * insample face p_tr/r_tr/pos_tr (round 10, fit = full TRAIN 460,000)

Question: how much of the R-TH01 tau* fold instability
[0.700, 0.480, 0.620, 0.600] is cross-regime calibration drift?

Readouts (pre-registered as readouts, none is a gate):
  1. pi*_f = iso_f(tau*_f) — tau* mapped into calibrated win-prob space;
     spread(pi*) vs spread(tau*) = 0.220
  2. pi_bar = median(pi*_f); per-fold inverse tau_f(pi_bar) on the round-10
     87-point P_GRID, and heldout bar-accounting net@maker2 at that single
     calibrated threshold
  3. reliability: 10 own-quantile bins, ECE + Brier, heldout vs insample
     face (same bars, bit-asserted) = per-fold in-sample calibration bias
  4. pool-degradation diagnostics (L-XO01 audit vaccine): live n, p_side
     support vs tau*, min bin occupancy

Anchors (zero fit, all must pass before any readout is written):
  A1 pos_iv==pos_tr and r_iv==r_tr bit-identical, 4 folds
  A2 heldout h60 battery strings at 12 tau x 4 folds string-identical to
     the round-11 results_frontier.tsv (frozen x10.battery_coord + r64)
  A3 th.tau_pick on that TSV re-derives the TAU_STAR literal, 4/4
  A4 isotonic determinism (fit twice -> np.array_equal on P_GRID) and
     monotone hand toy

Output: autoresearch/btcusdt_1min_label_redesign/results_phase0_calib.tsv
(long form: block/fold/key/value). Per-bin reliability table printed to
stdout for the report. No npz is rewritten; nothing else is touched.
"""
import os
import sys
import warnings

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gbdt_3class_probe as g3       # frozen: label_3class, _f, FOLDS
import gbdt_execdom_probe as x10     # frozen: coord_streams, battery, npz
import gbdt_tauheldout_probe as th   # frozen: TAU_GRID, tau_pick, literals

OUT_DIR = os.path.join("autoresearch", "btcusdt_1min_label_redesign")
OUT_TSV = os.path.join(OUT_DIR, "results_phase0_calib.tsv")

H = 60
C_BPS = 10                            # label threshold c (bps), frozen
MAKER = 2.0                           # net@maker2 round-trip cost (bps)
N_BINS = 10                           # reliability bins (own quantiles)
TAU_STAR = {0: 0.700, 1: 0.480, 2: 0.620, 3: 0.600}   # R-TH01 literal
P_GRID = np.asarray(x10.P_GRID, dtype=np.float64)      # 87-point grid

COLUMNS = ["block", "fold", "key", "value"]


def _rows_append(rows, block, fold, **kv):
    for k, v in kv.items():
        rows.append([block, fold, k, v])


def bar_net_mk2(sgn, r64, p_side, tau):
    """Bar-accounting net@maker2 (the round-11 selection-rule quantity)."""
    live = (p_side >= tau) & (sgn != 0)
    n = int(live.sum())
    if n == 0:
        return 0, float("nan")
    return n, float(np.mean(sgn[live] * r64[live]) * 1e4 - MAKER)


def fit_iso(ps, y):
    iso = IsotonicRegression(increasing=True, out_of_bounds="clip")
    iso.fit(ps.astype(np.float64), y.astype(np.float64))
    return iso


def iso_inverse(iso, target):
    """min{p in P_GRID: iso(p) >= target}; NaN when unreachable."""
    pred = iso.predict(P_GRID)
    ok = pred >= target - 1e-12
    return float(P_GRID[ok][0]) if ok.any() else float("nan")


# ----------------------------------------------------------------- anchors
def anchors():
    print("[anchor A1] pos_iv==pos_tr, r_iv==r_tr bit-identical")
    for k in g3.FOLDS:
        z = x10.load_npz(H, k, need_tail=True)
        assert np.array_equal(z["pos_iv"], z["pos_tr"]), k
        assert np.array_equal(z["r_iv"], z["r_tr"]), k
    print("    4/4 folds OK")

    print("[anchor A2] heldout battery strings vs round-11 frontier TSV")
    fr = th.read_frontier(th.OUT_DIR)
    fr_str = pd.read_csv(os.path.join(th.OUT_DIR, "results_frontier.tsv"),
                         sep="\t", dtype=str)   # literal cells, '+' kept
    arr = x10.v3_arr()
    n_checked = 0
    for k in g3.FOLDS:
        z = x10.load_npz(H, k, need_tail=True)
        p, pos = z["p_iv"], z["pos_iv"]
        r64 = x10.r64_at(arr, pos, H)
        d = np.nanmax(np.abs(r64 - z["r_iv"].astype(np.float64)))
        assert d < 1e-6, (k, d)
        for tau in th.TAU_GRID:
            b = x10.battery_coord(p, r64, pos, "pside", float(tau))
            lit = th.battery_row_literals(b, tau, len(pos))
            row = fr_str[(fr_str.h == str(H)) & (fr_str.fold == str(k))
                         & (fr_str.face == "heldout")
                         & (fr_str.tau == f"{tau:.3f}")]
            assert len(row) == 1, (k, tau, len(row))
            row = row.iloc[0]
            for col in ("n_sel", "n_live", "net_maker2", "net_taker10",
                        "gross_bps", "n_clu", "net_clu_maker2"):
                assert str(row[col]) == lit[col], (k, tau, col,
                                                   str(row[col]), lit[col])
            n_checked += 1
    print(f"    {n_checked} rows string-identical (12 tau x 4 folds)")

    print("[anchor A3] tau_pick re-derives TAU_STAR literal")
    for k in g3.FOLDS:
        t = th.tau_pick(fr, H, k, "heldout")
        assert np.isclose(t, TAU_STAR[k]), (k, t, TAU_STAR[k])
    print(f"    4/4: {[TAU_STAR[k] for k in g3.FOLDS]}")

    print("[anchor A4] isotonic determinism + monotone toy")
    rng = np.random.default_rng(20260727)
    xs = rng.uniform(0.3, 0.8, 5000)
    ys = (rng.uniform(0, 1, 5000) < np.clip(xs, 0, 1)).astype(float)
    i1, i2 = fit_iso(xs, ys), fit_iso(xs, ys)
    assert np.array_equal(i1.predict(P_GRID), i2.predict(P_GRID))
    pr = i1.predict(P_GRID)
    assert np.all(np.diff(pr) >= -1e-12)
    toy_x = np.array([0.4, 0.4, 0.5, 0.5, 0.6, 0.6])
    toy_y = np.array([0.0, 0.0, 0.0, 1.0, 1.0, 1.0])
    toy = fit_iso(toy_x, toy_y).predict(np.array([0.4, 0.5, 0.6]))
    assert np.allclose(toy, [0.0, 0.5, 1.0]), toy
    print("    OK (bit-identical refit, monotone grid, hand toy)")
    return fr, arr


# ------------------------------------------------------------------- main
def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    fr, arr = anchors()
    rows = []
    _rows_append(rows, "anchor", -1, frontier_rows_checked=48,
                 tau_pick_match="4/4", bitident="4/4", iso_determinism="ok")

    isos, pi_star, faces_cache = {}, {}, {}
    for k in g3.FOLDS:
        z = x10.load_npz(H, k, need_tail=True)
        r64 = x10.r64_at(arr, z["pos_iv"], H)
        lab = g3.label_3class(r64, C_BPS)
        faces_cache[k] = {}
        for face, p in (("heldout", z["p_iv"]), ("insample", z["p_tr"])):
            _, sgn, p_side = x10.coord_streams(p)
            live0 = sgn != 0
            y = (lab[live0] == sgn[live0]).astype(np.float64)
            ps = p_side[live0].astype(np.float64)
            faces_cache[k][face] = (sgn, p_side, ps, y, r64)
        sgn, p_side, ps, y, _ = faces_cache[k]["heldout"]
        isos[k] = fit_iso(ps, y)
        pi_star[k] = float(isos[k].predict([TAU_STAR[k]])[0])
        n_at, net_at = bar_net_mk2(sgn, r64, p_side, TAU_STAR[k])
        _rows_append(rows, "taumap", k,
                     tau_star=f"{TAU_STAR[k]:.3f}",
                     pi_star=g3._f(pi_star[k]),
                     n_live_at_taustar=n_at,
                     net_mk2_at_taustar=g3._f(net_at, 2))

    taus = np.array([TAU_STAR[k] for k in g3.FOLDS])
    pis = np.array([pi_star[k] for k in g3.FOLDS])
    pi_bar = float(np.median(pis))
    _rows_append(rows, "summary", -1,
                 tau_spread=g3._f(taus.max() - taus.min(), 3),
                 pi_spread=g3._f(pis.max() - pis.min()),
                 pi_bar=g3._f(pi_bar),
                 pi_values=",".join(g3._f(v) for v in pis))

    for k in g3.FOLDS:
        sgn, p_side, ps, y, r64 = faces_cache[k]["heldout"]
        t_inv = iso_inverse(isos[k], pi_bar)
        if np.isfinite(t_inv):
            n_c, net_c = bar_net_mk2(sgn, r64, p_side, t_inv)
        else:
            n_c, net_c = 0, float("nan")
        _rows_append(rows, "common_pi", k,
                     pi_bar=g3._f(pi_bar),
                     tau_at_pibar=(f"{t_inv:.3f}" if np.isfinite(t_inv)
                                   else "nan"),
                     dtau=(g3._f(t_inv - TAU_STAR[k], 3)
                           if np.isfinite(t_inv) else "nan"),
                     n_live=n_c, net_mk2=g3._f(net_c, 2))

    print("\n[reliability] 10 own-quantile bins per face "
          "(bin table below feeds the report)")
    for k in g3.FOLDS:
        rel = {}
        for face in ("heldout", "insample"):
            _, _, ps, y, _ = faces_cache[k][face]
            edges = np.quantile(ps, np.linspace(0, 1, N_BINS + 1))
            edges[0] -= 1e-9
            edges[-1] += 1e-9
            idx = np.digitize(ps, edges[1:-1])
            ece, bins = 0.0, []
            for b in range(N_BINS):
                m = idx == b
                nb = int(m.sum())
                yb, pb = float(y[m].mean()), float(ps[m].mean())
                ece += nb / len(ps) * abs(yb - pb)
                bins.append((nb, pb, yb))
            rel[face] = dict(ece=ece, brier=float(np.mean((ps - y) ** 2)),
                             base=float(y.mean()), pmean=float(ps.mean()),
                             bins=bins)
            print(f"    f{k} {face:8s} " + " ".join(
                f"[{pb:.3f}->{yb:.3f}/{nb}]" for nb, pb, yb in bins))
        _rows_append(rows, "reliability", k,
                     ece_heldout=g3._f(rel["heldout"]["ece"]),
                     ece_insample=g3._f(rel["insample"]["ece"]),
                     brier_heldout=g3._f(rel["heldout"]["brier"]),
                     brier_insample=g3._f(rel["insample"]["brier"]),
                     base_y_heldout=g3._f(rel["heldout"]["base"]),
                     base_y_insample=g3._f(rel["insample"]["base"]),
                     mean_pside_heldout=g3._f(rel["heldout"]["pmean"]),
                     mean_pside_insample=g3._f(rel["insample"]["pmean"]))

        sgn, p_side, ps, y, _ = faces_cache[k]["heldout"]
        min_bin = min(nb for nb, _, _ in rel["heldout"]["bins"])
        _rows_append(rows, "pool", k,
                     n_live0=len(ps), ps_min=g3._f(ps.min()),
                     ps_max=g3._f(ps.max()),
                     n_ge_taustar=int((ps >= TAU_STAR[k]).sum()),
                     min_bin_n=min_bin,
                     support_above_taustar=g3._f(ps.max() - TAU_STAR[k]))

    pd.DataFrame(rows, columns=COLUMNS).to_csv(OUT_TSV, sep="\t",
                                               index=False)
    print(f"\n[done] wrote {OUT_TSV} ({len(rows)} rows)")
    print(f"    tau* spread {taus.max() - taus.min():.3f} -> pi* spread "
          f"{pis.max() - pis.min():.4f}  (pre-registered read: "
          "pi* spread < 0.05 => instability mostly calibration drift)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
