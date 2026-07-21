"""BTC 1MIN exit-freedom oracle precheck — exit_oracle campaign.

Pre-registered design: autoresearch/btcusdt_1min_exit_oracle/design.md
(FROZEN 2026-07-21, adjudications A-L all defaults incl. K1 — the episode
population, the 92-rule literal grid, the A/B split, the null construction,
the bracket-width definition and the verdict tree must NOT change here
without re-registration).

Zero fit, zero training. The RL restart direction (role 2: gated executor
that only decides the EXIT inside R-TH01-selected clusters) gets a paper
verdict BEFORE any training compute: Q1 = exit-freedom upper bound
(ORACLE_max), Q2 = how much a simple pre-registered rule family captures,
Q3 = what survives null correction. RL's reason to exist := the Q1-Q2 gap,
and the gap must exceed the OHLC pricing-bracket noise.

Inputs (all frozen, read-only except the TSVs this file writes):
  * npz v3_C00_h60_f{0..3}: p_iv/r_iv/pos_iv held-out inner-val stream
    (round 11) — the episode population; p/r/pos test stream is touched
    ONLY by --stage slf1 (design decision K1, one-shot read-only).
  * v3 npy columns 1..4 = raw O/H/L/C at the npz absolute row coords
    (round-10 alignment protocol re-asserted in smoke).
  * R-TH01 tau* literal [0.700, 0.480, 0.620, 0.600] — never re-selected.

Frozen rule baseline = h60 Close exit (the R-TH01 accounting's exit leg).
Pricing bracket (decision C): both grids share Close-series triggers; the
optimistic grid exits at the trigger bar's Close, the pessimistic grid
prices the SAME trigger bar at its worst-in-bar (long exits Low, short
exits High). Entry is always Close_t (entry leg proven benign, R-XD01).
Costs maker2/taker10 subtracted per round trip; premiums (vs frozen) are
cost-invariant by construction. Aggregation (frozen decision 1): per-fold
per-episode med (aux Q1, aux mean) -> med4/Q14 across folds.

Stages (sequential; later stages read earlier stages' outputs):
  --stage smoke   zero IO-write. Cluster-extraction anchors vs the round-11
                  heldout battery literals (n_clu + net_clu@mk2), raw<->v3
                  alignment, hand-computed rule-engine toys (both grids),
                  frozen-identity (time-stop-60 == r_iv battery), A/B and
                  window-boundary asserts, null reproducibility.
  --stage main    episodes + ORACLE_max (U60/U240) + 92-rule battery on
                  A/B halves -> results_oracle.tsv / results_rules.tsv;
                  rule_best selection (A face, optimistic mk2 premium
                  med4, tie-break Q14) printed per universe; sizing
                  readout (info only) -> reports/sizing_readout.tsv.
  --stage null    off-signal cluster null, 200 draws x 4 folds, seed
                  20260721: vol-matched (main) + capacity-only (control)
                  arms; statistics oracle_prem / rule_prem / gap ->
                  results_null.tsv. rule_best re-derived from the rules
                  TSV (no re-selection).
  --stage slf1    K1 controlled test read-only decomposition (run ONLY
                  after main+null; enforced): frozen / rule_best / the
                  named SL subfamily / ORACLE on the 4 test folds at
                  tau* -> reports/slf1_test_decomposition.tsv. Zero
                  selection feedback; the frozen row's cluster-mean
                  column is asserted against the R-TH01 net_clu
                  literals (free bit-identical anchor).

Verdicts (guard / main gate / rule-win branch, design section 7) are
printed by gbdt_exitoracle_gate.py (reads the TSVs only).

Usage:
    uv run python tools/feature_diagnostics/gbdt_exitoracle_probe.py --stage smoke
    uv run python tools/feature_diagnostics/gbdt_exitoracle_probe.py --stage main
    uv run python tools/feature_diagnostics/gbdt_exitoracle_probe.py --stage null
    uv run python tools/feature_diagnostics/gbdt_exitoracle_probe.py --stage slf1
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

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gbdt_3class_probe as g3      # frozen: folds, purge, _f, npy path
import gbdt_hgbparam_probe as h7    # frozen: TSV helpers, inner geometry
import gbdt_topq_probe as t9        # frozen: costs, cluster accounting
import gbdt_execdom_probe as x10    # frozen: coord_masks, battery, npz IO

OUT_DIR = os.path.join("autoresearch", "btcusdt_1min_exit_oracle")
REP_DIR = os.path.join(OUT_DIR, "reports")

H_FROZEN = 60                       # frozen baseline = h60 Close exit
W_MAIN, W_SENS = 60, 240            # design decision A
UNIVERSES = {"U60": W_MAIN, "U240": W_SENS}

# R-TH01 operating point (round-11 closure literal; never re-selected)
TAU_STAR = {0: 0.700, 1: 0.480, 2: 0.620, 3: 0.600}

# round-11 results_frontier.tsv heldout-face literals at tau* (smoke anchors)
N_CLU_ANCHOR = {0: 417, 1: 6231, 2: 517, 3: 1144}
NET_CLU_ANCHOR = {0: "+4.13", 1: "+6.97", 2: "+7.61", 3: "+5.31"}
# R-TH01 test-face cluster-dedup literals (slf1 frozen-row anchor)
NET_CLU_TEST_ANCHOR = {0: "+24.72", 1: "-1.45", 2: "-1.97", 3: "+3.04"}

# design decision E: A/B split of the 115k inner-val segment
A_LEN, AB_PURGE = 56_780, 1_440
B_START = A_LEN + AB_PURGE          # 58,220
IV_LEN = h7.INNER_VAL               # 115,000

MAKER, TAKER = t9.MAKER_BPS, t9.TAKER_BPS
MIN_CLU = 50                        # design decision L
N_DRAWS = 200                       # design decision F
NULL_SEED = 20_260_721
RV_WIN = 60                         # trailing realized-vol window (bars)
N_VOL_BINS = 10

ORACLE_COLUMNS = ["universe", "grid", "fold", "half", "n_clu",
                  "frozen_mk2_med", "frozen_mk2_q1", "frozen_mk2_mean",
                  "frozen_tk10_med", "oracle_mk2_med", "oracle_mk2_q1",
                  "oracle_mk2_mean", "prem_med", "prem_q1"]
RULES_COLUMNS = ["rule_id", "family", "universe", "T", "slfam", "grid",
                 "fold", "half", "n_clu", "net_mk2_med", "net_mk2_q1",
                 "net_mk2_mean", "net_tk10_med", "prem_med", "prem_q1"]
NULL_COLUMNS = ["null_type", "statistic", "universe", "grid", "level",
                "real", "p50", "p95", "p99", "n_draws"]
SIZING_COLUMNS = ["fold", "n", "spearman_rho", "dbps_w_minus_eq",
                  "bin1", "bin2", "bin3", "bin4", "bin5"]
SLF1_COLUMNS = ["rule_id", "family", "universe", "grid", "fold", "n_clu",
                "net_mk2_med", "net_mk2_q1", "net_mk2_mean", "prem_med"]


# ------------------------------------------------------------- rule grid
def build_rules():
    """Design decision D: the 92-config literal grid. T=60 -> U60,
    T=240 -> U240 (time-stops 30/60 -> U60, 120/240 -> U240)."""
    rules = []
    for k, uni in ((30, "U60"), (60, "U60"), (120, "U240"), (240, "U240")):
        rules.append(dict(rid=f"ts{k}", family="F1_timestop", universe=uni,
                          tp=None, sl=None, trail=None, be=None, T=k,
                          slfam=False))
    for T in (60, 240):
        uni = "U60" if T == 60 else "U240"
        for d in (10, 20, 30, 50, 75, 100):
            rules.append(dict(rid=f"tr{d}_T{T}", family="F2_trail",
                              universe=uni, tp=None, sl=None, trail=d,
                              be=None, T=T, slfam=True))
        for tp in (20, 35, 50, 75, 100, None):
            for sl in (15, 25, 40, 60, 100, None):
                if tp is None and sl is None:
                    continue
                rid = (f"tp{tp if tp is not None else 'inf'}"
                       f"_sl{sl if sl is not None else 'inf'}_T{T}")
                rules.append(dict(rid=rid, family="F3_tpsl", universe=uni,
                                  tp=tp, sl=sl, trail=None, be=None, T=T,
                                  slfam=sl is not None))
        for b in (15, 30, 50):
            rules.append(dict(rid=f"be{b}_T{T}", family="F4_breakeven",
                              universe=uni, tp=None, sl=None, trail=None,
                              be=b, T=T, slfam=True))
    assert len(rules) == 92, len(rules)
    assert len({r["rid"] for r in rules}) == 92
    return rules


RULES = build_rules()
RULE_BY_ID = {r["rid"]: r for r in RULES}


# ------------------------------------------------------------ rule engine
def _first_true(mask):
    """First True column per row, or mask.shape[1] when the row has none."""
    hit = mask.any(axis=1)
    idx = np.argmax(mask, axis=1)
    idx[~hit] = mask.shape[1]
    return idx


def rule_exit_col(lrc, rule):
    """Exit column (0-based; col j <-> bar offset u=j+1) on the signed
    close path lrc (n x >=T, bps). Design decision C semantics: triggers
    on the Close series only; terminal exit at u=T. Same-bar TP/SL tie ->
    SL priority (vacuous under Close triggers: one close cannot be both
    >= tp and <= -sl; kept for literal completeness)."""
    T = rule["T"]
    m = lrc[:, :T]
    n = m.shape[0]
    if rule["family"] == "F1_timestop":
        return np.full(n, T - 1, dtype=np.int64)
    if rule["family"] == "F3_tpsl":
        ftp = (_first_true(m >= rule["tp"]) if rule["tp"] is not None
               else np.full(n, T, dtype=np.int64))
        fsl = (_first_true(m <= -rule["sl"]) if rule["sl"] is not None
               else np.full(n, T, dtype=np.int64))
        trig = np.where(fsl <= ftp, fsl, ftp)     # tie -> SL priority
        return np.minimum(trig, T - 1)
    if rule["family"] == "F2_trail":
        peak = np.maximum(np.maximum.accumulate(m, axis=1), 0.0)
        trig = _first_true(peak - m >= rule["trail"])
        return np.minimum(trig, T - 1)
    if rule["family"] == "F4_breakeven":
        arm = _first_true(m >= rule["be"])        # col of arming bar
        cols = np.arange(T, dtype=np.int64)[None, :]
        trig = _first_true((m <= 0.0) & (cols > arm[:, None]))
        return np.minimum(trig, T - 1)
    raise ValueError(rule["family"])


# --------------------------------------------------------- episode paths
def episode_paths(arr, pos_e, side, w=W_SENS):
    """Signed close path lrc and signed worst-in-bar path lrw (n x w,
    bps, float64) for entries at absolute rows pos_e with sides side.
    Entry price = Close_t (decision C); worst-in-bar = Low for longs,
    High for shorts."""
    rows = pos_e[:, None] + np.arange(1, w + 1)[None, :]
    p0 = np.asarray(arr[pos_e, 4], dtype=np.float64)[:, None]
    c = np.asarray(arr[rows, 4], dtype=np.float64)
    hi = np.asarray(arr[rows, 2], dtype=np.float64)
    lo = np.asarray(arr[rows, 3], dtype=np.float64)
    s = side[:, None].astype(np.float64)
    lrc = s * np.log(c / p0) * 1e4
    worst = np.where(s > 0, lo, hi)
    lrw = s * np.log(worst / p0) * 1e4
    return lrc, lrw


def gross_at(lrc, lrw, col):
    """(optimistic, pessimistic) gross bps at exit column `col`."""
    rows = np.arange(len(col))
    return lrc[rows, col], lrw[rows, col]


def oracle_gross(lrc, lrw, w):
    """Perfect-hindsight exit within [1, w], per grid; the pessimistic
    oracle maximizes the worst-in-bar-priced path itself (honest upper
    bound under that pricing)."""
    return lrc[:, :w].max(axis=1), lrw[:, :w].max(axis=1)


# ------------------------------------------------------- episode extract
def fold_entries(z, fold):
    """Cluster-first-bar entries from the held-out inner-val stream at
    tau* (decision B): absolute rows, sides, and A/B half labels
    ('A'/'B'/'P' for the purge zone, dropped downstream)."""
    p, pos = z["p_iv"], z["pos_iv"]
    sgn, _sel, live = x10.coord_masks(p, "pside", TAU_STAR[fold])
    pos_l, sgn_l = pos[live], sgn[live]
    first = np.concatenate([[True], np.diff(pos_l) > 1]) \
        if len(pos_l) else np.zeros(0, bool)
    pos_e, side = pos_l[first], sgn_l[first].astype(np.int64)
    rel = pos_e - pos[0]
    half = np.where(rel < A_LEN, "A",
                    np.where(rel >= B_START, "B", "P"))
    return pos_e, side, half, (pos, live, sgn)


def _q(v, q):
    return float(np.percentile(v, q)) if len(v) else float("nan")


def med_q1_mean(v):
    if len(v) < MIN_CLU:
        return float("nan"), float("nan"), float("nan")
    return float(np.median(v)), _q(v, 25), float(np.mean(v))


# ------------------------------------------------------------------ smoke
def stage_smoke(args):
    arr = x10.v3_arr()

    print("[smoke 1] cluster extraction vs round-11 heldout battery "
          "anchors (tau* literal)", flush=True)
    for k in g3.FOLDS:
        z = x10.load_npz(H_FROZEN, k)
        assert "p_iv" in z, f"npz f{k} lacks p_iv (round-11 keys)"
        r64 = x10.r64_at(arr, z["pos_iv"], H_FROZEN)
        d = np.nanmax(np.abs(r64 - z["r_iv"].astype(np.float64)))
        assert d < 1e-6, (k, d)
        b = x10.battery_coord(z["p_iv"], r64, z["pos_iv"], "pside",
                              TAU_STAR[k])
        assert b["n_clu"] == N_CLU_ANCHOR[k], (k, b["n_clu"])
        got = g3._f(b["net_clu_maker2"], 2)
        assert got == NET_CLU_ANCHOR[k], (k, got)
        pos_e, side, half, _ = fold_entries(z, k)
        assert len(pos_e) == b["n_clu"], (k, len(pos_e), b["n_clu"])
        nA = int((half == "A").sum())
        nB = int((half == "B").sum())
        nP = int((half == "P").sum())
        print(f"    f{k} tau*={TAU_STAR[k]:.3f} n_clu={len(pos_e)} "
              f"(A={nA} B={nB} purge-dropped={nP}) "
              f"net_clu@mk2={got} == anchor OK")

    print("[smoke 2] raw<->v3 alignment (round-10 protocol)", flush=True)
    raw = np.load(x10.RAW_NPY, allow_pickle=True)
    v3c = np.asarray(arr[g3.HEAD_DROP:g3.HEAD_DROP + 1000, 4],
                     dtype=np.float64)
    rawc = raw[:, 4].astype(np.float64)
    delta = -1
    for dd in range(0, 5000):
        j = g3.HEAD_DROP + dd
        if rawc[j] == v3c[0] and np.array_equal(rawc[j:j + 1000], v3c):
            delta = dd
            break
    assert delta >= 0, "raw<->v3 offset not found"
    rng = np.random.default_rng(g3.SEED)
    chk = rng.integers(g3.HEAD_DROP, g3.DEV_END - 1, size=3000)
    for c in (1, 2, 3, 4):
        a = np.asarray(arr[chk, c], dtype=np.float64)
        bcol = raw[chk + delta, c].astype(np.float64)
        assert np.array_equal(a, bcol), f"raw col {c} mismatch"
    print(f"    OK (delta={delta}; OHLC equal on 3000 sampled dev rows; "
          "r_iv recompute <1e-6 asserted in smoke 1)")

    print("[smoke 3] rule-engine toys (hand-computed, both grids)",
          flush=True)
    p0 = 100.0
    close = np.array([100.2, 100.8, 99.6, 99.1, 100.05, 99.0])
    high = np.array([100.3, 101.0, 100.9, 99.5, 100.3, 99.2])
    low = np.array([99.9, 100.1, 99.4, 98.6, 99.4, 98.8])
    lc = np.log(close / p0) * 1e4
    lh = np.log(high / p0) * 1e4
    ll = np.log(low / p0) * 1e4
    lrc_L, lrw_L = lc[None, :], ll[None, :]        # long
    lrc_S, lrw_S = -lc[None, :], -lh[None, :]      # short
    mk = lambda **kw: dict(dict(family="F3_tpsl", tp=None, sl=None,
                                trail=None, be=None, T=6), **kw)
    # time-stop k=2 -> exit col 1
    assert rule_exit_col(lrc_L, mk(family="F1_timestop", T=2))[0] == 1
    # TP50/SL40: TP first crossed at u2 (+79.7), SL at u3 (-40.1) -> u2
    assert rule_exit_col(lrc_L, mk(tp=50, sl=40))[0] == 1
    # SL-only 40 -> u3; pessimistic prices the trigger bar at Low
    j = rule_exit_col(lrc_L, mk(sl=40))[0]
    assert j == 2
    go, gp = gross_at(lrc_L, lrw_L, np.array([j]))
    assert np.isclose(go[0], np.log(99.6 / p0) * 1e4)
    assert np.isclose(gp[0], np.log(99.4 / p0) * 1e4)
    # TP-only 15 -> u1 (lrc1 = +19.98 >= 15)
    assert rule_exit_col(lrc_L, mk(tp=15))[0] == 0
    # no trigger -> terminal col 5
    assert rule_exit_col(lrc_L, mk(tp=200, sl=200))[0] == 5
    # trailing 100: peak +79.7 at u2, drawdown 119.8 at u3 -> u3
    assert rule_exit_col(lrc_L, mk(family="F2_trail", trail=100))[0] == 2
    # trailing 15 SHORT: entry-anchored peak floor 0 -> dd_u1 = +20 -> u1
    # (without the 0-floor the peak would be lrc1 and u1 could not fire)
    assert rule_exit_col(lrc_S, mk(family="F2_trail", trail=15))[0] == 0
    # breakeven 50: armed u2 (+79.7), first u>2 with lrc<=0 -> u3
    assert rule_exit_col(lrc_L, mk(family="F4_breakeven", be=50))[0] == 2
    # breakeven never armed -> terminal
    assert rule_exit_col(lrc_L, mk(family="F4_breakeven", be=200))[0] == 5
    # oracle: optimistic max at u2 close; pessimistic max = +10.0bps (L2)
    oo, op = oracle_gross(lrc_L, lrw_L, 6)
    assert np.isclose(oo[0], np.log(100.8 / p0) * 1e4)
    assert np.isclose(op[0], np.log(100.1 / p0) * 1e4)
    # Close-trigger tie vacuity: one close cannot cross tp and -sl at once
    ftp = _first_true(lrc_L[:, :6] >= 15)
    fsl = _first_true(lrc_L[:, :6] <= -15)
    assert ftp[0] != fsl[0]
    print("    OK (TP/SL, SL-only pess pricing, trailing 0-floor, "
          "breakeven arm/never-armed, terminal, oracle both grids)")

    print("[smoke 4] A/B geometry + window-boundary asserts", flush=True)
    assert A_LEN + AB_PURGE + (IV_LEN - B_START) == IV_LEN
    assert W_SENS < AB_PURGE and W_SENS + H_FROZEN < g3.PURGE + IV_LEN
    for k in g3.FOLDS:
        z = x10.load_npz(H_FROZEN, k)
        pos = z["pos_iv"]
        assert len(pos) == IV_LEN
        assert np.array_equal(np.diff(pos), np.ones(IV_LEN - 1)), k
        # B-tail windows extend into the outer purge only: never reach test
        te0 = pos[-1] + 1 + g3.PURGE
        assert pos[-1] + W_SENS < te0, k
        pos_e, side, half, _ = fold_entries(z, k)
        relA = pos_e[half == "A"] - pos[0]
        assert relA.max() < A_LEN
        # A windows die inside the A/B purge: last A entry + W < B start
        assert relA.max() + W_SENS < B_START, k
    print(f"    OK (A {A_LEN} / purge {AB_PURGE} / B {IV_LEN - B_START}; "
          f"W_max {W_SENS} crosses neither A->B nor into test)")

    print("[smoke 5] frozen identity: time-stop-60 == r_iv battery exit",
          flush=True)
    z = x10.load_npz(H_FROZEN, 0)
    pos_e, side, half, _ = fold_entries(z, 0)
    lrc, lrw = episode_paths(arr, pos_e, side)
    j60 = rule_exit_col(lrc, RULE_BY_ID["ts60"])
    go, _gp = gross_at(lrc, lrw, j60)
    ref = side * x10.r64_at(arr, pos_e, H_FROZEN) * 1e4
    assert np.allclose(go, ref, atol=1e-9), np.abs(go - ref).max()
    print(f"    OK (f0, {len(pos_e)} episodes, max|diff| "
          f"{np.abs(go - ref).max():.2e})")

    print("[smoke 6] null-draw reproducibility (seed frozen)", flush=True)
    rng1 = np.random.default_rng(NULL_SEED)
    rng2 = np.random.default_rng(NULL_SEED)
    a = [rng1.choice(1000, size=50, replace=False) for _ in range(3)]
    b = [rng2.choice(1000, size=50, replace=False) for _ in range(3)]
    assert all(np.array_equal(x, y) for x, y in zip(a, b))
    print("    OK (identical draws under the frozen seed)")
    print("\n[smoke] ALL PASS", flush=True)


# ------------------------------------------------------------------- main
def stage_main(args, oracle_tsv, rules_tsv, sizing_tsv):
    arr = x10.v3_arr()
    per_fold = {}
    for k in g3.FOLDS:
        z = x10.load_npz(H_FROZEN, k)
        pos_e, side, half, _ = fold_entries(z, k)
        lrc, lrw = episode_paths(arr, pos_e, side)
        fz_o, fz_p = gross_at(lrc, lrw,
                              np.full(len(pos_e), H_FROZEN - 1,
                                      dtype=np.int64))
        p_iv = z["p_iv"]
        pos_iv = z["pos_iv"]
        # entry p_side (sizing readout)
        _sc, _sg, ps_all = x10.coord_streams(p_iv)
        ps_e = ps_all[np.searchsorted(pos_iv, pos_e)]
        per_fold[k] = dict(pos_e=pos_e, side=side, half=half, lrc=lrc,
                           lrw=lrw, fz=dict(opt=fz_o, pess=fz_p),
                           ps=ps_e)
        for uni, w in UNIVERSES.items():
            or_o, or_p = oracle_gross(lrc, lrw, w)
            per_fold[k][uni] = dict(opt=or_o, pess=or_p)
        print(f"    [main f{k}] episodes A="
              f"{int((half == 'A').sum())} B={int((half == 'B').sum())} "
              f"purge-dropped={int((half == 'P').sum())}", flush=True)

    # ------------------------------------------------ oracle TSV
    for uni in UNIVERSES:
        for grid in ("opt", "pess"):
            for k in g3.FOLDS:
                for hf in ("A", "B"):
                    m = per_fold[k]["half"] == hf
                    fz = per_fold[k]["fz"][grid][m]
                    org = per_fold[k][uni][grid][m]
                    fm, fq, fmean = med_q1_mean(fz)
                    om, oq, omean = med_q1_mean(org)
                    pm, pq, _ = med_q1_mean(org - fz)
                    h7.write_row(oracle_tsv, [
                        uni, grid, k, hf, int(m.sum()),
                        g3._f(fm - MAKER, 2), g3._f(fq - MAKER, 2),
                        g3._f(fmean - MAKER, 2), g3._f(fm - TAKER, 2),
                        g3._f(om - MAKER, 2), g3._f(oq - MAKER, 2),
                        g3._f(omean - MAKER, 2),
                        g3._f(pm, 2), g3._f(pq, 2)])
    print("    [main] results_oracle.tsv written", flush=True)

    # ------------------------------------------------- rules TSV
    prem_A = {}          # (rid) -> per-fold A-half opt premium med
    for rule in RULES:
        for k in g3.FOLDS:
            pf = per_fold[k]
            j = rule_exit_col(pf["lrc"], rule)
            go, gp = gross_at(pf["lrc"], pf["lrw"], j)
            for grid, gg in (("opt", go), ("pess", gp)):
                for hf in ("A", "B"):
                    m = pf["half"] == hf
                    net = gg[m]
                    prem = net - pf["fz"][grid][m]
                    nm, nq, nmean = med_q1_mean(net)
                    pm, pq, _ = med_q1_mean(prem)
                    if grid == "opt" and hf == "A":
                        prem_A.setdefault(rule["rid"], {})[k] = pm
                    h7.write_row(rules_tsv, [
                        rule["rid"], rule["family"], rule["universe"],
                        rule["T"], int(rule["slfam"]), grid, k, hf,
                        int(m.sum()), g3._f(nm - MAKER, 2),
                        g3._f(nq - MAKER, 2), g3._f(nmean - MAKER, 2),
                        g3._f(nm - TAKER, 2), g3._f(pm, 2),
                        g3._f(pq, 2)])
    print("    [main] results_rules.tsv written (92 rules x 2 grids x "
          "4 folds x 2 halves)", flush=True)

    # rule_best per universe (decision E: A face, opt mk2 premium med4,
    # tie-break Q14). The gate recomputes this from the TSV; printed here
    # for the log only.
    for uni in UNIVERSES:
        best = select_rule_best(prem_A, uni)
        print(f"    [main] rule_best[{uni}] = {best[0]} "
              f"(A-face opt prem med4 {best[1]:+.2f}, Q14 {best[2]:+.2f})",
              flush=True)
        # per-fold control arm (record)
        for k in g3.FOLDS:
            cand = [(prem_A[r["rid"]][k], r["rid"]) for r in RULES
                    if r["universe"] == uni
                    and np.isfinite(prem_A[r["rid"]][k])]
            if cand:
                v, rid = max(cand)
                print(f"        per-fold control f{k}: {rid} "
                      f"(A prem med {v:+.2f})", flush=True)

    # -------------------------------------------- sizing readout (info)
    from scipy.stats import spearmanr
    for k in g3.FOLDS:
        pf = per_fold[k]
        m = pf["half"] == "B"
        net = pf["fz"]["opt"][m] - MAKER
        ps = pf["ps"][m]
        n = int(m.sum())
        if n < MIN_CLU:
            continue
        qs = np.quantile(ps, [0.2, 0.4, 0.6, 0.8])
        binid = np.searchsorted(qs, ps)
        med_bins = [float(np.median(net[binid == i])) if
                    (binid == i).any() else float("nan")
                    for i in range(5)]
        rho = float(spearmanr(np.arange(5), med_bins).statistic)
        wgt = ps - TAU_STAR[k]
        wgt = wgt / wgt.sum() if wgt.sum() > 0 else np.full(n, 1.0 / n)
        db = float(np.sum(wgt * net) - np.mean(net))
        h7.write_row(sizing_tsv, [k, n, g3._f(rho, 3), g3._f(db, 2)]
                     + [g3._f(v, 2) for v in med_bins])
        print(f"    [sizing f{k}] n={n} rho={rho:+.3f} "
              f"dbps(w-eq)={db:+.2f} bins={[g3._f(v, 2) for v in med_bins]}",
              flush=True)


def select_rule_best(prem_A, uni):
    """(rid, med4, q14) maximizing the A-face optimistic mk2 premium med4,
    tie-break Q14 (decision E). Rules with any non-finite fold med are
    excluded (capacity floor already NaNs thin cells)."""
    best = None
    for r in RULES:
        if r["universe"] != uni:
            continue
        v = np.array([prem_A[r["rid"]][k] for k in g3.FOLDS])
        if not np.isfinite(v).all():
            continue
        key = (float(np.median(v)), float(np.percentile(v, 25)))
        if best is None or key > best[1:]:
            best = (r["rid"], *key)
    assert best is not None, uni
    return best


def prem_A_from_tsv(rules_tsv):
    df = pd.read_csv(rules_tsv, sep="\t")
    sub = df[(df.grid == "opt") & (df.half == "A")]
    out = {}
    for r in sub.itertuples():
        out.setdefault(r.rule_id, {})[int(r.fold)] = float(r.prem_med)
    return out


# ------------------------------------------------------------------- null
def _bar_readouts(arr, pos_bars, rules_best, chunk=8192):
    """Per-bar episode readouts for BOTH sides at every candidate bar:
    dict[(side, grid)] -> frozen gross, dict[(side, grid, uni)] -> oracle
    gross and rule_best gross. float64, chunked to bound memory."""
    n = len(pos_bars)
    fz = {(s, g): np.empty(n) for s in (1, -1) for g in ("opt", "pess")}
    orc = {(s, g, u): np.empty(n) for s in (1, -1)
           for g in ("opt", "pess") for u in UNIVERSES}
    rb = {(s, g, u): np.empty(n) for s in (1, -1)
          for g in ("opt", "pess") for u in UNIVERSES}
    for lo_i in range(0, n, chunk):
        sl = slice(lo_i, min(lo_i + chunk, n))
        pe = pos_bars[sl]
        for s in (1, -1):
            side = np.full(len(pe), s, dtype=np.int64)
            lrc, lrw = episode_paths(arr, pe, side)
            f_o, f_p = gross_at(
                lrc, lrw, np.full(len(pe), H_FROZEN - 1, dtype=np.int64))
            fz[(s, "opt")][sl], fz[(s, "pess")][sl] = f_o, f_p
            for u, w in UNIVERSES.items():
                o_o, o_p = oracle_gross(lrc, lrw, w)
                orc[(s, "opt", u)][sl] = o_o
                orc[(s, "pess", u)][sl] = o_p
                j = rule_exit_col(lrc, RULE_BY_ID[rules_best[u]])
                r_o, r_p = gross_at(lrc, lrw, j)
                rb[(s, "opt", u)][sl] = r_o
                rb[(s, "pess", u)][sl] = r_p
    return fz, orc, rb


def trailing_rv(arr, pos_bars):
    """Trailing RV_WIN-bar std (ddof=1) of 1-bar log close returns,
    valued AT each bar (frozen literal, design decision F)."""
    lo_r, hi_r = int(pos_bars.min()) - RV_WIN - 1, int(pos_bars.max()) + 1
    c = np.asarray(arr[lo_r:hi_r, 4], dtype=np.float64)
    lr = pd.Series(np.log(c[1:] / c[:-1]))
    rv = lr.rolling(RV_WIN).std().to_numpy()
    # lr[i] = return of bar (lo_r+1+i); rv[i] ends at that bar
    return rv[pos_bars - (lo_r + 1)]


def stage_null(args, null_tsv, rules_tsv):
    arr = x10.v3_arr()
    prem_A = prem_A_from_tsv(rules_tsv)
    rules_best = {u: select_rule_best(prem_A, u)[0] for u in UNIVERSES}
    print(f"[null] rule_best (from rules TSV, no re-selection): "
          f"{rules_best}", flush=True)

    # per-draw per-fold medians: [arm][stat][uni][grid] -> (draws, folds)
    arms = ("volmatch", "capacity")
    stats = ("oracle_prem", "rule_prem")
    med = {a: {st: {u: {g: np.full((N_DRAWS, len(g3.FOLDS)), np.nan)
                        for g in ("opt", "pess")} for u in UNIVERSES}
               for st in stats} for a in arms}
    real = {st: {u: {g: np.full(len(g3.FOLDS), np.nan)
                     for g in ("opt", "pess")} for u in UNIVERSES}
            for st in stats}
    rngs = {"volmatch": np.random.default_rng(NULL_SEED),
            "capacity": np.random.default_rng(NULL_SEED + 1)}

    for k in g3.FOLDS:
        z = x10.load_npz(H_FROZEN, k)
        pos_e, side, half, (pos_iv, live, _sgn) = fold_entries(z, k)
        mB = half == "B"
        posB, sideB = pos_e[mB], side[mB]
        n_real = len(posB)
        # candidate bars = every B-half inner-val bar
        bars = pos_iv[B_START:]
        liveB = live[B_START:]
        off = ~liveB                       # off-signal pool (decision F)
        t0 = time.time()
        fz, orc, rb = _bar_readouts(arr, bars, rules_best)
        print(f"    [null f{k}] per-bar readouts on {len(bars)} B bars "
              f"({time.time() - t0:.0f}s)", flush=True)

        idx_real = np.searchsorted(bars, posB)
        assert np.array_equal(bars[idx_real], posB)
        # consistency: per-bar path == episode path for the real entries
        pf_lrc, pf_lrw = episode_paths(arr, posB, sideB)
        chk_o, chk_p = gross_at(
            pf_lrc, pf_lrw,
            np.full(n_real, H_FROZEN - 1, dtype=np.int64))
        pick = lambda tab, g, u=None: np.where(
            sideB > 0,
            tab[(1, g) if u is None else (1, g, u)][idx_real],
            tab[(-1, g) if u is None else (-1, g, u)][idx_real])
        assert np.allclose(pick(fz, "opt"), chk_o, atol=1e-9)
        assert np.allclose(pick(fz, "pess"), chk_p, atol=1e-9)

        for u in UNIVERSES:
            for gname in ("opt", "pess"):
                op = pick(orc, gname, u) - pick(fz, gname)
                rp = pick(rb, gname, u) - pick(fz, gname)
                if n_real >= MIN_CLU:
                    real["oracle_prem"][u][gname][k] = float(np.median(op))
                    real["rule_prem"][u][gname][k] = float(np.median(rp))

        # vol matching (decision F): decile edges from the REAL entries
        rv = trailing_rv(arr, bars)
        rv_real = rv[idx_real]
        edges = np.quantile(rv_real, np.linspace(0.1, 0.9, N_VOL_BINS - 1))
        bin_real = np.searchsorted(edges, rv_real)
        counts = np.bincount(bin_real, minlength=N_VOL_BINS)
        bin_all = np.searchsorted(edges, rv)
        pools = [np.flatnonzero(off & (bin_all == i) & np.isfinite(rv))
                 for i in range(N_VOL_BINS)]
        pool_flat = np.flatnonzero(off)
        long_frac = float((sideB > 0).mean()) if n_real else 0.5
        for i, (cnt, pool) in enumerate(zip(counts, pools)):
            if cnt > 0 and len(pool) < cnt:
                print(f"        [warn] f{k} vol bin {i}: pool "
                      f"{len(pool)} < {cnt} -> replace=True", flush=True)

        for arm in arms:
            rng = rngs[arm]
            for jdr in range(N_DRAWS):
                if arm == "volmatch":
                    parts = [rng.choice(pool, size=cnt,
                                        replace=len(pool) < cnt)
                             for cnt, pool in zip(counts, pools)
                             if cnt > 0 and len(pool) > 0]
                    idx = np.concatenate(parts)
                else:
                    idx = rng.choice(pool_flat, size=n_real,
                                     replace=False)
                sides = np.where(rng.random(len(idx)) < long_frac, 1, -1)
                for u in UNIVERSES:
                    for gname in ("opt", "pess"):
                        f_ = np.where(sides > 0, fz[(1, gname)][idx],
                                      fz[(-1, gname)][idx])
                        o_ = np.where(sides > 0, orc[(1, gname, u)][idx],
                                      orc[(-1, gname, u)][idx])
                        r_ = np.where(sides > 0, rb[(1, gname, u)][idx],
                                      rb[(-1, gname, u)][idx])
                        med[arm]["oracle_prem"][u][gname][jdr, k] = \
                            float(np.median(o_ - f_))
                        med[arm]["rule_prem"][u][gname][jdr, k] = \
                            float(np.median(r_ - f_))
        print(f"    [null f{k}] {N_DRAWS} draws x 2 arms done "
              f"(n_real={n_real}, off-pool={int(off.sum())}, "
              f"long_frac={long_frac:.3f})", flush=True)

    # ------------------------------------------------------- TSV
    def null_rows(arm, st, u, gname, dist_fold, real_fold):
        for k in g3.FOLDS:
            h7.write_row(null_tsv, [
                arm, st, u, gname, f"f{k}",
                g3._f(real_fold[k], 2),
                g3._f(_q(dist_fold[:, k], 50), 2),
                g3._f(_q(dist_fold[:, k], 95), 2),
                g3._f(_q(dist_fold[:, k], 99), 2), N_DRAWS])
        comb = np.median(dist_fold, axis=1)
        h7.write_row(null_tsv, [
            arm, st, u, gname, "comb",
            g3._f(float(np.median(real_fold)), 2),
            g3._f(_q(comb, 50), 2), g3._f(_q(comb, 95), 2),
            g3._f(_q(comb, 99), 2), N_DRAWS])

    for arm in arms:
        for u in UNIVERSES:
            for gname in ("opt", "pess"):
                for st in stats:
                    null_rows(arm, st, u, gname,
                              med[arm][st][u][gname],
                              real[st][u][gname])
                gap_d = (med[arm]["oracle_prem"][u][gname]
                         - med[arm]["rule_prem"][u][gname])
                gap_r = (real["oracle_prem"][u][gname]
                         - real["rule_prem"][u][gname])
                null_rows(arm, "gap", u, gname, gap_d, gap_r)
    print("    [null] results_null.tsv written", flush=True)


# ------------------------------------------------------------------- slf1
def stage_slf1(args, slf1_tsv, rules_tsv):
    """Design decision K1: one-shot READ-ONLY test-face decomposition,
    run only after main+null (zero selection feedback — rule_best and the
    SL subfamily are already frozen by the TSVs on disk)."""
    arr = x10.v3_arr()
    prem_A = prem_A_from_tsv(rules_tsv)
    rules_best = {u: select_rule_best(prem_A, u)[0] for u in UNIVERSES}
    sl_ids = [r["rid"] for r in RULES if r["slfam"]]
    show = (["FROZEN", "ORACLE"] + [rules_best[u] for u in UNIVERSES]
            + sl_ids)
    print(f"[slf1] K1 read-only test decomposition; rule_best="
          f"{rules_best}; {len(sl_ids)} SL-subfamily configs", flush=True)
    for k in g3.FOLDS:
        z = x10.load_npz(H_FROZEN, k)
        p, pos = z["p"], z["pos"]
        sgn, _sel, live = x10.coord_masks(p, "pside", TAU_STAR[k])
        pos_l, sgn_l = pos[live], sgn[live]
        first = np.concatenate([[True], np.diff(pos_l) > 1]) \
            if len(pos_l) else np.zeros(0, bool)
        pos_e, side = pos_l[first], sgn_l[first].astype(np.int64)
        lrc, lrw = episode_paths(arr, pos_e, side)
        fz = dict(zip(("opt", "pess"), gross_at(
            lrc, lrw, np.full(len(pos_e), H_FROZEN - 1, dtype=np.int64))))
        # free anchor: frozen cluster-MEAN mk2 == R-TH01 net_clu literal
        got = g3._f(float(np.mean(fz["opt"])) - MAKER, 2)
        assert got == NET_CLU_TEST_ANCHOR[k], (k, got)
        print(f"    [slf1 f{k}] n_clu={len(pos_e)} frozen clu-mean@mk2 "
              f"{got} == R-TH01 literal OK", flush=True)
        for rid in show:
            for uni, w in UNIVERSES.items():
                if rid == "FROZEN":
                    if uni != "U60":
                        continue
                    nets, fam = fz, "baseline"
                elif rid == "ORACLE":
                    nets = dict(zip(("opt", "pess"),
                                    oracle_gross(lrc, lrw, w)))
                    fam = "oracle"
                else:
                    rule = RULE_BY_ID[rid]
                    if rule["universe"] != uni:
                        continue
                    j = rule_exit_col(lrc, rule)
                    nets = dict(zip(("opt", "pess"),
                                    gross_at(lrc, lrw, j)))
                    fam = rule["family"]
                for gname in ("opt", "pess"):
                    nm, nq, nmean = med_q1_mean(nets[gname])
                    pm, _pq, _ = med_q1_mean(nets[gname] - fz[gname])
                    h7.write_row(slf1_tsv, [
                        rid, fam, uni, gname, k, len(pos_e),
                        g3._f(nm - MAKER, 2), g3._f(nq - MAKER, 2),
                        g3._f(nmean - MAKER, 2), g3._f(pm, 2)])


# ------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True,
                    choices=["smoke", "main", "null", "slf1"])
    ap.add_argument("--out-dir", default=OUT_DIR)
    args = ap.parse_args()

    oracle_tsv = os.path.join(args.out_dir, "results_oracle.tsv")
    rules_tsv = os.path.join(args.out_dir, "results_rules.tsv")
    null_tsv = os.path.join(args.out_dir, "results_null.tsv")
    rep_dir = os.path.join(args.out_dir, "reports")
    sizing_tsv = os.path.join(rep_dir, "sizing_readout.tsv")
    slf1_tsv = os.path.join(rep_dir, "slf1_test_decomposition.tsv")

    t0 = time.time()
    if args.stage == "smoke":
        stage_smoke(args)
    elif args.stage == "main":
        for p in (oracle_tsv, rules_tsv, sizing_tsv):
            assert not os.path.exists(p), \
                f"{p} exists — remove it to rerun (append-unsafe)"
        os.makedirs(rep_dir, exist_ok=True)
        h7.ensure_tsv(oracle_tsv, ORACLE_COLUMNS)
        h7.ensure_tsv(rules_tsv, RULES_COLUMNS)
        h7.ensure_tsv(sizing_tsv, SIZING_COLUMNS)
        stage_main(args, oracle_tsv, rules_tsv, sizing_tsv)
    elif args.stage == "null":
        assert os.path.exists(rules_tsv), "run --stage main first"
        assert not os.path.exists(null_tsv), \
            f"{null_tsv} exists — remove it to rerun (append-unsafe)"
        h7.ensure_tsv(null_tsv, NULL_COLUMNS)
        stage_null(args, null_tsv, rules_tsv)
    elif args.stage == "slf1":
        assert os.path.exists(null_tsv), \
            "K1 discipline: slf1 runs only after main+null are frozen"
        assert not os.path.exists(slf1_tsv), \
            f"{slf1_tsv} exists — remove it to rerun (append-unsafe)"
        h7.ensure_tsv(slf1_tsv, SLF1_COLUMNS)
        stage_slf1(args, slf1_tsv, rules_tsv)
    print(f"\n[done] {args.stage} total {(time.time()-t0)/60:.1f} min",
          flush=True)


if __name__ == "__main__":
    sys.exit(main())
