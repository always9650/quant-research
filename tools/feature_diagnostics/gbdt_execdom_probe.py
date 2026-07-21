"""BTC 1MIN execution-domain bracket probe — gbdt series round 10.

Pre-registered design: autoresearch/btcusdt_1min_gbdt_execdom/design.md
(FROZEN 2026-07-21 — coordinate definitions, tau* selection rule, GT-F and
bracket conditions, fill-proxy semantics must NOT change here without
re-registration).

Signal layer fully frozen: carrier = v3-94 x C00 anchor (R-TQ01); this
round consumes the round-9 anchor npz under
autoresearch/btcusdt_1min_gbdt_topq/preds/. The ONLY fits are the 8 v3 C00
regenerations (4 folds x h{30,60}) needed to persist the deploy-honest
train-tail proba stream into the npz (bit-identical asserted vs the
round-7 TSV literals + the round-9 npz/battery rows). Everything else is
zero-fit numpy.

Phase 1 (absolute-coordinate operating point):
  * dual coordinates: p_side (probability of the traded class; design
    decision A main) and |score| (control arm), each swept over a
    pre-registered literal grid (decision B) on BOTH the train-tail 115k
    stream and the test stream -> results_frontier.tsv (record item).
  * deploy-honest operating point (decision C), per fold/h/coord:
      tau* = min{tau in grid: train-tail net@maker2(tau) >= +10bps
                              and train-tail n_live(tau) >= 500}
    no solution -> that fold's tau* = NaN -> GT-F conditions 1/3 fail for
    that fold (never relaxed).
  * GT-F gate (h60, p_side, four conditions, design 3.2): (1) tau*-point
    per-fold test net@maker2 Q1 > 0; (2) same-point net@taker10 median >
    0; (3) per-fold n_live >= 50; (4) fold-0 real > round-9 label-roll
    null p95 (results_null.tsv v3 wing, q-hat matched column; zero new
    fits; coordinate-conversion caveat is reported, not gated).

Phase 2 (OHLC execution bracket; zero fit, OHLC read from the v3 npy
columns 1..4 = raw Open/High/Low/Close — same rows as `pos`, alignment
asserted vs Datas/BTCUSDT_1min_raw.npy in smoke):
  * evaluation point = GT-F tau* (p_side) or, on GT-F fail, the round-9
    q=1% anchor (npz tau_q[0], |score|); fixed before any fill readout.
  * maker fill proxy (decision F): limit = Close_t posted at the signal
    bar close, single-bar validity, unfilled -> cancelled. Optimistic
    grid = touch fill (<= / >=); pessimistic grid = price-through fill
    (< / >). Fill price = limit = Close_t, so filled-only net reuses the
    frozen r stream (adverse selection enters via the fill condition).
  * pessimistic exit tightening (decision G): worst-of-exit-bar pricing
    (long exits Low_{t+h}, short exits High_{t+h}); the bracket statistic
    is price-through fill + worst-exit, cluster-first-bar unit (decision
    E), filled-only net@maker2.
  * adverse-selection direct measure: E[side*r | filled] - E[side*r|all].
  * taker slippage stress (record only): entry at next-bar open and at
    worst-of-next-bar, @taker10, vs the close-fill assumption.

Stages (sequential; later stages read earlier stages' outputs):
  --stage smoke      pure-function toys (battery-mask equivalence, p_side
                     coordinate, fill proxy hand example, tau* rule) +
                     OHLC/raw alignment + npz geometry asserts. Zero fit.
  --stage regen      8 v3 C00 fits; per cell: score_ic vs round-7 literal,
                     battery rows vs round-9 results_topq.tsv literals,
                     npz test keys bit-identical; then the npz is
                     rewritten in place with p_tr/r_tr/pos_tr appended
                     (existing keys byte-preserved).
  --stage frontier   zero-fit dual-coordinate sweep -> results_frontier.tsv
                     + tau* table print.
  --stage fill       zero-fit Phase 2 readouts -> results_fill.tsv.

Verdicts are printed by gbdt_execdom_gate.py (reads the TSVs only).

Usage:
    uv run python tools/feature_diagnostics/gbdt_execdom_probe.py --stage smoke
    uv run python tools/feature_diagnostics/gbdt_execdom_probe.py --stage regen
    uv run python tools/feature_diagnostics/gbdt_execdom_probe.py --stage frontier
    uv run python tools/feature_diagnostics/gbdt_execdom_probe.py --stage fill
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
import gbdt_3class_probe as g3      # frozen: load_dev, folds, labels
import gbdt_hgbparam_probe as h7    # frozen: C00 literals, TSV helpers
import gbdt_hgbparam_v5_probe as h8  # frozen: fold_rows(pv), cfg_kwargs
import gbdt_topq_probe as t9        # frozen: battery, fit_full, tail_taus

OUT_DIR = os.path.join("autoresearch", "btcusdt_1min_gbdt_execdom")
TOPQ_DIR = os.path.join("autoresearch", "btcusdt_1min_gbdt_topq")
PRED_DIR = os.path.join(TOPQ_DIR, "preds")
RAW_NPY = os.path.join("Datas", "BTCUSDT_1min_raw.npy")

# symbol-generalization override (see g3; default symbol = no-op)
if g3.ps.SPEC is not None:
    OUT_DIR = g3.ps.SPEC.out_dir("execdom")
    TOPQ_DIR = g3.ps.SPEC.out_dir("topq")
    PRED_DIR = os.path.join(TOPQ_DIR, "preds")
    RAW_NPY = g3.ps.SPEC.raw_npy

H_MAIN, H_TRANSFER = 60, 30

# design decision B: pre-registered literal grids, never extrapolated
P_GRID = tuple(np.round(np.arange(0.340, 0.7701, 0.005), 3))   # 87 pts
S_GRID = tuple(np.round(np.arange(0.05, 0.7501, 0.01), 2))     # 71 pts
COORD_GRID = {"pside": P_GRID, "score": S_GRID}

# design decision C: deploy-honest operating-point rule
TAU_NET_MIN = 10.0                 # train-tail net@maker2 floor (bps)
TAU_N_MIN = 500                    # train-tail n_live floor

MIN_TEST_N = g3.MIN_TRADES         # GT-F condition 3 (= 50)
MIN_FILL_N = 30                    # design decision H: Phase 2 floor

FRONTIER_COLUMNS = ["coord", "h", "fold", "split", "tau", "n_total",
                    "n_sel", "n_live", "hit", "hit_c", "gross_bps",
                    "net_taker10", "net_maker2", "net_maker4", "n_clu",
                    "clu_med_len", "net_clu_maker2"]
FILL_COLUMNS = ["grid", "unit", "coord", "h", "fold", "tau", "n_orders",
                "n_filled", "fill_rate", "net_fill_maker2",
                "net_fill_we_maker2", "adv_sel_bps", "net_all_maker2",
                "net_tk_close", "net_tk_nextopen", "net_tk_worst"]


# ------------------------------------------------------------- coordinates
def coord_streams(p):
    """score, sign, p_side from a (n, 3) proba stream ([-1, 0, +1])."""
    score = p[:, -1] - p[:, 0]
    sgn = np.sign(score)
    p_side = np.where(score > 0, p[:, -1], p[:, 0])
    return score, sgn, p_side


def coord_masks(p, coord, tau):
    """Selection (n_sel) and live (n_live) masks for one coordinate/tau.

    coord='score' mirrors t9.battery's |score| >= tau exactly;
    coord='pside' selects p_side >= tau. Both exclude sgn == 0 from live."""
    score, sgn, p_side = coord_streams(p)
    sel = (np.abs(score) >= tau) if coord == "score" else (p_side >= tau)
    return sgn, sel, sel & (sgn != 0)


def battery_from_mask(sgn, r_te, pos_te, sel, live,
                      min_trades=g3.MIN_TRADES):
    """t9.battery's frozen accounting body, generalized to an arbitrary
    selection mask (smoke asserts field-level equivalence with t9.battery
    under coord='score')."""
    nan = float("nan")
    out = dict(n_sel=int(sel.sum()), n_live=int(live.sum()), hit=nan,
               hit_c=nan, gross_bps=nan, net_taker10=nan, net_maker2=nan,
               net_maker4=nan, n_clu=0, clu_med_len=nan,
               net_clu_maker2=nan)
    if out["n_live"] == 0:
        return out
    s_l, r_l, p_l = sgn[live], r_te[live], pos_te[live]
    mv = np.sign(r_l) != 0
    if mv.any():
        out["hit"] = float((s_l[mv] == np.sign(r_l[mv])).mean())
    big = np.abs(r_l) >= t9.C_THR
    if big.any():
        out["hit_c"] = float((s_l[big] == np.sign(r_l[big])).mean())
    if out["n_live"] >= min_trades:
        gross = float(np.mean(s_l * r_l) * 1e4)
        out["gross_bps"] = gross
        out["net_taker10"] = gross - t9.TAKER_BPS
        out["net_maker2"] = gross - t9.MAKER_BPS
        out["net_maker4"] = gross - t9.MAKER_ALT_BPS
    breaks = np.diff(p_l) > 1
    n_clu = int(breaks.sum()) + 1
    out["n_clu"] = n_clu
    clu_id = np.concatenate([[0], np.cumsum(breaks)])
    out["clu_med_len"] = float(np.median(np.bincount(clu_id)))
    first = np.concatenate([[True], breaks])
    if n_clu >= min_trades:
        out["net_clu_maker2"] = float(
            np.mean(s_l[first] * r_l[first]) * 1e4 - t9.MAKER_BPS)
    return out


def battery_coord(p, r_te, pos_te, coord, tau, min_trades=g3.MIN_TRADES):
    sgn, sel, live = coord_masks(p, coord, tau)
    return battery_from_mask(sgn, r_te, pos_te, sel, live, min_trades)


# ------------------------------------------------------------- data access
def npz_path(h, k):
    return os.path.join(PRED_DIR, f"v3_C00_h{h}_f{k}.npz")


def load_npz(h, k, need_tail=False):
    z = np.load(npz_path(h, k))
    d = {key: z[key] for key in z.files}
    z.close()
    if need_tail:
        assert "p_tr" in d, \
            f"npz h{h} f{k} lacks p_tr — run --stage regen first"
    return d


def v3_arr():
    """mmap view of the v3 npy; columns 0..4 = Date, O, H, L, C (raw)."""
    return np.load(g3.NPY, mmap_mode="r")


def r64_at(arr, pos, h):
    """float64 forward return log(C[t+h]/C[t]) at absolute rows `pos`
    (same formula as g3.forward_return; pos+h stays inside dev)."""
    c0 = np.asarray(arr[pos, 4], dtype=np.float64)
    ch = np.asarray(arr[pos + h, 4], dtype=np.float64)
    return np.log(ch / c0)


def tail_stream(clf, feats, r, rows_tr):
    """Deploy-honest train-tail stream (design decision B geometry: the
    same tail TAIL_LEN segment t9.tail_taus quantiles come from)."""
    seg = rows_tr[-t9.TAIL_LEN:]
    v = np.isfinite(r[seg])
    p = g3.proba_full(clf, feats[seg][v])
    return p, r[seg][v], seg[v]


# ------------------------------------------------------- tau* + GT-F eval
def read_frontier(out_dir):
    return pd.read_csv(os.path.join(out_dir, "results_frontier.tsv"),
                       sep="\t")


def tau_star(df, coord, h, fold, split="train_tail"):
    """Design decision C: min grid tau meeting the train-tail economic
    floor; NaN when no grid point qualifies (fold fails, never relaxed)."""
    sub = df[(df.coord == coord) & (df.h == h) & (df.fold == fold)
             & (df.split == split)].sort_values("tau")
    net = pd.to_numeric(sub["net_maker2"], errors="coerce")
    ok = (net >= TAU_NET_MIN) & (sub["n_live"] >= TAU_N_MIN)
    return float(sub["tau"][ok].iloc[0]) if ok.any() else float("nan")


def point_row(df, coord, h, fold, tau, split="test"):
    sub = df[(df.coord == coord) & (df.h == h) & (df.fold == fold)
             & (df.split == split)]
    sub = sub[np.isclose(sub["tau"].astype(float), tau)]
    assert len(sub) == 1, (coord, h, fold, tau, len(sub))
    return sub.iloc[0]


def gtf_eval(out_dir, coord="pside", verbose=False):
    """GT-F (design 3.2). Returns dict with tau*, per-fold readouts and
    the four boolean conditions. Zero fit — frontier TSV + round-9 null
    TSV only."""
    df = read_frontier(out_dir)
    null = pd.read_csv(os.path.join(TOPQ_DIR, "results_null.tsv"),
                       sep="\t")
    taus, rows = {}, {}
    for k in g3.FOLDS:
        taus[k] = tau_star(df, coord, H_MAIN, k)
        rows[k] = (point_row(df, coord, H_MAIN, k, taus[k])
                   if np.isfinite(taus[k]) else None)
    def col(name):
        return np.array([float(rows[k][name]) if rows[k] is not None
                         else np.nan for k in g3.FOLDS])
    mk2, tk10, nlive = col("net_maker2"), col("net_taker10"), col("n_live")
    c1 = bool(np.isfinite(mk2).all() and np.percentile(mk2, 25) > 0)
    c2 = bool(np.isfinite(np.median(tk10)) and np.median(tk10) > 0)
    c3 = bool(np.isfinite(nlive).all() and (nlive >= MIN_TEST_N).all())
    # condition 4: fold-0 real vs round-9 v3 null wing, q-hat matched
    c4, real, p95, qcol, qhat = False, float("nan"), float("nan"), "-", \
        float("nan")
    if rows[0] is not None:
        real = float(rows[0]["net_maker2"])
        qhat = float(rows[0]["n_sel"]) / float(rows[0]["n_total"])
        qcol = ("net1_maker2" if abs(qhat - 0.01) <= abs(qhat - 0.05)
                else "net5_maker2")
        nb = null[null.carrier == "v3"][qcol].astype(float)
        nb = nb[np.isfinite(nb)].to_numpy()
        assert len(nb) >= 15, f"null wing too thin ({len(nb)})"
        p95 = float(np.percentile(nb, 95))
        c4 = bool(np.isfinite(real) and real > p95)
    res = dict(coord=coord, taus=taus, mk2=mk2, tk10=tk10, nlive=nlive,
               c1=c1, c2=c2, c3=c3, c4=c4, real_f0=real, null_p95=p95,
               null_col=qcol, qhat_f0=qhat,
               passed=bool(c1 and c2 and c3 and c4))
    if verbose:
        _fmt = lambda v: "nan" if not np.isfinite(v) else f"{v:+.2f}"
        print(f"[GT-F {coord} h{H_MAIN}] tau*="
              f"{[g3._f(taus[k], 3) for k in g3.FOLDS]}")
        print(f"  1 net@mk2 {[_fmt(v) for v in mk2]} "
              f"Q1={_fmt(np.percentile(mk2, 25))} > 0 -> "
              f"{'PASS' if c1 else 'FAIL'}")
        print(f"  2 net@tk10 {[_fmt(v) for v in tk10]} "
              f"med={_fmt(np.median(tk10))} > 0 -> "
              f"{'PASS' if c2 else 'FAIL'}")
        print(f"  3 n_live {[int(v) if np.isfinite(v) else -1 for v in nlive]}"
              f" >= {MIN_TEST_N} -> {'PASS' if c3 else 'FAIL'}")
        print(f"  4 f0 {_fmt(real)} > null p95 {_fmt(p95)} "
              f"({qcol}, q-hat={qhat:.4f}) -> {'PASS' if c4 else 'FAIL'}")
        print(f"  => GT-F({coord}) {sum([c1, c2, c3, c4])}/4 "
              f"{'PASS' if res['passed'] else 'FAIL'}")
    return res


def eval_point(out_dir):
    """Phase 2 evaluation point (design 4.0), fixed before any fill
    readout: GT-F pass -> p_side tau*; fail -> round-9 q=1% anchor
    (npz tau_q[0], |score| coordinate)."""
    g = gtf_eval(out_dir, "pside")
    if g["passed"]:
        return "pside", g["taus"]
    taus = {k: float(load_npz(H_MAIN, k)["tau_q"][0]) for k in g3.FOLDS}
    return "score", taus


# ------------------------------------------------------------------ smoke
def stage_smoke(args):
    print("[smoke 1] battery_from_mask == t9.battery (toy + real stream)",
          flush=True)
    score = np.array([+0.9, +0.8, -0.7, +0.05, -0.9, +0.6])
    r_te = np.array([+0.002, -0.0005, -0.003, +0.001, +0.0015, 0.0])
    pos = np.array([100, 101, 103, 104, 105, 200])
    p_toy = np.stack([np.clip(-score, 0, None) + 0.1,
                      np.full(6, 0.1),
                      np.clip(score, 0, None) + 0.1], axis=1)
    p_toy /= p_toy.sum(axis=1, keepdims=True)
    sc_t = p_toy[:, -1] - p_toy[:, 0]
    for tau in (0.0, 0.1, 0.3, 0.6):
        ref = t9.battery(sc_t, r_te, pos, tau, min_trades=1)
        got = battery_coord(p_toy, r_te, pos, "score", tau, min_trades=1)
        for key, v in ref.items():
            g = got[key]
            assert (np.isnan(v) and np.isnan(g)) or v == g, (tau, key, v, g)
    z = load_npz(H_MAIN, 0)
    arr = v3_arr()
    r64 = r64_at(arr, z["pos"], H_MAIN)
    sc_r = z["p"][:, -1] - z["p"][:, 0]
    for tau in (float(z["tau_q"][0]), float(z["tau_q"][1]), 0.5):
        ref = t9.battery(sc_r, r64, z["pos"], tau)
        got = battery_coord(z["p"], r64, z["pos"], "score", tau)
        for key, v in ref.items():
            g = got[key]
            assert (isinstance(v, float) and np.isnan(v) and np.isnan(g)) \
                or v == g, (tau, key, v, g)
    print("    OK (4 toy taus + 3 real-stream taus, all fields identical)")

    print("[smoke 2] p_side coordinate toy (hand-computed)", flush=True)
    p2 = np.array([[0.20, 0.30, 0.50],    # side +1, p_side .50
                   [0.50, 0.40, 0.10],    # side -1, p_side .50
                   [0.34, 0.33, 0.33],    # side -1, p_side .34
                   [1 / 3, 1 / 3, 1 / 3]])  # score 0 -> never live
    r2 = np.array([+0.002, +0.001, +0.001, +0.005])
    pos2 = np.array([10, 11, 20, 21])
    b = battery_coord(p2, r2, pos2, "pside", 0.45, min_trades=1)
    # rows 0,1 selected: sides [+1,-1] vs sign(r) [+1,+1] -> hit 1/2;
    # side*r = [+.002, -.001] -> gross (20-10)/2 = +5 bps
    assert b["n_sel"] == 2 and b["n_live"] == 2, b
    assert np.isclose(b["hit"], 0.5), b["hit"]
    assert np.isclose(b["gross_bps"], 5.0), b["gross_bps"]
    assert b["n_clu"] == 1 and np.isclose(b["clu_med_len"], 2.0)
    b = battery_coord(p2, r2, pos2, "pside", 0.34, min_trades=1)
    assert b["n_sel"] == 3 and b["n_live"] == 3, b   # row 3 excluded
    print("    OK (side resolution, sgn=0 exclusion, clusters)")

    print("[smoke 3] fill proxy toy (hand-computed 7-bar OHLC)",
          flush=True)
    #        O      H      L      C
    ohlc = np.array([
        [100.0, 100.5, 99.5, 100.0],   # 0
        [100.0, 100.4, 99.8, 100.0],   # 1  <- BUY  limit 100.0
        [100.6, 101.2, 100.0, 101.0],  # 2  (touch, no pierce)
        [101.0, 102.2, 100.9, 102.0],  # 3  <- SELL limit 102.0
        [101.5, 102.5, 101.0, 101.0],  # 4  (touch and pierce)
        [100.5, 100.8, 99.9, 100.0],   # 5
        [99.9, 100.2, 99.5, 99.8]])    # 6
    close = ohlc[:, 3]
    ob = np.array([1, 3])
    side = np.array([+1.0, -1.0])
    h = 2
    limit = close[ob]
    hi1, lo1, op1 = ohlc[ob + 1, 1], ohlc[ob + 1, 2], ohlc[ob + 1, 0]
    opt = np.where(side > 0, lo1 <= limit, hi1 >= limit)
    pess = np.where(side > 0, lo1 < limit, hi1 > limit)
    assert list(opt) == [True, True] and list(pess) == [False, True]
    r_ord = np.log(close[ob + h] / close[ob])
    pnl_all = side * r_ord * 1e4
    assert np.allclose(pnl_all, [198.03, 198.03], atol=0.01), pnl_all
    exit_we = np.where(side > 0, ohlc[ob + h, 2], ohlc[ob + h, 1])
    pnl_we = side * np.log(exit_we / limit) * 1e4
    assert np.isclose(pnl_we[1], 118.34, atol=0.01), pnl_we  # H[5]=100.8
    entry_no, entry_wo = op1, np.where(side > 0, hi1, lo1)
    pnl_no = side * np.log(close[ob + h] / entry_no) * 1e4
    pnl_wo = side * np.log(close[ob + h] / entry_wo) * 1e4
    assert np.isclose(pnl_no[0], 138.21, atol=0.01), pnl_no  # O[2]=100.6
    assert np.isclose(pnl_wo[0], 78.74, atol=0.01), pnl_wo   # H[2]=101.2
    print("    OK (touch-vs-pierce, worst-exit, next-open/worst taker)")

    print("[smoke 4] tau* selection-rule toy", flush=True)
    toy = pd.DataFrame(dict(
        coord="pside", h=60, fold=0, split="train_tail",
        tau=[0.40, 0.45, 0.50, 0.55],
        net_maker2=[5.0, 12.0, 11.0, 20.0],
        n_live=[1000, 800, 400, 100]))
    assert tau_star(toy, "pside", 60, 0) == 0.45
    toy2 = toy.assign(net_maker2=[5.0, 8.0, 9.0, 9.5])
    assert np.isnan(tau_star(toy2, "pside", 60, 0))
    print("    OK (min-tau pick + no-solution -> NaN)")

    print("[smoke 5] OHLC alignment + npz geometry asserts", flush=True)
    arr = v3_arr()
    assert float(arr[g3.DEV_END - 1, 0]) < g3.UTC_2022 \
        <= float(arr[g3.DEV_END, 0]), "v3 DEV_END calendar FAIL"
    for h in h7.TEST_HS:
        for k in g3.FOLDS:
            z = load_npz(h, k)
            tr, te = h8.fold_rows(k, "v3")
            assert z["pos"][0] >= te[0] and z["pos"][-1] <= te[-1], (h, k)
            assert len(z["pos"]) == len(z["r"]) == len(z["p"])
            d = np.abs(r64_at(arr, z["pos"], h)
                       - z["r"].astype(np.float64))
            assert np.nanmax(d) < 1e-6, (h, k, np.nanmax(d))
    print("    OK (8 npz: pos in fold-test range, r == recomputed "
          "log-close, <1e-6)")
    raw = np.load(RAW_NPY, allow_pickle=True)
    v3c = np.asarray(arr[g3.HEAD_DROP:g3.HEAD_DROP + 1000, 4],
                     dtype=np.float64)
    rawc = raw[:, 4].astype(np.float64)
    delta = -1
    for dd in range(0, 5000):
        j = g3.HEAD_DROP + dd
        if rawc[j] == v3c[0] and \
                np.array_equal(rawc[j:j + 1000], v3c):
            delta = dd
            break
    assert delta >= 0, "raw<->v3 offset not found in [0, 5000)"
    rng = np.random.default_rng(g3.SEED)
    chk = rng.integers(g3.HEAD_DROP, g3.DEV_END, size=5000)
    for c in (1, 2, 3, 4):
        a = np.asarray(arr[chk, c], dtype=np.float64)
        b = raw[chk + delta, c].astype(np.float64)
        assert np.array_equal(a, b), f"raw col {c} mismatch"
    print(f"    OK (raw<->v3 row offset delta={delta}; OHLC equal on "
          f"5000 sampled dev rows)")

    print("[smoke 6] grid literals", flush=True)
    assert len(P_GRID) == 87 and P_GRID[0] == 0.340 and P_GRID[-1] == 0.770
    assert len(S_GRID) == 71 and S_GRID[0] == 0.05 and S_GRID[-1] == 0.75
    print("    OK (87 p_side pts / 71 |score| pts)")
    print("\n[smoke] ALL PASS", flush=True)


# ------------------------------------------------------------------ regen
def stage_regen(args):
    """8 v3 C00 fits. Per cell: (a) score_ic vs round-7 literal; (b) the
    full round-9 battery row literals (float64 in-memory, same t9 code
    path -> string-identical TSV cells); (c) battery_coord equivalence on
    the real fit; (d) npz test keys bit-identical; then npz rewritten
    with p_tr/r_tr/pos_tr appended (design decision K)."""
    r9 = pd.read_csv(os.path.join(TOPQ_DIR, "results_topq.tsv"),
                     sep="\t", dtype=str)
    _, close, feats = g3.load_dev("v3")
    for h in h7.TEST_HS:
        r = g3.forward_return(close, h)
        for k in g3.FOLDS:
            fp = npz_path(h, k)
            if args.resume and "p_tr" in np.load(fp).files:
                print(f"    [regen h{h} f{k}] already has p_tr — skip",
                      flush=True)
                continue
            tr, te = h8.fold_rows(k, "v3")
            fit = t9.fit_full(feats, r, tr, te, h8.cfg_kwargs("C00"))
            ref = h7.FROZEN_C00_TEST[(h, k)]
            assert g3._f(fit["sic"], 5) == ref, \
                f"bit-identical FAIL h{h} f{k}: {g3._f(fit['sic'], 5)}"
            taus = t9.tail_taus(fit["clf"], feats, r, tr)
            for q in t9.Q_GRID:
                b = t9.battery(fit["score"], fit["r_te"], fit["pos_te"],
                               taus[q])
                bc = battery_coord(fit["p"], fit["r_te"], fit["pos_te"],
                                   "score", taus[q])
                for key, v in b.items():
                    g = bc[key]
                    assert (isinstance(v, float) and np.isnan(v)
                            and np.isnan(g)) or v == g, (q, key)
                row = r9[(r9.pv == "v3") & (r9.config == "C00")
                         & (r9.horizon == str(h)) & (r9.fold == str(k))
                         & (r9.q == str(q))]
                assert len(row) == 1, (h, k, q)
                row = row.iloc[0]
                lit = {"tau": g3._f(taus[q]), "n_sel": str(b["n_sel"]),
                       "n_live": str(b["n_live"]),
                       "hit": g3._f(b["hit"]), "hit_c": g3._f(b["hit_c"]),
                       "gross_bps": g3._f(b["gross_bps"], 2),
                       "net_taker10": g3._f(b["net_taker10"], 2),
                       "net_maker2": g3._f(b["net_maker2"], 2),
                       "net_maker4": g3._f(b["net_maker4"], 2),
                       "n_clu": str(b["n_clu"]),
                       "clu_med_len": g3._f(b["clu_med_len"], 1),
                       "net_clu_maker2": g3._f(b["net_clu_maker2"], 2)}
                for key, v in lit.items():
                    assert v == row[key], \
                        f"battery literal FAIL h{h} f{k} q{q} {key}: " \
                        f"{v} != {row[key]}"
            z = np.load(fp)
            keep = {key: z[key] for key in z.files}
            z.close()
            assert np.array_equal(keep["p"], fit["p"].astype(np.float32))
            assert np.array_equal(keep["r"],
                                  fit["r_te"].astype(np.float32))
            assert np.array_equal(keep["pos"],
                                  fit["pos_te"].astype(np.int64))
            assert np.array_equal(keep["tau_q"],
                                  np.array([taus[q] for q in t9.Q_GRID]))
            p_tr, r_tr, pos_tr = tail_stream(fit["clf"], feats, r, tr)
            np.savez_compressed(
                fp, p=keep["p"], r=keep["r"], pos=keep["pos"],
                q_grid=keep["q_grid"], tau_q=keep["tau_q"],
                meta=keep["meta"],
                p_tr=p_tr.astype(np.float32),
                r_tr=r_tr.astype(np.float32),
                pos_tr=pos_tr.astype(np.int64),
                meta10=np.array(
                    "round10=gbdt_execdom FROZEN 2026-07-21;"
                    f"p_tr/r_tr/pos_tr=train-tail {t9.TAIL_LEN} "
                    "deploy-honest stream (design 1, decision K)"))
            print(f"    [regen h{h} f{k}] sic={fit['sic']:+.5f} == {ref} "
                  f"OK; battery literals OK; npz keys OK; p_tr appended "
                  f"({fit['secs']:.0f}s)", flush=True)


# --------------------------------------------------------------- frontier
def stage_frontier(args, frontier_tsv):
    arr = v3_arr()
    for h in h7.TEST_HS:
        for k in g3.FOLDS:
            z = load_npz(h, k, need_tail=True)
            for split, (p, pos, r32) in (
                    ("train_tail", (z["p_tr"], z["pos_tr"], z["r_tr"])),
                    ("test", (z["p"], z["pos"], z["r"]))):
                r64 = r64_at(arr, pos, h)
                d = np.nanmax(np.abs(r64 - r32.astype(np.float64)))
                assert d < 1e-6, (h, k, split, d)
                for coord, grid in COORD_GRID.items():
                    for tau in grid:
                        b = battery_coord(p, r64, pos, coord, float(tau))
                        h7.write_row(frontier_tsv, [
                            coord, h, k, split, f"{tau:.3f}", len(pos),
                            b["n_sel"], b["n_live"], g3._f(b["hit"]),
                            g3._f(b["hit_c"]), g3._f(b["gross_bps"], 2),
                            g3._f(b["net_taker10"], 2),
                            g3._f(b["net_maker2"], 2),
                            g3._f(b["net_maker4"], 2), b["n_clu"],
                            g3._f(b["clu_med_len"], 1),
                            g3._f(b["net_clu_maker2"], 2)])
            print(f"    [frontier h{h} f{k}] done "
                  f"({sum(len(gg) for gg in COORD_GRID.values())} taus x "
                  f"2 splits)", flush=True)
    df = read_frontier(args.out_dir)
    print("\n[frontier] deploy-honest tau* (train-tail rule, design C):")
    for coord in COORD_GRID:
        for h in h7.TEST_HS:
            ts = [tau_star(df, coord, h, k) for k in g3.FOLDS]
            print(f"    {coord} h{h}: "
                  f"{[g3._f(t, 3) for t in ts]}", flush=True)


# ------------------------------------------------------------------- fill
def stage_fill(args, fill_tsv):
    coord, taus = eval_point(args.out_dir)
    print(f"[fill] evaluation point: coord={coord} tau*="
          f"{[g3._f(taus[k], 4) for k in g3.FOLDS]} (design 4.0)",
          flush=True)
    arr = v3_arr()
    h = H_MAIN
    for k in g3.FOLDS:
        z = load_npz(h, k)
        sgn, sel, live = coord_masks(z["p"], coord, taus[k])
        pos, r64 = z["pos"][live], r64_at(arr, z["pos"], h)[live]
        side = sgn[live]
        breaks = np.diff(pos) > 1
        first = np.concatenate([[True], breaks]) if len(pos) else \
            np.zeros(0, bool)
        for unit in ("clu", "bar"):
            m = first if unit == "clu" else np.ones(len(pos), bool)
            ob, sd, r_o = pos[m], side[m], r64[m]
            n_ord = len(ob)
            limit = np.asarray(arr[ob, 4], dtype=np.float64)
            op1 = np.asarray(arr[ob + 1, 1], dtype=np.float64)
            hi1 = np.asarray(arr[ob + 1, 2], dtype=np.float64)
            lo1 = np.asarray(arr[ob + 1, 3], dtype=np.float64)
            ch = np.asarray(arr[ob + h, 4], dtype=np.float64)
            hi_h = np.asarray(arr[ob + h, 2], dtype=np.float64)
            lo_h = np.asarray(arr[ob + h, 3], dtype=np.float64)
            pnl_all = sd * r_o * 1e4
            net_all = (float(np.mean(pnl_all)) - t9.MAKER_BPS
                       if n_ord >= MIN_FILL_N else float("nan"))
            entry_wo = np.where(sd > 0, hi1, lo1)
            tk = {}
            if n_ord >= MIN_FILL_N:
                tk["close"] = float(np.mean(pnl_all)) - t9.TAKER_BPS
                tk["nextopen"] = float(
                    np.mean(sd * np.log(ch / op1)) * 1e4) - t9.TAKER_BPS
                tk["worst"] = float(
                    np.mean(sd * np.log(ch / entry_wo)) * 1e4) \
                    - t9.TAKER_BPS
            else:
                tk = {kk: float("nan")
                      for kk in ("close", "nextopen", "worst")}
            for grid in ("opt", "pess"):
                if grid == "opt":
                    fmask = np.where(sd > 0, lo1 <= limit, hi1 >= limit)
                else:
                    fmask = np.where(sd > 0, lo1 < limit, hi1 > limit)
                fmask = fmask.astype(bool)
                nf = int(fmask.sum())
                rate = nf / n_ord if n_ord else float("nan")
                nan = float("nan")
                net_fill, net_we, adv = nan, nan, nan
                if nf >= MIN_FILL_N:
                    net_fill = float(np.mean(pnl_all[fmask])) \
                        - t9.MAKER_BPS
                    adv = float(np.mean(pnl_all[fmask])
                                - np.mean(pnl_all))
                    if grid == "pess":
                        exit_we = np.where(sd > 0, lo_h, hi_h)
                        pnl_we = sd * np.log(exit_we / limit) * 1e4
                        net_we = float(np.mean(pnl_we[fmask])) \
                            - t9.MAKER_BPS
                h7.write_row(fill_tsv, [
                    grid, unit, coord, h, k, g3._f(taus[k]), n_ord, nf,
                    g3._f(rate, 3), g3._f(net_fill, 2), g3._f(net_we, 2),
                    g3._f(adv, 2), g3._f(net_all, 2),
                    g3._f(tk["close"], 2), g3._f(tk["nextopen"], 2),
                    g3._f(tk["worst"], 2)])
                print(f"    [fill f{k} {unit} {grid}] n={n_ord} "
                      f"filled={nf} ({g3._f(rate, 3)}) "
                      f"net_fill@mk2={g3._f(net_fill, 2)} "
                      f"we={g3._f(net_we, 2)} adv={g3._f(adv, 2)} "
                      f"tk[c/o/w]={g3._f(tk['close'], 2)}/"
                      f"{g3._f(tk['nextopen'], 2)}/"
                      f"{g3._f(tk['worst'], 2)}", flush=True)


# ------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True,
                    choices=["smoke", "regen", "frontier", "fill"])
    ap.add_argument("--out-dir", default=OUT_DIR)
    ap.add_argument("--symbol", default=g3.ps.PROBE_SYMBOL,
                    help="probe symbol (resolved at import; see g3)")
    ap.add_argument("--resume", action="store_true",
                    help="regen: skip cells whose npz already has p_tr")
    args = ap.parse_args()

    frontier_tsv = os.path.join(args.out_dir, "results_frontier.tsv")
    fill_tsv = os.path.join(args.out_dir, "results_fill.tsv")

    t0 = time.time()
    if args.stage == "smoke":
        stage_smoke(args)
    elif args.stage == "regen":
        stage_regen(args)
    elif args.stage == "frontier":
        assert not os.path.exists(frontier_tsv), \
            f"{frontier_tsv} exists — remove it to rerun (append-unsafe)"
        h7.ensure_tsv(frontier_tsv, FRONTIER_COLUMNS)
        stage_frontier(args, frontier_tsv)
    elif args.stage == "fill":
        assert not os.path.exists(fill_tsv), \
            f"{fill_tsv} exists — remove it to rerun (append-unsafe)"
        h7.ensure_tsv(fill_tsv, FILL_COLUMNS)
        stage_fill(args, fill_tsv)
    print(f"\n[done] {args.stage} total {(time.time()-t0)/60:.1f} min",
          flush=True)


if __name__ == "__main__":
    sys.exit(main())
