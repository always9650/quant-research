"""BTC 1MIN extremum-event entry-axis Stage-0 precheck — gbdt_extremum.

Pre-registered design: autoresearch/btcusdt_1min_gbdt_extremum/design.md
(FROZEN 2026-07-23, adjudications A-J; named reopen of the L-TT01-closed
single-source OHLCV label axis — escape hypothesis: event encoding +
amplitude gate + multiscale + ENTRY semantics).

Zero fit, zero training. All G0 readouts live on the per-fold TRAIN
segment only (460,000 bars incl. the inner-val sub-segment); the test
face is never touched. Label lookahead <= W_max = 1440 = PURGE, so no
label or exit ever crosses into a test row (asserted).

Labels, 3-class {min:+1, max:-1, 0} (decision A; theta in log-bps):
  DEF1 one-sided :  t = argmin/argmax Close[t..t+W], window range >= theta
  DEF2 centered  :  t = argmin/argmax Close[t-W//2..t+W//2], range >= theta
  DEF3 zigzag    :  alternating pivots, reversal threshold theta; the
                    prev-opposite-pivot swing >= theta by construction.
                    W-invariant labels (W only enters the h=W economics).

Stages:
  --stage smoke  zero IO-write. Naive-reference label equality (DEF1/DEF2
                 brute force on a seeded random walk), DEF3 structural
                 asserts (alternation / swing >= theta / segment-extremum),
                 DEF1 sign invariant on real f0 data, raw<->v3 alignment
                 (delta=100, Close bit-exact), lookahead bound, cluster
                 dedup naive check, null draw reproducibility.
  --stage g0     G0a label-construction table (+theta=20 sensitivity,
                 cross-W Jaccard)          -> results_g0a.tsv (+_jaccard)
                 G0b same-source corr table -> results_g0b.tsv
                 G0c label-perfect oracle economics vs off-event null,
                 vol-matched (main) + capacity-only (control) arms,
                 200 draws/fold, seeded per cell -> results_g0c_real.tsv,
                 results_g0c_null.tsv, results_g0c_pooldiag.tsv
                 G0d univariate rank-IC screen  -> results_g0d.tsv

Verdicts (capacity gate 500 clusters/fold; guard p99 binding with p95
dual-reported and a named [p95,p99) grey zone) are printed by
gbdt_extremum_gate.py, which reads the TSVs only.

Usage:
    uv run python tools/feature_diagnostics/gbdt_extremum_probe.py --stage smoke
    uv run python tools/feature_diagnostics/gbdt_extremum_probe.py --stage g0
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
import gbdt_3class_probe as g3      # frozen: folds, purge, npy path, _f
import gbdt_hgbparam_probe as h7    # frozen: TSV helpers
import gbdt_topq_probe as t9        # frozen: costs
import gbdt_execdom_probe as x10    # frozen: v3_arr

OUT_DIR = os.path.join("autoresearch", "btcusdt_1min_gbdt_extremum")

THETA = 10.0                        # decision B: main amplitude gate, log-bps
THETA_SENS = 20.0                   # decision B: G0a-count sensitivity only
W_GRID = [30, 240, 1440]            # decision C
DEFS = ["DEF1", "DEF2", "DEF3"]
H_FIX = 60                          # economics arm 1: h60 Close exit
MAKER, TAKER = t9.MAKER_BPS, t9.TAKER_BPS
N_DRAWS = 200                       # decision D/J
NULL_SEED = 20_260_723              # decision J (frozen)
RV_WIN = 60
N_VOL_BINS = 10
MIN_CLU_FOLD = 500                  # decision D: dedup clusters per fold
RAW_V3_DELTA = 100                  # round-10 alignment protocol

G0A_COLS = ["def", "W", "theta", "fold", "cls", "n_event_bars",
            "base_rate_pct", "n_clusters", "med_clu_len", "max_clu_len"]
G0AJ_COLS = ["def", "w_pair", "fold", "cls", "jaccard"]
G0B_COLS = ["def", "W", "fold", "n", "rho_signed_rW", "rho_abs_rW",
            "rho_rv60"]
G0CR_COLS = ["def", "W", "arm", "cost", "fold", "n_clu", "net_med",
             "net_q1", "net_mean", "long_frac"]
G0CN_COLS = ["def", "W", "arm", "cost", "null_type", "level", "n_clu",
             "real", "p50", "p95", "p99", "n_draws"]
G0CP_COLS = ["def", "W", "fold", "key", "v1", "v2", "v3"]
G0D_COLS = ["def", "W", "fold", "feature", "rank_ic"]


# ------------------------------------------------------------- label layer
def fwd_roll(x: np.ndarray, w: int, how: str) -> np.ndarray:
    """min/max over the FORWARD window [t, t+w] (w+1 bars); tail NaN."""
    rev = pd.Series(x[::-1]).rolling(w + 1)
    out = (rev.min() if how == "min" else rev.max()).to_numpy()[::-1]
    return out


def labels_def1(logc: np.ndarray, w: int, theta: float) -> np.ndarray:
    fmin, fmax = fwd_roll(logc, w, "min"), fwd_roll(logc, w, "max")
    rng_bps = (fmax - fmin) * 1e4
    lab = np.zeros(len(logc), dtype=np.int8)
    ok = np.isfinite(fmin) & (rng_bps >= theta)
    lab[ok & (logc <= fmin)] = 1
    lab[ok & (logc >= fmax)] = -1
    return lab


def labels_def2(logc: np.ndarray, w: int, theta: float) -> np.ndarray:
    half = w // 2
    s = pd.Series(logc).rolling(2 * half + 1, center=True)
    cmin, cmax = s.min().to_numpy(), s.max().to_numpy()
    rng_bps = (cmax - cmin) * 1e4
    lab = np.zeros(len(logc), dtype=np.int8)
    ok = np.isfinite(cmin) & (rng_bps >= theta)
    lab[ok & (logc <= cmin)] = 1
    lab[ok & (logc >= cmax)] = -1
    return lab


def labels_def3(logc: np.ndarray, theta: float) -> np.ndarray:
    """Classic close-series zigzag: a pivot is confirmed when price
    reverses >= theta (log-bps) from the running extreme; alternation and
    prev-opposite-pivot swing >= theta hold by construction."""
    lp = logc * 1e4
    n = len(lp)
    lab = np.zeros(n, dtype=np.int8)
    hi_v = lo_v = lp[0]
    hi_i = lo_i = 0
    direction = 0
    for t in range(1, n):
        v = lp[t]
        if v > hi_v:
            hi_v, hi_i = v, t
        if v < lo_v:
            lo_v, lo_i = v, t
        if direction >= 0 and hi_v - v >= theta:
            lab[hi_i] = -1
            direction = -1
            lo_v, lo_i = v, t
        elif direction <= 0 and v - lo_v >= theta:
            lab[lo_i] = 1
            direction = 1
            hi_v, hi_i = v, t
    return lab


def build_labels(logc: np.ndarray, theta: float) -> dict:
    """dict[(def, W)] -> int8 label array (DEF3 shared across W)."""
    out = {}
    d3 = labels_def3(logc, theta)
    for w in W_GRID:
        out[("DEF1", w)] = labels_def1(logc, w, theta)
        out[("DEF2", w)] = labels_def2(logc, w, theta)
        out[("DEF3", w)] = d3
    return out


# ------------------------------------------------------------ episode layer
def clusters(lab: np.ndarray, tr: np.ndarray):
    """Cluster-first-bar entries inside the train segment. Returns
    absolute rows pos, sides (+1 long at min / -1 short at max) sorted by
    pos, and per-class run-length arrays."""
    sub = lab[tr[0]:tr[-1] + 1]
    pos_l, side_l, runs = [], [], {}
    for cls in (1, -1):
        idx = np.flatnonzero(sub == cls)
        if not len(idx):
            runs[cls] = np.zeros(0, dtype=np.int64)
            continue
        first = np.concatenate([[True], np.diff(idx) > 1])
        starts = np.flatnonzero(first)
        lens = np.diff(np.append(starts, len(idx)))
        runs[cls] = lens
        pos_l.append(tr[0] + idx[first])
        side_l.append(np.full(int(first.sum()), cls, dtype=np.int64))
    if not pos_l:
        return (np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64),
                runs)
    pos = np.concatenate(pos_l)
    side = np.concatenate(side_l)
    o = np.argsort(pos, kind="stable")
    return pos[o], side[o], runs


def gross_bps(logc: np.ndarray, h: int) -> np.ndarray:
    """Unsigned forward gross log(C[t+h]/C[t]) * 1e4; tail NaN."""
    g = np.full(len(logc), np.nan)
    g[:-h] = (logc[h:] - logc[:-h]) * 1e4
    return g


def trailing_rv_global(logc: np.ndarray) -> np.ndarray:
    """Trailing RV_WIN-bar std (ddof=1) of 1-bar log close returns,
    valued AT each bar (same math as exit_oracle's trailing_rv)."""
    lr = np.diff(logc)
    rv = pd.Series(lr).rolling(RV_WIN).std().to_numpy()
    out = np.full(len(logc), np.nan)
    out[1:] = rv
    return out


def _q(v, q):
    return float(np.percentile(v, q)) if len(v) else float("nan")


def spearman_z(x: np.ndarray) -> np.ndarray:
    """Standardized average ranks (Spearman via Pearson-on-ranks)."""
    r = pd.Series(x).rank().to_numpy()
    r -= r.mean()
    sd = r.std()
    return r / sd if sd > 0 else r


# ------------------------------------------------------------------ smoke
def _naive_def12(logc, w, theta, centered):
    n = len(logc)
    lab = np.zeros(n, dtype=np.int8)
    half = w // 2
    for t in range(n):
        lo_i = t - half if centered else t
        hi_i = t + half if centered else t + w
        if lo_i < 0 or hi_i >= n:
            continue
        win = logc[lo_i:hi_i + 1]
        if (win.max() - win.min()) * 1e4 < theta:
            continue
        if logc[t] <= win.min():
            lab[t] = 1
        elif logc[t] >= win.max():
            lab[t] = -1
    return lab


def stage_smoke(args):
    t0 = time.time()
    # 1. naive-reference equality on a seeded random walk (DEF1/DEF2)
    rng = np.random.default_rng(7)
    toy = np.cumsum(rng.normal(0, 8e-4, 3000)) + 10.0
    for w in (5, 16):
        for th in (10.0, 20.0):
            a1 = labels_def1(toy, w, th)
            b1 = _naive_def12(toy, w, th, centered=False)
            assert np.array_equal(a1, b1), ("DEF1", w, th)
            a2 = labels_def2(toy, w, th)
            b2 = _naive_def12(toy, w, th, centered=True)
            assert np.array_equal(a2, b2), ("DEF2", w, th)
    print("[smoke] 1. DEF1/DEF2 vectorized == naive reference "
          "(3000-bar RW, w in {5,16}, theta in {10,20})", flush=True)

    # 2. DEF3 structural asserts on the toy walk
    lab3 = labels_def3(toy, 10.0)
    piv = np.flatnonzero(lab3 != 0)
    sgn = lab3[piv].astype(np.int64)
    assert np.all(sgn[1:] != sgn[:-1]), "DEF3 pivots must alternate"
    pv = toy[piv] * 1e4
    assert np.all(np.abs(np.diff(pv)) >= 10.0), "DEF3 swing >= theta"
    for i in range(1, len(piv) - 1):
        seg = toy[piv[i - 1]:piv[i + 1] + 1] * 1e4
        if sgn[i] < 0:
            assert pv[i] >= seg.max() - 1e-9
        else:
            assert pv[i] <= seg.min() + 1e-9
    print(f"[smoke] 2. DEF3 alternation/swing/segment-extremum OK "
          f"({len(piv)} toy pivots)", flush=True)

    # real data
    arr = x10.v3_arr()
    logc = np.log(np.asarray(arr[:g3.DEV_END, 4], dtype=np.float64))

    # 3. raw<->v3 alignment (round-10 protocol: delta=100, Close bit-exact;
    # raw npy is an object array -> frozen allow_pickle load pattern)
    raw = np.load(x10.RAW_NPY, allow_pickle=True)
    k0, n_chk = g3.HEAD_DROP, 200_000
    assert np.array_equal(
        raw[k0 + RAW_V3_DELTA:k0 + RAW_V3_DELTA + n_chk, 4]
        .astype(np.float64),
        np.asarray(arr[k0:k0 + n_chk, 4], dtype=np.float64)), \
        "raw<->v3 delta=100 Close mismatch"
    del raw
    print("[smoke] 3. raw<->v3 alignment delta=100 Close bit-exact "
          "(200k rows from HEAD_DROP)", flush=True)

    # 4. DEF1 sign invariant + lookahead bound on real f0 train segment
    tr, _ = g3.fold_rows(0)
    for w in W_GRID:
        lab = labels_def1(logc, w, THETA)
        pos, side, _ = clusters(lab, tr)
        g = gross_bps(logc, w)
        assert np.all(side * g[pos] >= 0), f"DEF1 W={w} sign invariant"
        assert pos.max() + w <= tr[0] + g3.TRAIN_LEN + g3.PURGE - 1, \
            f"DEF1 W={w} lookahead crosses purge"
    print("[smoke] 4. DEF1 sign invariant (side*r_W >= 0) + lookahead "
          "<= train+purge on f0, all W", flush=True)

    # 5. cluster dedup naive check (f0, DEF1 W=30)
    lab = labels_def1(logc, 30, THETA)
    pos, side, _ = clusters(lab, tr)
    naive = [int(t) for t in tr
             if lab[t] != 0 and (t == tr[0] or lab[t - 1] != lab[t])]
    assert np.array_equal(pos, np.array(sorted(naive))), "cluster dedup"
    print(f"[smoke] 5. cluster dedup == naive scan (f0 DEF1 W=30, "
          f"n={len(pos)})", flush=True)

    # 6. null reproducibility: same per-cell seed -> identical draws
    rv = trailing_rv_global(logc)
    g60 = gross_bps(logc, H_FIX)
    off = tr[(lab[tr] == 0) & np.isfinite(rv[tr])]
    med_a = _null_draw_meds(off, pos, side, rv, g60, ("DEF1", 30), 0,
                            "volmatch", n_draws=8)
    med_b = _null_draw_meds(off, pos, side, rv, g60, ("DEF1", 30), 0,
                            "volmatch", n_draws=8)
    assert np.array_equal(med_a, med_b), "null draws not reproducible"
    print("[smoke] 6. null draw reproducibility (seeded, 8 draws) "
          "bit-identical", flush=True)
    print(f"[smoke] ALL PASS ({time.time() - t0:.0f}s)", flush=True)


# ------------------------------------------------------------------- null
def _cell_rng(cell, fold, null_type):
    d_i = DEFS.index(cell[0])
    a_i = 0 if null_type == "volmatch" else 1
    return np.random.default_rng(
        [NULL_SEED, d_i, int(cell[1]), fold, a_i])


def _null_draw_meds(off, pos_real, side_real, rv, g_arm, cell, fold,
                    null_type, n_draws=N_DRAWS, diag=None, seed=None):
    """Per-draw medians of SIGNED GROSS bps (cost subtracted at row-write
    time) for one (cell, fold, exit-arm, null_type). Vol matching follows
    the exit_oracle literal: decile edges from the REAL entries' trailing
    RV; capacity + side-ratio matched."""
    n_real = len(pos_real)
    if n_real == 0 or len(off) == 0:
        return np.full(n_draws, np.nan)
    rng = (np.random.default_rng(seed) if seed is not None
           else _cell_rng(cell, fold, null_type))
    long_frac = float((side_real > 0).mean())
    rv_real = rv[pos_real]
    rv_off = rv[off]
    if null_type == "volmatch":
        edges = np.quantile(rv_real, np.linspace(0.1, 0.9, N_VOL_BINS - 1))
        bin_real = np.searchsorted(edges, rv_real)
        counts = np.bincount(bin_real, minlength=N_VOL_BINS)
        bin_off = np.searchsorted(edges, rv_off)
        pools = [off[bin_off == i] for i in range(N_VOL_BINS)]
        if diag is not None:
            for i in range(N_VOL_BINS):
                diag["bins"].append(
                    (fold, i, int(counts[i]), int(len(pools[i])),
                     int(counts[i] > 0 and len(pools[i]) < counts[i])))
    meds = np.full(n_draws, np.nan)
    rv_draw_med = []
    for j in range(n_draws):
        if null_type == "volmatch":
            parts = [rng.choice(pool, size=int(cnt),
                                replace=len(pool) < cnt)
                     for cnt, pool in zip(counts, pools)
                     if cnt > 0 and len(pool) > 0]
            if not parts:
                continue
            idx = np.concatenate(parts)
        else:
            idx = rng.choice(off, size=min(n_real, len(off)),
                             replace=len(off) < n_real)
        sides = np.where(rng.random(len(idx)) < long_frac, 1, -1)
        meds[j] = float(np.median(sides * g_arm[idx]))
        if diag is not None:
            rv_draw_med.append(float(np.median(rv[idx])))
    if diag is not None and rv_draw_med:
        diag["rv"].append((fold, float(np.median(rv_real)),
                           float(np.mean(rv_draw_med))))
    return meds


# --------------------------------------------------------------------- g0
def stage_g0(args):
    os.makedirs(OUT_DIR, exist_ok=True)
    p_a = os.path.join(OUT_DIR, "results_g0a.tsv")
    p_aj = os.path.join(OUT_DIR, "results_g0a_jaccard.tsv")
    p_b = os.path.join(OUT_DIR, "results_g0b.tsv")
    p_cr = os.path.join(OUT_DIR, "results_g0c_real.tsv")
    p_cn = os.path.join(OUT_DIR, "results_g0c_null.tsv")
    p_cp = os.path.join(OUT_DIR, "results_g0c_pooldiag.tsv")
    p_d = os.path.join(OUT_DIR, "results_g0d.tsv")
    for p, cols in ((p_a, G0A_COLS), (p_aj, G0AJ_COLS), (p_b, G0B_COLS),
                    (p_cr, G0CR_COLS), (p_cn, G0CN_COLS),
                    (p_cp, G0CP_COLS), (p_d, G0D_COLS)):
        if os.path.exists(p):
            os.remove(p)
        h7.ensure_tsv(p, cols)

    arr = x10.v3_arr()
    n_feat = arr.shape[1] - 5
    assert n_feat == 94, f"expected v3-94, got {n_feat}"
    feat_names = [c.strip() for c in open(g3.TXT).read().splitlines()
                  if c.strip()][5:]
    assert len(feat_names) == n_feat
    logc = np.log(np.asarray(arr[:g3.DEV_END, 4], dtype=np.float64))
    rv = trailing_rv_global(logc)

    t0 = time.time()
    labs = build_labels(logc, THETA)
    labs_sens = build_labels(logc, THETA_SENS)
    print(f"[g0] labels built theta={{10,20}} x 9 cells "
          f"({time.time() - t0:.0f}s)", flush=True)

    g_arm = {H_FIX: gross_bps(logc, H_FIX)}
    for w in W_GRID:
        g_arm[w] = gross_bps(logc, w)

    cells = [(d, w) for d in DEFS for w in W_GRID]
    # per-cell per-arm containers for the combined null rows
    real_med = {}      # (cell, harm) -> per-fold gross med
    draw_med = {}      # (cell, harm, null_type) -> (N_DRAWS, folds)
    n_clu_cell = {}    # (cell, fold) -> n

    for k in g3.FOLDS:
        tr, _ = g3.fold_rows(k)
        tr0, tr1 = int(tr[0]), int(tr[-1])
        t_f = time.time()

        # ---- G0d fold prep: standardized feature ranks
        feats = np.asarray(arr[tr0:tr1 + 1, 5:], dtype=np.float32)
        fz = np.empty_like(feats, dtype=np.float64)
        for j in range(n_feat):
            fz[:, j] = spearman_z(feats[:, j])
        del feats

        # ---- G0b fold prep: standardized target ranks
        tz = {}
        for w in W_GRID:
            gw = g_arm[w][tr0:tr1 + 1]
            tz[("r", w)] = spearman_z(gw)
            tz[("a", w)] = spearman_z(np.abs(gw))
        tz["rv"] = spearman_z(rv[tr0:tr1 + 1])
        n_tr = tr1 + 1 - tr0

        ev_sets = {}
        for cell in cells:
            d, w = cell
            lab = labs[cell]
            sub = lab[tr0:tr1 + 1]

            # ---- G0a
            for cls, name in ((1, "min"), (-1, "max")):
                nb = int((sub == cls).sum())
                _, _, runs = clusters(lab, tr)
                rl = runs[cls]
                h7.write_row(p_a, [d, w, int(THETA), f"f{k}", name, nb,
                                   g3._f(100.0 * nb / n_tr, 3),
                                   int(len(rl)),
                                   g3._f(float(np.median(rl)) if len(rl)
                                         else float("nan"), 1),
                                   int(rl.max()) if len(rl) else 0])
            sub_s = labs_sens[cell][tr0:tr1 + 1]
            for cls, name in ((1, "min"), (-1, "max")):
                nb = int((sub_s == cls).sum())
                _, _, runs_s = clusters(labs_sens[cell], tr)
                h7.write_row(p_a, [d, w, int(THETA_SENS), f"f{k}", name,
                                   nb, g3._f(100.0 * nb / n_tr, 3),
                                   int(len(runs_s[cls])), "nan", 0])
            ev_sets[cell] = {c: set(np.flatnonzero(sub == c).tolist())
                             for c in (1, -1)}

            # ---- G0b
            lz = spearman_z(sub.astype(np.float64))
            h7.write_row(p_b, [d, w, f"f{k}", n_tr,
                               g3._f(float(lz @ tz[("r", w)]) / n_tr, 4),
                               g3._f(float(lz @ tz[("a", w)]) / n_tr, 4),
                               g3._f(float(lz @ tz["rv"]) / n_tr, 4)])

            # ---- G0d
            ic = (lz @ fz) / n_tr
            for j in range(n_feat):
                h7.write_row(p_d, [d, w, f"f{k}", feat_names[j],
                                   g3._f(float(ic[j]), 4)])

            # ---- G0c real + null
            pos, side, _ = clusters(lab, tr)
            n_clu_cell[(cell, k)] = len(pos)
            long_frac = float((side > 0).mean()) if len(pos) else float("nan")
            off = tr[(sub == 0) & np.isfinite(rv[tr0:tr1 + 1])]
            for harm, hlab in ((H_FIX, "h60"), (w, "hW")):
                g_h = g_arm[harm]
                net = side * g_h[pos] if len(pos) else np.zeros(0)
                for cost, clab in ((MAKER, "mk2"), (TAKER, "tk10")):
                    if len(pos):
                        v = net - cost
                        h7.write_row(p_cr, [d, w, hlab, clab, f"f{k}",
                                            len(pos),
                                            g3._f(float(np.median(v)), 2),
                                            g3._f(_q(v, 25), 2),
                                            g3._f(float(np.mean(v)), 2),
                                            g3._f(long_frac, 3)])
                    else:
                        h7.write_row(p_cr, [d, w, hlab, clab, f"f{k}", 0,
                                            "nan", "nan", "nan", "nan"])
                real_med.setdefault((cell, hlab), np.full(
                    len(g3.FOLDS), np.nan))[k] = \
                    float(np.median(side * g_h[pos])) if len(pos) \
                    else float("nan")
                for null_type in ("volmatch", "capacity"):
                    diag = ({"bins": [], "rv": []}
                            if null_type == "volmatch" and hlab == "h60"
                            else None)
                    meds = _null_draw_meds(off, pos, side, rv, g_h, cell,
                                           k, null_type, diag=diag)
                    draw_med.setdefault(
                        (cell, hlab, null_type),
                        np.full((N_DRAWS, len(g3.FOLDS)), np.nan))[:, k] \
                        = meds
                    if diag is not None:
                        for f_, b_, nr, np_, rp in diag["bins"]:
                            h7.write_row(p_cp, [d, w, f"f{f_}",
                                                f"bin{b_}", nr, np_, rp])
                        for f_, rvr, rvd in diag["rv"]:
                            h7.write_row(p_cp, [d, w, f"f{f_}", "rv_med",
                                                g3._f(rvr * 1e4, 3),
                                                g3._f(rvd * 1e4, 3), ""])
        # ---- G0a Jaccard (cross-W, DEF1/DEF2 only; DEF3 W-invariant)
        for d in ("DEF1", "DEF2"):
            for wa, wb in ((30, 240), (240, 1440), (30, 1440)):
                for cls, name in ((1, "min"), (-1, "max")):
                    sa, sb = ev_sets[(d, wa)][cls], ev_sets[(d, wb)][cls]
                    u = len(sa | sb)
                    h7.write_row(p_aj, [d, f"{wa}x{wb}", f"f{k}", name,
                                        g3._f(len(sa & sb) / u if u
                                              else float("nan"), 4)])
        print(f"[g0] fold {k} done ({time.time() - t_f:.0f}s)", flush=True)

    # ---- combined null rows (per-draw med4 across folds)
    for cell in cells:
        d, w = cell
        for hlab in ("h60", "hW"):
            rm = real_med[(cell, hlab)]
            for null_type in ("volmatch", "capacity"):
                dm = draw_med[(cell, hlab, null_type)]
                for cost, clab in ((MAKER, "mk2"), (TAKER, "tk10")):
                    for k in g3.FOLDS:
                        h7.write_row(p_cn, [
                            d, w, hlab, clab, null_type, f"f{k}",
                            n_clu_cell[(cell, k)],
                            g3._f(rm[k] - cost, 2),
                            g3._f(_q(dm[:, k], 50) - cost, 2),
                            g3._f(_q(dm[:, k], 95) - cost, 2),
                            g3._f(_q(dm[:, k], 99) - cost, 2), N_DRAWS])
                    comb = np.nanmedian(dm, axis=1)
                    h7.write_row(p_cn, [
                        d, w, hlab, clab, null_type, "comb",
                        int(np.median([n_clu_cell[(cell, k)]
                                       for k in g3.FOLDS])),
                        g3._f(float(np.nanmedian(rm)) - cost, 2),
                        g3._f(_q(comb[np.isfinite(comb)], 50) - cost, 2),
                        g3._f(_q(comb[np.isfinite(comb)], 95) - cost, 2),
                        g3._f(_q(comb[np.isfinite(comb)], 99) - cost, 2),
                        N_DRAWS])
    print("[g0] all TSVs written -> " + OUT_DIR, flush=True)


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


# ------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True,
                    choices=["smoke", "g0", "s1", "s1t", "ortho",
                             "supp"])
    ap.add_argument("--fast", action="store_true",
                    help="s1 plumbing check: FAST_KW, f0 only, 2 "
                         "problems, *_fast.tsv outputs")
    args = ap.parse_args()
    if args.stage == "smoke":
        stage_smoke(args)
    elif args.stage == "g0":
        stage_g0(args)
    elif args.stage == "s1":
        stage_s1(args)
    elif args.stage == "s1t":
        stage_s1t(args)
    elif args.stage == "ortho":
        stage_ortho(args)
    else:
        stage_supp(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
