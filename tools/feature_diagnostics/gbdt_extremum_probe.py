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
                    null_type, n_draws=N_DRAWS, diag=None):
    """Per-draw medians of SIGNED GROSS bps (cost subtracted at row-write
    time) for one (cell, fold, exit-arm, null_type). Vol matching follows
    the exit_oracle literal: decile edges from the REAL entries' trailing
    RV; capacity + side-ratio matched."""
    n_real = len(pos_real)
    if n_real == 0 or len(off) == 0:
        return np.full(n_draws, np.nan)
    rng = _cell_rng(cell, fold, null_type)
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


# ------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["smoke", "g0"])
    args = ap.parse_args()
    if args.stage == "smoke":
        stage_smoke(args)
    else:
        stage_g0(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
