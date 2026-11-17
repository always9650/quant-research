"""Constants, label/episode layers and null helpers of gbdt_extremum_probe.

Moved verbatim out of gbdt_extremum_probe.py (file-size split, no behaviour
change); gbdt_extremum_probe re-exports every name defined here.
"""
from __future__ import annotations

import os


import numpy as np
import pandas as pd

import gbdt_topq_probe as t9        # frozen: costs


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
