#!/usr/bin/env python
"""actionadv_probe.py — PPO action-advantage readiness Phase 0 probe.

Design (FROZEN 2026-07-30): autoresearch/btcusdt_1min_ppo_actionadv/design.md

Action = target position a in {-1,0,+1} given exogenous inventory p; targets are
fixed-liquidation advantages A_H(a;p) = (a-p)*r_H*1e4 - c_side*(|a-p|+|a|-|p|).
H=60 gates; H=240 (time-stop pi0 continuation) is report-only. Geometry, data
loading and cost literals are reused verbatim from the frozen toolchain
(gbdt_3class_probe v5 + hgbparam inner split + topq cost arms). DEV only; the
outer test windows are DEV-heldout, never OOS. Never touches rows >= dev_end.

Usage (repo root):
  uv run python tools/feature_diagnostics/actionadv_probe.py --smoke
  uv run python tools/feature_diagnostics/actionadv_probe.py --audit
  uv run python tools/feature_diagnostics/actionadv_probe.py --probe
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import deque

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gbdt_3class_probe as g3   # frozen: load_dev, fold_rows, forward_return

OUT_DIR = os.path.join("autoresearch", "btcusdt_1min_ppo_actionadv")

# ---------------------------------------------------------------- frozen spec
PV = "v5"
CAD_TRAIN, CAD_EVAL = 15, 60
H_MAIN, H_CONT = 60, 240
ACTIONS = (-1, 0, 1)
COST_ARMS = dict(gross=0.0, maker2=1.0, maker4=2.0, taker10=5.0)  # per side
GATE_ARM = "maker2"
TRAJ_SEED = 20260730
ENS_SEEDS = (42, 43, 44, 45, 46)
Z_LCB = 1.0
Q_GRID = (0.01, 0.05, 0.20)
ROLL_W, MIN_HIST = 720, 240
MIN_TRADES = 50                       # == g3.MIN_TRADES (asserted in smoke)
N_SHIFT = 20
N_VOL_DRAWS, N_VOL_BINS, RV_WIN = 200, 10, 1440
DECORR_RHO, DECORR_STEP = 0.95, 60
RSI_MID = 0.5          # v5 cache RSI scale = raw/100; design midline 50 -> 0.5
INNER_TRAIN, INNER_VAL = 343_560, 115_000   # == hgbparam literals (asserted)

INV_COLS = ["inv_position", "inv_upnl_bps", "inv_entry_dist_bps",
            "inv_hold_dur"]

# design section 3.1 (frozen candidate lists, hgb_reval ranking order)
D_CAND = [
    "RSI_20", "Regime_Trend_20", "RSI_100", "RSI_50", "Regime_Trend_100",
    "Regime_Trend_50", "Regime_Quad_100_BearHigh", "Regime_Quad_20_BullHigh",
    "Regime_Quad_20_BullLow", "Regime_Quad_20_BearHigh",
    "Regime_Quad_20_BearLow", "Regime_Quad_50_BullHigh",
    "Regime_Quad_50_BullLow", "Regime_Quad_50_BearHigh",
    "Regime_Quad_50_BearLow", "Regime_Quad_100_BullHigh",
    "Regime_Quad_100_BullLow", "Regime_Quad_100_BearLow",
    "Return_5", "Wavelet_D1", "Return_10", "Return_1", "Return_20",
    "MS_Return_30", "MS_Return_240", "MS_Return_1440",
    "ATRNormReturn_5", "ATRNormReturn_30", "ATRNormReturn_240",
    "ATRNormReturn_1440", "MS_BodyRatio_30", "MS_BodyRatio_240",
    "MS_BodyRatio_1440", "BB_Position_20", "BB_Position_50",
    "BB_Position_100", "Ehlers_SS_Dist", "Ehlers_SS_Slope", "Ehlers_Roofing",
    "Wavelet_D2", "Momentum_Bull_Regime", "Momentum_Bear_Regime",
]
S_CAND = [
    "BB_Width_20", "BB_Width_50", "BB_Width_100",
    "MS_Range_30", "MS_Range_240", "MS_Range_1440",
    "Trailing_RV_30", "Trailing_RV_240",
    "Resid_ema60_Std_30", "Resid_ema60_Std_240", "Resid_kalman_Std_240",
    "Resid_hp_Std_240", "Resid_butter_Std_240",
    "Resid_supersmoother_Std_240",
    "MTF_MS_Range_240_12h", "MTF_BB_Width_50_12h", "MTF_MS_Range_1440_1D",
    "MTF_Open_Position_vH100_1D",
]

EV_COLS = ["model", "arm", "H", "fold", "scope", "row", "epoch", "p", "a",
           "margin", "sigma", "lcb", "r_bps",
           "adv_gross", "adv_maker2", "adv_maker4", "adv_taker10"]


# ---------------------------------------------------------------- primitives
def transition_cost(a, p, c_side: float):
    """Design section 2 literal: both branches force-liquidate at t+H."""
    a = np.asarray(a, dtype=np.float64)
    p = np.asarray(p, dtype=np.float64)
    return c_side * (np.abs(a - p) + np.abs(a) - np.abs(p))


def advantage(a, p, r, c_side: float):
    a = np.asarray(a, dtype=np.float64)
    p = np.asarray(p, dtype=np.float64)
    return (a - p) * r * 1e4 - transition_cost(a, p, c_side)


def head_drop_pv() -> int:
    return g3.PV_CFG[PV]["head_drop"]


def dev_end_pv() -> int:
    return g3.PV_CFG[PV]["dev_end"]


def fold_rows_pv(k: int):
    return g3.fold_rows(k, head_drop_pv())


def inner_rows_pv(k: int):
    """hgbparam_v5 inner split literal (343,560 / PURGE 1440 / 115,000)."""
    tr, _ = fold_rows_pv(k)
    itr = tr[:INNER_TRAIN]
    ival = tr[INNER_TRAIN + g3.PURGE:]
    assert len(ival) == INNER_VAL and ival[-1] == tr[-1]
    return itr, ival


def frozen_offsets(n_rows: int) -> np.ndarray:
    """20 circular-shift offsets, one frozen draw shared by every consumer."""
    rng = np.random.default_rng(TRAJ_SEED)
    return rng.integers(int(0.1 * n_rows), int(0.9 * n_rows), N_SHIFT)


# ---------------------------------------------------------------- data layer
class Data:
    def __init__(self):
        t0 = time.time()
        self.feat_names, self.close, self.feats = g3.load_dev(PV)
        self.head, self.dev_end = head_drop_pv(), dev_end_pv()
        arr = np.load(g3.PV_CFG[PV]["npy"], mmap_mode="r")
        self.epoch = np.asarray(arr[:self.dev_end, 0], dtype=np.float64)
        del arr
        self.logc = np.log(self.close)
        self.r = {h: g3.forward_return(self.close, h)
                  for h in (H_MAIN, H_CONT)}
        self.grid = np.arange(self.head, self.dev_end, CAD_EVAL)
        self._build_trajectory()
        self.rv = (pd.Series(np.diff(self.logc, prepend=self.logc[0]))
                   .rolling(RV_WIN).std().to_numpy())
        self.col = {n: i for i, n in enumerate(self.feat_names)}
        print(f"[data] dev rows={self.dev_end} grid events={len(self.grid)} "
              f"({time.time()-t0:.1f}s)", flush=True)

    def _build_trajectory(self):
        """Exogenous seeded random target-position walk (design section 2.2).

        pos_entering[t] = position held entering row t (before any decision
        at t); decisions execute at grid rows on Close[g]."""
        rng = np.random.default_rng(TRAJ_SEED)
        self.targets = rng.integers(-1, 2, len(self.grid)).astype(np.int8)
        seg_entry = np.full(len(self.grid), -1, dtype=np.int64)
        held, ent = 0, -1
        for j, tgt in enumerate(self.targets):
            if tgt != held:
                ent = int(self.grid[j]) if tgt != 0 else -1
                held = int(tgt)
            seg_entry[j] = ent
        idx = np.searchsorted(self.grid, np.arange(self.head, self.dev_end),
                              side="right") - 1
        pos_hold = np.zeros(self.dev_end, dtype=np.int8)
        entry_hold = np.full(self.dev_end, -1, dtype=np.int64)
        pos_hold[self.head:] = self.targets[idx]
        entry_hold[self.head:] = seg_entry[idx]
        self.pos_entering = np.zeros(self.dev_end, dtype=np.int8)
        self.entry_entering = np.full(self.dev_end, -1, dtype=np.int64)
        self.pos_entering[self.head + 1:] = pos_hold[self.head:-1]
        self.entry_entering[self.head + 1:] = entry_hold[self.head:-1]

    def inv_features(self, rows: np.ndarray) -> np.ndarray:
        p = self.pos_entering[rows].astype(np.float64)
        er = self.entry_entering[rows]
        live = p != 0
        dist = np.zeros(len(rows))
        dur = np.zeros(len(rows))
        dist[live] = (self.logc[rows[live]] - self.logc[er[live]]) * 1e4
        dur[live] = rows[live] - er[live]
        out = np.column_stack([p, p * dist, dist, dur])
        assert out.shape[1] == len(INV_COLS)          # P-RL-02
        return out.astype(np.float32)

    def events(self, lo: int, hi: int) -> np.ndarray:
        ev = self.grid[(self.grid >= lo) & (self.grid < hi)]
        ok = np.isfinite(self.r[H_MAIN][ev]) & np.isfinite(self.r[H_CONT][ev])
        return ev[ok]

    def train_rows(self, rows: np.ndarray, h: int) -> np.ndarray:
        sub = rows[::CAD_TRAIN]
        return sub[np.isfinite(self.r[h][sub])]


# ------------------------------------------------------------- feature arms
def decorr(d: Data, cand: list[str]) -> list[str]:
    """Label-free greedy keep-first at Spearman |rho|>0.95 (design 3.1)."""
    sub = np.arange(d.head, d.dev_end, DECORR_STEP)
    mat = np.column_stack([rankdata(d.feats[sub, d.col[c]]) for c in cand])
    rho = np.corrcoef(mat, rowvar=False)
    kept: list[int] = []
    for i in range(len(cand)):
        if all(abs(rho[i, j]) <= DECORR_RHO for j in kept):
            kept.append(i)
    return [cand[i] for i in kept]


def build_arms(d: Data) -> dict[str, list[str]]:
    d_kept, s_kept = decorr(d, D_CAND), decorr(d, S_CAND)
    arms = {
        "inv": [],
        "D": d_kept,
        "S": s_kept,
        "DS": d_kept + [c for c in s_kept if c not in d_kept],
    }
    path = os.path.join(OUT_DIR, "arms.json")
    with open(path, "w") as f:
        json.dump({k: v + INV_COLS for k, v in arms.items()}, f, indent=1)
    print(f"[arms] D={len(d_kept)} S={len(s_kept)} DS={len(arms['DS'])} "
          f"(+{len(INV_COLS)} inv each) -> {path}", flush=True)
    return arms


def arm_matrix(d: Data, market_cols: list[str], rows: np.ndarray,
               shift_block: np.ndarray | None = None) -> np.ndarray:
    """Market cols (optionally the circular-shifted copy) + 4 inventory cols.
    Inventory is never shifted (design section 5.1)."""
    if market_cols:
        if shift_block is not None:
            mk = shift_block[rows]
        else:
            idx = [d.col[c] for c in market_cols]
            mk = d.feats[rows][:, idx]
        x = np.column_stack([mk, d.inv_features(rows)])
    else:
        x = d.inv_features(rows)
    names = market_cols + INV_COLS
    assert all(c in names for c in INV_COLS)          # P-RL-02 assert
    return x


# ---------------------------------------------------------------- probe fit
def fit_heads(x: np.ndarray, p: np.ndarray, r: np.ndarray,
              seeds, kw: dict) -> list[dict]:
    """One gross-advantage regressor per action per seed."""
    out = []
    for seed in seeds:
        heads = {}
        for a in ACTIONS:
            y = (a - p.astype(np.float64)) * r * 1e4
            mdl = HistGradientBoostingRegressor(
                **{**kw, "random_state": seed})
            mdl.fit(x, y)
            heads[a] = mdl
        out.append(heads)
    return out


def fit_ridge(x: np.ndarray, p: np.ndarray, r: np.ndarray) -> list[dict]:
    mu, sd = x.mean(0), x.std(0) + 1e-12
    heads = {}
    for a in ACTIONS:
        y = (a - p.astype(np.float64)) * r * 1e4
        mdl = Ridge(alpha=1.0)
        mdl.fit((x - mu) / sd, y)
        heads[a] = (mdl, mu, sd)
    return [heads]


def score(models: list[dict], x: np.ndarray, p: np.ndarray):
    """margin(a) = Qhat(a) - Qhat(p) (gross; costs applied at decision layer).
    Returns margins (n,3 in ACTIONS order) and per-action ensemble sigma."""
    n = len(p)
    qs = np.zeros((len(models), n, len(ACTIONS)))
    for si, heads in enumerate(models):
        for ai, a in enumerate(ACTIONS):
            h = heads[a]
            if isinstance(h, tuple):                  # ridge
                mdl, mu, sd = h
                qs[si, :, ai] = mdl.predict((x - mu) / sd)
            else:
                qs[si, :, ai] = h.predict(x)
    p_ai = np.searchsorted(ACTIONS, p)
    qp = np.take_along_axis(qs, p_ai[None, :, None], axis=2)
    m_seed = qs - qp                                  # per-seed gross margin
    margins = m_seed.mean(axis=0)
    sigma = m_seed.std(axis=0)
    assert np.allclose(np.take_along_axis(margins, p_ai[:, None], 1), 0.0)
    return margins, sigma


def decide(margins, sigma, p, c_side: float, z: float):
    """Cost-sensitive decision layer. Returns a_star, margin_best, lcb."""
    net = margins.copy()
    for ai, a in enumerate(ACTIONS):
        net[:, ai] -= transition_cost(a, p, c_side)
    p_ai = np.searchsorted(ACTIONS, p)
    net[np.arange(len(p)), p_ai] = -np.inf            # best switch only
    best_ai = net.argmax(axis=1)
    a_star = np.asarray(ACTIONS)[best_ai]
    margin_best = net[np.arange(len(p)), best_ai]
    sig_best = sigma[np.arange(len(p)), best_ai]
    return a_star, margin_best, margin_best - z * sig_best


def exec_capacity(margin_best, lcb, q: float, warm: np.ndarray) -> np.ndarray:
    """Trailing rolling-quantile capacity rule (design section 4)."""
    hist = deque(warm.tolist(), maxlen=ROLL_W)
    sel = np.zeros(len(margin_best), dtype=bool)
    for i, m in enumerate(margin_best):
        if len(hist) >= MIN_HIST:
            thr = float(np.quantile(np.asarray(hist), 1.0 - q))
            sel[i] = (m >= thr) and (lcb[i] > 0)
        hist.append(float(m))
    return sel


def event_stats(a, p, r, prefix="adv"):
    row = {}
    for arm, c in COST_ARMS.items():
        adv = advantage(a, p, r, c)
        row[f"{prefix}_{arm}_mean"] = float(np.mean(adv)) if len(adv) else np.nan
        row[f"{prefix}_{arm}_med"] = float(np.median(adv)) if len(adv) else np.nan
        row[f"{prefix}_{arm}_q1"] = (float(np.quantile(adv, 0.25))
                                     if len(adv) else np.nan)
    return row


# ---------------------------------------------------------------- vol null
def vol_null(d: Data, ev: np.ndarray, sel: np.ndarray, a_sel: np.ndarray,
             seed: int):
    """Vol-matched + side-matched null over the same event universe.
    Returns (p95 of draw means, p95 of draw medians)."""
    p_ev = d.pos_entering[ev]
    rv_ev = d.rv[ev]
    edges = np.quantile(rv_ev[np.isfinite(rv_ev)],
                        np.linspace(0, 1, N_VOL_BINS + 1))
    bins = np.clip(np.searchsorted(edges, rv_ev, side="right") - 1,
                   0, N_VOL_BINS - 1)
    real_rows = ev[sel]
    real_bins, real_sides = bins[sel], a_sel
    rng = np.random.default_rng(seed)
    means, meds = [], []
    for _ in range(N_VOL_DRAWS):
        adv_all = []
        for b in np.unique(real_bins):
            for s in np.unique(real_sides[real_bins == b]):
                n = int(np.sum((real_bins == b) & (real_sides == s)))
                cand = np.where((bins == b) & ~sel & (p_ev != s))[0]
                if len(cand) == 0:
                    continue
                pick = rng.choice(cand, size=n, replace=len(cand) < n)
                adv_all.append(advantage(
                    s, p_ev[pick], d.r[H_MAIN][ev[pick]],
                    COST_ARMS[GATE_ARM]))
        if adv_all:
            adv_all = np.concatenate(adv_all)
            means.append(np.mean(adv_all))
            meds.append(np.median(adv_all))
    if not means:
        return np.nan, np.nan
    return float(np.quantile(means, 0.95)), float(np.quantile(meds, 0.95))


# ------------------------------------------------------------------- smoke
def run_smoke():
    print("== smoke: frozen-literal anchors ==")
    assert INNER_TRAIN + g3.PURGE + INNER_VAL == g3.TRAIN_LEN
    assert MIN_TRADES == g3.MIN_TRADES
    assert g3.PURGE >= H_CONT, "purge must cover label lookahead"

    d = Data()
    for k in g3.FOLDS:
        tr, te = fold_rows_pv(k)
        itr, ival = inner_rows_pv(k)
        assert itr[-1] + g3.PURGE + 1 == ival[0] or \
            ival[0] - itr[-1] - 1 == g3.PURGE - 0  # gap == PURGE rows
        assert ival[0] - itr[-1] > H_CONT
        assert te[0] - tr[-1] > H_CONT
        f = lambda r: pd.to_datetime(d.epoch[r], unit="s")
        print(f"fold{k}: train {f(tr[0])}..{f(tr[-1])} | "
              f"heldout {f(te[0])}..{f(te[-1])}")

    print("== smoke: transition cost table ==")
    expect = {(-1, -1): 0, (-1, 0): 0, (-1, 1): 2, (0, -1): 2, (0, 0): 0,
              (0, 1): 2, (1, -1): 2, (1, 0): 0, (1, 1): 0}
    for (p, a), u in expect.items():
        got = transition_cost(a, p, 1.0)
        assert got == u, (p, a, got, u)
    print("9/9 (p,a) cells match design section 2 table")

    print("== smoke: label has no future observation ==")
    rng = np.random.default_rng(0)
    rows = rng.integers(d.head, d.dev_end - H_CONT - 1, 1000)
    assert np.allclose(d.r[H_MAIN][rows],
                       np.log(d.close[rows + H_MAIN] / d.close[rows]))
    assert np.all(np.isnan(d.r[H_CONT][d.dev_end - H_CONT:]))
    ev_all = d.events(d.head, d.dev_end)
    assert ev_all.max() + H_CONT < d.dev_end
    assert np.all(np.diff(d.grid) == CAD_EVAL)  # H=60 labels tile, no overlap

    print("== smoke: trajectory determinism + inventory ==")
    pos1, ent1 = d.pos_entering.copy(), d.entry_entering.copy()
    d._build_trajectory()
    assert np.array_equal(pos1, d.pos_entering)
    assert np.array_equal(ent1, d.entry_entering)
    frac = [float(np.mean(d.pos_entering[d.grid] == v)) for v in ACTIONS]
    turns = float(np.mean(np.diff(
        np.concatenate([[0], d.targets])) != 0))
    inv = d.inv_features(ev_all)
    assert np.all(np.isfinite(inv))
    live = inv[:, 0] != 0
    assert np.all(inv[~live][:, 1:] == 0)
    assert np.all(inv[live][:, 3] > 0)
    assert np.allclose(inv[:, 1], inv[:, 0] * inv[:, 2])
    print(f"p dist={np.round(frac,3)} turnover={turns:.3f} "
          f"mean_dur={inv[live][:,3].mean():.0f} bars (4 inv cols asserted)")

    print("== smoke: arms + decorr ==")
    for c in D_CAND + S_CAND:
        assert c in d.col, f"missing column {c}"
    arms = build_arms(d)
    assert "RSI_20" in arms["D"]

    print("== smoke: RSI scale anchor ==")
    rsi_all = d.feats[ev_all, d.col["RSI_20"]].astype(np.float64)
    med = float(np.median(rsi_all))
    assert 0.4 < med < 0.6 and rsi_all.max() <= 1.5, \
        f"RSI_20 scale drifted (med={med}); RSI_MID literal invalid"
    print(f"RSI_20 med={med:.3f} max={rsi_all.max():.3f} -> midline {RSI_MID}")

    print("== smoke: null machinery ==")
    off = frozen_offsets(d.dev_end)
    assert np.array_equal(off, frozen_offsets(d.dev_end))
    sub = ev_all[::20]
    x = d.feats[sub, d.col["RSI_20"]].astype(np.float64)
    y = d.r[H_MAIN][sub]
    ic_real = abs(np.corrcoef(rankdata(x), rankdata(y))[0, 1])
    r_roll = np.roll(d.r[H_MAIN], int(off[0]))
    ok = np.isfinite(r_roll[sub])
    ic_null = abs(np.corrcoef(rankdata(x[ok]),
                              rankdata(r_roll[sub][ok]))[0, 1])
    print(f"RSI_20 |IC| real={ic_real:.4f} shifted={ic_null:.4f}")
    assert ic_real > ic_null

    v1 = vol_null(d, ev_all[:5000],
                  np.arange(5000) % 100 == 0,
                  np.where(d.pos_entering[ev_all[:5000][
                      np.arange(5000) % 100 == 0]] <= 0, 1, -1)
                  .astype(np.int8), seed=7)
    v2 = vol_null(d, ev_all[:5000],
                  np.arange(5000) % 100 == 0,
                  np.where(d.pos_entering[ev_all[:5000][
                      np.arange(5000) % 100 == 0]] <= 0, 1, -1)
                  .astype(np.int8), seed=7)
    assert v1 == v2, "vol null must be seed-reproducible"

    print("== smoke: tiny fit + margin identity ==")
    itr, _ = inner_rows_pv(0)
    rows = d.train_rows(itr, H_MAIN)[::40]
    x = arm_matrix(d, arms["D"], rows)
    p = d.pos_entering[rows]
    models = fit_heads(x, p, d.r[H_MAIN][rows], seeds=(42,), kw=g3.FAST_KW)
    margins, sigma = score(models, x[:500], p[:500])
    assert np.all(np.isfinite(margins)) and np.all(np.isfinite(sigma))
    print("margin(a=p)==0 asserted inside score(); smoke ALL PASS")


# ------------------------------------------------------------------- audit
def run_audit():
    d = Data()
    off = frozen_offsets(d.dev_end)
    rows_out = []
    scopes = [("pooled", d.head, d.dev_end)]
    for k in g3.FOLDS:
        _, te = fold_rows_pv(k)
        scopes.append((f"fold{k}", int(te[0]), int(te[-1]) + 1))

    for name, lo, hi in scopes:
        ev = d.events(lo, hi)
        p = d.pos_entering[ev].astype(np.int8)
        base = dict(scope=name, n_events=len(ev),
                    frac_m1=float(np.mean(p == -1)),
                    frac_0=float(np.mean(p == 0)),
                    frac_p1=float(np.mean(p == 1)))
        for h in (H_MAIN, H_CONT):
            r = d.r[h][ev]
            for (pp, aa) in [(pv, av) for pv in ACTIONS for av in ACTIONS
                             if pv != av]:
                m = p == pp
                if m.sum() == 0:
                    continue
                adv2 = advantage(aa, pp, r[m], COST_ARMS[GATE_ARM])
                rows_out.append({**base, "kind": f"pa_h{h}", "p": pp, "a": aa,
                                 "n": int(m.sum()),
                                 "mean": float(adv2.mean()),
                                 "med": float(np.median(adv2)),
                                 "frac_pos": float(np.mean(adv2 > 0))})
            # oracle (hindsight best switch) per cost arm — upper bound only
            for arm, c in COST_ARMS.items():
                best = np.maximum.reduce(
                    [advantage(a, p, r, c) for a in ACTIONS])
                top5 = np.quantile(best, 0.95)
                rows_out.append({**base, "kind": f"oracle_h{h}",
                                 "cost_arm": arm,
                                 "mean": float(best.mean()),
                                 "med": float(np.median(best)),
                                 "frac_pos": float(np.mean(best > 0)),
                                 "top5_mean": float(best[best >= top5].mean())})
        # G0b fixed rule (H=60, zero-fit): a = -sign(RSI_20 - midline).
        # v5 cache stores RSI/100 (smoke-asserted), so design's raw-scale 50
        # midline is 0.5 here. Disclosed scale fix; rule intent unchanged.
        rsi = d.feats[ev, d.col["RSI_20"]].astype(np.float64)
        a_rule = np.where(rsi > RSI_MID, -1,
                          np.where(rsi < RSI_MID, 1, p)).astype(int)
        r = d.r[H_MAIN][ev]
        gross = advantage(a_rule, p, r, 0.0)
        mk2 = advantage(a_rule, p, r, COST_ARMS[GATE_ARM])
        nulls = []
        for o in off:
            r_n = np.roll(d.r[H_MAIN], int(o))[ev]
            ok = np.isfinite(r_n)
            nulls.append(float(np.mean(advantage(a_rule[ok], p[ok],
                                                 r_n[ok], 0.0))))
        rows_out.append({**base, "kind": "g0b_rule_h60",
                         "mean": float(gross.mean()),
                         "med": float(np.median(gross)),
                         "mean_maker2": float(mk2.mean()),
                         "null_p95": float(np.quantile(nulls, 0.95)),
                         "null_mean": float(np.mean(nulls))})

    df = pd.DataFrame(rows_out)
    path = os.path.join(OUT_DIR, "results_zerofit.tsv")
    df.to_csv(path, sep="\t", index=False)

    po = df[(df.scope == "pooled") & (df.kind == "oracle_h60")
            & (df.cost_arm == GATE_ARM)].iloc[0]
    pb = df[(df.scope == "pooled") & (df.kind == "g0b_rule_h60")].iloc[0]
    g0a = bool(po.frac_pos >= 0.05)
    g0b = bool(pb["mean"] > pb.null_p95)
    print(f"[G0a] oracle {GATE_ARM} frac_pos={po.frac_pos:.3f} "
          f"(need >=0.05) -> {'PASS' if g0a else 'FAIL'}")
    print(f"[G0b] rule gross mean={pb['mean']:.3f} bps vs null "
          f"p95={pb.null_p95:.3f} (null mean={pb.null_mean:.3f}) "
          f"-> {'PASS' if g0b else 'FAIL'}")
    verdict = "PASS" if (g0a and g0b) else "STOP"
    print(f"[G0] zero-fit verdict: {verdict}; wrote {path}")
    return verdict


# ------------------------------------------------------------------- probe
def seg_events_and_warm(d: Data, arms_cols, models, seg_lo, seg_hi,
                        warm_rows):
    """Score events of a segment plus warm-up scores from prior rows."""
    ev = d.events(seg_lo, seg_hi)
    x = arm_matrix(d, arms_cols, ev)
    p = d.pos_entering[ev]
    margins, sigma = score(models, x, p)
    a_star, m_best, lcb = decide(margins, sigma, p,
                                 COST_ARMS[GATE_ARM], Z_LCB)
    if len(warm_rows):
        xw = arm_matrix(d, arms_cols, warm_rows)
        pw = d.pos_entering[warm_rows]
        mw, sw = score(models, xw, pw)
        _, warm_scores, _ = decide(mw, sw, pw, COST_ARMS[GATE_ARM], Z_LCB)
    else:
        warm_scores = np.array([])
    return ev, p, a_star, m_best, lcb, warm_scores


def read_segment(d: Data, ev, p, a_star, m_best, lcb, warm, q, h=H_MAIN):
    sel = exec_capacity(m_best, lcb, q, warm)
    n = int(sel.sum())
    out = dict(q=q, n_events=len(ev), n_exec=n,
               coverage=float(n / max(len(ev), 1)))
    if n:
        out.update(event_stats(a_star[sel], p[sel], d.r[h][ev[sel]]))
        for v in ACTIONS:
            out[f"n_a_{v}"] = int(np.sum(a_star[sel] == v))
        ns = ~sel
        out["abstain_best_gross_mean"] = float(np.mean(advantage(
            a_star[ns], p[ns], d.r[h][ev[ns]], 0.0))) if ns.sum() else np.nan
    return sel, out


def run_probe():
    os.makedirs(OUT_DIR, exist_ok=True)
    d = Data()
    arms = build_arms(d)
    off = frozen_offsets(d.dev_end)
    res_rows, ev_rows = [], []

    for arm_name, cols in arms.items():
        for h in (H_MAIN, H_CONT):
            for k in g3.FOLDS:
                t0 = time.time()
                tr, te = fold_rows_pv(k)
                itr, ival = inner_rows_pv(k)

                # ---- inner fit + q selection (all choices inner-val only)
                rtr = d.train_rows(itr, h)
                x_in = arm_matrix(d, cols, rtr)
                models_in = fit_heads(x_in, d.pos_entering[rtr],
                                      d.r[h][rtr], ENS_SEEDS, g3.HGB_KW)
                warm_rows = d.events(int(itr[0]), int(itr[-1]))[-ROLL_W:]
                pack = seg_events_and_warm(d, cols, models_in,
                                           int(ival[0]), int(ival[-1]) + 1,
                                           warm_rows)
                best_q, best_mean = None, -np.inf
                for q in Q_GRID:
                    _, stats = read_segment(d, *pack, q, h)
                    stats.update(model="hgb", arm=arm_name, H=h, fold=k,
                                 scope="inner")
                    res_rows.append(stats)
                    m = stats.get(f"adv_{GATE_ARM}_mean", np.nan)
                    if stats["n_exec"] >= MIN_TRADES and np.isfinite(m) \
                            and m > best_mean:
                        best_q, best_mean = q, m
                q_sel = best_q if best_q is not None else Q_GRID[-1]
                q_fallback = best_q is None

                # ---- outer refit, DEV-heldout single read
                rot = d.train_rows(tr, h)
                x_ot = arm_matrix(d, cols, rot)
                models_ot = fit_heads(x_ot, d.pos_entering[rot],
                                      d.r[h][rot], ENS_SEEDS, g3.HGB_KW)
                warm_rows = d.events(int(tr[0]), int(tr[-1]))[-ROLL_W:]
                pack = seg_events_and_warm(d, cols, models_ot,
                                           int(te[0]), int(te[-1]) + 1,
                                           warm_rows)
                ev, p, a_star, m_best, lcb, warm = pack
                sel, stats = read_segment(d, *pack, q_sel, h)
                stats.update(model="hgb", arm=arm_name, H=h, fold=k,
                             scope="heldout", q_sel=q_sel,
                             q_fallback=q_fallback,
                             turnover=float(np.mean(a_star[sel] != p[sel]))
                             if sel.sum() else np.nan)

                # vol-matched null (gate arm, H=60 only)
                if h == H_MAIN and sel.sum():
                    vp95_mean, vp95_med = vol_null(
                        d, ev, sel, a_star[sel], seed=TRAJ_SEED + k)
                    stats["volnull_p95_mean"] = vp95_mean
                    stats["volnull_p95_med"] = vp95_med
                res_rows.append(stats)

                if sel.sum():
                    r_ev = d.r[h][ev[sel]]
                    for j in range(int(sel.sum())):
                        i = np.where(sel)[0][j]
                        rec = dict(model="hgb", arm=arm_name, H=h, fold=k,
                                   scope="heldout", row=int(ev[i]),
                                   epoch=float(d.epoch[ev[i]]),
                                   p=int(p[i]), a=int(a_star[i]),
                                   margin=float(m_best[i]),
                                   sigma=float(m_best[i] - lcb[i]),
                                   lcb=float(lcb[i]),
                                   r_bps=float(d.r[h][ev[i]] * 1e4))
                        for ca, c in COST_ARMS.items():
                            rec[f"adv_{ca}"] = float(advantage(
                                a_star[i], p[i], d.r[h][ev[i]], c))
                        ev_rows.append(rec)

                # ---- ridge baseline (report-only, single seed, z=0)
                models_r = fit_ridge(x_ot, d.pos_entering[rot], d.r[h][rot])
                pack_r = seg_events_and_warm(d, cols, models_r,
                                             int(te[0]), int(te[-1]) + 1,
                                             warm_rows)
                _, stats_r = read_segment(d, *pack_r, q_sel, h)
                stats_r.update(model="ridge", arm=arm_name, H=h, fold=k,
                               scope="heldout", q_sel=q_sel)
                res_rows.append(stats_r)

                # ---- shift null (D / DS, H=60 gate target only)
                if arm_name in ("D", "DS") and h == H_MAIN:
                    null_means = []
                    idx = [d.col[c] for c in cols]
                    for o in off:
                        blk = np.roll(d.feats[:, idx], int(o), axis=0)
                        xo = np.column_stack([blk[rot],
                                              d.inv_features(rot)])
                        mo = fit_heads(xo, d.pos_entering[rot],
                                       d.r[h][rot], (42,), g3.FAST_KW)
                        evn = d.events(int(te[0]), int(te[-1]) + 1)
                        xn = np.column_stack([blk[evn],
                                              d.inv_features(evn)])
                        pn = d.pos_entering[evn]
                        mg, sg = score(mo, xn, pn)
                        an, mb, lc = decide(mg, sg, pn,
                                            COST_ARMS[GATE_ARM], 0.0)
                        wrows = d.events(int(tr[0]), int(tr[-1]))[-ROLL_W:]
                        xw = np.column_stack([blk[wrows],
                                              d.inv_features(wrows)])
                        mw, sw2 = score(mo, xw, d.pos_entering[wrows])
                        _, wsc, _ = decide(mw, sw2, d.pos_entering[wrows],
                                           COST_ARMS[GATE_ARM], 0.0)
                        seln = exec_capacity(mb, lc, q_sel, wsc)
                        if seln.sum():
                            adv = advantage(an[seln], pn[seln],
                                            d.r[h][evn[seln]],
                                            COST_ARMS[GATE_ARM])
                            null_means.append(float(adv.mean()))
                    res_rows.append(dict(
                        model="hgb", arm=arm_name, H=h, fold=k,
                        scope="shiftnull", q_sel=q_sel,
                        n_null=len(null_means),
                        null_p95_mean=float(np.quantile(null_means, 0.95))
                        if null_means else np.nan,
                        null_mean=float(np.mean(null_means))
                        if null_means else np.nan))
                print(f"[probe] arm={arm_name} H={h} fold={k} q={q_sel}"
                      f"{' (fallback)' if q_fallback else ''} "
                      f"n_exec={stats['n_exec']} "
                      f"{GATE_ARM}_mean={stats.get(f'adv_{GATE_ARM}_mean')} "
                      f"({time.time()-t0:.0f}s)", flush=True)

    res = pd.DataFrame(res_rows)
    res.to_csv(os.path.join(OUT_DIR, "results_actionadv.tsv"),
               sep="\t", index=False)
    pd.DataFrame(ev_rows).to_csv(
        os.path.join(OUT_DIR, "results_events.tsv"), sep="\t", index=False)
    print(f"[probe] wrote {len(res)} result rows, {len(ev_rows)} events")

    # pooled summary for gates (H=60, heldout, hgb)
    evd = pd.DataFrame(ev_rows)
    if len(evd):
        for arm_name in arms:
            e = evd[(evd.arm == arm_name) & (evd.H == H_MAIN)]
            if len(e):
                print(f"[pooled] {arm_name}: n={len(e)} "
                      f"{GATE_ARM} mean={e[f'adv_{GATE_ARM}'].mean():.3f} "
                      f"med={e[f'adv_{GATE_ARM}'].median():.3f} "
                      f"q1={e[f'adv_{GATE_ARM}'].quantile(.25):.3f}")


# -------------------------------------------------------------------- main
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--audit", action="store_true")
    ap.add_argument("--probe", action="store_true")
    args = ap.parse_args()
    os.makedirs(OUT_DIR, exist_ok=True)
    if args.smoke:
        run_smoke()
    if args.audit:
        run_audit()
    if args.probe:
        run_probe()
    if not (args.smoke or args.audit or args.probe):
        print(__doc__)
