"""well_swing1 — shared layer for the swing-object well (spec: autoresearch/well_swing1/design.md, frozen 3168ebb).

Zero RL, zero training-pipeline coupling, zero frozen read: every bar used here has dec_time + horizon <= DEV_END
(4h bars with open < 2024-12-11 only; labels whose window does not fit are NaN / censored).
  * data      : Datas/universal/{SYM}_{4hour,1hour,1day}.npy  (Date = bar OPEN epoch s, OHLCV); 1W = causal W-MON resample of 1D
  * clock     : decision time = 4h bar close (open + 4h); decision price C = that bar's Close
  * labels    : symmetric bracket in cost units c = 14 bps round-trip.  D_t = direction of the first touch of C(1 ± c) within t;
                S_t = largest n (levels 1,2,3,5,8) reached at C(1 + D n c) before the reverse stop C(1 − D c); same-bar double touch
                resolves in the UNFAVOURABLE order (stop first).  Judged on 4h High / Low, bars i+1 .. i+t.
  * economics : bracket(t, n) P&L in c units = D·(P_exit / C − 1)/c − 2·cost_leg/c_rt ; win = n − 2, stop = −3 at 7 bps/leg
  * blocks    : P = causal running zigzag leg state (theta ∈ {2,3,5}c, 6 cols each) ; S = 8 direction-state cols (wg2 sig168 / agree720 / breadth ...)
  * pyramid   : 1h(24) / 4h(42) / 1D(30) / 1W(26) layers, PIT (close <= dec_time), 12 cols per layer + 3 variance ratios
  * folds     : valid starts 2021-01-01 / 2022-04-26 / 2023-08-19 (wg8 cuts), purge 14 d + embargo 1 d
Flag-gated, standalone; nothing in the training pipeline imports this file.
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tools" / "well_gen"))
from tools.well_gen.wg6_run import U9                                     # noqa: E402
from tools.well_gen.wf1_run import MAKER, TAKER, sharpe, L168, L720       # noqa: E402,F401

OUTD = ROOT / "autoresearch" / "well_swing1"; REP = OUTD / "reports"
DEV_END = pd.Timestamp("2024-12-11")
STAT_START = pd.Timestamp("2020-01-01")
C_RT = 14.0 / 1e4                       # cost unit: 14 bps round trip (7 bps/leg taker)
C_HALF = C_RT / 2.0
LEVELS = [1, 2, 3, 5, 8]
HORIZONS_H = [4, 24, 72, 168, 336]
T_BARS = {4: 1, 24: 6, 72: 18, 168: 42, 336: 84}
TMAX = 84
THETAS = [2, 3, 5]
FOLD_CUTS = [pd.Timestamp("2021-01-01"), pd.Timestamp("2022-04-26"), pd.Timestamp("2023-08-19")]
PURGE = pd.Timedelta(days=14) + pd.Timedelta(days=1)
LAYERS = {"1h": 24, "4h": 42, "1D": 30, "1W": 26}
PAIRED = {4: ["1h", "4h"], 24: ["4h"], 72: ["4h", "1D"], 168: ["1D"], 336: ["1D", "1W"]}
N_NOISE = 6
# per-symbol effective taker cost per leg (bps): BTC / ETH = 7 (fee); others = 7 + ws1 P1 slip_1M_bps (upper bound, see P0 §5)
WS1_SLIP = {"ADAUSDT": 23.0562, "AVAXUSDT": 31.8228, "BNBUSDT": 10.2564, "BTCUSDT": 0.4687, "DOGEUSDT": 13.0029,
            "ETHUSDT": 1.0275, "SOLUSDT": 8.6967, "TRXUSDT": 34.1999, "XRPUSDT": 10.6191}
COST_LEG = {s: (7.0 if s in ("BTCUSDT", "ETHUSDT") else 7.0 + WS1_SLIP[s]) / 1e4 for s in U9}


# ─────────────────────────── data ───────────────────────────
def load_bars(sym: str, tf: str) -> pd.DataFrame:
    """tf in {'4h','1h','1D','1W'}; index = bar open time (naive UTC); columns o,h,l,c,v,close_time. Cut at DEV_END (open < DEV_END)."""
    if tf == "1W":
        d1 = load_bars(sym, "1D")
        w = d1.resample("W-MON", label="left", closed="left").agg({"o": "first", "h": "max", "l": "min", "c": "last", "v": "sum"}).dropna()
        w["close_time"] = w.index + pd.Timedelta(days=7)
        return w[w.close_time <= DEV_END]                     # only fully-formed weeks
    fn = {"4h": "4hour", "1h": "1hour", "1D": "1day"}[tf]
    a = np.load(ROOT / "Datas" / "universal" / f"{sym}_{fn}.npy")
    idx = pd.to_datetime(a[:, 0], unit="s")
    d = pd.DataFrame({"o": a[:, 1], "h": a[:, 2], "l": a[:, 3], "c": a[:, 4], "v": a[:, 5]}, index=idx).sort_index()
    d = d[~d.index.duplicated(keep="last")]
    d["close_time"] = d.index + pd.Timedelta({"4h": "4h", "1h": "1h", "1D": "1D"}[tf])
    return d[d.index < DEV_END]


# ─────────────────────────── bracket labels (vectorised state machine) ───────────────────────────
def bracket_scan(O, H, L, C, tmax=TMAX, c=C_RT, levels=LEVELS, side=None):
    """For every bar i (decision at its close, price C[i]) scan bars i+1..i+tmax.
    Returns dict of int arrays (0 = never within tmax): entry_k, D (±1 / 0), stop_k, first_k[n] per level, entry_px.
    side (optional, ±1 / 0 per bar): one-directional control — only the entry stop on that side is armed (0 = both sides)."""
    n = len(C); K = np.arange(n)
    side = np.zeros(n, int) if side is None else np.asarray(side, int)
    entry_k = np.zeros(n, int); D = np.zeros(n, int); stop_k = np.zeros(n, int); entry_px = np.full(n, np.nan)
    first_k = {lv: np.zeros(n, int) for lv in levels}
    up1, dn1 = C * (1 + c), C * (1 - c)
    alive = np.ones(n, bool)                                    # bracket not yet stopped
    for k in range(1, tmax + 1):
        j = K + k; ok = j < n
        Hj = np.where(ok, H[np.minimum(j, n - 1)], -np.inf); Lj = np.where(ok, L[np.minimum(j, n - 1)], np.inf)
        Oj = np.where(ok, O[np.minimum(j, n - 1)], np.nan); Cj = np.where(ok, C[np.minimum(j, n - 1)], np.nan)
        # ── entry ──
        noent = entry_k == 0
        tu, td = noent & ok & (Hj >= up1) & (side != -1), noent & ok & (Lj <= dn1) & (side != 1)
        both = tu & td
        d_new = np.where(both, np.where(Cj >= C, 1, -1), np.where(tu, 1, -1))
        ent = tu | td
        D[ent] = d_new[ent]; entry_k[ent] = k
        lvl = np.where(D == 1, up1, dn1)
        entry_px[ent] = np.where(D[ent] == 1, np.maximum(lvl[ent], Oj[ent]), np.minimum(lvl[ent], Oj[ent]))   # gap-through fills at open
        first_k[1][ent] = k
        # ── stop / targets for entered & alive brackets (incl. the entry bar itself; unfavourable order = stop first) ──
        act = (entry_k > 0) & alive & ok
        stop_lvl = np.where(D == 1, dn1, up1)
        hit_stop = act & np.where(D == 1, Lj <= stop_lvl, Hj >= stop_lvl)
        stop_k[hit_stop] = k; alive[hit_stop] = False
        act2 = act & ~hit_stop
        for lv in levels[1:]:
            tgt = C * (1 + D * lv * c)
            reach = act2 & (first_k[lv] == 0) & np.where(D == 1, Hj >= tgt, Lj <= tgt)
            first_k[lv][reach] = k
        # brackets that have not been entered and whose window is exhausted simply stay 0
    return dict(entry_k=entry_k, D=D, stop_k=stop_k, first_k=first_k, entry_px=entry_px)


def labels_from_scan(sc, t_bars):
    """S_t (max level reached before stop within t; 0 = not triggered), D_t (0 if no entry within t)."""
    S = np.zeros(len(sc["D"]), int)
    for lv in LEVELS:
        fk = sc["first_k"][lv]; S = np.where((fk > 0) & (fk <= t_bars), lv, S)
    Dt = np.where((sc["entry_k"] > 0) & (sc["entry_k"] <= t_bars), sc["D"], 0)
    return S, Dt


def bracket_pnl(sc, C, t_bars, n, cost_leg, c=C_RT):
    """Per-bar bracket(t, n) outcome in c units. Returns (pnl_c, traded, exit_k, exit_px, kind) with kind 0 none / 1 target / 2 stop / 3 expiry.
    Windows that do not fit before the data end are marked untradeable (traded=False, pnl NaN)."""
    N = len(C); K = np.arange(N)
    ek, D, sk = sc["entry_k"], sc["D"], sc["stop_k"]; fk = sc["first_k"][n]
    fits = (K + t_bars) < N
    entered = (ek > 0) & (ek <= t_bars) & fits
    tgt_hit = entered & (fk > 0) & (fk <= t_bars)
    stopped = entered & ~tgt_hit & (sk > 0) & (sk <= t_bars)
    expired = entered & ~tgt_hit & ~stopped
    exit_k = np.where(tgt_hit, fk, np.where(stopped, sk, np.where(expired, t_bars, 0)))
    tgt_px = C * (1 + D * n * c); stop_px = C * (1 - D * c)
    exp_px = C[np.minimum(K + t_bars, N - 1)]
    exit_px = np.where(tgt_hit, tgt_px, np.where(stopped, stop_px, np.where(expired, exp_px, np.nan)))
    gross = D * (exit_px / sc["entry_px"] - 1.0)
    pnl = np.where(entered, gross / c - 2.0 * cost_leg / c, np.nan)
    kind = np.where(tgt_hit, 1, np.where(stopped, 2, np.where(expired, 3, 0)))
    return pnl, entered, exit_k, exit_px, kind


def per_bar_pnl(sc, C, t_bars, n, cost_leg, select, c=C_RT):
    """Mark-to-market per-bar P&L (return units, unit notional per bracket) of the brackets placed on the selected decision bars.
    Bar k accrues: entry bar D(C_k/entry − 1) − cost; middle bars D(C_k/C_{k−1} − 1); exit bar D(exit/C_{k−1} − 1) − cost.
    Also returns the net-position count per bar (sum of D over active brackets)."""
    N = len(C); pnl, entered, exit_k, exit_px, kind = bracket_pnl(sc, C, t_bars, n, cost_leg, c)
    sel = np.where(select & entered)[0]
    out = np.zeros(N); pos = np.zeros(N + 1)
    if len(sel) == 0:
        return out, pos[:N]
    D = sc["D"][sel].astype(float); e = sel + sc["entry_k"][sel]; x = sel + exit_k[sel]
    r = np.concatenate([[0.0], C[1:] / C[:-1] - 1.0])
    same = e == x
    # entry bar (not exit): D(C_e/entry − 1) − cost ; exit bar: D(exit/C_{x−1} − 1) − cost ; same bar: D(exit/entry − 1) − 2 cost
    np.add.at(out, e[~same], D[~same] * (C[e[~same]] / sc["entry_px"][sel][~same] - 1.0) - cost_leg)
    np.add.at(out, x[~same], D[~same] * (exit_px[sel][~same] / C[x[~same] - 1] - 1.0) - cost_leg)
    np.add.at(out, e[same], D[same] * (exit_px[sel][same] / sc["entry_px"][sel][same] - 1.0) - 2 * cost_leg)
    # middle bars e+1 .. x−1 : position D
    dpos = np.zeros(N + 1)
    m = x - e >= 2
    np.add.at(dpos, e[m] + 1, D[m]); np.add.at(dpos, x[m], -D[m])
    pos = np.cumsum(dpos)[:N]
    out += pos * r
    return out, pos


# ─────────────────────────── causal zigzag leg state (block P) + confirmed legs (P0 survival) ───────────────────────────
def zigzag_state(C, theta_c, c=C_RT):
    """Running (unconfirmed) leg state per bar, causal. thr = theta_c * c in log price.
    Returns dict: leg_dir, leg_age, leg_amp (c units, pivot -> running extreme), leg_retrace (c, extreme -> close), leg_speed,
    bars_since_ext, pivot_idx (start pivot of the running leg), ext_idx; and the confirmed pivot list [(idx, price, sign)]."""
    n = len(C); lc = np.log(C); thr = theta_c * c
    leg_dir = np.zeros(n, int); leg_age = np.zeros(n, int); leg_amp = np.zeros(n); leg_ret = np.zeros(n)
    since_ext = np.zeros(n, int); piv_idx = np.zeros(n, int); ext_idx_a = np.zeros(n, int)
    pivots = []
    dirn = 0; hi, hi_i, lo, lo_i = -np.inf, 0, np.inf, 0
    piv_i, piv_p = 0, lc[0]
    for k in range(n):
        x = lc[k]
        if x > hi: hi, hi_i = x, k
        if x < lo: lo, lo_i = x, k
        if dirn >= 0 and hi - x >= thr:          # top confirmed -> down leg starts at hi_i
            pivots.append((hi_i, hi, 1)); dirn = -1; piv_i, piv_p = hi_i, hi; lo, lo_i = x, k
        elif dirn <= 0 and x - lo >= thr:        # bottom confirmed -> up leg starts at lo_i
            pivots.append((lo_i, lo, -1)); dirn = 1; piv_i, piv_p = lo_i, lo; hi, hi_i = x, k
        if dirn == 0:
            continue
        ext, ext_i = (hi, hi_i) if dirn == 1 else (lo, lo_i)
        leg_dir[k] = dirn; leg_age[k] = k - piv_i; piv_idx[k] = piv_i; ext_idx_a[k] = ext_i
        leg_amp[k] = dirn * (ext - piv_p) / c; leg_ret[k] = dirn * (ext - x) / c; since_ext[k] = k - ext_i
    speed = np.where(leg_age > 0, leg_amp / np.maximum(leg_age, 1), 0.0)
    return dict(leg_dir=leg_dir, leg_age=leg_age, leg_amp=leg_amp, leg_retrace=leg_ret, leg_speed=speed,
                bars_since_ext=since_ext, pivot_idx=piv_idx, ext_idx=ext_idx_a), pivots


def confirmed_legs(pivots, lc_last_idx, c=C_RT):
    """Legs between consecutive confirmed pivots: (start_idx, end_idx, amp_c, dur_bars, dir, censored=False).
    The running leg after the last pivot is right-censored (end = last index, amp = so far). Prices are log."""
    legs = []
    for (i0, p0, s0), (i1, p1, s1) in zip(pivots[:-1], pivots[1:]):
        d = -s0                                   # after a top (+1) comes a down leg (−1)
        legs.append((i0, i1, d * (p1 - p0) / c, i1 - i0, d, False))
    return legs


# ─────────────────────────── surrogate paths (block bootstrap of 4h log returns) ───────────────────────────
def block_bootstrap_path(lc, rng, block=42):
    """Surrogate log-price path with the same length, start value and marginal-ish return distribution; 7-day (42-bar) blocks."""
    r = np.diff(lc); n = len(r)
    nb = int(np.ceil(n / block)); starts = rng.integers(0, max(n - block, 1), size=nb)
    rr = np.concatenate([r[s:s + block] for s in starts])[:n]
    return np.concatenate([[lc[0]], lc[0] + np.cumsum(rr)])


# ─────────────────────────── pyramid observation ───────────────────────────
def _layer_feats(bars: pd.DataFrame, dec_times: pd.DatetimeIndex, W: int, prefix: str, c=C_RT):
    """12 PIT features from the last W bars whose close_time <= dec_time. NaN rows where fewer than W bars are available."""
    ct = bars.close_time.to_numpy(); o, h, l, cl = (bars[k].to_numpy(float) for k in ("o", "h", "l", "c"))
    last = np.searchsorted(ct, dec_times.to_numpy(), side="right") - 1
    ok = last >= W - 1
    idx = last[:, None] - np.arange(W)[None, :][:, ::-1]            # (n, W) ascending
    idx = np.clip(idx, 0, len(cl) - 1)
    Cw, Hw, Lw = cl[idx], h[idx], l[idx]
    lr = np.diff(np.log(Cw), axis=1)                                  # W−1 returns
    X = {}
    for j in range(1, 7):
        X[f"{prefix}_r{j}"] = lr[:, -j]
    X[f"{prefix}_cum"] = np.log(Cw[:, -1] / Cw[:, 0])
    X[f"{prefix}_rv"] = np.sqrt((lr ** 2).mean(1))
    X[f"{prefix}_range"] = ((Hw - Lw) / Cw).mean(1)
    hi, lo = Hw.max(1), Lw.min(1)
    X[f"{prefix}_pos"] = (Cw[:, -1] - lo) / np.where(hi > lo, hi - lo, np.nan)
    X[f"{prefix}_exc_up"] = (hi / Cw[:, -1] - 1.0) / c
    X[f"{prefix}_exc_dn"] = (1.0 - lo / Cw[:, -1]) / c
    df = pd.DataFrame(X, index=dec_times)
    df[~ok] = np.nan
    return df


def pyramid(sym: str, dec_times: pd.DatetimeIndex) -> pd.DataFrame:
    parts = []
    for tf, W in LAYERS.items():
        parts.append(_layer_feats(load_bars(sym, tf), dec_times, W, tf))
    X = pd.concat(parts, axis=1)
    X["vr_1h_1D"] = np.log(X["1h_rv"] ** 2 * 24 / (X["1D_rv"] ** 2))
    X["vr_4h_1D"] = np.log(X["4h_rv"] ** 2 * 6 / (X["1D_rv"] ** 2))
    X["vr_1D_1W"] = np.log(X["1D_rv"] ** 2 * 7 / (X["1W_rv"] ** 2))
    return X


def layer_cols(cols, tfs):
    return [c for c in cols if any(c.startswith(tf + "_") for tf in tfs)]


def paired_cols(cols, t_h):
    """[2t, 8t] window mask: keep the layers listed in PAIRED[t] plus the variance ratios that only use those layers."""
    tfs = PAIRED[t_h]; keep = layer_cols(cols, tfs)
    vr = {"vr_1h_1D": {"1h", "1D"}, "vr_4h_1D": {"4h", "1D"}, "vr_1D_1W": {"1D", "1W"}}
    keep += [k for k, s in vr.items() if s <= set(tfs)]
    return keep


# ─────────────────────────── block S ───────────────────────────
def block_S(C_by_sym: dict, sym: str, dec_index: pd.DatetimeIndex, states: dict) -> pd.DataFrame:
    """8 cols: sig168, agree720, breadth, leg_dir_theta{2,3,5}, ms_pos, ms_neg (count of positive / negative signs over 6/18/42/84/180 bars)."""
    s = C_by_sym[sym]; lc = np.log(s.to_numpy()); n = len(lc)
    def lag_sign(Lb):
        out = np.zeros(n); out[Lb:] = np.sign(lc[Lb:] - lc[:-Lb]); return out
    sig1, sig7 = lag_sign(L168), lag_sign(L720)
    ms = np.stack([lag_sign(Lb) for Lb in (6, 18, 42, 84, 180)], 1)
    df = pd.DataFrame({"S_sig168": sig1, "S_agree720": (sig1 == sig7).astype(float) * (sig1 != 0),
                       "S_ms_pos": (ms > 0).sum(1), "S_ms_neg": (ms < 0).sum(1)}, index=s.index)
    for th in THETAS:
        df[f"S_legdir_{th}"] = states[th]["leg_dir"]
    # breadth: share of the other U9 symbols whose sig168 at the same bar equals this symbol's sig168
    def _sig(v):
        a = np.log(v.to_numpy(float)); out = np.zeros(len(a))
        if len(a) > L168: out[L168:] = np.sign(a[L168:] - a[:-L168])
        return pd.Series(out, index=v.index)
    panel = pd.DataFrame({k: _sig(v) for k, v in C_by_sym.items()}).sort_index().ffill()
    al = panel.reindex(s.index).ffill()
    others = al.drop(columns=[sym])
    same = (others.to_numpy() == sig1[:, None]) & np.isfinite(others.to_numpy()) & (others.to_numpy() != 0)
    cnt = (np.isfinite(others.to_numpy()) & (others.to_numpy() != 0)).sum(1)
    df["S_breadth"] = np.where(cnt > 0, same.sum(1) / np.maximum(cnt, 1), np.nan)
    df.loc[df.S_sig168 == 0, "S_breadth"] = np.nan
    df.index = s.index + pd.Timedelta(hours=4)
    return df.reindex(dec_index)


def block_P(states: dict, index4h: pd.DatetimeIndex, dec_index: pd.DatetimeIndex) -> pd.DataFrame:
    cols = {}
    for th in THETAS:
        st = states[th]
        for k in ("leg_dir", "leg_age", "leg_amp", "leg_retrace", "leg_speed", "bars_since_ext"):
            cols[f"P_{k}_{th}"] = st[k]
    df = pd.DataFrame(cols, index=index4h + pd.Timedelta(hours=4))
    return df.reindex(dec_index)


# ─────────────────────────── folds ───────────────────────────
def fold_masks(dec_time: pd.Series):
    """→ list of (train_mask, valid_mask, cut, end). train: dec_time <= cut − 15 d; valid: cut <= dec_time < end."""
    out = []
    for k, cut in enumerate(FOLD_CUTS):
        end = FOLD_CUTS[k + 1] if k + 1 < len(FOLD_CUTS) else DEV_END
        tr = (dec_time <= cut - PURGE).to_numpy(); va = ((dec_time >= cut) & (dec_time < end)).to_numpy()
        out.append((tr, va, cut, end))
    return out


def uniqueness_weights(sym_arr, resolve_k, t_bars):
    """López-de-Prado uniqueness: label i is active on bars i+1..i+resolve_k[i]; weight = mean over its span of 1/concurrency (per symbol)."""
    w = np.ones(len(sym_arr))
    for s in np.unique(sym_arr):
        ix = np.where(sym_arr == s)[0]; n = len(ix); rk = np.clip(resolve_k[ix], 1, t_bars)
        d = np.zeros(n + t_bars + 2); np.add.at(d, np.arange(n) + 1, 1); np.add.at(d, np.arange(n) + 1 + rk, -1)
        conc = np.cumsum(d)[:n + t_bars + 1]; inv = 1.0 / np.maximum(conc, 1); cinv = np.concatenate([[0.0], np.cumsum(inv)])
        a = np.arange(n) + 1; b = a + rk
        w[ix] = (cinv[np.minimum(b, len(cinv) - 1)] - cinv[a]) / rk
    return w


def md(df: pd.DataFrame, index: bool = False, nd: int = 3) -> str:
    d = df.reset_index() if index else df
    cols = [str(c) for c in d.columns]
    def fmt(x):
        if isinstance(x, (float, np.floating)):
            return "nan" if not np.isfinite(x) else f"{x:.{nd}f}"
        return str(x)
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in d.iterrows():
        out.append("| " + " | ".join(fmt(x) for x in r.tolist()) + " |")
    return "\n".join(out)


# ─────────────────────────── assembled per-symbol table (cached) ───────────────────────────
def build_symbol(sym: str, with_blocks=True):
    """→ dict(bars4h, scan, states, X (pyramid + blocks), dec DataFrame with labels / D for each t)."""
    b = load_bars(sym, "4h"); O, H, L, C = (b[k].to_numpy(float) for k in ("o", "h", "l", "c"))
    sc = bracket_scan(O, H, L, C)
    states = {th: zigzag_state(C, th)[0] for th in THETAS}
    dec_time = b.close_time
    lab = pd.DataFrame({"sym": sym, "ts": b.index, "dec_time": dec_time.to_numpy(), "C": C}, index=dec_time)
    N = len(C)
    for t_h, tb in T_BARS.items():
        S, Dt = labels_from_scan(sc, tb); fits = (np.arange(N) + tb) < N
        lab[f"S_{t_h}"] = np.where(fits, S, -1); lab[f"D_{t_h}"] = np.where(fits, Dt, 0)
        stop_or_t = np.where((sc["stop_k"] > 0) & (sc["stop_k"] <= tb), sc["stop_k"], tb)
        lab[f"resolve_{t_h}"] = stop_or_t
    # trailing RV_168h (42 bars) for vol-matched surrogate null
    lr = np.diff(np.log(C), prepend=np.nan); lab["rv168"] = pd.Series(lr).rolling(42).std().to_numpy()
    lab["year"] = lab.dec_time.dt.year
    return dict(bars=b, scan=sc, states=states, lab=lab)
