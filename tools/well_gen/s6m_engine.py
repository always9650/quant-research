"""s6_maker1 — 1-min execution engine for 15-min rule positions (spec: autoresearch/s6_maker1/design.md).
  * 15-min bars from the 1-min path (calendar floor); rule positions via s6_ta_scanner.card_scan (S6 RULES, verbatim)
  * leg events: position changes at 15-min bar close k -> desired position from 1-min index e0 = close_idx[k] + 1
  * models: T (taker at close of e0, 7 bps); M-fb(tau) limit at c0 filled at first minute in (e0, e0+tau] with low < c0 (buy) / high > c0 (sell),
            else taker at close of e0+tau; M-cx(tau) same but unfilled ENTRIES (|p_new| > |p_old| or sign flip) are cancelled -> for flips the
            exit half still executes (position goes to 0 with fallback), the new-direction half is dropped
  * equity: per-minute increments with fill-price corrections (design.md 會計)
Zero RL / training / frozen read."""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.mcts_oracle.s6_ta_scanner import card_scan, wilder_atr, RULES          # noqa: E402
from tools.well_gen.wf1_run import sharpe                                          # noqa: E402,F401

OUTD = ROOT / "autoresearch" / "s6_maker1"; REP = OUTD / "reports"
CACHE = ROOT / "Datas" / "wsat1_cache"
DEV_END = pd.Timestamp("2024-12-11"); MAIN_START = pd.Timestamp("2020-01-01")
MAKER, TAKER = 2.0 / 1e4, 7.0 / 1e4
PARAMS = {"trend_atr": 1.0, "sr_band": 0.25, "donch_scale": 1.0, "kz": 3.0, "dtb_tol": 0.25}
TF = 15


def load_1min(sym: str) -> dict:
    CACHE.mkdir(parents=True, exist_ok=True)
    f = CACHE / f"{sym}_1min.npz"
    if f.exists():
        z = np.load(f); return {k: z[k] for k in ("m", "o", "h", "l", "c")}
    arr = np.load(ROOT / "Datas" / f"{sym}_1min_raw.npy", allow_pickle=True)
    m = (pd.DatetimeIndex(arr[:, 0]).asi8 // 60_000_000_000).astype(np.int64)
    o, h, l, c = (arr[:, i].astype(np.float64) for i in (1, 2, 3, 4))
    order = np.argsort(m, kind="stable"); m, o, h, l, c = m[order], o[order], h[order], l[order], c[order]
    keep = np.concatenate([[True], np.diff(m) > 0])
    d = dict(m=m[keep], o=o[keep], h=h[keep], l=l[keep], c=c[keep]); np.savez(f, **d); return d


def tf_bars(p: dict):
    """15-min bars: open-time key, OHLC, and close_idx (1-min index of the bar's last minute)."""
    key = (p["m"] // TF) * TF
    bo, starts = np.unique(key, return_index=True)
    ends = np.concatenate([starts[1:], [len(key)]]) - 1
    return dict(bo=bo, o=p["o"][starts], h=np.maximum.reduceat(p["h"], starts), l=np.minimum.reduceat(p["l"], starts), c=p["c"][ends], close_idx=ends)


def rule_pos(bars: dict, card: str, variant: str) -> np.ndarray:
    atr = wilder_atr(bars["h"], bars["l"], bars["c"])
    pos, _ = card_scan(card, variant, bars["o"], bars["h"], bars["l"], bars["c"], atr, PARAMS)
    return np.asarray(pos, float)


def simulate(p: dict, bars: dict, pos_tf: np.ndarray, model: str, tau: int = 15):
    """Returns (daily net pd.Series, stats dict). model in {'T', 'Mfb', 'Mcx'}."""
    m, h, l, c = p["m"], p["h"], p["l"], p["c"]; n = len(c)
    ch = np.where(np.diff(np.concatenate([[0.0], pos_tf])) != 0)[0]        # 15-min bars where the position changes
    e0s = bars["close_idx"][ch] + 1; targets = pos_tf[ch]; c0s = bars["c"][ch]
    fills = []                                                            # (minute, p_new, price, cost, filled_passively, adverse_bps)
    cur = 0.0
    for e0, tgt, c0 in zip(e0s, targets, c0s):
        if e0 >= n:
            break
        if model == "T":
            fills.append((e0, tgt, c0 if False else c[e0], TAKER, False, 0.0)); cur = tgt; continue
        legs = []
        is_flip = cur != 0 and tgt != 0 and np.sign(cur) != np.sign(tgt)
        if is_flip:
            legs = [(0.0, "exit"), (tgt, "entry")]
        elif abs(tgt) > abs(cur):
            legs = [(tgt, "entry")]
        else:
            legs = [(tgt, "exit")]
        t_start = e0
        for p_new, kind in legs:
            side = np.sign(p_new - cur)                                    # +1 buy, -1 sell
            lo_i, hi_i = t_start + 1, min(n - 1, t_start + tau)
            filled = None
            if hi_i >= lo_i:
                seg_l = l[lo_i:hi_i + 1]; seg_h = h[lo_i:hi_i + 1]
                hit = np.where(seg_l < c0)[0] if side > 0 else np.where(seg_h > c0)[0]
                if len(hit):
                    filled = lo_i + int(hit[0])
            if filled is not None:
                f_min, price, cost, passive = filled, c0, MAKER, True
            else:
                if model == "Mcx" and kind == "entry":
                    continue                                              # cancelled entry
                f_min, price, cost, passive = hi_i, c[hi_i], TAKER, False
            adverse = float(side * (c[f_min] / price - 1.0) * 1e4)        # >0: price moved in favour after fill (we bought lower) ; <0: adverse
            fills.append((f_min, p_new, price, cost, passive, adverse)); cur = p_new; t_start = f_min
    # ── equity ──
    pos = np.zeros(n); inc = np.zeros(n)
    prev_i = 0; cur = 0.0
    for (f_min, p_new, price, cost, passive, adv) in fills:
        pos[prev_i:f_min] = cur
        prev_i = f_min
        # fill minute correction
        inc[f_min] += cur * (price / c[f_min - 1] - 1.0) + p_new * (c[f_min] / price - 1.0) - abs(p_new - cur) * cost
        cur = p_new
    pos[prev_i:] = cur
    r = np.concatenate([[0.0], c[1:] / c[:-1] - 1.0])
    fill_min = np.zeros(n, bool); fill_min[[f[0] for f in fills]] = True
    inc += np.where(fill_min, 0.0, np.concatenate([[0.0], pos[:-1]]) * r)
    day = pd.to_datetime(m * 60, unit="s").floor("D")
    daily = pd.Series(inc, index=day).groupby(level=0).sum()
    n_legs = len(fills); passive = sum(1 for f in fills if f[4]); adv = np.array([f[5] for f in fills if f[4]])
    stats = dict(n_legs=n_legs, fill_rate=(passive / n_legs if n_legs else np.nan), adverse_bps=(float(adv.mean()) if len(adv) else np.nan),
                 eff_cost_bps=float(np.mean([f[3] for f in fills]) * 1e4) if n_legs else np.nan)
    return daily, stats
