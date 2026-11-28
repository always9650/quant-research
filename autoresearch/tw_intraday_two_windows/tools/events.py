"""Per-year event extraction for TWI-REG-001 (design.md §3-§5, §4b).

Bins: `Datas/tw_5min_bins_{YYYY}.pkl`, bin k = wall clock (09:00+5k, 09:05+5k], raw track.
A signal completed at the close of bin k is filled at the VWAP of bin k+1 (or later bins for c>0).
Every function here is per (symbol, day) row and uses only bins up to the decision bin.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

N_BINS = 53
LAST_EXIT = 49                 # (13:05, 13:10]  -> R4 13:10 flat
BOX_END = 6                    # bins 0..5 = 09:00-09:30 (R0)
ROLL_WIDTH_MAX = 0.02
SL_PCT = 0.015
NULL_DRAWS = 20
WINDOWS = {"open": (3, 6), "early": (7, 11), "am": (12, 29), "lunch": (30, 41), "pre": (42, 47)}
TAUS = {"1030": 17, "1145": 32, "1245": 44}
R3_HOLD = 4

warnings.filterwarnings("ignore", category=RuntimeWarning)


def load_year(path: str) -> dict:
    d = pd.read_pickle(path)
    b = {k: np.asarray(v, dtype=np.float64) for k, v in d["bins"].items()}
    v = b["v"]
    c_ff = pd.DataFrame(b["c"]).ffill(axis=1).to_numpy()
    vw = np.where(v > 0, b["cv"] / np.where(v > 0, v, 1.0), np.nan)
    px = np.where(v > 0, vw, c_ff)
    idx = d["index"]
    return {"date": pd.to_datetime(idx.get_level_values(0)), "sym": idx.get_level_values(1).astype(str),
            "h": b["h"], "l": b["l"], "c": c_ff, "v": v, "amt": np.nan_to_num(b["amt"]), "vw": vw, "px": px}


def daily_stats(B: dict) -> pd.DataFrame:
    return pd.DataFrame({"date": B["date"], "sym": B["sym"], "dayH": np.nanmax(B["h"], 1), "dayL": np.nanmin(B["l"], 1),
                         "last": B["c"][:, -1], "amt_day": B["amt"].sum(1), "c5": B["c"][:, 5],
                         "c41": B["c"][:, 41], "amt41": B["amt"][:, :42].sum(1)})


def subset(B: dict, rows: np.ndarray) -> dict:
    return {k: (v[rows] if isinstance(v, np.ndarray) else v[rows]) for k, v in B.items()}


def zones(B: dict, kind: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Consolidation zone known at the close of bin k-1 (used at bin k): (zH, zL, zV, ok), each (N, 53)."""
    h, l, v = B["h"], B["l"], B["v"]
    n = h.shape[0]
    zH, zL, zV = (np.full((n, N_BINS), np.nan) for _ in range(3))
    if kind == "box":
        zH[:, BOX_END:] = np.nanmax(h[:, :BOX_END], 1)[:, None]
        zL[:, BOX_END:] = np.nanmin(l[:, :BOX_END], 1)[:, None]
        zV[:, BOX_END:] = v[:, :BOX_END].mean(1)[:, None]
        ok = np.isfinite(zH) & np.isfinite(zL) & (zV > 0)
        return zH, zL, zV, ok
    L = int(kind.removeprefix("roll"))
    zH[:, L:] = np.nanmax(sliding_window_view(h, L, axis=1)[:, :N_BINS - L], 2)
    zL[:, L:] = np.nanmin(sliding_window_view(l, L, axis=1)[:, :N_BINS - L], 2)
    zV[:, L:] = sliding_window_view(v, L, axis=1)[:, :N_BINS - L].mean(2)
    width = (zH - zL) / ((zH + zL) / 2)
    ok = np.isfinite(width) & (width <= ROLL_WIDTH_MAX) & (zV > 0)
    return zH, zL, zV, ok


def first_breakout(B: dict, Z: tuple, vol_rule: str, conf: int, win: tuple[int, int]) -> np.ndarray:
    """Signal bin k of the first fresh breakout whose entry bin e = k+conf+1 lies in win; -1 if none."""
    c, v = B["c"], B["v"]
    zH, _, zV, ok = Z
    ev = np.full(c.shape[0], -1)
    for k in range(1, N_BINS):
        e = k + conf + 1
        if e < win[0] or e > win[1]:
            continue
        ratio = v[:, k] / zV[:, k]
        vol_ok = ratio >= float(vol_rule[1:]) if vol_rule.startswith("m") else ratio < 1.0
        brk = ok[:, k] & (c[:, k] > zH[:, k]) & (c[:, k - 1] <= zH[:, k]) & vol_ok & (v[:, e] > 0)
        for j in range(1, conf + 1):
            brk &= c[:, k + j] > zH[:, k]
        ev[brk & (ev < 0)] = k
    return ev


def exit_bins(B: dict, e: np.ndarray, stop: np.ndarray | None) -> np.ndarray:
    """First bin j >= e (j <= 48) whose close < stop -> exit at j+1; otherwise bin 49. stop=None -> 49."""
    if stop is None:
        return np.full(e.shape, LAST_EXIT)
    j = np.arange(N_BINS)[None, :]
    hit = (B["c"] < stop[:, None]) & (j >= e[:, None]) & (j <= LAST_EXIT - 1)
    return np.where(hit.any(1), hit.argmax(1) + 1, LAST_EXIT)


def trade_frame(B: dict, rows: np.ndarray, e: np.ndarray, x: np.ndarray, **extra) -> pd.DataFrame:
    ep = B["vw"][rows, e]
    xp = B["px"][rows, x]
    rng_e = (B["h"][rows, e] - B["l"][rows, e]) / ep
    rng_x = (B["h"][rows, x] - B["l"][rows, x]) / xp
    out = pd.DataFrame({"date": B["date"][rows], "sym": B["sym"][rows], "row": rows, "e": e, "x": x, "ep": ep,
                        "ret": xp / ep - 1.0, "slip": 0.5 * (np.nan_to_num(rng_e) + np.nan_to_num(rng_x)), **extra})
    return out[np.isfinite(out.ret)]


def exposure_null(B: dict, t: pd.DataFrame, win: tuple[int, int], rng: np.random.Generator) -> np.ndarray:
    """Same stock-day, random entry bin in win, same holding bins, no stop. (n, NULL_DRAWS) returns."""
    rows, hold = t.row.to_numpy(), (t.x - t.e).to_numpy()
    lo = np.full(len(t), win[0])
    hi = np.maximum(np.minimum(win[1], LAST_EXIT - hold), lo)
    e2 = lo[:, None] + (rng.random((len(t), NULL_DRAWS)) * (hi - lo + 1)[:, None]).astype(int)
    x2 = np.minimum(e2 + hold[:, None], LAST_EXIT)
    return B["px"][rows[:, None], x2] / B["vw"][rows[:, None], e2] - 1.0


def am_trades(B: dict, Z: tuple, vol_rule: str, conf: int, win: tuple[int, int], xr: str, rng, cell: str):
    k = first_breakout(B, Z, vol_rule, conf, win)
    rows = np.flatnonzero(k >= 0)
    k = k[rows]
    e = k + conf + 1
    return finish_am(B, Z, rows, k, e, win, xr, rng, cell)


def finish_am(B, Z, rows, k, e, win, xr, rng, cell):
    if xr == "1310":
        stop = None
    elif xr == "box":
        stop = Z[1][rows, k]
    else:
        stop = B["vw"][rows, e] * (1 - SL_PCT)
    sub = {kk: (vv[rows] if isinstance(vv, np.ndarray) and vv.ndim == 2 else vv) for kk, vv in B.items()}
    x = exit_bins(sub, e, stop)
    amt_sig = np.cumsum(B["amt"][rows], 1)[np.arange(len(rows)), k]
    t = trade_frame(B, rows, e, x, cell=cell, amt_sig=amt_sig)
    nd = exposure_null(B, t, win, rng)
    t["null"] = np.nanmean(nd, 1)
    return t, nd


def am_none(B: dict, Zbox: tuple, xr: str, rng, cell: str):
    """T = none: enter at bin 12 (10:00-10:05) VWAP unconditionally; stop levels as in R1."""
    rows = np.flatnonzero((B["v"][:, 12] > 0) & Zbox[3][:, 12])
    k = np.full(len(rows), 11)
    e = np.full(len(rows), 12)
    return finish_am(B, Zbox, rows, k, e, WINDOWS["am"], xr, rng, cell)


def pm_features(B: dict, tau_name: str) -> pd.DataFrame:
    """R3 features at decision bin tau (close), entry tau+1, exit tau+1+R3_HOLD (design §4 R3, §5)."""
    tau = TAUS[tau_name]
    h, l, c, v = B["h"], B["l"], B["c"], B["v"]
    box_low = np.nanmin(l[:, :BOX_END], 1)
    held = np.nanmin(l[:, BOX_END:tau + 1], 1) >= box_low
    H, L = np.nanmax(h[:, :tau + 1], 1), np.nanmin(l[:, :tau + 1], 1)
    upper = (c[:, tau] - L) / (H - L) >= 2 / 3
    vr = v[:, tau - 2:tau + 1].mean(1) / v[:, tau - 14:tau - 2].mean(1)
    e, x = tau + 1, tau + 1 + R3_HOLD
    rows = np.flatnonzero(v[:, e] > 0)
    t = trade_frame(B, rows, np.full(len(rows), e), np.full(len(rows), x), cell=f"pm_{tau_name}")
    r = t.row.to_numpy()
    t["condA"] = held[r] & upper[r]
    t["vr"] = vr[r]
    t["amt_tau"] = B["amt"][r, :tau + 1].sum(1)
    t["tau"] = tau_name
    return t
