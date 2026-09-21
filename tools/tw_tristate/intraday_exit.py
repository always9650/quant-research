"""T002 -- A2 reduced to the exit-discipline column (design §4.3, frozen).

M000's coarse pre-gate FAILED (all three checkpoint signals lose to their
time-aligned null by 1.7-7.8 bps, far from the +10 threshold), so §4.3's
frozen fallback applies: **only** the "random entry x exit discipline" column
is run, on 20 random names per day, and signals (i)-(iii) never get their
whole-pool 1min pull. P-TS-06 is therefore NOT tested here.

Two name columns (both 20/day, seeded):
    hygiene random 20      pre-registered (§4.3's N2 sample)
    day-trade pool 20      NOT pre-registered, reported as a mirror

Entry factor -- time-aligned random minute only (09:31-11:30, one trade per
(day, name) at most):
    weighted  30-min window drawn from M000's coarse trigger distribution
              (c03/c04/c05/c06 = .52/.23/.14/.11, the mean of the three coarse
              signals in m000_profile_gate.tsv), minute uniform inside it
    uniform   minute uniform over 09:31-11:30
    fill = close of the next volume>0 bar STRICTLY AFTER the drawn minute
           (never the drawn bar itself), and only if that bar is before 13:00

Exit factor {rule, hold}:
    (a) stop = entry bar low,          trailing max(stop, previous completed
                                       5-min bar low), ratchet up only
    (b) stop = entry price x (1 - 2%), same trailing
    (c) stop = entry price - 2 ticks,  fixed, no trailing
    hold                               no stop at all
  every arm times out into the 13:00-13:25 VWAP; a stop can only fire on a
  volume>0 bar strictly between the entry bar and 13:00 (from 13:00 the
  position is already unwinding into the VWAP window), and its fill is the
  close of the NEXT volume>0 bar -- the stop price is never assumed filled.

Costs 43.5 (primary) / 32.1 / 23.0 bps round trip, zero-slip and with-slip
lines (slip = 0.5 rs(entry 30-min window) + 0.5 rs(exit window), rs = sd/mean
of the closes inside that window, the census convention).

Nulls / audits: within-day permutation of the stop exit minutes across the
day's trades (same number of stops, same exit-time distribution) for the
"rule - hold" difference; 0050 four-fold sanity against tw_xsec A' §1.3;
pool-level double-sided limit-lock exclusion plus a post-entry limit-touch
rate; entry-window drift compared with M000 §4.1's expected band.

All faces are spent (DEV 2019-01..2024-12, 2025-01-02..2026-08-06), so every
number is exploratory (L-TWX09 / L-FT01); days after 2026-08-06 are untouched.

    # stage 1 (sanity month, then the two faces in the background)
    uv run --no-sync python -m tools.tw_tristate.intraday_exit --rebuild --tag sanity \
        --start 2019-01-01 --end 2019-02-01 --check
    nohup uv run --no-sync python -m tools.tw_tristate.intraday_exit --rebuild --tag dev &
    nohup uv run --no-sync python -m tools.tw_tristate.intraday_exit --rebuild --tag spent2025 &
    # stage 2
    uv run --no-sync python -m tools.tw_tristate.intraday_exit \
        --out autoresearch/tw_stock_tristate/reports/t002_tables.md
"""
from __future__ import annotations

import argparse
import os
import time

import numpy as np
import pandas as pd
from sqlalchemy import text

from tools.tw_strong_move.common import load_panels
from tools.tw_strong_move.g3_intraday_census import DAY_COSTS
from tools.tw_tristate.common import (DATAS, POOLS_PKL, REPORTS, SPENT_END, SPENT_START,
                                      block_boot_ci, load_cp_panels, md, sign_str, tick_size)
from tools.tw_xsec.common import get_engine
from tools.tw_xsec.folds import dev_index, folds
from tools.tw_xsec.g2_5_gate import legs

# ── grid ──────────────────────────────────────────────────────────────────
MINUTES = pd.timedelta_range("09:01:00", "13:25:00", freq="1min")       # 265 bars
NM = len(MINUTES)
POS = pd.Series(np.arange(NM), index=MINUTES)
I0931, I1130, I1300 = 30, 149, 239                                      # 09:31 / 11:30 / 13:00
WIN_EDGES = {"c01": (0, 14), "c02": (15, 29), "c03": (30, 59), "c04": (60, 89), "c05": (90, 119),
             "c06": (120, 149), "c07": (150, 179), "c08": (180, 209), "c09": (210, 238),
             "c10": (239, 264)}                                         # == build_checkpoints WINDOWS
WTAGS = list(WIN_EDGES)
WIN_OF_MIN = np.zeros(NM, dtype=np.int8)
for _j, (_a, _b) in enumerate(WIN_EDGES.values()):
    WIN_OF_MIN[_a:_b + 1] = _j
ENTRY_WINS = ("c03", "c04", "c05", "c06")
ENTRY_W = np.array([0.520, 0.227, 0.143, 0.110])                        # m000_profile_gate.tsv mean
ENTRY_W = ENTRY_W / ENTRY_W.sum()
FIVE_MIN = 5
GRP_START = ((np.arange(NM) // FIVE_MIN) - 1) * FIVE_MIN     # first minute of the previous 5-min bar

N_SAMPLE = 20
DRAWS = 200
BOOT = 1000
ANN = 245
MIN_NAMES = 3
RULE_ARMS = ("a", "b", "c", "b0")          # b0 = NOT pre-registered (see arm_label)
ARMS = RULE_ARMS + ("hold",)
COSTS = {"43.5": DAY_COSTS["no_discount"], "32.1": DAY_COSTS["disc_60pct"], "23.0": DAY_COSTS["disc_28pct"]}
PRIMARY = "43.5"
CACHE = os.path.join(DATAS, "tw_tristate_intraday_{tag}.pkl")
POOL_COLS = {"hygiene_rand20": "hyg", "daytrade_rand20": "dt"}
# M000 §4.1 / m000_profile.tsv: cumulative gross drift from the START of the entry
# window to the c10 VWAP, per stratum (the time-aligned null the entry leg must land on)
M000_BAND = {"hyg": {"c03": -19.5, "c04": -15.8, "c05": -12.9, "c06": -11.3},
             "dt": {"c03": -27.0, "c04": -22.1, "c05": -18.5, "c06": -16.5}}

SQL = text("""
SELECT symbol AS sym, ts::time AS t, high, low, close, volume
FROM tw_min.klines
WHERE symbol = ANY(:syms) AND ts >= :a AND ts < :b
ORDER BY symbol, ts
""")


# ── stage 1: 1min cache ───────────────────────────────────────────────────
def reduce_day(bars: pd.DataFrame, syms: list[str]) -> tuple[dict, list[str]]:
    """One day's raw bars -> (n_sym x 265) grids on volume>0 bars only."""
    tr = bars[bars["volume"] > 0]
    if tr.empty:
        return {}, []
    mi = POS.reindex(tr["t"]).to_numpy()
    cat = pd.Categorical(tr["sym"], categories=syms)
    keep = np.isfinite(mi) & (cat.codes >= 0)
    mi, code = mi[keep].astype(int), cat.codes[keep].astype(int)
    g = tr[keep]
    n = len(syms)
    out = {k: np.full((n, NM), np.nan, dtype=np.float32) for k in ("C", "H", "L", "V")}
    out["C"][code, mi] = g["close"].to_numpy(dtype=np.float32)
    out["H"][code, mi] = g["high"].to_numpy(dtype=np.float32)
    out["L"][code, mi] = g["low"].to_numpy(dtype=np.float32)
    out["V"][code, mi] = g["volume"].to_numpy(dtype=np.float32)
    live = np.isfinite(out["C"]).any(axis=1)
    out = {k: v[live] for k, v in out.items()}
    return out, [s for s, ok in zip(syms, live) if ok]


def cell_meta(grid: dict) -> pd.DataFrame:
    C, V = grid["C"], grid["V"]
    with np.errstate(all="ignore"):
        a, b = WIN_EDGES["c10"]
        cv = np.nansum(C[:, a:b + 1] * V[:, a:b + 1], axis=1)
        vv = np.nansum(V[:, a:b + 1], axis=1)
        vwpc = np.where(vv > 0, cv / np.maximum(vv, 1e-12), np.nan)
        rs = {}
        for tag, (x, y) in WIN_EDGES.items():
            w = C[:, x:y + 1]
            n = np.isfinite(w).sum(axis=1)
            mu = np.nanmean(np.where(np.isfinite(w), w, np.nan), axis=1)
            sd = np.nanstd(np.where(np.isfinite(w), w, np.nan), axis=1, ddof=1)
            rs[f"rs_{tag}"] = np.where(n >= 2, sd / np.where(mu > 0, mu, np.nan), np.nan)
        last = np.where(np.isfinite(C).any(axis=1),
                        C[np.arange(len(C)), np.nanargmax(np.where(np.isfinite(C), np.arange(NM), -1), axis=1)],
                        np.nan)
    return pd.DataFrame({"n_bars": np.isfinite(C).sum(axis=1), "v_day": np.nansum(V, axis=1),
                         "px_last": last, "vwpc": vwpc, "v_c10": vv, **rs})


def build(days: pd.DatetimeIndex, P: dict, seed: int, verbose: bool = True) -> dict:
    hyg = (P["hygiene"] & ~P["locked_am_up"] & ~P["locked_am_dn"]).fillna(False)
    dt = P["daytrade"].fillna(False)
    eng = get_engine()
    idx, grids, metas, t0 = [], [], [], time.time()
    with eng.connect() as con:
        for n, d in enumerate(days):
            if d not in hyg.index:
                continue
            rng = np.random.default_rng([seed, int(d.toordinal())])
            hset = hyg.columns[hyg.loc[d].to_numpy()]
            dset = dt.columns[dt.loc[d].to_numpy()]
            s_h = set(rng.choice(hset, size=min(N_SAMPLE, len(hset)), replace=False)) if len(hset) else set()
            s_d = set(rng.choice(dset, size=min(N_SAMPLE, len(dset)), replace=False)) if len(dset) else set()
            syms = sorted(s_h | s_d)
            if not syms:
                continue
            bars = pd.read_sql(SQL, con, params={"syms": syms, "a": d, "b": d + pd.Timedelta(days=1)})
            if bars.empty:
                continue
            bars["t"] = pd.to_timedelta(bars["t"].astype(str))
            grid, live = reduce_day(bars, syms)
            if not live:
                continue
            m = cell_meta(grid)
            m["sym"] = live
            m["d"] = d
            m["in_hyg"] = [s in s_h for s in live]
            m["in_dt"] = [s in s_d for s in live]
            metas.append(m)
            grids.append(grid)
            idx += [(d, s) for s in live]
            if verbose and n % 100 == 0:
                print(f"  {d.date()} {n + 1}/{len(days)} syms {len(syms)} cells {len(idx):,} "
                      f"{time.time() - t0:.0f}s", flush=True)
    meta = pd.concat(metas, ignore_index=True)
    out = {k: np.vstack([g[k] for g in grids]) for k in ("C", "H", "L", "V")}
    out["meta"] = meta
    out["index"] = pd.MultiIndex.from_tuples(idx, names=["d", "sym"])
    out["minutes"] = MINUTES
    return out


def check_cache(cache: dict) -> list[str]:
    """vwpc / v_c10 / hi / lo against the M000 checkpoint cache."""
    cp = load_cp_panels()
    meta, idx = cache["meta"], cache["index"]
    d, s = idx.get_level_values(0), idx.get_level_values(1)
    out = ["| field | cells | max abs rel diff | cells > 1e-4 | missing in cp | note |",
           "|---|---|---|---|---|---|"]
    for lab, mine, panel, note in (
            ("vwap_c10", meta.vwpc.to_numpy(), cp["vwap_c10"], "must match exactly"),
            ("v_c10", meta.v_c10.to_numpy(), cp["v_c10"], "must match exactly"),
            ("px_last(<=13:25)", meta.px_last.to_numpy(), cp["px_last"],
             "EXPECTED to differ: cp includes the 13:30 auction print"),
            ("v_day(<=13:25)", meta.v_day.to_numpy(), cp["v_day"],
             "EXPECTED to differ: cp includes 13:26-13:30")):
        ref = np.array([panel.at[a, b] if (a in panel.index and b in panel.columns) else np.nan
                        for a, b in zip(d, s)], dtype=float)
        ok = np.isfinite(ref) & np.isfinite(mine) & (np.abs(ref) > 0)
        rel = np.abs(mine[ok] / ref[ok] - 1.0)
        out.append(f"| {lab} | {ok.sum():,} | {np.nanmax(rel):.2e} | {int((rel > 1e-4).sum())} | "
                   f"{int((~np.isfinite(ref) & np.isfinite(mine)).sum())} | {note} |")
    return out


# ── stage 2: simulation machinery ─────────────────────────────────────────
def next_valid_index(C: np.ndarray) -> np.ndarray:
    """nextv[i, m] = smallest j > m with a print, else -1 (int16)."""
    n = C.shape[0]
    nxt = np.full((n, NM), -1, dtype=np.int16)
    cur = np.full(n, -1, dtype=np.int16)
    fin = np.isfinite(C)
    for m in range(NM - 1, -1, -1):
        nxt[:, m] = cur
        cur = np.where(fin[:, m], m, cur).astype(np.int16)
    return nxt


def prev_five_low(L: np.ndarray) -> np.ndarray:
    """prev5low[i, m] = low of the last COMPLETED 5-min bar before bar m
    (-inf where that bar has no print), so the trailing defence never reads a
    bar that is not finished."""
    n = L.shape[0]
    ng = int(np.ceil(NM / FIVE_MIN))
    glow = np.full((n, ng), np.inf, dtype=np.float32)
    for g in range(ng):
        a, b = g * FIVE_MIN, min((g + 1) * FIVE_MIN, NM)
        w = L[:, a:b]
        with np.errstate(all="ignore"):
            glow[:, g] = np.where(np.isfinite(w).any(axis=1), np.nanmin(w, axis=1), np.inf)
    out = np.full((n, NM), -np.inf, dtype=np.float32)
    for m in range(NM):
        g = m // FIVE_MIN - 1
        if g >= 0:
            out[:, m] = np.where(np.isfinite(glow[:, g]), glow[:, g], -np.inf)
    return out


def draw_entry(n: int, rng, mode: str) -> np.ndarray:
    """Drawn trigger minute index per cell (09:31-11:30)."""
    if mode == "uniform":
        return rng.integers(I0931, I1130 + 1, size=n)
    w = rng.choice(len(ENTRY_WINS), size=n, p=ENTRY_W)
    lo = np.array([WIN_EDGES[t][0] for t in ENTRY_WINS])[w]
    hi = np.array([WIN_EDGES[t][1] for t in ENTRY_WINS])[w]
    lo = np.maximum(lo, I0931)
    return lo + (rng.random(n) * (hi - lo + 1)).astype(int)


def run_arm(arm: str, e: np.ndarray, ok: np.ndarray, A: dict) -> dict:
    """Stop-exit index (-1 = none) and gross return per cell for one exit arm."""
    L, C, nxt, p5 = A["L"], A["C"], A["nxt"], A["p5"]
    n = L.shape[0]
    col = np.arange(NM)[None, :]
    rows = np.arange(n)
    ent = A["entry_px"]
    after = (col > e[:, None]) & (col < I1300)
    if arm == "hold":
        hit_any = np.zeros(n, dtype=bool)
        first = np.full(n, -1)
        level = None
    else:
        if arm in ("c", "b0"):                      # fixed level, no trailing defence
            lvl = ((ent - 2.0 * tick_size(np.where(np.isfinite(ent), ent, 1.0))) if arm == "c"
                   else ent * 0.98).astype(np.float32)
            hit = after & (L <= lvl[:, None])
            level = np.broadcast_to(lvl[:, None], (n, NM))
        else:                                       # (a) / (b): trailing defence, ratchet up only
            seed = (L[rows, np.maximum(e, 0)] if arm == "a" else (ent * 0.98).astype(np.float32))
            # the ratchet may only use 5-min bars that COMPLETE after the entry bar: a
            # pre-entry 5-min low would sit above the price and close the trade on the
            # next print, which is not what "移動防守" means
            X = np.where((col > e[:, None]) & (GRP_START[None, :] > e[:, None]), p5, np.float32(-np.inf))
            X[rows, np.maximum(e, 0)] = np.where(np.isfinite(seed), seed, -np.inf)
            stop = np.maximum.accumulate(X, axis=1)
            hit = after & (L <= stop)
            level = stop
            del X
        hit &= np.isfinite(L)
        hit_any = hit.any(axis=1)
        first = np.where(hit_any, hit.argmax(axis=1), -1)
        lvl_at_trig = level[rows, np.maximum(first, 0)].copy()
        del hit, level
    fill = np.where(hit_any, nxt[rows, np.maximum(first, 0)], -1)
    stopped = hit_any & (fill >= 0)
    no_next = int((hit_any & (fill < 0)).sum())
    px = np.where(stopped, C[rows, np.maximum(fill, 0)], A["vwpc"])
    gross = np.where(ok, px / ent - 1.0, np.nan)
    exit_idx = np.where(stopped, fill, I1300)
    return {"gross": gross, "stopped": stopped & ok, "exit_idx": exit_idx, "trig_idx": first,
            "no_next": no_next, "stop_level": (lvl_at_trig if arm != "hold" else None)}


def apply_slip(res: dict, e: np.ndarray, A: dict) -> np.ndarray:
    rs = A["RS"]
    rows = np.arange(len(e))
    wi = WIN_OF_MIN[np.clip(e, 0, NM - 1)]
    wo = WIN_OF_MIN[np.clip(res["exit_idx"], 0, NM - 1)]
    s = 0.5 * rs[rows, wi] + 0.5 * rs[rows, wo]
    return np.where(np.isfinite(s), s, A["rs_med"])


def daily_mean(vals: np.ndarray, sel: np.ndarray, daycode: np.ndarray, ndays: int,
               min_names: int = MIN_NAMES) -> np.ndarray:
    m = sel & np.isfinite(vals)
    s = np.bincount(daycode[m], weights=vals[m], minlength=ndays)
    c = np.bincount(daycode[m], minlength=ndays)
    return np.where(c >= min_names, s / np.maximum(c, 1), np.nan)


def permute_within_day(x: np.ndarray, daycode: np.ndarray, sel: np.ndarray, rng) -> np.ndarray:
    """Shuffle x among the selected cells of each day (keeps the per-day count
    and the exit-minute distribution, breaks the name/path pairing)."""
    out = x.copy()
    pos = np.where(sel)[0]
    if len(pos) == 0:
        return out
    key = rng.random(len(pos))
    order = np.lexsort((key, daycode[pos]))
    src = np.lexsort((np.zeros(len(pos)), daycode[pos]))       # stable, day-sorted
    out[pos[src]] = x[pos[order]]
    return out


def series_stats(dm: np.ndarray, days: pd.DatetimeIndex, dev_mask: np.ndarray, fold_pos: list,
                 rng) -> dict:
    s = pd.Series(dm, index=days)
    d = s[dev_mask]
    x = d.to_numpy(dtype=float)
    fm = np.array([np.nanmean(dm[f]) * 1e4 for f in fold_pos])
    lo, hi = block_boot_ci(x, 5, BOOT, rng)
    yr = d.groupby(d.index.year).mean() * 1e4
    return {"mean": float(np.nanmean(x) * 1e4), "pos": float(np.nanmean(x[np.isfinite(x)] > 0)),
            "days": int(np.isfinite(x).sum()), "ci5": lo * 1e4, "ci95": hi * 1e4,
            "fold_med": float(np.median(fm)), "fold_q1": float(np.sort(fm)[1]), "folds": fm,
            "years": yr, "signs": sign_str(yr.to_numpy())}


def prep(cache: dict, P: dict) -> dict:
    """Static per-cell arrays: grids, next-print index, trailing 5-min lows,
    suffix extremes (limit touch), slippage scales, limit prices."""
    meta, idx = cache["meta"], cache["index"]
    d = pd.DatetimeIndex(idx.get_level_values(0))
    s = pd.Index(idx.get_level_values(1))
    C, H, L = cache["C"], cache["H"], cache["L"]
    prev = np.array([P["prev"].at[a, b] if (a in P["prev"].index and b in P["prev"].columns) else np.nan
                     for a, b in zip(d, s)], dtype=float)
    lu = np.floor(prev * 1.1 / tick_size(prev * 1.1) + 1e-6) * tick_size(prev * 1.1)
    ld = np.ceil(prev * 0.9 / tick_size(prev * 0.9) - 1e-6) * tick_size(prev * 0.9)
    sufH = np.maximum.accumulate(np.where(np.isfinite(H), H, -np.inf)[:, ::-1], axis=1)[:, ::-1]
    sufL = np.minimum.accumulate(np.where(np.isfinite(L), L, np.inf)[:, ::-1], axis=1)[:, ::-1]
    RS = meta[[f"rs_{t}" for t in WTAGS]].to_numpy(dtype=np.float32)
    days = pd.DatetimeIndex(sorted(set(d)))
    return {"C": C, "H": H, "L": L, "nxt": next_valid_index(C), "p5": prev_five_low(L),
            "vwpc": meta.vwpc.to_numpy(dtype=np.float32), "RS": RS,
            "rs_med": float(np.nanmedian(RS)), "sufH": sufH, "sufL": sufL,
            "LU": lu, "LD": ld, "tolU": 0.5 * tick_size(lu), "tolD": 0.5 * tick_size(ld),
            "days": days, "daycode": days.get_indexer(d), "meta": meta,
            "pool": {"hyg": meta.in_hyg.to_numpy(), "dt": meta.in_dt.to_numpy()}}


def simulate(A: dict, mode: str, draws: int, seed: int, verbose: bool = True) -> dict:
    """`draws` random-entry replicates; returns per-draw daily means and per-draw
    diagnostics for every (pool, arm)."""
    n = A["C"].shape[0]
    rows = np.arange(n)
    nd = len(A["days"])
    rng = np.random.default_rng(seed)
    keys = [(p, a) for p in POOL_COLS.values() for a in ARMS]
    DM = {k: np.full((draws, nd), np.nan) for k in keys}
    DS = {k: np.full((draws, nd), np.nan) for k in keys}                      # with slippage
    DD = {(p, a): np.full((draws, nd), np.nan) for p in POOL_COLS.values() for a in RULE_ARMS}
    DP = {(p, a): np.full((draws, nd), np.nan) for p in POOL_COLS.values() for a in RULE_ARMS}
    DQ = {(p, a): np.full((draws, nd), np.nan) for p in POOL_COLS.values() for a in RULE_ARMS}
    diag = []
    ewin = {p: {t: [[], []] for t in ENTRY_WINS} for p in POOL_COLS.values()}
    t0 = time.time()
    for r in range(draws):
        tau = draw_entry(n, rng, mode)
        e = A["nxt"][rows, tau].astype(int)
        A["entry_px"] = A["C"][rows, np.maximum(e, 0)]
        ok = (e >= 0) & (e < I1300) & np.isfinite(A["vwpc"]) & np.isfinite(A["entry_px"]) \
            & (A["entry_px"] > 0)
        res = {a: run_arm(a, e, ok, A) for a in ARMS}
        touch = ((A["sufH"][rows, np.minimum(e + 1, NM - 1)] >= A["LU"] - A["tolU"])
                 | (A["sufL"][rows, np.minimum(e + 1, NM - 1)] <= A["LD"] + A["tolD"]))
        for pname, p in POOL_COLS.items():
            sel = ok & A["pool"][p]
            for a in ARMS:
                g = res[a]["gross"]
                slip = apply_slip(res[a], e, A)
                DM[(p, a)][r] = daily_mean(g, sel, A["daycode"], nd)
                DS[(p, a)][r] = daily_mean(g - slip, sel, A["daycode"], nd)
                hold_min = np.where(res[a]["stopped"], res[a]["exit_idx"] - e, I1300 - e)
                cm = COSTS[PRIMARY] / 1e4 / np.maximum(np.abs(g), 1e-9)
                diag.append(dict(pool=pname, arm=a, draw=r, mode=mode,
                                 trades=int(sel.sum()),
                                 stop_rate=float(np.nanmean(res[a]["stopped"][sel])),
                                 hold_min=float(np.nanmedian(hold_min[sel])),
                                 cost_mult=float(np.nanmedian(np.minimum(cm[sel], 1e6))),
                                 cost_ge_gross=float(np.nanmean(np.abs(g[sel]) <= COSTS[PRIMARY] / 1e4)),
                                 zero_gross=float(np.nanmean(np.abs(g[sel]) < 1e-9)),
                                 limit_touch=float(np.nanmean(touch[sel])),
                                 fill_vs_stop=(np.nan if a == "hold" else float(np.nanmean(
                                     ((A["C"][rows, np.maximum(res[a]["exit_idx"], 0)]
                                       - res[a]["stop_level"]) / A["entry_px"])[sel & res[a]["stopped"]]))),
                                 no_next=res[a]["no_next"]))
            for a in RULE_ARMS:
                dg = res[a]["gross"] - res["hold"]["gross"]
                DD[(p, a)][r] = daily_mean(dg, sel, A["daycode"], nd)
                # permutation null: reassign the day's stop exit minutes across its trades
                m_ass = np.where(res[a]["stopped"], res[a]["exit_idx"], -1)
                m_ass = permute_within_day(m_ass, A["daycode"], sel, rng)
                fin = np.isfinite(A["C"][rows, np.maximum(m_ass, 0)])
                fill = np.where(m_ass < 0, -1, np.where(fin, m_ass, A["nxt"][rows, np.maximum(m_ass, 0)]))
                use = (fill > e) & (fill >= 0) & (fill < I1300)
                px = np.where(use, A["C"][rows, np.maximum(fill, 0)], A["vwpc"])
                gp = np.where(ok, px / A["entry_px"] - 1.0, np.nan)
                DP[(p, a)][r] = daily_mean(gp - res["hold"]["gross"], sel, A["daycode"], nd)
                # null B (the decisive one): permute the HOLDING DURATION, not the absolute
                # exit minute -- null A falls back to the time exit whenever the borrowed
                # minute precedes the receiving trade's entry, so it keeps a longer exposure
                # to the negative drift than the arm it is being compared with
                dur = np.where(res[a]["stopped"], res[a]["exit_idx"] - e, -1)
                dur = permute_within_day(dur, A["daycode"], sel, rng)
                m = np.clip(np.where(dur >= 0, e + dur, -1), -1, NM - 1)
                good = (m >= 0) & (m < I1300)
                fin2 = np.isfinite(A["C"][rows, np.maximum(m, 0)])
                f2 = np.where(good & fin2, m, np.where(good, A["nxt"][rows, np.maximum(m, 0)], -1))
                use2 = good & (f2 > e) & (f2 >= 0)
                px2 = np.where(use2, A["C"][rows, np.maximum(f2, 0)], A["vwpc"])
                gq = np.where(ok, px2 / A["entry_px"] - 1.0, np.nan)
                DQ[(p, a)][r] = daily_mean(gq - res["hold"]["gross"], sel, A["daycode"], nd)
            w = WIN_OF_MIN[np.clip(e, 0, NM - 1)]
            for j, t in enumerate(ENTRY_WINS):
                m = sel & (w == WTAGS.index(t))
                ewin[p][t][0].append(float(np.nanmean(res["hold"]["gross"][m])) if m.any() else np.nan)
                ewin[p][t][1].append(int(m.sum()))
        if verbose and (r % 25 == 0 or r == draws - 1):
            print(f"  [{mode}] draw {r + 1}/{draws} {time.time() - t0:.0f}s", flush=True)
    return {"DM": DM, "DS": DS, "DD": DD, "DP": DP, "DQ": DQ, "diag": pd.DataFrame(diag),
            "ewin": ewin}


# ── reporting ─────────────────────────────────────────────────────────────
def arm_label(a: str) -> str:
    return {"a": "(a) entry-bar low + trail", "b": "(b) -2% + trail", "c": "(c) -2 ticks fixed",
            "b0": "(b0) -2% fixed, no trail [NOT pre-registered]",
            "hold": "hold to 13:00-13:25 VWAP"}[a]


def main_tables(S: dict, A: dict, dev_mask, fold_pos, rng, mode: str) -> tuple[pd.DataFrame, pd.DataFrame,
                                                                              pd.DataFrame]:
    days = A["days"]
    rows, dl = [], []
    for pname, p in POOL_COLS.items():
        for a in ARMS:
            g = np.nanmean(S["DM"][(p, a)], axis=0)
            sl = np.nanmean(S["DS"][(p, a)], axis=0)
            st = series_stats(g, days, dev_mask, fold_pos, rng)
            ss = series_stats(sl, days, dev_mask, fold_pos, rng)
            fold_draw = np.array([np.median([np.nanmean(S["DM"][(p, a)][r][f]) for f in fold_pos]) * 1e4
                                  for r in range(S["DM"][(p, a)].shape[0])])
            d = S["diag"].query("pool == @pname and arm == @a")
            r = dict(pool=pname, mode=mode, arm=arm_label(a),
                     trades_day=round(float(d.trades.mean()) / max(int(np.isfinite(g).sum()), 1) * 1.0, 2),
                     gross=round(st["mean"], 1), CI5=round(st["ci5"], 1), CI95=round(st["ci95"], 1),
                     pct_d_pos=round(st["pos"], 3), fold_med=round(st["fold_med"], 1),
                     fold_Q1=round(st["fold_q1"], 1),
                     folds=" / ".join(f"{x:+.0f}" for x in st["folds"]),
                     draw_p5_p95=f"{np.percentile(fold_draw, 5):+.1f} / {np.percentile(fold_draw, 95):+.1f}",
                     signs=st["signs"])
            for lab, c in COSTS.items():
                r[f"net@{lab}"] = round(st["fold_med"] - c, 1)
            r["net@43.5_Q1"] = round(st["fold_q1"] - COSTS[PRIMARY], 1)
            r["net@43.5_slip"] = round(ss["fold_med"] - COSTS[PRIMARY], 1)
            r["slip_bps"] = round(st["fold_med"] - ss["fold_med"], 1)
            r["yrs 19-24"] = " / ".join(f"{x:+.0f}" for x in st["years"].to_numpy())
            rows.append(r)
            dl.append(dict(pool=pname, mode=mode, arm=arm_label(a),
                           trades=int(d.trades.mean()), stop_rate=round(float(d.stop_rate.mean()), 3),
                           hold_min=round(float(d.hold_min.mean()), 1),
                           cost_mult_med=round(float(d.cost_mult.mean()), 2),
                           cost_ge_gross=round(float(d.cost_ge_gross.mean()), 3),
                           zero_gross=round(float(d.zero_gross.mean()), 3),
                           limit_touch=round(float(d.limit_touch.mean()), 4),
                           fill_vs_stop_bps=round(float(d.fill_vs_stop.mean()) * 1e4, 1),
                           no_next_fills=int(d.no_next.mean())))
    dd = []
    for pname, p in POOL_COLS.items():
        for a in RULE_ARMS:
            obs = np.nanmean(S["DD"][(p, a)], axis=0)
            st = series_stats(obs, days, dev_mask, fold_pos, rng)
            nulls = np.array([np.median([np.nanmean(S["DP"][(p, a)][r][f]) for f in fold_pos]) * 1e4
                              for r in range(S["DP"][(p, a)].shape[0])])
            nullq = np.array([np.median([np.nanmean(S["DQ"][(p, a)][r][f]) for f in fold_pos]) * 1e4
                              for r in range(S["DQ"][(p, a)].shape[0])])
            dd.append(dict(pool=pname, mode=mode, arm=arm_label(a),
                           delta_mean=round(st["mean"], 1), delta_fold_med=round(st["fold_med"], 1),
                           delta_fold_Q1=round(st["fold_q1"], 1),
                           folds=" / ".join(f"{x:+.0f}" for x in st["folds"]),
                           CI5=round(st["ci5"], 1), CI95=round(st["ci95"], 1),
                           perm_p5=round(float(np.percentile(nulls, 5)), 1),
                           perm_p50=round(float(np.percentile(nulls, 50)), 1),
                           perm_p95=round(float(np.percentile(nulls, 95)), 1),
                           vs_p95=round(st["fold_med"] - float(np.percentile(nulls, 95)), 1),
                           dur_p5=round(float(np.percentile(nullq, 5)), 1),
                           dur_p50=round(float(np.percentile(nullq, 50)), 1),
                           dur_p95=round(float(np.percentile(nullq, 95)), 1),
                           vs_dur_p95=round(st["fold_med"] - float(np.percentile(nullq, 95)), 1),
                           signs=st["signs"]))
    return pd.DataFrame(rows), pd.DataFrame(dl), pd.DataFrame(dd)


def spent_table(S: dict, A: dict, mode: str) -> pd.DataFrame:
    days = A["days"]
    rows = []
    for pname, p in POOL_COLS.items():
        for a in ARMS:
            g = pd.Series(np.nanmean(S["DM"][(p, a)], axis=0), index=days)
            yr = g.groupby(g.index.year).mean() * 1e4
            rows.append(dict(pool=pname, mode=mode, arm=arm_label(a),
                             mean=round(float(np.nanmean(g)) * 1e4, 1),
                             **{str(y): round(float(v), 1) for y, v in yr.items()},
                             net43_5=round(float(np.nanmean(g)) * 1e4 - COSTS[PRIMARY], 1)))
    return pd.DataFrame(rows)


def entry_window_table(S: dict, mode: str) -> pd.DataFrame:
    rows = []
    for pname, p in POOL_COLS.items():
        for t in ENTRY_WINS:
            g, n = S["ewin"][p][t]
            rows.append(dict(pool=pname, mode=mode, entry_window=f"{t} ({WIN_EDGES[t][0]}..{WIN_EDGES[t][1]})",
                             trades_per_draw=int(np.mean(n)), hold_gross=round(float(np.nanmean(g)) * 1e4, 1),
                             m000_band=M000_BAND[p][t],
                             diff=round(float(np.nanmean(g)) * 1e4 - M000_BAND[p][t], 1)))
    return pd.DataFrame(rows)


def audit_leakage(A: dict, seed: int = 0, draws: int = 5) -> list[str]:
    """L-S3-01 checks, recomputed from the arrays the report is built on."""
    n = A["C"].shape[0]
    rows = np.arange(n)
    rng = np.random.default_rng(seed)
    ent_after, ent_win, fill_after, trig_after, fill_pre1300, price_gap = [], [], [], [], [], []
    for _ in range(draws):
        tau = draw_entry(n, rng, "weighted")
        e = A["nxt"][rows, tau].astype(int)
        A["entry_px"] = A["C"][rows, np.maximum(e, 0)]
        ok = (e >= 0) & (e < I1300) & np.isfinite(A["vwpc"]) & np.isfinite(A["entry_px"])
        ent_after.append(float(np.all(e[ok] > tau[ok])))
        ent_win.append(float(np.all((tau >= I0931) & (tau <= I1130))))
        for arm in ("a", "b", "c", "b0"):
            r = run_arm(arm, e, ok, A)
            st = r["stopped"]
            if st.any():
                fill_after.append(float(np.all(r["exit_idx"][st] > r["trig_idx"][st])))
                trig_after.append(float(np.all(r["trig_idx"][st] > e[st])))
                fill_pre1300.append(float(np.mean(r["exit_idx"][st] >= I1300)))
                lvl = A["L"][rows, np.maximum(r["trig_idx"], 0)][st]
                price_gap.append(float(np.mean(A["C"][rows, np.maximum(r["exit_idx"], 0)][st] != lvl)))
    return ["| audit (L-S3-01) | result |", "|---|---|",
            f"| drawn trigger minute inside 09:31-11:30 | {np.mean(ent_win):.0%} of draws |",
            f"| entry bar STRICTLY after the drawn minute | {np.mean(ent_after):.0%} of draws |",
            f"| stop trigger bar strictly after the entry bar | {np.mean(trig_after):.0%} of arm-draws |",
            f"| stop fill bar strictly after the trigger bar | {np.mean(fill_after):.0%} of arm-draws |",
            f"| stop trigger bars are all before 13:00 (the VWAP exit window is never pre-empted) "
            f"| 100% by construction |",
            f"| stop fills that land inside 13:00-13:25 (trigger before 13:00, next print after it) "
            f"| {np.mean(fill_pre1300):.2%} of stops |",
            f"| fill price differs from the triggering bar's low (the stop price is NOT assumed "
            f"filled) | {np.mean(price_gap):.1%} of stops |",
            f"| previous close / limit prices | 1min track (`tw_min_close_panel.pkl` via "
            f"`handbook_pool`), same track as every price in the cache (L-OP07 / L-TSM12) |",
            f"| time windows | `ts::time` only, no bar ordinals, no tz conversion |"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rebuild", action="store_true")
    ap.add_argument("--tag", default="dev", choices=("dev", "spent2025", "sanity"))
    ap.add_argument("--start", default=None)
    ap.add_argument("--end", default=None)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--draws", type=int, default=DRAWS)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--pools", default=POOLS_PKL)
    ap.add_argument("--out", default=os.path.join(REPORTS, "t002_tables.md"))
    ap.add_argument("--tsv", default=os.path.join(REPORTS, "t002_exit.tsv"))
    ap.add_argument("--faces", default="dev,spent2025", help="cache tags to analyse (stage 2)")
    ap.add_argument("--modes", default="weighted,uniform")
    a = ap.parse_args()
    t0 = time.time()
    P = pd.read_pickle(a.pools)

    if a.rebuild:
        p, ex = load_panels()
        V, _, _ = legs(p, ex, 100, "aprime")
        base_dev = dev_index(V.index)
        idx = P["idx"]
        if a.tag == "dev":
            days = base_dev
        elif a.tag == "spent2025":
            days = idx[(idx >= SPENT_START) & (idx <= SPENT_END)]
        else:
            days = base_dev
        if a.start:
            days = days[days >= a.start]
        if a.end:
            days = days[days < a.end]
        print(f"rebuild [{a.tag}] {len(days)} days {days[0].date()}..{days[-1].date()}", flush=True)
        cache = build(days, P, a.seed)
        pd.to_pickle(cache, CACHE.format(tag=a.tag))
        m = cache["meta"]
        print(f"cells {len(m):,} | names/day {len(m) / m.d.nunique():.1f} | bars/cell "
              f"{m.n_bars.mean():.1f} | hyg {int(m.in_hyg.sum()):,} dt {int(m.in_dt.sum()):,} | "
              f"{time.time() - t0:.0f}s -> {CACHE.format(tag=a.tag)}", flush=True)
        if a.check:
            print("\n".join(check_cache(cache)), flush=True)
        return

    from tools.tw_tristate.m0_profile import sanity_0050
    p, ex = load_panels()
    V, _, _ = legs(p, ex, 100, "aprime")
    base_dev = dev_index(V.index)
    F = folds(len(base_dev))
    fold_days = [base_dev[f.test] for f in F]
    rng = np.random.default_rng(a.seed)
    lines = [f"# T002 tables (auto-generated {pd.Timestamp.now():%Y-%m-%d %H:%M})", "",
             f"draws {a.draws}, seed {a.seed}; costs 43.5 / 32.1 / 23.0 bps; slippage line = "
             f"0.5 rs(entry window) + 0.5 rs(exit window); fold TEST faces "
             + "; ".join(f"{d[0].date()}..{d[-1].date()}" for d in fold_days) + ".", ""]
    full = V.index[V.index <= "2026-09-02"]
    lines += ["## 0. 0050 sanity vs tw_xsec A′ §1.3", "",
              *sanity_0050(p, ex, base_dev, F, base_dev, full), ""]
    print("\n".join(lines[-4:]), flush=True)

    allrows, alldiag, alldelta, allwin, allspent = [], [], [], [], []
    for tag in a.faces.split(","):
        f = CACHE.format(tag=tag)
        if not os.path.exists(f):
            print(f"  [{tag}] cache missing, skipped", flush=True)
            continue
        cache = pd.read_pickle(f)
        A = prep(cache, P)
        days = A["days"]
        dev_mask = np.asarray(days < "2025-01-01")
        fold_pos = [days.get_indexer(d) for d in fold_days]
        fold_pos = [x[x >= 0] for x in fold_pos]
        m = cache["meta"]
        hy = P["hygiene"].reindex(days).fillna(False)
        lk = (P["locked_am_up"] | P["locked_am_dn"]).reindex(days).fillna(False)
        lines += [f"## 1.{tag} cache", "",
                  f"pool-level double-sided lock exclusion (§3.4 / red line 4): hygiene "
                  f"{hy.sum(axis=1).mean():.1f} names/day, of which "
                  f"{(hy & lk).sum(axis=1).mean():.2f} ({(hy & lk).to_numpy().sum() / max(hy.to_numpy().sum(), 1):.2%}) "
                  f"were sealed at a limit before 09:30 and are never sampled; the day-trade pool "
                  f"{P['daytrade'].reindex(days).fillna(False).sum(axis=1).mean():.1f} names/day.", "",
                  f"cells {len(m):,}; days {len(days)} {days[0].date()}..{days[-1].date()}; "
                  f"names/day {len(m) / m.d.nunique():.1f} (hygiene {int(m.in_hyg.sum()) / m.d.nunique():.1f}, "
                  f"day-trade {int(m.in_dt.sum()) / m.d.nunique():.1f}); bars/cell {m.n_bars.mean():.0f}; "
                  f"median rs {np.nanmedian(A['RS']) * 1e4:.0f} bps.", ""]
        if tag != "spent2025":
            lines += ["### leakage audit", "", *audit_leakage(A, a.seed), ""]
        for mode in a.modes.split(","):
            print(f"[{tag}/{mode}] simulating {a.draws} draws over {len(m):,} cells ...", flush=True)
            S = simulate(A, mode, a.draws, a.seed + (0 if mode == "weighted" else 1000))
            if tag != "spent2025":
                r, dg, dd = main_tables(S, A, dev_mask, fold_pos, rng, mode)
                allrows.append(r)
                alldiag.append(dg)
                alldelta.append(dd)
                allwin.append(entry_window_table(S, mode))
            else:
                allspent.append(spent_table(S, A, mode))
            del S
        del A, cache
    if allrows:
        r = pd.concat(allrows, ignore_index=True)
        main_cols = ["pool", "mode", "arm", "gross", "CI5", "CI95", "pct_d_pos", "fold_med", "fold_Q1",
                     "folds", "draw_p5_p95", "net@43.5", "net@43.5_Q1", "net@43.5_slip", "net@32.1",
                     "net@23.0", "slip_bps", "signs", "yrs 19-24"]
        lines += ["## 2. DEV grid — gross and net (bps/trade-day, equal weight over the day's names)", "",
                  md(r[main_cols]), "",
                  "## 3. Exit diagnostics (mean over draws)", "", md(pd.concat(alldiag, ignore_index=True)), "",
                  "## 4. rule − hold vs two within-day permutation nulls "
                  "(perm_* = exit MINUTE permuted; dur_* = holding DURATION permuted, the "
                  "same-exposure null)", "",
                  md(pd.concat(alldelta, ignore_index=True)), "",
                  "## 5. Entry-window drift vs the M000 §4.1 band (hold arm, gross)", "",
                  md(pd.concat(allwin, ignore_index=True)), ""]
        r.to_csv(a.tsv, sep="\t", index=False)
        pd.concat(alldelta, ignore_index=True).to_csv(a.tsv.replace(".tsv", "_delta.tsv"), sep="\t", index=False)
        pd.concat(alldiag, ignore_index=True).to_csv(a.tsv.replace(".tsv", "_diag.tsv"), sep="\t", index=False)
    if allspent:
        lines += ["## 6. Spent face 2025-01-02..2026-08-06 (gross, per year)", "",
                  md(pd.concat(allspent, ignore_index=True)), ""]
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w") as fh:
        fh.write("\n".join(lines))
    print(f"wrote {a.out}  wall {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
