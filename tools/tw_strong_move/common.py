"""Shared plumbing for tw_stock_strong_move (thin layer over tools/tw_xsec).

    load_panels(exec_pkl, cache)  -> (Panels, ex)  aligned, aprime-ready
    fwd_ret(buy, ac, H)           -> pm-VWAP(t) -> pm-VWAP(t+H) simple return
    signals(p, ex)                -> dict of zero-parameter carriers known at 13:00(t)

Conventions inherited verbatim (design.md §7 red lines):
  * signal known at 13:00(t) or close(t-1) only; buy in the pm window of day t
  * boards on RAW quotes, returns on back-adjusted prices
  * **two back-adjusted tracks -- never divide across them.** The exec cache's
    adjusted columns (`vw30` / `vw15` / `vwpc` / `pmid_a` / `*_a`) were anchored
    at 2018-12-01 by `build_exec.attach_adjust_factor`; `Panels.adj_close` is
    anchored at whatever start date the loader was given. The two differ by a
    per-symbol constant (measured 2026-09-09: ratio median 1.017, p90 1.044,
    749 of 1189 symbols outside +-1%). Ratios inside one track are correct in
    both; a ratio mixing them carries that constant. `p1300` / `hi1300` / `ppc`
    / `p15` are the RAW originals and pair with `raw_close`, not `adj_close`.
    The only cross-track spot in this package is `fwd_ret`'s
    `.fillna(ac.shift(-H))` exit fallback, which fires on 0.033% of pool cells
  * pool = `pool_mask(p, ex, "aprime")` (hygiene + 20-day bar completeness +
    not locked at the 13:00 snapshot); 0050 benchmark legs are UNMASKED (L-TWX08).
    Since HH-947 the default is the HH-775 corrected pool (`POOL_FIXES`, needs
    `ex['px_last']`); published readings pass `fixes=LEGACY_POOL`
  * `gain1300` divides the 1min `p1300` by px_last(t-1) by default (HH-947; HH-775 #6).
    `signals(..., same_track=False)` is the published tw_daily `raw_close(t-1)`
    denominator, a second cross-track spot (TWD-LBL-005); G1/G4 pass it to reproduce
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from modules.input_pin import verify_file  # noqa: E402
from tools.tw_xsec.common import (LEGACY_POOL, POOL_FIXES,  # noqa: E402,F401
                                  PRIMARY_COST_BPS, Panels, attach_px_last,
                                  get_engine, load_daily_panels, pin_kw,
                                  pool_mask, same_track_prev_close)

ANN = 245
MIN_NAMES = 20
EXEC_KEYS = ("vwpc", "vw15", "vw30", "p1300", "hi1300", "v_day",
             "rspc", "ppc", "p15", "vpc")      # rspc = pm-window sd/mean (slippage scale)
DEFAULT_EXEC = os.path.join(PROJECT_ROOT, "Datas", "tw_xsec_exec.pkl")
DEFAULT_CACHE = os.path.join(PROJECT_ROOT, "Datas", "tw_strong_move_panels.pkl")


def load_panels(exec_pkl: str = DEFAULT_EXEC, cache: str | None = DEFAULT_CACHE,
                start: str = "2015-01-01",
                cache_sha256: str | None = None) -> tuple[Panels, dict]:
    """`cache_sha256` pins the cache file (full/prefix hex, or `"frozen"` = the
    E-group value in `modules.input_pin`); a pinned cache that is missing raises
    instead of silently rebuilding from the live DB (HH-775 #12)."""
    if cache_sha256 is not None:
        if not (cache and os.path.exists(cache)):
            raise FileNotFoundError(f"cache pinned ({cache_sha256}) but not found: {cache}")
        verify_file(cache, cache_sha256)
    if cache and os.path.exists(cache):
        return pd.read_pickle(cache)
    from tools.tw_xsec.build_exec import to_panels
    from tools.tw_xsec.g0_census import align
    p = load_daily_panels(start, engine=get_engine())
    p, ex = align(p, to_panels(pd.read_pickle(exec_pkl)))
    ex = {k: ex[k] for k in EXEC_KEYS}
    if cache:
        pd.to_pickle((p, ex), cache)
    return p, ex


def fwd_ret(buy: pd.DataFrame, ac: pd.DataFrame, H: int) -> pd.DataFrame:
    """Buy pm-VWAP(t), exit pm-VWAP(t+H); fall back to adj close when the exit
    day printed no bars. Row t = the return of a position opened on day t."""
    return buy.shift(-H).fillna(ac.shift(-H)) / buy - 1.0


def signals(p: Panels, ex: dict, same_track: bool = True) -> dict[str, pd.DataFrame]:
    """Zero-parameter carriers, all legal for a pm buy on day t.

    `same_track` only touches `gain1300`'s denominator: True (default, HH-947) =
    px_last(t-1) (needs `ex['px_last']`, see `attach_px_last`); False = tw_daily
    `raw_close(t-1)`, the published readings. Every other carrier is unchanged."""
    ac = p.adj_close
    c1 = ac.shift(1)
    den = same_track_prev_close(p, ex) if same_track else p.raw_close.shift(1)
    return {
        "gain1300": ex["p1300"] / den - 1.0,                          # known 13:00(t)
        "mom5":      c1 / ac.shift(6) - 1.0,                          # close(t-1)
        "mom20":     c1 / ac.shift(21) - 1.0,
        "mom60":     c1 / ac.shift(61) - 1.0,
        "mom120":    c1 / ac.shift(121) - 1.0,
        "mom120s20": ac.shift(21) / ac.shift(121) - 1.0,
        "hi250":     c1 / ac.rolling(250, min_periods=120).max().shift(1),
        "volsurge":  p.turnover.shift(1) / p.turnover.rolling(20).median().shift(1),
        "rev5":      -(c1 / ac.shift(6) - 1.0),
        "lowvol20":  -(ac.pct_change().rolling(20).std().shift(1)),
    }


def net_yr(gross_per_trade: float, H: int, cost_bps: float = PRIMARY_COST_BPS) -> float:
    """Full-rotation accounting: one round trip per slot per H days, %/yr."""
    return (gross_per_trade - cost_bps / 1e4) * ANN / H * 100


def top_k(signal: pd.DataFrame, ok: pd.DataFrame, k: int) -> pd.DataFrame:
    return signal.where(ok).rank(axis=1, ascending=False, method="first").le(k)


def random_topk_null(R_pool: np.ndarray, ok: np.ndarray, k: int, draws: int,
                     rng: np.random.Generator) -> np.ndarray:
    """draws x days matrix: mean H-return of k uniformly random pool names/day."""
    out = np.empty((draws, ok.shape[0]))
    for i in range(draws):
        u = rng.random(ok.shape)
        u[~ok] = -1.0
        kth = -np.sort(-u, axis=1)[:, k - 1:k]
        out[i] = np.nanmean(np.where(u >= kth, R_pool, np.nan), axis=1)
    return out
