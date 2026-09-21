"""Leg construction shared by every trial (design.md §1 / §4): returns, slippage, pool, buyability,
0050 benchmarks and the diagnostic ranks, all on the 1min track of the checkpoint cache.

    overnight       decide 13:00, buy vwap_c10 (13:00-13:25), sell vwap_c01(t+1) (09:01-09:15)
    overnight_c02   same entry, sell vwap_c02(t+1) (09:15-09:30)  -- P3 HD010 exit-window variant
    intraday_0930   decide 09:30, buy vwap_c03 (09:30-10:00), sell vwap_c10
    intraday_1000   decide 10:00, buy vwap_c04 (10:00-10:30), sell vwap_c10
    intraday_*_c09  same entries, sell vwap_c09 (12:30-13:00)  -- P4 exit-window candidate (non-preregistered)

pool = hygiene & ~locked_{1300,am}_up & buyable & R notna, where buyable means the entry-window
VWAP printed below LU - 0.5 tick (design §4: removed from label AND evaluation).  `w4_pool=True`
reproduces the W4 pool (no buyability filter) for the instrument reconciliation.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from tools.feature_diagnostics.tw_layer1 import load_all  # noqa: E402
from tools.tw_tristate.common import limit_up, prev_close_panel, tick_size  # noqa: E402
from tools.tw_handbook_dl.panel import Leg  # noqa: E402

LEG_WINDOWS = {
    "overnight": dict(entry="c10", exit="c01", shift_exit=1, lock="locked_1300_up"),
    "overnight_c02": dict(entry="c10", exit="c02", shift_exit=1, lock="locked_1300_up"),    # P3 HD010: sell vwap_c02(t+1) (09:15-09:30)
    "intraday_0930": dict(entry="c03", exit="c10", shift_exit=0, lock="locked_am_up"),
    "intraday_1000": dict(entry="c04", exit="c10", shift_exit=0, lock="locked_am_up"),
    "intraday_0930_c09": dict(entry="c03", exit="c09", shift_exit=0, lock="locked_am_up"),   # P4 exit-window candidate: sell vwap_c09 (12:30-13:00)
    "intraday_1000_c09": dict(entry="c04", exit="c09", shift_exit=0, lock="locked_am_up"),
}


def load_base():
    """idx, cols, cp (checkpoint panels), pools, adj -- the tw_layer1 loader (read-only)."""
    return load_all()


def buyable_mask(cp: dict, prev: pd.DataFrame, entry: str) -> pd.DataFrame:
    """Entry-window VWAP strictly below limit-up minus half a tick (1min-track prev close)."""
    lu = pd.DataFrame(limit_up(prev.to_numpy()), index=prev.index, columns=prev.columns)
    tol = pd.DataFrame(0.5 * tick_size(lu.to_numpy()), index=prev.index, columns=prev.columns)
    return (cp[f"vwap_{entry}"] < lu - tol).fillna(False)


def build_leg(name: str, idx, cols, cp: dict, pools: dict, w4_pool: bool = False) -> Leg:
    w = LEG_WINDOWS[name]
    ent = cp[f"vwap_{w['entry']}"]
    ex = cp[f"vwap_{w['exit']}"].shift(-w["shift_exit"])
    R = ex / ent - 1.0
    slip = 0.5 * (cp[f"rs_{w['entry']}"] + cp[f"rs_{w['exit']}"].shift(-w["shift_exit"]))
    slip = slip.fillna(slip.stack(future_stack=True).median())
    hyg = pools["hygiene"].fillna(False).astype(bool)
    ok = hyg & ~pools[w["lock"]].fillna(False).astype(bool) & R.notna()
    prev = prev_close_panel(idx, cols)
    buy = buyable_mask(cp, prev, w["entry"])
    if not w4_pool:
        ok = ok & buy
    # diagnostics (same definitions as tw_layer1)
    px = cp["px_last"]
    ret1 = px / px.shift(1) - 1.0
    vol20 = ret1.rolling(20, min_periods=10).std().shift(1)
    rng = (cp["hi"] - cp["lo"]) / px.shift(1)
    amp30 = rng.shift(1).rolling(30, min_periods=20).mean()
    b_leg = R["0050"] if "0050" in R.columns else pd.Series(np.nan, index=idx)
    b24 = (cp["vwap_c01"].shift(-1) / cp["vwap_c01"] - 1.0)["0050"] if "0050" in cols else pd.Series(np.nan, index=idx)
    return Leg.from_spec(name, R=R, slip=slip, ok=ok, entry_px=ent,
                         vol20_rank=vol20.where(ok).rank(axis=1, pct=True),
                         amp30_rank=amp30.where(ok).rank(axis=1, pct=True),
                         lu_entry=~buy, b0050_leg=b_leg, b0050_24h=b24)
