"""Paired fixture + diagnostics for the ForwardLedger E6 v3 pool (HH-1240, from FL HH-1238 / PR #101).

FL `tw_forward/pool.py` rebuilds `am_pool(p, ex) & am_move(ex) > -9.5%` from `tw_min.klines` daily
aggregates. This script answers the four questions of HH-1240 on the research inputs and writes a
paired fixture (1min daily aggregates + tw_daily volume + adjust factor -> expected pool) so FL can
pin its pool against the research instrument.

Expected pool = `am_pool(p, ex, fixes=HYGIENE_FIXES) & am_move(ex).gt(-LIMIT_UP)` -- the HH-947
default (corrected) pool, double-sided, on the tw_daily grid. Nothing here is a strategy reading:
no returns are computed, only pool membership.

Diagnostics (written to <out>/diag.json):
  units      -- tw_daily `volume` / tw_min `sum(volume)` per (d, sym)
  legacy_vs_hygiene -- daily membership of the two pools (LEGACY_POOL = published readings)
  afternoon  -- name-days excluded only by vwpc(t) / pmid_a(t) being NaN
  grid       -- 1min dates with no tw_daily row (exec-only dates)
  fl_replay  -- FL `am_pool_members` on sampled days: as shipped (tw_min v_day) and with
                v_day := tw_daily volume; both vs the expected pool

Usage (FL checkout on PR #101 head on PYTHONPATH for the replay):
  PYTHONPATH=../ForwardLedger/src uv run python \
      autoresearch/tw_stock_daytrading_operator/tools/fl_pool_fixture.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess

import numpy as np
import pandas as pd

from modules.input_pin import verify_file
from tools.tw_strong_move.g3_intraday_census import CACHE, LIMIT_UP, am_move, am_pool, load
from tools.tw_xsec.common import HYGIENE_FIXES, LEGACY_POOL, PROJECT_ROOT, attach_px_last

CACHE_SHA = "8b8693776295410705556e00006467ba584bf38a09f014d953c72e04a1be914f"   # = gap_v3
EXEC = os.path.join(PROJECT_ROOT, "Datas", "tw_xsec_exec.pkl")
PX_LAST = os.path.join(PROJECT_ROOT, "Datas", "tw_min_close_panel.pkl")
CAMPAIGN = os.path.join(PROJECT_ROOT, "autoresearch", "tw_stock_daytrading_operator")
MIN_COLS = ["symbol", "d", "v_day", "px_last", "cv30", "v30", "cvpc", "vpc", "pmid"]
WINDOW = 30          # tw_daily trading days in the fixture: 20 (rolling) + 1 (shift) + 9 decision days
FIRST_DECISION = 20  # 0-based index of the first day whose rolling windows are full inside the fixture
N_REPLAY = 24


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def stack_bool(m: pd.DataFrame) -> pd.Series:
    s = m.stack()
    return s[s.astype(bool)]


def fl_members(fl, minute: pd.DataFrame, fac: pd.DataFrame, day: pd.Timestamp) -> set[str]:
    return set(fl.am_pool_members(minute, fac, day))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", default=os.path.join(CAMPAIGN, "reports", "fl_pool_fixture"))
    ap.add_argument("--n-symbols", type=int, default=80)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    rng = np.random.default_rng(a.seed)

    cache_sha = verify_file(CACHE, CACHE_SHA)
    p, ex = load(EXEC, CACHE)
    px_sha = verify_file(PX_LAST, "frozen")
    ex = attach_px_last(ex, p, source=PX_LAST, sha256="frozen")
    raw = pd.read_pickle(EXEC)
    exec_sha = sha256(EXEC)
    raw = raw[["sym", "d"] + [c for c in MIN_COLS if c not in ("symbol", "d")] + ["fac"]]

    lm = am_move(ex)
    pools = {"hygiene": am_pool(p, ex, fixes=HYGIENE_FIXES) & lm.gt(-LIMIT_UP),
             "legacy": am_pool(p, ex, fixes=LEGACY_POOL) & lm.gt(-LIMIT_UP)}
    exp = pools["hygiene"]
    diag: dict = {"inputs": {"cache_sha256": cache_sha, "px_last_sha256": px_sha, "exec_sha256": exec_sha,
                             "grid": [str(p.raw_close.index[0].date()), str(p.raw_close.index[-1].date())]}}

    # 1. units ------------------------------------------------------------------------------------
    vmin = ex["v_day"].reindex_like(p.volume)
    r = (p.volume / vmin).stack()
    r = r[np.isfinite(r) & (r > 0)]
    diag["units"] = {"n": int(len(r)),
                     "ratio_quantiles": {str(q): float(r.quantile(q)) for q in (.01, .05, .25, .5, .75, .95, .99)},
                     "share_within_1pct_of_1000": float(((r / 1000 - 1).abs() < 0.01).mean()),
                     "share_within_1pct_of_1": float(((r - 1).abs() < 0.01).mean())}

    # 2. legacy vs hygiene ------------------------------------------------------------------------
    h, lg = pools["hygiene"], pools["legacy"]
    inter, union = (h & lg).sum(axis=1), (h | lg).sum(axis=1)
    live = union > 0
    diag["legacy_vs_hygiene"] = {
        "pool_size_median": {"hygiene": float(h.sum(axis=1)[live].median()),
                             "legacy": float(lg.sum(axis=1)[live].median())},
        "jaccard_daily_median": float((inter / union)[live].median()),
        "jaccard_daily_p5": float((inter / union)[live].quantile(0.05)),
        "name_days": {"both": int((h & lg).sum().sum()), "hygiene_only": int((h & ~lg).sum().sum()),
                      "legacy_only": int((~h & lg).sum().sum())},
        "days_identical": float((inter == union)[live].mean())}

    # 3. afternoon-only exclusions ----------------------------------------------------------------
    pm_ok = ex["vwpc"].notna() & ex["pmid_a"].notna()
    # same pool with the two afternoon notna terms dropped; am_move only needs vwpc(t-1)
    vw30_only = (am_pool_no_pm(p, ex) & lm.gt(-LIMIT_UP))
    pm_only = vw30_only & ~pm_ok
    diag["afternoon"] = {"name_days_pool": int(exp.sum().sum()),
                         "name_days_excluded_only_by_pm_nan": int(pm_only.sum().sum()),
                         "share_of_pool": float(pm_only.sum().sum() / exp.sum().sum()),
                         "days_with_any": int(pm_only.any(axis=1).sum())}

    # 4. grid -------------------------------------------------------------------------------------
    min_days = pd.DatetimeIndex(sorted(raw["d"].unique()))
    exec_only = min_days.difference(p.raw_close.index)
    exec_only = exec_only[(exec_only >= p.raw_close.index[0]) & (exec_only <= p.raw_close.index[-1])]
    diag["grid"] = {"exec_only_dates": [str(d.date()) for d in exec_only]}

    # 5. fixture ----------------------------------------------------------------------------------
    grid = p.raw_close.index
    win = grid[-WINDOW:]
    assert not set(win) & set(exec_only), "fixture window contains an exec-only date"
    dec = win[FIRST_DECISION:]
    # stratified symbols: in-pool, hygiene-vs-legacy differ, and each single-condition exclusion
    w_exp, w_leg = exp.loc[dec], pools["legacy"].loc[dec]
    cand = {"in_pool": w_exp.any(),
            "legacy_differs": (w_exp ^ w_leg).any(),
            "pm_only": pm_only.loc[dec].any(),
            "out_of_pool": ~w_exp.any() & ex["v_day"].loc[win].notna().any()}
    per = a.n_symbols // len(cand)
    syms: list[str] = []
    for k, m in cand.items():
        pool_k = sorted(set(m.index[m.to_numpy(bool)]) - set(syms))
        take = min(per, len(pool_k))
        syms += list(rng.choice(pool_k, size=take, replace=False)) if take else []
    syms = sorted(syms)
    sub = raw[raw["sym"].isin(syms) & raw["d"].isin(win)].rename(columns={"sym": "symbol"})
    minute = sub[MIN_COLS].sort_values(["symbol", "d"]).reset_index(drop=True)
    vol = p.volume.loc[win, syms].stack().rename("volume").reset_index()
    vol.columns = ["d", "symbol", "volume"]
    fac = sub[["symbol", "d", "fac"]].sort_values(["symbol", "d"])
    want = exp.loc[dec, syms]
    expected = stack_bool(want).reset_index().iloc[:, :2]
    expected.columns = ["d", "symbol"]
    files = {"minute_daily_agg.csv": minute, "tw_daily_volume.csv": vol[["symbol", "d", "volume"]],
             "fac.csv": fac, "expected_pool.csv": expected}
    for name, df in files.items():
        df.to_csv(os.path.join(a.out_dir, name), index=False, date_format="%Y-%m-%d")
    diag["fixture"] = {"window": [str(win[0].date()), str(win[-1].date())],
                       "decision_days": [str(d.date()) for d in dec], "symbols": len(syms),
                       "expected_name_days": int(len(expected)),
                       "strata": {k: int(m.reindex(syms).fillna(False).sum()) for k, m in cand.items()},
                       "sha256": {n: sha256(os.path.join(a.out_dir, n)) for n in files}}

    # 6. FL replay --------------------------------------------------------------------------------
    try:
        from forwardledger.tw_forward import pool as fl
    except ImportError as e:  # FL checkout not on PYTHONPATH
        diag["fl_replay"] = {"skipped": str(e)}
    else:
        def replay(days, symbols, use_daily_volume: bool) -> dict:
            mism, got_n, want_n = [], 0, 0
            for day in days:
                i = grid.get_loc(day)
                w = grid[max(0, i - WINDOW + 1): i + 1]
                m = raw[raw["sym"].isin(symbols) & raw["d"].isin(w)].rename(columns={"sym": "symbol"})
                f = m.pivot_table(index="d", columns="symbol", values="fac")
                m = m[MIN_COLS].copy()
                if use_daily_volume:
                    dv = p.volume.loc[w, symbols].stack()
                    m["v_day"] = [dv.get((d, s), np.nan) for d, s in zip(m["d"], m["symbol"])]
                got = fl_members(fl, m, f, day)
                ref = set(exp.loc[day, symbols][exp.loc[day, symbols]].index)
                got_n, want_n = got_n + len(got), want_n + len(ref)
                if got != ref:
                    mism.append({"day": str(day.date()), "fl_only": len(got - ref), "research_only": len(ref - got)})
            return {"days": len(days), "fl_name_days": got_n, "research_name_days": want_n,
                    "days_mismatch": len(mism), "mismatches": mism[:10]}

        idx = np.arange(WINDOW, len(grid))
        # skip days whose window contains an exec-only date (FL grid != research grid there)
        ok_days = [grid[i] for i in idx if not set(grid[i - WINDOW + 1: i + 1]) & set(exec_only)
                   and not (exec_only[(exec_only > grid[i - WINDOW + 1]) & (exec_only < grid[i])].size)]
        sample = sorted(rng.choice(ok_days, size=min(N_REPLAY, len(ok_days)), replace=False))
        all_syms = list(p.raw_close.columns)
        diag["fl_replay"] = {
            "fixture_as_shipped": replay(dec, syms, use_daily_volume=False),
            "fixture_daily_volume": replay(dec, syms, use_daily_volume=True),
            "sampled_all_symbols_as_shipped": replay(sample, all_syms, use_daily_volume=False),
            "sampled_all_symbols_daily_volume": replay(sample, all_syms, use_daily_volume=True)}

    diag["code_hash"] = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True,
                                       text=True, cwd=PROJECT_ROOT).stdout.strip()
    with open(os.path.join(a.out_dir, "diag.json"), "w") as f:
        json.dump(diag, f, indent=1, ensure_ascii=False, default=str)
    print(json.dumps(diag, indent=1, ensure_ascii=False, default=str))


def am_pool_no_pm(p, ex) -> pd.DataFrame:
    """`am_pool(p, ex, HYGIENE_FIXES)` without the vwpc(t) / pmid_a(t) notna terms."""
    from tools.tw_strong_move.g3_intraday_census import LIQ_WINDOW, MIN_LIQ_TWD, MIN_PRICE
    from tools.tw_xsec.common import bar_complete_mask, px_last_aligned
    px = px_last_aligned(p, ex)
    liq = (p.volume * px).rolling(LIQ_WINDOW).median()
    hyg = p.volume.gt(0) & px.shift(1).ge(MIN_PRICE) & liq.ge(MIN_LIQ_TWD)
    return hyg & ex["vw30"].notna() & bar_complete_mask(ex) & am_move(ex).lt(LIMIT_UP)


if __name__ == "__main__":
    main()
