"""TWD-DAT-002 Stage B: displacement of the random k=10 null and mom20 when the
`>= 5 TWD` hygiene term moves from the adjusted track to the raw track.

Runs the parent campaign's OWN accounting (imported verbatim from
`tools.tw_strong_move.*` and `tools.tw_xsec.*`) over two pools that differ in
exactly one term, so the only thing the diff can attribute is the price track.

  orig = pool_mask(p, ex, "aprime")                        -- today's published pool
  fixA = same, but `>= 5` reads the RAW same-day close     -- pure track swap
  fixB = same, but `>= 5` reads the RAW previous close     -- L-OP07's literal fix (primary)

Emits, per pool: mom20 k=10 H=20 per-fold / median / Q1 (sticky + slippage, 58.5 bps),
the random k=10 null p95 per fold, and the 0050 benchmark leg (K2: must not move --
0050 is taken unmasked per L-TWX08, so any movement means the harness leaked).

Also serves Stage 0: the `orig` column IS the re-measurement of the parent's anchors
on current code + data.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time

import numpy as np
import pandas as pd
from sqlalchemy import text

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from tools.tw_strong_move.common import (fwd_ret, load_panels, random_topk_null,
                                        signals, top_k)
from tools.tw_strong_move.g1_rules import (MAIN_H, MAIN_K, PURGE, ann, cohort_frames,
                                           day_net, fold_stats)
from tools.tw_xsec.common import (LEGACY_POOL, LIQ_WINDOW, MIN_LIQ_TWD, MIN_PRICE, PRIMARY_COST_BPS,
                                  bar_complete_mask, get_engine, locked_at_1300,
                                  norm_symbol, pool_mask)
from tools.tw_xsec.folds import dev_index, folds
from tools.tw_xsec.g1_baselines import flags

try:
    from tools.tw_strong_move.g1_rules import MIN_NAMES
except ImportError:
    from tools.tw_xsec.common import MIN_NAMES

CAMP = os.path.join(PROJECT_ROOT, "autoresearch", "tw_pool_exposure_calib")
REPORTS = os.path.join(CAMP, "reports")
START = "2018-08-01"    # long runway so rolling(20) is warm well before 2019-01-02
# Right-hand bound, inclusive, and the DEFAULT -- s4/s5/s6/s8 all call the two panel
# builders below with no arguments, so an opt-in bound would leave them reading "to
# now". Same value as s1/s2 so every script in the campaign cuts at one edge.
END = "2026-10-02"

# Every `--end` in the campaign spells out the day-boundary rule, so the sentence
# itself lives in one place: tightening or rewording it cannot land on half of them.
_END_HELP_RULE = "day boundaries only, a time part is rejected (default: %(default)s)"
# Two prefixes, because the scripts bound different reads. s3/s7 cut tw_min.klines
# alone; s1/s2 cut tw_daily.bars, tw_min.klines AND their own `idx <= end` with one
# flag, so naming a single table there would describe the bound more narrowly than
# it acts -- hence the plain wording rather than a reuse of END_HELP.
END_HELP_PLAIN = f"inclusive right-hand DATE bound (YYYY-MM-DD); {_END_HELP_RULE}"
END_HELP = (f"inclusive right-hand DATE bound (YYYY-MM-DD) on the tw_min.klines read; "
            f"{_END_HELP_RULE}")


def exclusive_bound(end: str) -> str:
    """`end + 1 day`, the exclusive `ts < :b` value for an inclusive DATE bound.

    Date-only on purpose, and enforced rather than documented: `pd.Timestamp`
    happily parses `2026-10-02 11:30`, after which the `+1 day` and the
    `%Y-%m-%d` round-trip widen it back to all of 2026-10-02 -- the caller would
    get a whole extra day of bars instead of the intraday cut they asked for.
    """
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", str(end).strip()):
        raise ValueError(
            f"end must be a bare date (YYYY-MM-DD), got {end!r}. The right bound "
            "cuts on day boundaries only; it cannot express an intraday cut.")
    return (pd.Timestamp(end) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")


def date_bound(end: str) -> str:
    """argparse `type=` for `--end`: reject a non-date at PARSE time.

    `exclusive_bound` is the validator, but it returns `end + 1 day` and the CLI
    has to carry `end` itself, so the converted value is discarded. Without this
    gate the `ValueError` only surfaces once a panel builder composes its SQL --
    i.e. after `load_panels()` has spent minutes on the exec cache or the DB.

    Re-raised as `ArgumentTypeError` because argparse discards a `ValueError`'s
    message and prints only "invalid date_bound value".
    """
    try:
        exclusive_bound(end)
    except ValueError as e:
        raise argparse.ArgumentTypeError(str(e)) from e
    return end


def cached_panel(path: str | None, build, engine_fn, end: str | None) -> pd.DataFrame:
    """`build(engine_fn(), end=end)`, through an on-disk cache keyed by `end`.

    The pickle stores the `end` that produced the panel, because a cache hit
    used to silently win over `--end`: a cache built before the right bound
    existed holds a read-to-now panel, and reusing it un-pins the campaign with
    no sign in the log. Mismatched or unkeyed caches are rebuilt instead.

    `engine_fn` stays a thunk so a hit needs no DB connection at all.
    """
    if path and os.path.exists(path):
        blob = pd.read_pickle(path)
        if isinstance(blob, dict) and blob.get("end", object()) == end:
            return blob["panel"]
        was = repr(blob["end"]) if isinstance(blob, dict) and "end" in blob else "unrecorded"
        print(f"WARNING: {path} holds a panel built with end={was}, not {end!r} "
              f"-- rebuilding from the DB and overwriting", flush=True)
    panel = build(engine_fn(), end=end)
    if path:
        pd.to_pickle({"end": end, "panel": panel}, path)
    return panel


def raw_close_panel(engine, start: str = START,
                    end: str | None = END) -> pd.DataFrame:
    """Daily RAW last print from tw_min.klines == build_exec.py's `px_last`
    == the `["last"]` panel of the unreachable Datas/tw_min_close_panel.pkl.

    `end` is an inclusive right-hand DATE bound, emitted as `ts < end + 1 day`
    to match s1/s2 and every other tw_min.klines reader here: `ts` carries
    intraday Taipei wall clock under a UTC label, so a literal `ts <= :e` would
    drop all of `end`'s bars, and no timezone conversion is permitted
    (tools/tw_xsec/common.py invariant 3). `end=None` restores the unbounded
    read -- "to now" against the live DB, so `code_hash` pins nothing.
    """
    sql = ("SELECT symbol, (ts)::date AS d, "
           "(array_agg(close ORDER BY ts DESC))[1] AS px_last "
           "FROM tw_min.klines WHERE ts >= :a")
    params = {"a": start}
    if end is not None:
        sql += " AND ts < :b"
        params["b"] = exclusive_bound(end)
    sql += " GROUP BY symbol, (ts)::date"
    df = pd.read_sql(text(sql), engine, params=params)
    df["d"] = pd.to_datetime(df["d"])
    df["sym"] = df.symbol.map(norm_symbol)
    return df.pivot_table(index="d", columns="sym", values="px_last")


def pool_variant(p, ex, raw_px: pd.DataFrame | None, prev: bool) -> pd.DataFrame:
    """aprime with ONLY the price-floor term re-sourced. Everything else verbatim."""
    if raw_px is None:
        return pool_mask(p, ex, "aprime", fixes=LEGACY_POOL)
    px = raw_px.reindex(index=p.raw_close.index, columns=p.raw_close.columns)
    if prev:
        px = px.shift(1)
    liq = p.turnover.rolling(LIQ_WINDOW).median()
    hyg = (p.volume.gt(0) & px.ge(MIN_PRICE) & liq.ge(MIN_LIQ_TWD)
           & p.raw_return.notna())
    ok = hyg & ex["vw30"].notna() & ex["vw15"].notna() & ex["vwpc"].notna()
    return ok & bar_complete_mask(ex) & ~locked_at_1300(p, ex, same_track=False)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exec", dest="exec_pkl", default=None)
    ap.add_argument("--cache", default=None)
    ap.add_argument("--draws", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--end", default=END, type=date_bound, help=END_HELP)
    a = ap.parse_args()
    os.makedirs(REPORTS, exist_ok=True)
    t0 = time.time()

    kw = {k: v for k, v in (("exec_pkl", a.exec_pkl), ("cache", a.cache)) if v}
    p, ex = load_panels(**kw)
    print(f"panels loaded in {time.time()-t0:.0f}s  {p.adj_close.shape}", flush=True)

    raw_px = raw_close_panel(get_engine(), end=a.end)
    print(f"raw px panel {raw_px.shape}", flush=True)

    pools = {
        "orig": pool_variant(p, ex, None, False),
        "fixA": pool_variant(p, ex, raw_px, False),
        "fixB": pool_variant(p, ex, raw_px, True),
    }

    # --- sanity: do the tracks actually differ, and does the swap bite? ---------
    dbc = p.raw_close
    rx = raw_px.reindex(index=dbc.index, columns=dbc.columns)
    both = dbc.notna() & rx.notna()
    ratio = (dbc / rx).where(both)
    have_bars = ex["v_day"].notna()
    sanity = {
        "median_adj_over_raw_2019": float(ratio.loc["2019"].stack().median()),
        "median_adj_over_raw_2024": float(ratio.loc["2024"].stack().median()),
        "cells_tracks_differ_gt_1pct_pct": float((ratio.sub(1).abs().gt(0.01)).sum().sum()
                                                 / max(both.sum().sum(), 1) * 100),
        "cells_with_bars_but_no_raw_px": int((have_bars & rx.isna()).sum().sum()),
    }
    print("\n=== sanity (K1 reverse trap) ===")
    for k, v in sanity.items():
        print(f"  {k}: {v}")

    dev = dev_index(p.adj_close.index)
    F = folds(len(dev), PURGE)
    fold_days = [dev[f.test] for f in F]
    print("\nfolds: " + " ".join(
        f"f{i+1}={d[0].date()}..{d[-1].date()}" for i, d in enumerate(fold_days)), flush=True)

    buy, ac, rspc = ex["vwpc"], p.adj_close, ex["rspc"]
    slip_med = float(rspc.stack().median())
    fl = flags(p, ex)
    unbuy = fl["unbuyable"]
    H, k = MAIN_H, MAIN_K
    R = fwd_ret(buy, ac, H)

    # 0050 benchmark: unmasked, identical across pools by construction (K2)
    b0050 = R["0050"]
    b_folds = np.array([ann(b0050.reindex(d).mean(), H) for d in fold_days])

    out, rows = {}, []
    for name, ok in pools.items():
        rng = np.random.default_rng(a.seed)          # same seed => paired draws
        day_ok = ok.sum(axis=1).ge(MIN_NAMES)
        dev_days = dev[day_ok.reindex(dev).fillna(False).to_numpy()]
        Rp = R.where(ok)

        nul = random_topk_null(Rp.loc[dev_days].to_numpy(), ok.loc[dev_days].to_numpy(),
                              k, a.draws, rng)
        nul_net = nul - PRIMARY_COST_BPS / 1e4 - slip_med
        null_p95 = np.array([ann(np.percentile(
            np.nanmean(nul_net[:, dev_days.isin(d)], axis=1), 95), H) for d in fold_days])
        # per-場 (per H-day cohort) mean level of the null, in bps
        null_bps = np.array([float(np.nanmean(nul_net[:, dev_days.isin(d)])) * 1e4
                             for d in fold_days])

        sig = signals(p, ex, same_track=False)["mom20"]
        M = top_k(sig, ok, k) & day_ok.to_numpy()[:, None]
        cf = cohort_frames(R, M, H, rspc, unbuy)
        net = day_net(cf, PRIMARY_COST_BPS, True, True)
        st = fold_stats(net, fold_days, H, rng, boot=False)
        mom_bps = np.array([float(net.reindex(d).mean()) * 1e4 for d in fold_days])

        out[name] = {
            "pool_names_mean": float(ok.sum(axis=1).loc[dev_days].mean()),
            "pool_cells": int(ok.loc[dev_days].sum().sum()),
            "mom20_folds": st["folds"].tolist(), "mom20_med": st["med"], "mom20_q1": st["q1"],
            "mom20_bps_per_trade": mom_bps.tolist(),
            "null_p95_folds": null_p95.tolist(), "null_p95_med": float(np.median(null_p95)),
            "null_bps_per_trade": null_bps.tolist(),
            "b0050_folds": b_folds.tolist(),
        }
        rows.append({"pool": name, "pool_names_mean": out[name]["pool_names_mean"],
                     "mom20_med_yr": st["med"], "mom20_q1_yr": st["q1"],
                     "null_p95_med_yr": float(np.median(null_p95))})
        print(f"\n--- {name} --- pool {out[name]['pool_names_mean']:.1f} names/day")
        print(f"  mom20 folds %/yr : {np.round(st['folds'],1).tolist()}  "
              f"med {st['med']:.1f}  Q1 {st['q1']:.1f}")
        print(f"  mom20 bps/trade  : {np.round(mom_bps,1).tolist()}")
        print(f"  null p95 %/yr    : {np.round(null_p95,1).tolist()}  med {np.median(null_p95):.1f}")
        print(f"  null bps/trade   : {np.round(null_bps,1).tolist()}")
        print(f"  0050 folds %/yr  : {np.round(b_folds,1).tolist()}", flush=True)

    # --- displacement vs frozen predictions ------------------------------------
    print("\n=== Stage B displacement (fix - orig) ===")
    verdict = {}
    for name in ("fixA", "fixB"):
        dn = np.array(out[name]["null_bps_per_trade"]) - np.array(out["orig"]["null_bps_per_trade"])
        dm = np.array(out[name]["mom20_bps_per_trade"]) - np.array(out["orig"]["mom20_bps_per_trade"])
        d0 = np.array(out[name]["b0050_folds"]) - np.array(out["orig"]["b0050_folds"])
        verdict[name] = {
            "null_disp_bps_per_trade": dn.tolist(), "null_disp_max_abs": float(np.abs(dn).max()),
            "mom20_disp_bps_per_trade": dm.tolist(), "mom20_disp_max_abs": float(np.abs(dm).max()),
            "b0050_disp_max_abs": float(np.abs(d0).max()),
            "B1_null_lt_2bps": bool(np.abs(dn).max() < 2.0),
            "B2_mom20_lt_5bps": bool(np.abs(dm).max() < 5.0),
            "K2_b0050_unchanged": bool(np.abs(d0).max() < 1e-9),
        }
        v = verdict[name]
        print(f"\n  {name}:")
        print(f"    null  disp bps/場 per fold: {np.round(dn,3).tolist()}  "
              f"max|Δ| {v['null_disp_max_abs']:.3f}  "
              f"B1 (<2) {'PASS' if v['B1_null_lt_2bps'] else 'FAIL'}")
        print(f"    mom20 disp bps/場 per fold: {np.round(dm,3).tolist()}  "
              f"max|Δ| {v['mom20_disp_max_abs']:.3f}  "
              f"B2 (<5) {'PASS' if v['B2_mom20_lt_5bps'] else 'FAIL'}")
        print(f"    0050  max|Δ| {v['b0050_disp_max_abs']:.2e}  "
              f"K2 {'OK' if v['K2_b0050_unchanged'] else 'TRIGGERED'}")

    pd.DataFrame(rows).to_csv(f"{REPORTS}/stageB_summary.csv", index=False)
    with open(f"{REPORTS}/stageB_raw.json", "w") as f:
        json.dump({"pools": out, "displacement": verdict, "sanity": sanity,
                   "draws": a.draws, "seed": a.seed, "H": H, "k": k}, f, indent=2)
    print(f"\nwrote {REPORTS}/stageB_summary.csv and stageB_raw.json "
          f"({time.time()-t0:.0f}s total)", flush=True)


if __name__ == "__main__":
    main()
