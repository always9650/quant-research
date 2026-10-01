"""TWD-DAT-002 Stage C2: displacement when the TURNOVER term is corrected.

Stage B ran the frozen B1/B2 thresholds against the `>= 5 TWD` price floor and got
~0, because Stage A had already shown that term is redundant. Stage C then found the
pool-layer exposure lives in the other term bug (a) touches: `turnover = volume *
raw_close` feeds the liquidity filter, which moves the pool by 3-8% of names in
2019-22 -- the magnitude 2b3e341 actually claimed.

This re-runs Stage B's accounting verbatim (same seed, same paired draws, same
thresholds) on those pools, so the B1/B2 readings are directly comparable:

  orig  = published pool (both terms on the adjusted track)
  fixT  = turnover on the true raw track, price floor left as published
  fixBT = both terms on the true raw track
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from tools.tw_strong_move.common import (MIN_NAMES, PRIMARY_COST_BPS, fwd_ret,
                                         load_panels, random_topk_null, signals, top_k)
from tools.tw_strong_move.g1_rules import (MAIN_H, MAIN_K, PURGE, ann, cohort_frames,
                                           day_net, fold_stats)
from tools.tw_xsec.common import get_engine
from tools.tw_xsec.folds import dev_index, folds
from tools.tw_xsec.g1_baselines import flags

sys.path.insert(0, os.path.dirname(__file__))
from s3_displacement import raw_close_panel  # noqa: E402
from s5_turnover_term import pool  # noqa: E402

CAMP = os.path.join(PROJECT_ROOT, "autoresearch", "tw_pool_exposure_calib")
REPORTS = os.path.join(CAMP, "reports")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exec", dest="exec_pkl", default=None)
    ap.add_argument("--cache", default=None)
    ap.add_argument("--rawpx-cache", default=None)
    ap.add_argument("--draws", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(REPORTS, exist_ok=True)
    t0 = time.time()

    kw = {k: v for k, v in (("exec_pkl", a.exec_pkl), ("cache", a.cache)) if v}
    p, ex = load_panels(**kw)
    if a.rawpx_cache and os.path.exists(a.rawpx_cache):
        raw_px = pd.read_pickle(a.rawpx_cache)
    else:
        raw_px = raw_close_panel(get_engine())
        if a.rawpx_cache:
            pd.to_pickle(raw_px, a.rawpx_cache)
    raw_px = raw_px.reindex(index=p.raw_close.index, columns=p.raw_close.columns)
    adj = p.raw_close
    print(f"panels+rawpx ready ({time.time()-t0:.0f}s)", flush=True)

    pools = {"orig": pool(p, ex, adj, adj),
             "fixT": pool(p, ex, adj, raw_px),
             "fixBT": pool(p, ex, raw_px.shift(1), raw_px)}

    dev = dev_index(p.adj_close.index)
    F = folds(len(dev), PURGE)
    fold_days = [dev[f.test] for f in F]
    print("folds: " + " ".join(f"f{i+1}={d[0].date()}..{d[-1].date()}"
                               for i, d in enumerate(fold_days)), flush=True)

    buy, ac, rspc = ex["vwpc"], p.adj_close, ex["rspc"]
    slip_med = float(rspc.stack().median())
    unbuy = flags(p, ex)["unbuyable"]
    H, k = MAIN_H, MAIN_K
    R = fwd_ret(buy, ac, H)
    b_folds = np.array([ann(R["0050"].reindex(d).mean(), H) for d in fold_days])

    out = {}
    for name, ok in pools.items():
        rng = np.random.default_rng(a.seed)
        day_ok = ok.sum(axis=1).ge(MIN_NAMES)
        dev_days = dev[day_ok.reindex(dev).fillna(False).to_numpy()]
        Rp = R.where(ok)
        nul = random_topk_null(Rp.loc[dev_days].to_numpy(), ok.loc[dev_days].to_numpy(),
                               k, a.draws, rng)
        nul_net = nul - PRIMARY_COST_BPS / 1e4 - slip_med
        null_p95 = np.array([ann(np.percentile(
            np.nanmean(nul_net[:, dev_days.isin(d)], axis=1), 95), H) for d in fold_days])
        null_bps = np.array([float(np.nanmean(nul_net[:, dev_days.isin(d)])) * 1e4
                             for d in fold_days])

        sig = signals(p, ex)["mom20"]
        M = top_k(sig, ok, k) & day_ok.to_numpy()[:, None]
        cf = cohort_frames(R, M, H, rspc, unbuy)
        net = day_net(cf, PRIMARY_COST_BPS, True, True)
        st = fold_stats(net, fold_days, H, rng, boot=False)
        mom_bps = np.array([float(net.reindex(d).mean()) * 1e4 for d in fold_days])

        out[name] = {
            "pool_names_mean": float(ok.sum(axis=1).loc[dev_days].mean()),
            "mom20_folds": st["folds"].tolist(), "mom20_med": st["med"], "mom20_q1": st["q1"],
            "mom20_bps_per_trade": mom_bps.tolist(),
            "null_p95_folds": null_p95.tolist(), "null_p95_med": float(np.median(null_p95)),
            "null_bps_per_trade": null_bps.tolist(),
            "b0050_folds": b_folds.tolist(),
        }
        print(f"\n--- {name} --- pool {out[name]['pool_names_mean']:.1f} names/day")
        print(f"  mom20 folds %/yr : {np.round(st['folds'],2).tolist()}  "
              f"med {st['med']:.2f}  Q1 {st['q1']:.2f}")
        print(f"  mom20 bps/trade  : {np.round(mom_bps,2).tolist()}")
        print(f"  null p95 %/yr    : {np.round(null_p95,2).tolist()}  med {np.median(null_p95):.2f}")
        print(f"  null bps/trade   : {np.round(null_bps,2).tolist()}", flush=True)

    print("\n=== Stage C2 displacement (fix - orig), SAME thresholds as Stage B ===")
    verdict = {}
    for name in ("fixT", "fixBT"):
        dn = np.array(out[name]["null_bps_per_trade"]) - np.array(out["orig"]["null_bps_per_trade"])
        dm = np.array(out[name]["mom20_bps_per_trade"]) - np.array(out["orig"]["mom20_bps_per_trade"])
        d0 = np.array(out[name]["b0050_folds"]) - np.array(out["orig"]["b0050_folds"])
        verdict[name] = {
            "null_disp_bps_per_trade": dn.tolist(), "null_disp_max_abs": float(np.abs(dn).max()),
            "mom20_disp_bps_per_trade": dm.tolist(), "mom20_disp_max_abs": float(np.abs(dm).max()),
            "mom20_med_shift_pct_yr": out[name]["mom20_med"] - out["orig"]["mom20_med"],
            "mom20_q1_shift_pct_yr": out[name]["mom20_q1"] - out["orig"]["mom20_q1"],
            "b0050_disp_max_abs": float(np.abs(d0).max()),
            "B1_null_lt_2bps": bool(np.abs(dn).max() < 2.0),
            "B2_mom20_lt_5bps": bool(np.abs(dm).max() < 5.0),
            "K2_b0050_unchanged": bool(np.abs(d0).max() < 1e-9),
        }
        v = verdict[name]
        print(f"\n  {name}:")
        print(f"    null  disp bps/場: {np.round(dn,3).tolist()}  max|Δ| {v['null_disp_max_abs']:.3f}"
              f"  B1 (<2) {'PASS' if v['B1_null_lt_2bps'] else 'FAIL'}")
        print(f"    mom20 disp bps/場: {np.round(dm,3).tolist()}  max|Δ| {v['mom20_disp_max_abs']:.3f}"
              f"  B2 (<5) {'PASS' if v['B2_mom20_lt_5bps'] else 'FAIL'}")
        print(f"    mom20 median shift {v['mom20_med_shift_pct_yr']:+.2f} pp/yr, "
              f"Q1 shift {v['mom20_q1_shift_pct_yr']:+.2f} pp/yr")
        print(f"    0050  max|Δ| {v['b0050_disp_max_abs']:.2e}  "
              f"K2 {'OK' if v['K2_b0050_unchanged'] else 'TRIGGERED'}")

    with open(f"{REPORTS}/stageC2_raw.json", "w") as f:
        json.dump({"pools": out, "displacement": verdict,
                   "draws": a.draws, "seed": a.seed, "H": H, "k": k}, f, indent=2)
    print(f"\nwrote stageC2_raw.json ({time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
