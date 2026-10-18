"""G0 -- holding-period sweep (design.md §5 G0). Ran 2026-09-08.

Decision at 13:00(t); buy pm-window VWAP of day t; exit pm-window VWAP of day
t+H for H in 1/5/10/20/40/60. Zero-parameter carriers only (common.signals).
Companions per cell: pool EW, random-k null (200 draws, p50/p95, per fold),
0050 same window UNMASKED, cost 58.5 bps amortised 245/H, overnight/intraday
leg decomposition, whole-cross-section rank IC and D10-D1 spread.
DEV only (<2025); per-fold = the 4 TEST slices of tools/tw_xsec/folds.py.

    uv run python tools/tw_strong_move/g0_hsweep.py \
        --out autoresearch/tw_stock_strong_move/reports/g0_hsweep.tsv
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd

from tools.tw_strong_move.common import (LEGACY_POOL, ANN, MIN_NAMES, PRIMARY_COST_BPS, fwd_ret,
                                         load_panels, net_yr, random_topk_null,
                                         signals, top_k)
from tools.tw_xsec.folds import dev_index, folds

HS = (1, 5, 10, 20, 40, 60)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exec", default=None)
    ap.add_argument("--cache", default=None)
    ap.add_argument("--out", default="autoresearch/tw_stock_strong_move/reports/g0_hsweep.tsv")
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--draws", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    K, rng = a.k, np.random.default_rng(a.seed)

    t0 = time.time()
    kw = {k: v for k, v in (("exec_pkl", a.exec), ("cache", a.cache)) if v}
    p, ex = load_panels(**kw)
    from tools.tw_xsec.common import pool_mask
    ok = pool_mask(p, ex, "aprime", fixes=LEGACY_POOL)
    idx = p.adj_close.index
    dev = dev_index(idx)
    F = folds(len(dev))
    fold_days = [dev[f.test] for f in F]
    print(f"loaded {p.adj_close.shape} in {time.time()-t0:.0f}s; DEV {len(dev)} days "
          f"{dev[0].date()}..{dev[-1].date()}", flush=True)

    buy, ac, ao = ex["vwpc"], p.adj_close, p.adj_open
    cs_on = (ao / ac.shift(1) - 1.0).fillna(0).cumsum()      # overnight legs
    cs_in = (ac / ao - 1.0).fillna(0).cumsum()               # intraday legs
    sig = signals(p, ex, same_track=False)
    n_pool = ok.sum(axis=1)
    day_ok = n_pool.ge(MIN_NAMES)
    stat = lambda s, d: float(s.reindex(d).dropna().mean()) if s.reindex(d).notna().any() else np.nan  # noqa: E731

    rows = []
    for H in HS:
        R = fwd_ret(buy, ac, H)
        Rp = R.where(ok)
        pool_ew = Rp.mean(axis=1)
        b0050 = R["0050"] if "0050" in R.columns else pd.Series(np.nan, index=idx)
        on_H, in_H = cs_on.shift(-H) - cs_on, cs_in.shift(-H) - cs_in
        dev_days = dev[day_ok.reindex(dev).fillna(False).to_numpy()]
        Rd = Rp.loc[dev_days]
        nul = random_topk_null(Rd.to_numpy(), ok.loc[dev_days].to_numpy(), K, a.draws, rng)
        null_all = np.nanmean(nul, axis=1)
        null95_fold = {f.k: float(np.percentile(np.nanmean(nul[:, dev_days.isin(fd)], axis=1), 95))
                       for f, fd in zip(F, fold_days)}
        for name, s in sig.items():
            M = top_k(s, ok, K) & day_ok.to_numpy()[:, None]
            r = R.where(M).mean(axis=1)
            g_dev = stat(r, dev_days)
            g_folds = [stat(r, d) for d in fold_days]
            b_folds = [stat(b0050, d) for d in fold_days]
            ic = s.where(ok).loc[dev_days].rank(axis=1).corrwith(Rd.rank(axis=1), axis=1)
            dec = s.where(ok).rank(axis=1, pct=True)
            spread = R.where(dec.ge(0.9)).mean(axis=1) - R.where(dec.le(0.1)).mean(axis=1)
            rows.append(dict(
                H=H, signal=name, k=K,
                gross_bps=g_dev * 1e4, pool_ew_bps=stat(pool_ew, dev_days) * 1e4,
                b0050_bps=stat(b0050, dev_days) * 1e4,
                null50_bps=float(np.percentile(null_all, 50)) * 1e4,
                null95_bps=float(np.percentile(null_all, 95)) * 1e4,
                net_yr=net_yr(g_dev, H), pool_net_yr=net_yr(stat(pool_ew, dev_days), H),
                b0050_yr=stat(b0050, dev_days) * ANN / H * 100,
                **{f"net_f{f.k}": net_yr(g, H) for f, g in zip(F, g_folds)},
                net_fold_med=float(np.median([net_yr(g, H) for g in g_folds])),
                net_fold_min=float(np.min([net_yr(g, H) for g in g_folds])),
                folds_beat_null=int(sum(g > null95_fold[f.k] for g, f in zip(g_folds, F))),
                folds_beat_0050=int(sum(net_yr(g, H) > b * ANN / H * 100
                                        for g, b in zip(g_folds, b_folds))),
                on_bps=stat(on_H.where(M).mean(axis=1), dev_days) * 1e4,
                in_bps=stat(in_H.where(M).mean(axis=1), dev_days) * 1e4,
                ic=float(ic.mean()), ic_pos=float((ic > 0).mean()),
                ic_t=float(ic.mean() / ic.std() * np.sqrt(len(ic))),
                d10_spread_bps=stat(spread, dev_days) * 1e4,
            ))
        print(f"H={H} done {time.time()-t0:.0f}s", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(a.out, sep="\t", index=False)
    pd.set_option("display.width", 250)
    print(f"\npool median names/day {int(n_pool.reindex(dev).median())}  cost {PRIMARY_COST_BPS} bps  k={K}")
    for key in ("net_yr", "net_fold_min", "ic", "folds_beat_0050"):
        print(f"\n=== {key} by H ===")
        print(df.pivot(index="signal", columns="H", values=key)
              .to_string(float_format=lambda x: f"{x:+8.3f}" if key == "ic" else f"{x:+7.1f}"))


if __name__ == "__main__":
    main()
