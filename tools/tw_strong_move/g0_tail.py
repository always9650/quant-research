"""G0 follow-up -- is the multi-day momentum effect tail-only? Ran 2026-09-08.

For mom20 / mom60 / hi250 at H in 10/20/40: k-sweep (5..100) with per-fold
net %/yr, per-trade (slot-day) distribution of the top-10, decile curve of
H-return relative to pool EW, top-5/2/1% tail, and day-portfolio hit rate.

    uv run python tools/tw_strong_move/g0_tail.py
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from tools.tw_strong_move.common import (ANN, MIN_NAMES, fwd_ret, load_panels, net_yr,
                                         signals)
from tools.tw_xsec.common import LEGACY_POOL, pool_mask
from tools.tw_xsec.folds import dev_index, folds

CARRIERS = ("mom20", "mom60", "hi250")
KS = (5, 10, 20, 50, 100)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exec", default=None)
    ap.add_argument("--cache", default=None)
    ap.add_argument("--hs", default="10,20,40")
    a = ap.parse_args()
    kw = {k: v for k, v in (("exec_pkl", a.exec), ("cache", a.cache)) if v}
    p, ex = load_panels(**kw)
    ok = pool_mask(p, ex, "aprime", fixes=LEGACY_POOL)
    dev = dev_index(p.adj_close.index)
    fd = [dev[f.test] for f in folds(len(dev))]
    ac, buy = p.adj_close, ex["vwpc"]
    day_ok = ok.sum(axis=1).ge(MIN_NAMES)
    sig = {k: v for k, v in signals(p, ex, same_track=False).items() if k in CARRIERS}
    m = lambda s, d: s.reindex(d).mean()  # noqa: E731

    for H in (int(h) for h in a.hs.split(",")):
        R = fwd_ret(buy, ac, H)
        ew = R.where(ok).mean(axis=1)
        b = R["0050"]
        print(f"\n######## H={H}  pool EW per-fold net%/yr: "
              + " ".join(f"{net_yr(m(ew, d), H):+6.1f}" for d in fd)
              + "   0050: " + " ".join(f"{m(b, d)*ANN/H*100:+6.1f}" for d in fd))
        for name, s in sig.items():
            sp = s.where(ok)
            rk = sp.rank(axis=1, ascending=False, method="first")
            pct = sp.rank(axis=1, pct=True)
            print(f"\n--- {name} ---")
            print("  k-sweep (net %/yr): " + "  ".join(
                f"k={k}: pooled {net_yr(m(R.where(rk.le(k) & day_ok.to_numpy()[:, None]).mean(axis=1), dev), H):+6.1f} folds["
                + " ".join(f"{net_yr(m(R.where(rk.le(k)).mean(axis=1), d), H):+6.1f}" for d in fd) + "]"
                for k in KS))
            M = rk.le(10) & day_ok.to_numpy()[:, None]
            x = R.where(M).loc[dev].stack()
            rel = R.sub(ew, axis=0).where(M).loc[dev].stack()
            print(f"  top-10 per-trade H-ret: mean {x.mean()*1e4:+7.1f} med {x.median()*1e4:+7.1f} "
                  f"q1 {x.quantile(.25)*1e4:+7.1f} q3 {x.quantile(.75)*1e4:+7.1f} %pos {(x>0).mean():.2f}  "
                  f"| rel-to-pool med {rel.median()*1e4:+6.1f} %beat-pool {(rel>0).mean():.2f}  n={len(x)}")
            dec = np.ceil(pct * 10).clip(1, 10)
            rel_all = R.sub(ew, axis=0)
            cur = [m(rel_all.where(dec.eq(d)).mean(axis=1), dev) * 1e4 for d in range(1, 11)]
            top = [m(rel_all.where(pct.ge(q)).mean(axis=1), dev) * 1e4 for q in (0.95, 0.98, 0.99)]
            print("  decile curve (rel bps): " + " ".join(f"{v:+6.0f}" for v in cur)
                  + f"   top5% {top[0]:+5.0f} top2% {top[1]:+5.0f} top1% {top[2]:+5.0f}")
            dp = (R.where(M).mean(axis=1) - ew).reindex(dev).dropna()
            print(f"  day-portfolio vs pool: %days>0 {(dp>0).mean():.2f}  med {dp.median()*1e4:+6.1f}bps  per fold %days>0: "
                  + " ".join(f"{(dp.reindex(d).dropna()>0).mean():.2f}" for d in fd))


if __name__ == "__main__":
    main()
