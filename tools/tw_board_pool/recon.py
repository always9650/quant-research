"""Board-pool recon: the exchange's own top-100 lists used AS the pool.

Two layers, in this order, because the second is only worth reading if the
first survives:

  A. instrument -- how much of each published board can we actually trade?
     published/day -> in panel -> passes the aprime mask -> and what the drop
     is made of (ETF / OTC / no exec data). This is the selection bias the
     study exists to size; board_recon §3 measured it for the REBUILT boards,
     never for the published ones used as a universe.
  B. econ -- with H=20 / k=10 / mom20 / sticky + slippage / 58.5 bps, the same
     accounting as tw_strong_move G1, what does each board pool pay? Reported
     as pool-EW (hold the whole pool) and carrier (top-10 by mom20), against a
     random-k null, over the four DEV folds.

**Every DEV reading here is in-sample** (L-TWX09 / L-TSM: DEV 2019-2024 and
FROZEN 2025-01..2026-08 are both spent). Section B is EXPLORATORY -- it maps
which board pools are even in the running, and no gate may be declared on it.
The pool-definition axis was formally closed 2026-09-08 (A'-pool-stability);
this reopens it only because the instrument changed (published boards now span
the whole evaluation window), not because the verdict was disputed.

    uv run python -m tools.tw_board_pool.recon \
        --out autoresearch/tw_stock_board_pool/reports/recon.tsv
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd

from tools.tw_board_pool.common import BOARDS, board_members, load_published
from tools.tw_strong_move.common import (MIN_NAMES, fwd_ret, load_panels,
                                         random_topk_null, signals, top_k)
from tools.tw_strong_move.g1_rules import PURGE, cohort_frames, day_net, fold_stats
from tools.tw_xsec.common import LEGACY_POOL, PRIMARY_COST_BPS, pool_mask
from tools.tw_xsec.folds import dev_index, folds
from tools.tw_xsec.g1_baselines import flags

H, K, CARRIER = 20, 10, "mom20"
N_TOP = 100


def churn(m: pd.DataFrame) -> tuple[float, float]:
    """(entries + exits)/day and the share of yesterday's pool that stays."""
    prev = m.shift(1).fillna(False)
    ent = (m & ~prev).sum(axis=1)
    ext = (~m & prev).sum(axis=1)
    n = m.sum(axis=1)
    stay = (m & prev).sum(axis=1) / n.replace(0, np.nan)
    return float((ent + ext).mean()), float(stay.mean())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", default=None)
    ap.add_argument("--n-top", type=int, default=N_TOP)
    ap.add_argument("--out", default="autoresearch/tw_stock_board_pool/reports/recon.tsv")
    ap.add_argument("--draws", type=int, default=200)
    ap.add_argument("--tripwire", action="store_true",
                    help="加跑 shift=0 的漲幅榜（同日榜當池，違反 red line 1）。"
                         "只用來確認 shift=1 真的擋住了洩漏——若兩者讀數相同，"
                         "代表 shift 沒有生效。")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    t0 = time.time()

    p, ex = load_panels(**({"cache": a.cache} if a.cache else {}))
    aprime = pool_mask(p, ex, "aprime", fixes=LEGACY_POOL)
    etf = pd.Index(p.adj_close.columns).str.startswith("00")
    stock = pd.DataFrame(np.tile(~etf, (len(p.adj_close), 1)),
                         index=p.adj_close.index, columns=p.adj_close.columns)
    aprime_s = aprime & stock                 # same ETF rule for every pool
    unbuy = flags(p, ex)["unbuyable"]
    buy, ac, rspc = ex["vwpc"], p.adj_close, ex["rspc"]
    R = fwd_ret(buy, ac, H)
    sig = signals(p, ex, same_track=False)[CARRIER]

    dev = dev_index(p.adj_close.index)
    F = folds(len(dev), PURGE)
    fold_days = [dev[f.test] for f in F]
    print(f"loaded in {time.time()-t0:.0f}s; DEV {len(dev)} days, "
          f"folds " + " ".join(f"f{f.k}={fold_days[i][0].date()}..{fold_days[i][-1].date()}"
                               for i, f in enumerate(F)))

    pub = load_published()
    pools = {"aprime": (aprime_s, None)}
    for name in BOARDS:
        m, cnt = board_members(pub, name, p, a.n_top)
        pools[f"pub_{name}"] = (m & aprime_s, cnt)
    if a.tripwire:
        m0, c0 = board_members(pub, "gain", p, a.n_top, shift=0)
        pools["LEAK_gain_shift0"] = (m0 & aprime_s, c0)
    # the four boards the study is actually about, unioned
    u = pools["pub_turnover"][0] | pools["pub_gain"][0] | pools["pub_pricediff"][0]
    pools["pub_union4"] = (u & aprime_s, None)

    rows = []
    for name, (ok, cnt) in pools.items():
        day_ok = ok.sum(axis=1).ge(MIN_NAMES)
        dev_ok = dev[day_ok.reindex(dev).fillna(False).to_numpy()]
        n_day = float(ok.loc[dev_ok].sum(axis=1).mean())
        ch, stay = churn(ok.loc[dev_ok])
        # how much of this pool the incumbent turnover board already contains
        # -- a board that is 90% the turnover board brings no new universe
        inc = pools["pub_turnover"][0]
        ov = float((ok & inc).loc[dev_ok].sum(axis=1).sum()
                   / max(ok.loc[dev_ok].sum(axis=1).sum(), 1))

        # A. instrument: where the published names went
        pub_d = in_panel = exec_ok = np.nan
        if cnt is not None:
            c = cnt.reindex(dev_ok)
            pub_d = float(c.published.mean())
            in_panel = float(c.in_panel.mean())
            exec_ok = n_day / pub_d if pub_d else np.nan

        # B. econ, same accounting as G1's main cell
        Rp = R.where(ok)
        cf_pool = cohort_frames(Rp, ok, H, rspc, unbuy)
        s_pool = day_net(cf_pool, PRIMARY_COST_BPS, sticky=True, slippage=True)
        M = top_k(sig, ok, K)
        cf = cohort_frames(R.where(M), M, H, rspc, unbuy)
        s_car = day_net(cf, PRIMARY_COST_BPS, sticky=True, slippage=True)
        unb = float(unbuy.where(M).loc[dev_ok].sum(axis=1).sum()
                    / max(M.loc[dev_ok].sum(axis=1).sum(), 1))

        st_pool = fold_stats(s_pool, fold_days, H, rng, boot=False)
        st_car = fold_stats(s_car, fold_days, H, rng, boot=False)

        # random-k null on the SAME accounting: a random pick almost never
        # repeats, so it pays the full round trip plus two slippage legs.
        nul = random_topk_null(Rp.loc[dev_ok].to_numpy(),
                               ok.loc[dev_ok].to_numpy(), K, a.draws, rng)
        nul = nul - PRIMARY_COST_BPS / 1e4 - float(rspc.loc[dev_ok].stack().median())
        nul_s = pd.DataFrame(nul, columns=dev_ok)
        p95 = np.median([np.percentile(
            np.nanmean(nul_s[d.intersection(dev_ok)].to_numpy(), axis=1)
            * 245 / H * 100, 95) for d in fold_days])

        rows.append({
            "pool": name, "days": len(dev_ok), "n_day": round(n_day, 1),
            "published_day": None if cnt is None else round(pub_d, 1),
            "in_panel_day": None if cnt is None else round(in_panel, 1),
            "exec_share": None if cnt is None else round(exec_ok, 3),
            "churn_day": round(ch, 1), "stay": round(stay, 3),
            "in_turnover": round(ov, 3),
            "pool_med": round(st_pool["med"], 1), "pool_q1": round(st_pool["q1"], 1),
            "car_med": round(st_car["med"], 1), "car_q1": round(st_car["q1"], 1),
            "car_folds": " ".join(f"{v:+.0f}" for v in st_car["folds"]),
            "null_p95": round(float(p95), 1),
            "unbuyable_picks": round(unb, 4),
        })
        print(f"  {name:16s} n/day {n_day:6.1f}  exec {exec_ok if cnt is not None else float('nan'):.3f}"
              f"  pool {st_pool['med']:+7.1f}  {CARRIER} k{K} {st_car['med']:+7.1f}"
              f" (Q1 {st_car['q1']:+.1f}, null p95 {p95:+.1f})")

    out = pd.DataFrame(rows)
    out.to_csv(a.out, sep="\t", index=False)
    print(f"\nwrote {a.out}  ({time.time()-t0:.0f}s)")
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
