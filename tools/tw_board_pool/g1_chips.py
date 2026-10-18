"""G1 -- the four pre-registered chips arms (design.md §5), G1 accounting.

Arms, all ranked on `chips.daily` shifted one TRADING day (T86 for day t-1 is
published that evening, so it is legal for a pm buy on day t):

    foreign          foreign_net / 20d median volume        P-BP-01, P-BP-02
    trust            trust_net   / 20d median volume        P-BP-04
    mom20            zero-parameter control, re-scored on the SAME face
    mom20_x_foreign  cross-sectional rank sum of the two    P-BP-03

`mom20_x_foreign` is a rank SUM rather than "top-50 by mom20 then top-10 by
foreign" because the latter smuggles in a 50 that nobody pre-registered. Rank
sum is the parameter-free reading of "both conditions".

Accounting is tw_strong_move G1's main cell verbatim: pool `aprime` (ETF
excluded), k=10, H=20, decision 13:00(t), buy pm-VWAP(t) -> exit pm-VWAP(t+H),
sticky + 0.5 x rspc slippage per leg + 58.5 bps, PURGE 41, four DEV folds.

Two nulls, because L-TSM14 is the lesson that cost this line its frozen read:
  random-k    is the arm better than picking k pool names at random?
  roll        is the arm better than ITSELF with the signal circularly rolled?
              a static tilt (always buying the same kind of name) passes the
              first and fails the second.

**Every reading here is in-sample and exploratory** (design §4): DEV 2019-2024
and FROZEN 2025-01..2026-08 are both spent. This generates hypotheses for the
clean faces (post-2026-09-03, Study B's +51 symbols); it declares no gate.

    uv run python -m tools.tw_board_pool.g1_chips \
        --cache Datas/tw_strong_move_panels.pkl
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd
from sqlalchemy import text

from tools.tw_board_pool.common import PROJECT_ROOT  # noqa: F401  (path setup)
from tools.tw_strong_move.common import (MIN_NAMES, fwd_ret, load_panels,
                                         random_topk_null, signals, top_k)
from tools.tw_strong_move.g1_rules import (PURGE, ROLL_OFFSETS, cohort_frames,
                                           day_net, fold_stats)
from tools.tw_xsec.common import LEGACY_POOL, PRIMARY_COST_BPS, get_engine, norm_symbol, pool_mask
from tools.tw_xsec.folds import dev_index, folds

H, K = 20, 10


def chips_panel(p, col: str, engine=None) -> pd.DataFrame:
    """(date x sym) net flow in `col`, normalised by 20d median volume and
    lagged one trading day. Both numerator and denominator end at t-1."""
    engine = engine or get_engine()
    df = pd.read_sql(text(f"SELECT date, symbol, {col} FROM chips.daily"), engine)
    df["date"] = pd.to_datetime(df.date)
    df["sym"] = df.symbol.map(norm_symbol)
    x = df.pivot_table(index="date", columns="sym", values=col, aggfunc="sum")
    x = x.reindex(index=p.adj_close.index, columns=p.adj_close.columns)
    v20 = p.volume.rolling(20).median().replace(0, np.nan)
    return (x / v20).replace([np.inf, -np.inf], np.nan).shift(1)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", default=None)
    ap.add_argument("--out", default="autoresearch/tw_stock_board_pool/reports/g1_chips.tsv")
    ap.add_argument("--draws", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    t0 = time.time()

    p, ex = load_panels(**({"cache": a.cache} if a.cache else {}))
    eng = get_engine()
    ok = pool_mask(p, ex, "aprime", fixes=LEGACY_POOL)
    etf = pd.Index(p.adj_close.columns).str.startswith("00")
    ok = ok & pd.DataFrame(np.tile(~etf, (len(ok), 1)),
                           index=ok.index, columns=ok.columns)
    buy, ac, rspc = ex["vwpc"], p.adj_close, ex["rspc"]
    R = fwd_ret(buy, ac, H)
    Rp = R.where(ok)

    dev = dev_index(p.adj_close.index)
    F = folds(len(dev), PURGE)
    fold_days = [dev[f.test] for f in F]
    day_ok = ok.sum(axis=1).ge(MIN_NAMES)
    dev_ok = dev[day_ok.reindex(dev).fillna(False).to_numpy()]
    print(f"loaded in {time.time()-t0:.0f}s; DEV {len(dev_ok)} scored days, "
          f"pool {ok.loc[dev_ok].sum(axis=1).mean():.0f} names/day")

    fgn = chips_panel(p, "foreign_net", eng)
    trs = chips_panel(p, "trust_net", eng)
    mom = signals(p, ex, same_track=False)["mom20"]

    def ranks(x):
        return x.where(ok).rank(axis=1, pct=True)

    arms = {
        "foreign": fgn,
        "trust": trs,
        "mom20": mom,
        "mom20_x_foreign": ranks(mom) + ranks(fgn),
    }

    # P-BP-01: whole-cross-section rank IC against the H-day forward return
    print("\n--- P-BP-01: rank IC vs H=20 pm-to-pm return, aprime pool ---")
    ics = {}
    for name in ("foreign", "trust", "mom20"):
        ic = arms[name].where(ok).corrwith(Rp, axis=1, method="spearman")
        ics[name] = float(ic.reindex(dev_ok).mean())
        print(f"  {name:16s} IC {ics[name]:+.4f}")

    rows = []
    for name, sig in arms.items():
        M = top_k(sig, ok, K)
        cf = cohort_frames(R.where(M), M, H, rspc, unbuy=pd.DataFrame(
            False, index=R.index, columns=R.columns))
        s = day_net(cf, PRIMARY_COST_BPS, sticky=True, slippage=True)
        st = fold_stats(s, fold_days, H, rng, boot=False)

        # roll null: the same signal, circularly shifted -- kills static tilt
        roll = []
        for off in ROLL_OFFSETS:
            Ms = top_k(sig.shift(off).fillna(sig.shift(-off)), ok, K)
            cfs = cohort_frames(R.where(Ms), Ms, H, rspc, unbuy=pd.DataFrame(
                False, index=R.index, columns=R.columns))
            ss = day_net(cfs, PRIMARY_COST_BPS, sticky=True, slippage=True)
            roll.append(fold_stats(ss, fold_days, H, rng, boot=False)["folds"])
        roll = np.array(roll)                       # offsets x folds
        roll_p95 = np.percentile(roll, 95, axis=0)
        beats_roll = int((st["folds"] > roll_p95).sum())

        rows.append({
            "arm": name, "ic": round(ics.get(name, float("nan")), 4),
            "med": round(st["med"], 1), "q1": round(st["q1"], 1),
            "folds": " ".join(f"{v:+.0f}" for v in st["folds"]),
            "roll_p95": " ".join(f"{v:+.0f}" for v in roll_p95),
            "beats_roll": f"{beats_roll}/4",
        })
        print(f"  {name:16s} med {st['med']:+7.1f}  Q1 {st['q1']:+7.1f}  "
              f"folds {rows[-1]['folds']}  beats own roll null {beats_roll}/4")

    # shared random-k null (same pool for every arm)
    nul = random_topk_null(Rp.loc[dev_ok].to_numpy(), ok.loc[dev_ok].to_numpy(),
                           K, a.draws, rng)
    nul = nul - PRIMARY_COST_BPS / 1e4 - float(rspc.loc[dev_ok].stack().median())
    ns = pd.DataFrame(nul, columns=dev_ok)
    p95 = float(np.median([np.percentile(
        np.nanmean(ns[d.intersection(dev_ok)].to_numpy(), axis=1) * 245 / H * 100, 95)
        for d in fold_days]))
    print(f"\n  random-k null p95 (median over folds) {p95:+.1f}")

    out = pd.DataFrame(rows)
    out["random_p95"] = round(p95, 1)
    out.to_csv(a.out, sep="\t", index=False)
    print(f"\nwrote {a.out}  ({time.time()-t0:.0f}s)")
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
