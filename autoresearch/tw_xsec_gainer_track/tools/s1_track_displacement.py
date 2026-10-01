"""TWD-LBL-005 §4: the 13:00 gainers board on two price tracks.

One axis only. The board's denominator moves from `tw_daily.bars`'s
`raw_close(t-1)` (an ex-dividend-adjusted track, L-OP07) to the 1min track's
previous close (`px_last`, RAW) so that numerator and denominator sit on the
same track (L-TSM12). Label, cost book, null protocol and fold geometry are
the parent's, verbatim.

The fix touches two call sites in `tools/tw_xsec/common.py`, so the readings
are reported as a 2x2 rather than one number: the board denominator and the
`locked_at_1300` pool gate can each be on either track.

    A  coverage + K1 validity (the +-10% daily limit as a mechanical test)
    B  locked_at_1300 on both tracks -> pool membership
    C  board name overlap  <- the K2 cheap gate
    D  arm economics: V leg, cost ladder, fold median / Q1, random-k null
    E  frozen predictions P1-P4 and kill conditions K1/K2

DEV only. The frozen span is never requested (L-TWX09, folds.py speed bump).

    uv run --no-sync python -m autoresearch.tw_xsec_gainer_track.tools.s1_track_displacement \
        --exec $HOME/hh102/cache/tw_xsec_exec.pkl --out <dir>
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

from tools.tw_xsec import folds as F  # noqa: E402
from tools.tw_xsec.build_exec import to_panels  # noqa: E402
from tools.tw_xsec.common import (COST_TIERS, LIMIT_UP_PCT, Panels,  # noqa: E402
                                  get_engine, load_daily_panels)
from tools.tw_xsec.g0_census import align  # noqa: E402

# Day-trade ladder (design §4: halved transaction tax). Carried for the record;
# see §E on why a 13:00-decision arm cannot spend it.
DAYTRADE_TIERS = {"no_discount": 43.5, "disc_60pct": 32.1, "disc_28pct": 23.0}

# Taiwan's daily price limit is +-10%. A board gain outside it is not a market
# move, it is a broken denominator -- this is the K1 test.
LIMIT_TOL = 0.105


def load(exec_pkl: str, start: str) -> tuple[Panels, dict, pd.DataFrame]:
    raw = pd.read_pickle(exec_pkl)
    ex = to_panels(raw)
    # px_last is in the exec frame but not in to_panels()'s key list; it is the
    # 1min track's last print of the day, i.e. exactly what
    # Datas/tw_min_close_panel.pkl["last"] holds (HH-101 s1 established this).
    ex["px_last"] = raw.pivot_table(index="d", columns="sym", values="px_last")
    p = load_daily_panels(start, engine=get_engine())
    p, ex = align(p, ex)
    return p, ex, ex["px_last"]


def denominators(p: Panels, ex: dict) -> dict[str, pd.DataFrame]:
    return {"cross": p.raw_close.shift(1), "same": ex["px_last"].shift(1)}


def gain_1300(ex: dict, den: pd.DataFrame) -> pd.DataFrame:
    """The 13:00 board score: last print at or before 13:00 over prev close."""
    return ex["p1300"] / den - 1.0


def locked(ex: dict, den: pd.DataFrame) -> pd.DataFrame:
    """common.py locked_at_1300 with the denominator parameterised."""
    up = gain_1300(ex, den)
    return (up.ge(LIMIT_UP_PCT) & ex["p1300"].ge(ex["hi1300"] * 0.999)).fillna(False)


def pool(p: Panels, ex: dict, den: pd.DataFrame) -> pd.DataFrame:
    """aprime pool (common.py pool_mask) with the lock gate's track parameterised."""
    liq = p.turnover.rolling(20).median()
    hyg = (p.volume.gt(0) & p.raw_close.ge(5.0) & liq.ge(2e7)
           & p.raw_return.notna())
    ok = hyg & ex["vw30"].notna() & ex["vw15"].notna() & ex["vwpc"].notna()
    has = ex["v_day"].notna().astype(float)
    complete = has.rolling(20, min_periods=20).sum().ge(20)
    return ok & complete & ~locked(ex, den)


def top_k(score: pd.DataFrame, msk: pd.DataFrame, k: int) -> pd.DataFrame:
    return score.where(msk).rank(axis=1, ascending=False, method="first").le(k)


def ew(sel: pd.DataFrame, R: pd.DataFrame) -> pd.Series:
    """Equal-weight basket return per day, days with no name dropped."""
    x = R.where(sel & R.notna())
    n = x.notna().sum(axis=1)
    return (x.sum(axis=1) / n.replace(0, np.nan))


def fold_stats(s: pd.Series, dev: pd.DatetimeIndex, fl: list) -> dict:
    per = [float(np.nanmean(s.reindex(dev[f.test]).to_numpy(dtype=float)) * 1e4)
           for f in fl]
    return {"folds": [round(x, 2) for x in per],
            "med": round(float(np.median(per)), 2),
            "q1": round(float(sorted(per)[1]), 2),   # 2nd lowest of 4 = Q1
            "mean": round(float(np.nanmean(s.reindex(dev).to_numpy(dtype=float)) * 1e4), 2)}


def random_k_null(msk: pd.DataFrame, R: pd.DataFrame, k: int,
                  dev: pd.DatetimeIndex, fl: list, draws: int, seed: int) -> dict:
    """Same-k random selection from the same pool -- the parent's §B null."""
    rng = np.random.default_rng(seed)
    live = (msk & R.notna()).reindex(dev)
    Rv = R.reindex(dev).to_numpy(dtype=float)
    av = live.to_numpy()
    avail = [np.flatnonzero(av[i]) for i in range(av.shape[0])]
    meds = []
    for _ in range(draws):
        pick = np.zeros_like(av)
        for i, idx in enumerate(avail):
            if idx.size:
                pick[i, rng.choice(idx, size=min(k, idx.size), replace=False)] = True
        tot = np.where(pick, Rv, 0.0).sum(axis=1)
        cnt = pick.sum(axis=1)
        s = pd.Series(np.divide(tot, cnt, out=np.full_like(tot, np.nan),
                                where=cnt > 0), index=dev)
        meds.append(fold_stats(s, dev, fl)["med"])
    return {"p5": round(float(np.percentile(meds, 5)), 2),
            "p50": round(float(np.percentile(meds, 50)), 2),
            "p95": round(float(np.percentile(meds, 95)), 2)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exec", dest="exec_pkl", required=True)
    ap.add_argument("--out", required=True, help="report directory")
    ap.add_argument("--start", default="2015-01-01")
    ap.add_argument("--draws", type=int, default=200)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--ks", default="1,10")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    KS = [int(x) for x in a.ks.split(",")]
    rec: dict = {"ks": KS, "draws": a.draws, "seed": a.seed}

    p, ex, pxl = load(a.exec_pkl, a.start)
    den = denominators(p, ex)
    idx = p.raw_close.index
    dev = F.dev_index(idx)
    fl = F.folds(len(dev))
    rec["sample"] = {"days": len(idx), "symbols": int(p.raw_close.shape[1]),
                     "first": str(idx.min().date()), "last": str(idx.max().date()),
                     "dev_days": len(dev), "dev_first": str(dev[0].date()),
                     "dev_last": str(dev[-1].date()),
                     "fold_test": [[str(dev[f.test][0].date()), str(dev[f.test][-1].date())]
                                   for f in fl]}
    print(f"sample {len(idx)}d x {p.raw_close.shape[1]} syms "
          f"{idx.min().date()}..{idx.max().date()};  DEV {len(dev)}d "
          f"{dev[0].date()}..{dev[-1].date()}  [{time.time()-t0:.0f}s]", flush=True)

    # ── A. coverage and the +-10% limit test (K1) ───────────────────────────
    print("\n=== A. denominator coverage and the +-10% daily-limit test ===", flush=True)
    have_num = ex["p1300"].notna()
    rows = []
    for tag, d in den.items():
        g = gain_1300(ex, d).where(have_num)
        viol = g.abs().gt(LIMIT_TOL)
        by_year = pd.DataFrame({"cells": g.notna().sum(axis=1),
                                "viol": viol.sum(axis=1)}).groupby(idx.year).sum()
        for y, r in by_year.iterrows():
            rows.append({"track": tag, "year": int(y), "cells": int(r.cells),
                         "viol": int(r.viol),
                         "viol_pct": round(100.0 * r.viol / max(r.cells, 1), 3)})
    viol_df = pd.DataFrame(rows)
    rec["A_limit_violation"] = viol_df.to_dict("records")
    pv = viol_df.pivot(index="year", columns="track", values="viol_pct")
    print(pv.to_string(float_format=lambda x: f"{x:8.3f}"))

    ratio = (den["same"] / den["cross"]).where(have_num)
    med_by_year = ratio.stack().groupby(lambda i: i[0].year).median()
    rec["A_same_over_cross_median_by_year"] = {int(k): round(float(v), 5)
                                               for k, v in med_by_year.items()}
    print("\nmedian(same/cross) by year:")
    print(med_by_year.to_string(float_format=lambda x: f"{x:8.4f}"))

    cov = {"num_cells": int(have_num.sum().sum()),
           "cross_den_present": int((have_num & den["cross"].notna()).sum().sum()),
           "same_den_present": int((have_num & den["same"].notna()).sum().sum())}
    cov["same_only_missing"] = int((have_num & den["cross"].notna()
                                    & den["same"].isna()).sum().sum())
    rec["A_coverage"] = cov
    print(f"\ncoverage {cov}")

    # ── B. locked_at_1300 on both tracks ────────────────────────────────────
    print("\n=== B. locked_at_1300 and pool membership ===", flush=True)
    lk = {t: locked(ex, d) for t, d in den.items()}
    pl = {t: pool(p, ex, d) for t, d in den.items()}
    rows = []
    for y, sub in pd.Series(idx.year, index=idx).groupby(lambda i: i.year):
        sl = sub.index
        rows.append({
            "year": int(y),
            "lock_cross": int(lk["cross"].loc[sl].sum().sum()),
            "lock_same": int(lk["same"].loc[sl].sum().sum()),
            "lock_cross_only": int((lk["cross"] & ~lk["same"]).loc[sl].sum().sum()),
            "lock_same_only": int((lk["same"] & ~lk["cross"]).loc[sl].sum().sum()),
            "pool_cross": int(pl["cross"].loc[sl].sum().sum()),
            "pool_same": int(pl["same"].loc[sl].sum().sum()),
        })
    lock_df = pd.DataFrame(rows)
    lock_df["pool_delta_pct"] = (100.0 * (lock_df.pool_same - lock_df.pool_cross)
                                 / lock_df.pool_cross.replace(0, np.nan)).round(3)
    rec["B_lock_by_year"] = lock_df.to_dict("records")
    print(lock_df.to_string(index=False))
    for t in den:
        print(f"  mean pool names/day [{t}]: "
              f"{float(pl[t].reindex(dev).sum(axis=1).mean()):.1f}")
    rec["B_pool_names_per_day"] = {t: round(float(pl[t].reindex(dev).sum(axis=1).mean()), 3)
                                   for t in den}

    # ── C. board name overlap -- the K2 cheap gate ──────────────────────────
    print("\n=== C. 13:00 board name overlap (K2 cheap gate) ===", flush=True)
    ov_rows = []
    for k in KS:
        for ptag in ("cross", "same"):
            sx = top_k(gain_1300(ex, den["cross"]), pl[ptag], k).reindex(dev)
            ss = top_k(gain_1300(ex, den["same"]), pl[ptag], k).reindex(dev)
            inter = (sx & ss).sum(axis=1)
            uni = (sx | ss).sum(axis=1)
            both_live = (sx.sum(axis=1) > 0) & (ss.sum(axis=1) > 0)
            ov_rows.append({
                "k": k, "pool": ptag,
                "jaccard_mean": round(float((inter / uni.replace(0, np.nan))[both_live].mean()), 4),
                "overlap_share": round(float(inter[both_live].sum() / sx.sum(axis=1)[both_live].sum()), 4),
                "days": int(both_live.sum()),
            })
    ov_df = pd.DataFrame(ov_rows)
    rec["C_board_overlap"] = ov_df.to_dict("records")
    print(ov_df.to_string(index=False))

    # ── D. arm economics on the V leg ───────────────────────────────────────
    print("\n=== D. arm economics (V leg: buy 13:00-13:25(t), sell 09:01-09:15(t+1)) ===",
          flush=True)
    R = ex["vw15"].shift(-1) / ex["vwpc"] - 1.0
    arm_rows = []
    series: dict[str, pd.Series] = {}
    for k in KS:
        for btag in ("cross", "same"):
            for ptag in ("cross", "same"):
                sel = top_k(gain_1300(ex, den[btag]), pl[ptag], k)
                s = ew(sel, R)
                series[f"k{k}_board-{btag}_pool-{ptag}"] = s
                st = fold_stats(s, dev, fl)
                row = {"k": k, "board": btag, "pool": ptag,
                       "gross_med": st["med"], "gross_q1": st["q1"],
                       "gross_mean": st["mean"], "folds": st["folds"],
                       "n_day": round(float(sel.reindex(dev).sum(axis=1).mean()), 2)}
                for lab, c in COST_TIERS.items():
                    row[f"net{c:.1f}_med"] = round(st["med"] - c, 2)
                    row[f"net{c:.1f}_q1"] = round(st["q1"] - c, 2)
                arm_rows.append(row)
    arm_df = pd.DataFrame(arm_rows)
    rec["D_arms"] = arm_df.to_dict("records")
    print(arm_df.to_string(index=False))

    print("\n  random-k null (same pool, same k):", flush=True)
    nulls = {}
    for k in KS:
        for ptag in ("cross", "same"):
            n = random_k_null(pl[ptag], R, k, dev, fl, a.draws, a.seed)
            nulls[f"k{k}_pool-{ptag}"] = n
            print(f"   k={k} pool={ptag}: gross p5/p50/p95 "
                  f"{n['p5']:+.2f} / {n['p50']:+.2f} / {n['p95']:+.2f}", flush=True)
    rec["D_null"] = nulls

    # ── F. the xboard100 label (L-TWX06's own label) ────────────────────────
    # P2 wanted the hit@1 multiple, which needs the GBDT selector and therefore
    # us_daily.pkl (share-only, unreachable here). The label itself needs
    # neither, and the fix reaches it through exactly one term: `buyable`.
    print("\n=== F. xboard100 label sensitivity (selector-free part of P2) ===",
          flush=True)
    p_full = load_daily_panels(a.start, engine=get_engine())
    rr_next = p_full.raw_return.shift(-1)
    hyg_next = p_full.hygiene_mask().shift(-1).fillna(False).astype(bool)
    on_board = (rr_next.where(hyg_next).rank(axis=1, ascending=False, method="first")
                .le(100).reindex(index=idx, columns=p.raw_close.columns).fillna(False))
    unb = (p.raw_return.ge(LIMIT_UP_PCT)
           & ex["ppc"].ge(p.raw_high * 0.999)).fillna(False)
    lab = {t: (on_board & ~unb.astype(bool) & ~lk[t]).astype(bool) for t in den}
    rows = []
    for y in sorted(set(idx.year)):
        sl = idx[idx.year == y]
        rows.append({"year": int(y),
                     "pos_cross": int(lab["cross"].loc[sl].sum().sum()),
                     "pos_same": int(lab["same"].loc[sl].sum().sum()),
                     "on_board": int(on_board.loc[sl].sum().sum())})
    lab_df = pd.DataFrame(rows)
    lab_df["pos_delta_pct"] = (100.0 * (lab_df.pos_same - lab_df.pos_cross)
                               / lab_df.pos_cross.replace(0, np.nan)).round(3)
    rec["F_xboard100_label"] = lab_df.to_dict("records")
    print(lab_df.to_string(index=False))
    # in-pool base rate: the denominator of any hit@k multiple
    for t in den:
        inpool = (lab[t] & pl[t]).reindex(dev)
        rec.setdefault("F_base_rate", {})[t] = {
            "label_names_per_day": round(float(inpool.sum(axis=1).mean()), 4),
            "pool_names_per_day": round(float(pl[t].reindex(dev).sum(axis=1).mean()), 2),
            "base_rate": round(float(inpool.sum(axis=1).sum()
                                     / pl[t].reindex(dev).sum(axis=1).sum()), 6)}
        print(f"  [{t}] in-pool xboard100 names/day "
              f"{rec['F_base_rate'][t]['label_names_per_day']:.3f}  "
              f"base rate {rec['F_base_rate'][t]['base_rate']:.5f}")
    lab_df.to_csv(os.path.join(a.out, "s1_xboard100_label.tsv"), sep="\t", index=False)

    # ── E. frozen predictions ───────────────────────────────────────────────
    print("\n=== E. frozen predictions and kill conditions ===", flush=True)
    g = arm_df.set_index(["k", "board", "pool"])
    disp = {}
    for k in KS:
        for ptag in ("cross", "same"):
            d_gross = (g.loc[(k, "same", ptag), "gross_med"]
                       - g.loc[(k, "cross", ptag), "gross_med"])
            disp[f"k{k}_pool-{ptag}"] = round(float(d_gross), 2)
    # the full §4 change: both call sites move together
    for k in KS:
        disp[f"k{k}_full_fix"] = round(float(g.loc[(k, "same", "same"), "gross_med"]
                                             - g.loc[(k, "cross", "cross"), "gross_med"]), 2)
    rec["E_displacement_bps"] = disp
    print(f"  displacement (gross fold-median, bps; cost-invariant): {disp}")

    v = pv.reindex(columns=["cross", "same"])
    y2019 = float(v.loc[2019, "same"]) if 2019 in v.index else float("nan")
    rest = float(v.loc[[y for y in v.index if 2020 <= y <= 2024], "same"].mean())
    rec["E_K1"] = {"same_viol_pct_2019": round(y2019, 4),
                   "same_viol_pct_2020_24_mean": round(rest, 4),
                   "gap_pp": round(y2019 - rest, 4),
                   "fired": bool(y2019 - rest > 5.0)}
    print(f"  K1 (2019 vs 2020-24 limit-violation gap, same track): {rec['E_K1']}")

    main_disp = max(abs(v2) for v2 in [disp[f"k{k}_full_fix"] for k in KS])
    rec["E_K2"] = {"max_abs_displacement_bps": round(float(main_disp), 2),
                   "fired": bool(main_disp < 10.0)}
    print(f"  K2 (displacement < 10 bps): {rec['E_K2']}")
    rec["E_P4_note"] = ("net@43.5 is the day-trade ladder; a 13:00-decision arm "
                        "has no same-day exit window in this instrument (the "
                        "13:30 close auction is excluded by the parent's "
                        "execution constraint), so P4 is evaluated on the V leg "
                        "against the same-k random null instead.")
    rec["daytrade_tiers_unused"] = DAYTRADE_TIERS

    # ── persist ─────────────────────────────────────────────────────────────
    with open(os.path.join(a.out, "s1_raw.json"), "w") as f:
        json.dump(rec, f, indent=1, sort_keys=True)
    viol_df.to_csv(os.path.join(a.out, "s1_limit_violation.tsv"), sep="\t", index=False)
    lock_df.to_csv(os.path.join(a.out, "s1_lock_pool.tsv"), sep="\t", index=False)
    ov_df.to_csv(os.path.join(a.out, "s1_board_overlap.tsv"), sep="\t", index=False)
    arm_df.to_csv(os.path.join(a.out, "s1_arms.tsv"), sep="\t", index=False)
    pd.DataFrame(series).to_pickle(os.path.join(a.out, "s1_series.pkl"))
    print(f"\n   wrote {a.out}  total {time.time()-t0:.0f}s")
    print("   DEV only. FROZEN + 4 TEST faces untouched.")


if __name__ == "__main__":
    main()
