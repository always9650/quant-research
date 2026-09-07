"""well_gen7 P2 supplement — abst_fomc (calendar-only) robustness: ex-2021 shuffled null, per-year avoided loss, window variants,
and per-decision-type (hike / hold / cut) breakdown of the avoided segments. Dev only. Output: reports/p2_main/supp.tsv"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
from wg7_common import *                                                     # noqa
from wg7_p2_econ import basket, shuffle_null
from tools.well_gen.wf1_run import MAKER, sharpe

def main():
    rng = np.random.default_rng(0); P = load_daily(); seg = load_w1_segments()
    S = seg[seg.ts >= pd.Timestamp("2021-01-01")].reset_index(drop=True)          # same window as P2 (WF valid folds)
    sig, vs = S.sig1.to_numpy().astype(float), S.vol_size.to_numpy(); bpos = sig * vs
    rows = []
    fomc = pd.read_csv(ROOT / "Datas" / "FOMC_events.csv", parse_dates=["announce_date"]); dec = dict(zip(fomc.announce_date.dt.normalize(), fomc.decision))
    for name, rels in (("D-1..D0", (-1, 0)), ("D0", (0,)), ("D-1", (-1,)), ("D-1..D+1", (-1, 0, 1)), ("D0..D+1", (0, 1)), ("D-2..D+2", (-2, -1, 0, 1, 2))):
        keep = (~np.asarray(fomc_window_mask(pd.DatetimeIndex(S.day), P["cal"], rels))).astype(float)
        b = basket(S, bpos, MAKER)[0]; o = basket(S, bpos * keep, MAKER)[0]
        nb = shuffle_null(S, bpos, keep, 300, rng)
        m21 = b.index.year != 2021
        # ex-2021 null: same shuffle, Sharpe computed ex-2021
        sym = S.sym.to_numpy(); groups = {s: np.where(sym == s)[0] for s in np.unique(sym)}; nb21 = []
        for _ in range(300):
            k2 = keep.copy()
            for s, ix in groups.items(): k2[ix] = keep[ix][rng.permutation(len(ix))]
            oo = basket(S, bpos * k2, MAKER)[0]; nb21.append(sharpe(oo[m21]) - sharpe(b[m21]))
        r = dict(window=name, days_removed=int((keep == 0).sum() / 9), dSharpe=sharpe(o) - sharpe(b), null_p95=float(np.percentile(nb, 95)),
                 dSharpe_ex2021=sharpe(o[m21]) - sharpe(b[m21]), null_p95_ex2021=float(np.percentile(nb21, 95)))
        # avoided P&L per year (bps/yr of basket) inside the window
        inside = basket(S, bpos * (1 - keep), MAKER)[0]
        r["avoided_bps_per_year"] = {int(y): round(float(s.sum() * 1e4), 0) for y, s in inside.groupby(inside.index.year)}
        rows.append(r); print(r, flush=True)
    # per decision type, window D-1..D0, w1v2 positions
    keep = (~np.asarray(fomc_window_mask(pd.DatetimeIndex(S.day), P["cal"], (-1, 0)))).astype(float)
    S2 = S.assign(net=bpos * S.seg_fwd - np.abs(bpos - pd.Series(bpos).groupby(S.sym).shift(1).fillna(0).to_numpy()) * MAKER - bpos * S.fund_sum)
    S2 = S2[keep == 0].copy(); ev = pd.DatetimeIndex(P["cal"]["fomc"])
    S2["E"] = [min([e for e in ev if e >= d], default=pd.NaT) for d in S2.day]; S2["decision"] = S2.E.map(dec)
    by = S2.groupby("decision").net.agg(["count", "mean", "median"]); by["mean_bps"] = by["mean"] * 1e4; by["median_bps"] = by["median"] * 1e4
    print(by[["count", "mean_bps", "median_bps"]])
    out = OUTD / "reports" / "p2_main"; pd.DataFrame(rows).to_csv(out / "supp.tsv", sep="\t", index=False); by.to_csv(out / "supp_decision.tsv", sep="\t")

if __name__ == "__main__": main()
