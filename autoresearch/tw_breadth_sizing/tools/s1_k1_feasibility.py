"""TWD-PTF-001 Stage A -- K1 feasibility gate (design.md §6.2 K1).

The card's cheapest first test: print the breadth quintile x per-year table of
sample days and entry-day cohort returns. If the low-breadth days turn out to be
concentrated in one or two years, the whole card closes here and no sizing or
null is run -- L-TSM13/14 ("magnitude is regime, not alpha") would make any
reading unreadable rather than wrong.

K1 trips when, on the w-valid DEV span, the lowest breadth quintile has
  (a) < 200 days, or
  (b) >= 70% of its days inside <= 2 calendar years.

Nothing here selects anything. The entry-day quintile table is also the
L-TSM06 anchor (Q1 +735 -> Q5 -63 bps on mom60), so this stage doubles as part
of Stage 0's re-measurement.

    uv run python -m autoresearch.tw_breadth_sizing.tools.s1_k1_feasibility \
        --cache Datas/tw_strong_move_panels.pkl
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np
import pandas as pd

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from tools.tw_strong_move.common import MIN_NAMES, fwd_ret, load_panels, signals, top_k
from tools.tw_strong_move.g1_rules import cohort_frames, day_net
from tools.tw_xsec.common import LEGACY_POOL, COST_TIERS, assert_no_lookahead, pool_mask
from tools.tw_xsec.folds import dev_index, folds
from tools.tw_xsec.g1_baselines import flags

CARRIERS = ("mom20", "mom60")
MAIN_K, MAIN_H = 10, 20
PURGE = 41
WARMUP = 250            # expanding-CDF warmup for u(t) (design §4.2)
NQ = 5
K1_MIN_DAYS = 200
K1_YEAR_SHARE = 0.70
K1_MAX_YEARS = 2


def breadth_series(p, ex, ok: pd.DataFrame) -> pd.Series:
    """design §4.1 -- verbatim g2_5_market_gate.gate_vars()['breadth']."""
    mom20 = signals(p, ex, same_track=False)["mom20"]                 # built from adj_close.shift(1)
    b = (mom20.where(ok) > 0).sum(axis=1) / ok.sum(axis=1).replace(0, np.nan)
    fr = b.to_frame()
    fr.attrs["known_at"] = "close_t_minus_1"
    assert_no_lookahead(fr, "pm")
    return b


def causal_u(b: pd.Series, warmup: int = WARMUP) -> pd.Series:
    """Expanding empirical CDF of breadth using ONLY past-and-present values.

    u(t) = #{s <= t : b(s) < b(t)} / #{s <= t}. breadth(t) is known at
    close(t-1), so including it in its own denominator is legal; a full-sample
    quantile would not be (design §7 red line 1).
    """
    v = b.dropna()
    x = v.to_numpy(dtype=float)
    n = len(x)
    below = np.tril(x[None, :] < x[:, None]).sum(axis=1)       # #{s <= t : b(s) < b(t)}
    u = below / np.arange(1, n + 1)
    return pd.Series(np.where(np.arange(1, n + 1) >= warmup, u, np.nan),
                     index=v.index).reindex(b.index)


def quintile_table(net: pd.Series, b: pd.Series, label: str) -> tuple[pd.DataFrame, dict]:
    """Entry-day cohort net by breadth quintile, with the per-year spread."""
    d = pd.DataFrame({"net": net, "b": b}).dropna()
    d["q"] = pd.qcut(d.b, NQ, labels=False, duplicates="drop")
    d["year"] = d.index.year
    piv = d.pivot_table(index="q", columns="year", values="net", aggfunc="size").fillna(0).astype(int)
    g = d.groupby("q").net
    piv["n"] = g.size()
    piv["bps"] = g.mean() * 1e4
    piv["b_lo"] = d.groupby("q").b.min()
    piv["b_hi"] = d.groupby("q").b.max()
    years = [c for c in piv.columns if isinstance(c, (int, np.integer))]
    q1 = piv.loc[piv.index.min()]
    top2 = float(np.sort(q1[years].to_numpy())[-K1_MAX_YEARS:].sum())
    n_q1 = int(q1["n"])
    diag = dict(face=label, n_q1=n_q1, top2_share=top2 / max(n_q1, 1),
                spearman=float(d.b.corr(d.net, method="spearman")),
                q_bps=[float(v) for v in g.mean() * 1e4])
    return piv, diag


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exec", default=None)
    ap.add_argument("--cache", default="Datas/tw_strong_move_panels.pkl")
    ap.add_argument("--out", default="autoresearch/tw_breadth_sizing/reports/stageA_k1")
    a = ap.parse_args()
    t0 = time.time()
    k, H = MAIN_K, MAIN_H

    kw = {kk: v for kk, v in (("exec_pkl", a.exec), ("cache", a.cache)) if v}
    p, ex = load_panels(**kw)
    ok = pool_mask(p, ex, "aprime", fixes=LEGACY_POOL)
    unbuy = flags(p, ex)["unbuyable"]
    dev = dev_index(p.adj_close.index)
    F = folds(len(dev), PURGE)
    iv = dev[np.concatenate([np.arange(len(dev))[f.inner_val] for f in F])].sort_values()
    te = dev[np.concatenate([np.arange(len(dev))[f.test] for f in F])].sort_values()
    R = fwd_ret(ex["vwpc"], p.adj_close, H)
    day_ok = ok.sum(axis=1).ge(MIN_NAMES)
    sig = signals(p, ex, same_track=False)

    b = breadth_series(p, ex, ok)
    u = causal_u(b)
    b_dev = b.reindex(dev).dropna()
    w_valid = u.reindex(dev).dropna().index          # the span the tilt can act on
    print(f"loaded {time.time()-t0:.0f}s | DEV {len(dev)} d | breadth valid {len(b_dev)} d "
          f"| u valid (warmup {WARMUP}) {len(w_valid)} d {w_valid[0].date()}..{w_valid[-1].date()}")
    print(f"breadth: median {b_dev.median():.3f} p10 {b_dev.quantile(.1):.3f} p90 {b_dev.quantile(.9):.3f}")

    faces = {"dev_wvalid": w_valid, "dev_all": b_dev.index,
             "inner_val": iv.intersection(w_valid), "test": te.intersection(w_valid)}
    rows, diags = [], []
    for carrier in CARRIERS:
        M = top_k(sig[carrier], ok, k) & day_ok.to_numpy()[:, None]
        cf = cohort_frames(R, M, H, ex["rspc"], unbuy)
        s = day_net(cf, COST_TIERS["no_discount"], True, True)     # sticky+slip 58.5
        for fname, idx in faces.items():
            piv, dg = quintile_table(s.reindex(idx), b.reindex(idx), f"{carrier}/{fname}")
            dg["carrier"], dg["face"], dg["n_days"] = carrier, fname, len(idx)
            diags.append(dg)
            print(f"\n{carrier} [{fname}] n={len(idx)}d  spearman(breadth, net) {dg['spearman']:+.3f}")
            print("  " + " | ".join(f"Q{i+1} {v:+.0f}bps (n={int(piv.n.iloc[i])}, "
                                   f"b {piv.b_lo.iloc[i]:.2f}-{piv.b_hi.iloc[i]:.2f})"
                                   for i, v in enumerate(piv.bps)))
            ys = [c for c in piv.columns if isinstance(c, (int, np.integer))]
            print("  Q1 per-year: " + " ".join(f"{y}:{int(piv.loc[piv.index.min(), y])}" for y in ys)
                  + f"  -> top-2-year share {dg['top2_share']:.1%}")
            for i in piv.index:
                rows.append(dict(carrier=carrier, face=fname, q=int(i) + 1,
                                 n=int(piv.n.loc[i]), bps=float(piv.bps.loc[i]),
                                 b_lo=float(piv.b_lo.loc[i]), b_hi=float(piv.b_hi.loc[i]),
                                 spearman=dg["spearman"],
                                 **{f"y{y}": int(piv.loc[i, y]) for y in ys}))

    df = pd.DataFrame(rows)
    df.to_csv(a.out + ".tsv", sep="\t", index=False, float_format="%.4f")

    # ── K1 verdict: frozen on the w-valid DEV span, mom20 main carrier ──────
    g = next(d for d in diags if d["carrier"] == "mom20" and d["face"] == "dev_wvalid")
    fail_n = g["n_q1"] < K1_MIN_DAYS
    fail_y = g["top2_share"] >= K1_YEAR_SHARE
    print("\n=== K1 (design §6.2; frozen face = dev_wvalid, carrier mom20) ===")
    print(f"  (a) lowest-quintile days {g['n_q1']} vs floor {K1_MIN_DAYS}: "
          f"{'TRIP' if fail_n else 'ok'}")
    print(f"  (b) top-2-year share {g['top2_share']:.1%} vs ceiling {K1_YEAR_SHARE:.0%}: "
          f"{'TRIP' if fail_y else 'ok'}")
    print(f"  K1 => {'TRIPPED -- stop, do not run sizing or nulls' if (fail_n or fail_y) else 'PASS -- Stage 1 may run'}")
    pd.DataFrame(diags).to_csv(a.out + "_diag.tsv", sep="\t", index=False, float_format="%.4f")
    print(f"\nwrote {a.out}.tsv ({len(df)} rows) + _diag.tsv in {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
