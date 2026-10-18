"""G2.5 -- market-level abstention gate (design.md Sec.5 G2.5).

The question is NOT "can a regime variable raise the median" -- G1 already
delivered the median and L-RC01 says regime conditioning is not a lever. The
question is whether a single day-level variable, known at close(t-1), can
compress the PATH: the G1 carrier's day book runs -44% maxDD and 696 days
underwater. The pre-registered gate is "four-fold Q1 rises AND the median does
not fall, over the null p95".

Rule (one free parameter, design's "自由度 <= 2"):

    on day t, if z(t) < tau: open no new cohort. Cohorts already open run to
    their scheduled exit -- no forced liquidation, no extra cost, no extra DoF.

z arms, both named in design Sec.5 G2.5, both tagged known_at:
    breadth   share of the pool with mom20 > 0             (close(t-1))
    ma60      0050 adj close / its own 60-day mean - 1      (close(t-1))

**Capital-neutral accounting.** An abstained day earns 0; it does not vanish
from the average. Annualising over traded days only would pay the gate for
leaving capital idle -- at f = 0.6 that alone inflates the reading by 1.7x.
Every arm, null and baseline here annualises over the same calendar. Days with
no tradable pool at all stay NaN, exactly as in G1/G2.

Nulls, because abstention is self-flattering (less exposure = less drawdown):
    random-f    i.i.d. abstention at the SAME per-fold f -> per-fold p95 on net
                and the maxDD distribution. Catches the pure exposure artifact.
    roll        circular roll of the gate series over DEV, 20 offsets 25..500
                (L-RC01: the correct null for a regime variable preserves its
                autocorrelation and f, and destroys only the alignment).
    scaled      the ungated book scaled by (1 - abstained share): same average
                exposure, zero timing. The honest "did the gate do anything" line.

    uv run python -m tools.tw_strong_move.g2_5_market_gate \
        --cache Datas/tw_strong_move_panels.pkl \
        --out autoresearch/tw_stock_strong_move/reports/g2_5_market_gate.tsv
"""
from __future__ import annotations

import argparse
import time
from types import SimpleNamespace

import numpy as np
import pandas as pd

from tools.tw_strong_move.common import (MIN_NAMES, fwd_ret, load_panels, signals,
                                         top_k)
from tools.tw_strong_move.g1_rules import ann, block_boot, cohort_frames, day_net
from tools.tw_strong_move.g2_tail_clf import Slice, dd_stats, summarize
from tools.tw_xsec.common import LEGACY_POOL, PRIMARY_COST_BPS, assert_no_lookahead, pool_mask
from tools.tw_xsec.folds import dev_index, folds
from tools.tw_xsec.g1_baselines import flags

CARRIERS = ("mom20", "mom60")
MAIN_K, MAIN_H = 10, 20
PURGE = 41
BOOT = 1000
ROLL_OFFSETS = tuple(range(25, 525, 25))          # 20 offsets over DEV, all > 2H
MA_WINDOW = 60
DD_DRAWS = 50                                     # maxDD distribution sub-sample

# absolute, interpretable thresholds -- one free parameter per arm
TAU_GRID = {
    "breadth": (0.30, 0.35, 0.40, 0.45, 0.50, 0.55),
    "ma60": (-0.10, -0.05, -0.02, 0.00, 0.02, 0.05),
}


# ── gate variables ────────────────────────────────────────────────────────
def gate_vars(p, ex, ok: pd.DataFrame) -> dict[str, pd.Series]:
    """Day-level regime variables, every one of them known at close(t-1)."""
    mom20 = signals(p, ex, same_track=False)["mom20"]                  # built from adj_close.shift(1)
    breadth = (mom20.where(ok) > 0).sum(axis=1) / ok.sum(axis=1).replace(0, np.nan)
    b = p.adj_close["0050"]                          # UNMASKED benchmark leg (L-TWX08)
    ma60 = b.shift(1) / b.rolling(MA_WINDOW).mean().shift(1) - 1.0
    out = {"breadth": breadth, "ma60": ma60}
    for v in out.values():
        fr = v.to_frame()
        fr.attrs["known_at"] = "close_t_minus_1"
        assert_no_lookahead(fr, "pm")
        v.attrs["known_at"] = "close_t_minus_1"
    return out


def narrow(S: Slice, cols) -> SimpleNamespace:
    """Same fields as Slice, restricted to the names a carrier ever picks."""
    return SimpleNamespace(days=S.days, sl=S.sl, cols=cols, day_ok=S.day_ok,
                           ok=S.ok[cols], R=S.R[cols], rspc=S.rspc[cols],
                           unbuy=S.unbuy[cols], ac=S.ac[cols])


# ── accounting ────────────────────────────────────────────────────────────
def econ_gated(M: pd.DataFrame, S, gate: pd.Series | None, H: int,
               rng=None, boot: bool = False, cost: float = PRIMARY_COST_BPS):
    """Capital-neutral net over S.days. `gate` True = trade that day."""
    on = (pd.Series(True, index=S.sl) if gate is None
          else gate.reindex(S.sl).fillna(False))
    Mg = M & on.to_numpy()[:, None]
    cf = cohort_frames(S.R, Mg, H, S.rspc, S.unbuy)
    s = day_net(cf, cost, True, True).reindex(S.days)
    s = s.mask(~on.reindex(S.days).astype(bool), 0.0)       # abstained -> 0
    x = s.to_numpy(dtype=float)
    ci = tuple(ann(v, H) for v in block_boot(x, H, BOOT, rng)) if boot else (np.nan, np.nan)
    return ann(np.nanmean(x), H), ci, s, Mg, cf


def book(Mg: pd.DataFrame, cf: dict, S, k: int, H: int) -> pd.Series:
    W = sum(Mg.shift(j).fillna(False).astype(float) for j in range(H)) / (k * H)
    ec = ((PRIMARY_COST_BPS / 1e4 + cf["slip"]) * (1.0 - cf["roll"].astype(float))
          ).sum(axis=1).fillna(0) / (k * H)
    return ((W.shift(1) * S.ac.pct_change()).sum(axis=1) - ec).reindex(S.days)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exec", default=None)
    ap.add_argument("--cache", default=None)
    ap.add_argument("--out", default="autoresearch/tw_stock_strong_move/reports/g2_5_market_gate.tsv")
    ap.add_argument("--draws", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--direction", choices=("below", "above"), default="below",
                    help="below = the PRE-REGISTERED gate (abstain when z < tau). "
                         "above = the inverse (abstain when z > tau) -- EXPLORATORY ONLY: "
                         "its sign was chosen after seeing the G2.5 quintile diagnostic, so "
                         "it is in-sample by construction and is not evidence.")
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    t0 = time.time()
    k, H = MAIN_K, MAIN_H

    kw = {kk: v for kk, v in (("exec_pkl", a.exec), ("cache", a.cache)) if v}
    p, ex = load_panels(**kw)
    ok = pool_mask(p, ex, "aprime", fixes=LEGACY_POOL)
    unbuy = flags(p, ex)["unbuyable"]
    dev = dev_index(p.adj_close.index)
    F = folds(len(dev), PURGE)
    R = fwd_ret(ex["vwpc"], p.adj_close, H)
    day_ok = ok.sum(axis=1).ge(MIN_NAMES)
    Z = gate_vars(p, ex, ok)
    sig = signals(p, ex, same_track=False)

    iv = [dev[f.inner_val] for f in F]
    SL = [Slice(p, ex, ok, unbuy, R, day_ok, d[day_ok.reindex(d).fillna(False).to_numpy()], H)
          for d in iv]
    print(f"loaded {time.time()-t0:.0f}s | DEV {len(dev)} d | PURGE {PURGE} | inner-val "
          + " ".join(f"f{f.k}={SL[i].days[0].date()}..{SL[i].days[-1].date()}" for i, f in enumerate(F)))
    for nm, z in Z.items():
        zd = z.reindex(dev).dropna()
        print(f"  gate {nm:8s}: n {len(zd)} median {zd.median():+.3f} "
              f"p10 {zd.quantile(.1):+.3f} p90 {zd.quantile(.9):+.3f}")

    rows = []
    for carrier in CARRIERS:
        M_full = top_k(sig[carrier], ok, k) & day_ok.to_numpy()[:, None]
        SLc = []
        for S in SL:                       # keep only names this carrier ever picks
            c = M_full.loc[S.sl].any()
            c = c[c].index
            SLc.append((narrow(S, c), M_full.loc[S.sl, c]))

        base_net, base_ci, base_books, base_s = [], [], [], []
        for Sx, M in SLc:
            v, ci, s, Mg, cf = econ_gated(M, Sx, None, H, rng, boot=True)
            base_net.append(v); base_ci.append(ci); base_s.append(s)
            base_books.append(book(Mg, cf, Sx, k, H))
        b = summarize(np.array(base_net))
        base_book = pd.concat(base_books).sort_index()
        bdd, buw, bann = dd_stats(base_book)
        rows.append(dict(carrier=carrier, gate="none", tau=np.nan, f_trade=1.0,
                         med=b["med"], q1=b["q1"], med_ex4=b["med_ex4"],
                         **{f"f{i+1}": v for i, v in enumerate(base_net)},
                         maxdd=bdd, underwater=buw, book_ann=bann))
        print(f"\n{carrier} NO GATE: folds {np.array2string(np.array(base_net), precision=1, floatmode='fixed')} "
              f"med {b['med']:+.1f} Q1 {b['q1']:+.1f} | CI90 "
              + " ".join(f"[{lo:+.0f},{hi:+.0f}]" for lo, hi in base_ci)
              + f" | book ann {bann:+.1f}% maxDD {bdd:.1f}% uw {buw}d")

        # why the gate helps or hurts: is a low-z entry day actually a bad entry?
        sall = pd.concat(base_s).sort_index().dropna()
        for gname, z in Z.items():
            zz = z.reindex(sall.index)
            d = pd.DataFrame({"net": sall, "z": zz}).dropna()
            q = pd.qcut(d.z, 5, labels=False, duplicates="drop")
            g5 = d.groupby(q).net
            print(f"  entry-day conditional net by {gname} quintile (bps/trade, n): "
                  + " | ".join(f"Q{i+1} {v*1e4:+.0f} ({n})"
                               for i, (v, n) in enumerate(zip(g5.mean(), g5.size()))))
            print(f"    spearman(z, cohort net) = {d.z.corr(d.net, method='spearman'):+.3f}")
            rows.append(dict(carrier=carrier, gate=f"diag_{gname}", tau=np.nan,
                             **{f"q{i+1}_bps": v * 1e4 for i, v in enumerate(g5.mean())},
                             spearman=float(d.z.corr(d.net, method="spearman"))))

        for gname, z in Z.items():
            for tau in TAU_GRID[gname]:
                g = (z >= tau) if a.direction == "below" else (z <= tau)
                nets, f_tr, books = [], [], []
                for Sx, M in SLc:
                    v, _, _, Mg, cf = econ_gated(M, Sx, g, H, rng)
                    nets.append(v)
                    f_tr.append(float(g.reindex(Sx.days).fillna(False).mean()))
                    books.append(book(Mg, cf, Sx, k, H))
                st = summarize(np.array(nets))
                gdd, guw, gba = dd_stats(pd.concat(books).sort_index())
                f = float(np.mean(f_tr))

                # null 1: i.i.d. random abstention at the same per-fold f
                rn = np.empty((a.draws, len(SLc)))
                rdd = []
                for d_ in range(a.draws):
                    dd_books = []
                    for i, (Sx, M) in enumerate(SLc):
                        gr = pd.Series(rng.random(len(Sx.sl)) < f_tr[i], index=Sx.sl)
                        v, _, _, Mg, cf = econ_gated(M, Sx, gr, H, rng)
                        rn[d_, i] = v
                        if d_ < DD_DRAWS:
                            dd_books.append(book(Mg, cf, Sx, k, H))
                    if d_ < DD_DRAWS:
                        rdd.append(dd_stats(pd.concat(dd_books).sort_index())[0])
                rnd95 = np.percentile(rn, 95, axis=0)
                rnd_med95 = float(np.percentile(np.median(rn, axis=1), 95))
                rnd_dd_med, rnd_dd_p05 = float(np.median(rdd)), float(np.percentile(rdd, 5))

                # null 2: circular roll of the gate over DEV (L-RC01)
                zdev = z.reindex(dev)
                roll = []
                for off in ROLL_OFFSETS:
                    zr = pd.Series(np.roll(zdev.to_numpy(), off), index=dev)
                    gr = (zr >= tau) if a.direction == "below" else (zr <= tau)
                    roll.append([econ_gated(M, Sx, gr, H, rng)[0] for Sx, M in SLc])
                roll = np.array(roll)
                roll_med95 = float(np.percentile(np.median(roll, axis=1), 95))

                # null 3: same average exposure, zero timing
                sdd, suw, sann = dd_stats(base_book * f)

                gate_pass = ((st["q1"] > b["q1"]) and (st["med"] >= b["med"])
                             and (st["med"] > rnd_med95) and (st["med"] > roll_med95))
                rows.append(dict(
                    carrier=carrier, gate=gname, direction=a.direction, tau=tau, f_trade=f,
                    med=st["med"], q1=st["q1"], med_ex4=st["med_ex4"],
                    **{f"f{i+1}": v for i, v in enumerate(nets)},
                    maxdd=gdd, underwater=guw, book_ann=gba,
                    rnd95_med=float(np.median(rnd95)), rnd_med_of_med95=rnd_med95,
                    rnd_maxdd_med=rnd_dd_med, rnd_maxdd_p05=rnd_dd_p05,
                    roll95_med=float(np.median(np.percentile(roll, 95, axis=0))),
                    roll_med_of_med95=roll_med95,
                    scaled_maxdd=sdd, scaled_uw=suw, scaled_ann=sann,
                    folds_gt_base=int((np.array(nets) > np.array(base_net)).sum()),
                    gate_pass=gate_pass))
                print(f"  {gname:8s} tau {tau:+.2f} f {f:.2f} | folds "
                      f"{np.array2string(np.array(nets), precision=1, floatmode='fixed')} "
                      f"med {st['med']:+6.1f} (base {b['med']:+.1f}) Q1 {st['q1']:+6.1f} (base {b['q1']:+.1f}) "
                      f"| maxDD {gdd:6.1f}% (base {bdd:.1f} rand-f {rnd_dd_med:.1f} scaled {sdd:.1f}) "
                      f"uw {guw}d | null med-of-med rand {rnd_med95:+.1f} roll {roll_med95:+.1f} "
                      f"| {'PASS' if gate_pass else 'fail'}", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(a.out, sep="\t", index=False, float_format="%.4f")

    tag = ("PRE-REGISTERED" if a.direction == "below"
           else "EXPLORATORY inverse -- sign chosen after seeing the data, NOT evidence")
    print(f"\n=== G2.5 gate [{tag}] "
          "(design Sec.5: four-fold Q1 up AND median not down, over null p95) ===")
    for carrier in CARRIERS:
        d = df[(df.carrier == carrier) & (df.gate != "none")
               & ~df.gate.str.startswith("diag_")]
        base = df[(df.carrier == carrier) & (df.gate == "none")].iloc[0]
        best = d.loc[d.q1.idxmax()]
        bdd_ = d.loc[d.maxdd.idxmax()]        # maxdd is negative: idxmax = shallowest
        print(f"  {carrier}: {int(d.gate_pass.sum())}/{len(d)} cells pass | base med {base.med:+.1f} "
              f"Q1 {base.q1:+.1f} maxDD {base.maxdd:.1f}% uw {int(base.underwater)}d")
        print(f"    best-Q1  {best.gate} tau {best.tau:+.2f} f {best.f_trade:.2f}: med {best.med:+.1f} "
              f"Q1 {best.q1:+.1f} maxDD {best.maxdd:.1f}% uw {int(best.underwater)}d "
              f"({'PASS' if best.gate_pass else 'fail'})")
        print(f"    best-DD  {bdd_.gate} tau {bdd_.tau:+.2f} f {bdd_.f_trade:.2f}: maxDD {bdd_.maxdd:.1f}% "
              f"vs rand-f {bdd_.rnd_maxdd_med:.1f}% vs scaled-exposure {bdd_.scaled_maxdd:.1f}% "
              f"| med {bdd_.med:+.1f} Q1 {bdd_.q1:+.1f}")
    print(f"\nwrote {a.out} ({len(df)} rows) in {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
