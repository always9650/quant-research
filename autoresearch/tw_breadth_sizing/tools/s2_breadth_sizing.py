"""TWD-PTF-001 Stage 1 -- breadth as a continuous sizing tilt (design.md §4-§6).

Only one axis moves relative to TWD-LBL-003: the capital multiple committed to
the cohort opened on day t.

    u(t) = causal expanding-CDF percentile of breadth(t)   (past-and-present only)
    w(t) = 1 + lambda * (1 - 2*u(t))                       lambda = 1.0 is the main cell

lambda = 1 means the lowest-breadth day runs 2x exposure and the highest runs 0x.
lambda = 0 must reproduce the parent baseline bit-for-bit (P-BSZ-05 positive
control); if it does not, the instrument has a bug and the report is void.

Accounting is capital-neutral (L-TSM07): day_net() already returns net per unit
of capital per H-day trade, so committing w(t) units scales gross and cost
together and s_tilt(t) = w(t) * s_base(t). Annualisation is over the same
calendar for every arm -- a w=0 day earns 0, it does not vanish.

Criteria are Q1 / maxDD / Sharpe only. "Median does not fall" is BANNED
(L-TSM08): on an upward-drift strategy any sizing change structurally
compresses the median, so a median test would pass or fail for the wrong reason.

Three nulls (design §5.2):
    N1 shuffle  i.i.d. permutation of w over the face -> per-fold p95 + maxDD dist
    N2 roll     circular roll of breadth, 20 offsets 25..500, w rebuilt (L-RC01)
    N3 scaled   baseline book x realised mean exposure: same exposure, zero timing

    uv run python autoresearch/tw_breadth_sizing/tools/s2_breadth_sizing.py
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

from tools.tw_strong_move.common import ANN, MIN_NAMES, fwd_ret, load_panels, signals, top_k
from tools.tw_strong_move.g1_rules import ann, cohort_frames, day_net
from tools.tw_xsec.common import LEGACY_POOL, COST_TIERS, pool_mask
from tools.tw_xsec.folds import dev_index, folds
from tools.tw_xsec.g1_baselines import flags

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from s1_k1_feasibility import WARMUP, breadth_series, causal_u  # noqa: E402

CARRIERS = ("mom20", "mom60")
MAIN_K, MAIN_H = 10, 20
PURGE = 41
LAMBDAS = (0.0, 0.25, 0.50, 0.75, 1.00)
MAIN_LAMBDA = 1.00
# 20 offsets (L-RC01). NOTE: design.md §5.2 and an earlier version of this
# comment claimed all offsets exceed 2H, but 25 < 2H = 40. Keeping some
# alignment should inflate the null, which would be conservative here -- but
# measured, offset 25 scores +0.308 and never reaches the tail, so dropping it
# only shrinks the denominator: p goes 5/20 = 0.250 -> 5/19 = 0.263 and p95
# +0.726 -> +0.734. (An earlier comment asserted 4/19 = 0.21, which was inferred
# from the mechanism rather than measured, and leaned the card's way.) Left
# as-is because the criteria were frozen before the readings (design §6.2).
ROLL_OFFSETS = tuple(range(25, 525, 25))
COST = COST_TIERS["no_discount"]              # 58.5 bps, sticky + slippage


def tilt(u: pd.Series, lam: float) -> pd.Series:
    """w = 1 + lam*(1 - 2u); NaN u (warmup) -> 0 exposure, charged as 0 not dropped."""
    return (1.0 + lam * (1.0 - 2.0 * u)).fillna(0.0)


def exposure_neutral(w: pd.Series, u: pd.Series, face,
                     warmup: int = WARMUP) -> pd.Series:
    """w divided by its own causal expanding mean, over w-defined days only.

    Post-hoc CONTROL, added after the main run showed mean(w) = 1.11 on the
    evaluation face: u is ranked against all history but the face is a subset
    where breadth sat below its historical median, so the raw tilt quietly adds
    11% average leverage. Dividing by the expanding mean (past-and-present only,
    so still causal) strips the leverage and leaves only the timing. It can only
    shrink the measured effect, never create one.

    The mean must skip the warmup days: those carry w = 0 by construction, and
    averaging them in makes the divisor start near 0.55 and drift up to 1, which
    is a leverage ramp of its own -- it put lambda = 0 at 1.49x exposure instead
    of the 1.00x the positive control requires.

    `face` is required, not defaulted: min_periods counts non-NaN observations,
    so the divisor only starts `warmup` VALID days after u does, i.e. ~2*warmup
    days into the panel. Before that this arm silently runs at zero exposure.
    Today that lands entirely inside inner-train, but the lambda = 0 positive
    control cannot catch it if it ever stops doing so -- the control is zeroed
    too, so it still equals the baseline. The whole point of the check is to stop
    relying on the caller remembering, so there is no default to skip it with.
    """
    m = w.where(u.notna()).expanding(min_periods=warmup).mean().replace(0.0, np.nan)
    dead = m.reindex(face).isna()
    if dead.any():
        raise ValueError(
            f"exposure_neutral: divisor undefined on {int(dead.sum())} of {len(face)} "
            f"scored days (first {dead.idxmax().date()}). The control arm would run at "
            f"zero exposure there while the main arm trades, silently understating it. "
            f"u becomes valid at {u.dropna().index[0].date()} and the divisor needs "
            f"{warmup} further valid days; the earliest scored day must be later than that."
        )
    return (w / m).fillna(0.0)


def sharpe(book: pd.Series) -> float:
    x = book.dropna().to_numpy(dtype=float)
    sd = x.std(ddof=1)
    return float(x.mean() / sd * np.sqrt(ANN)) if sd > 0 and len(x) > 1 else np.nan


def dd_uw(book: pd.Series) -> tuple[float, int]:
    eq = (1 + book.fillna(0)).cumprod()
    dd = eq / eq.cummax() - 1
    runs, cur = [], 0
    for v in (dd < 0).astype(int).to_numpy():
        cur = cur + 1 if v else 0
        runs.append(cur)
    return float(dd.min()) * 100, int(max(runs) if runs else 0)


class Book:
    """Pre-decomposed overlapping-cohort book so any w is a cheap band sum.

    The parent's book is
        sum_{j=1..H} (M.shift(j) * r1).sum(axis=1) / (k*H)  -  entry_cost
    so pre-computing A_j = (M.shift(j) * r1).sum(axis=1) once lets every null
    draw re-weight with w.shift(j) instead of rebuilding H frames of 1189
    columns. Identical arithmetic, ~200x cheaper per draw.

    Verified against the parent on synthetic data to 3.5e-18 (HH-209). The one
    boundary difference: the parent's .sum(axis=1) skips NaN, so its first H
    rows come out as -ec, while of() propagates NaN there. Those rows sit at the
    very start of the panel index, far before any evaluation face, and dd_uw
    fillna(0)s while sharpe dropna()s -- so it does not reach a reading.
    """

    def __init__(self, M: pd.DataFrame, cf: dict, ac: pd.DataFrame, k: int, H: int):
        r1 = ac.pct_change()
        Mf = M.astype(float)
        self.A = pd.concat([(Mf.shift(j) * r1).sum(axis=1) for j in range(1, H + 1)],
                           axis=1, keys=range(1, H + 1)) / (k * H)
        self.ec = ((COST / 1e4 + cf["slip"]) * (1.0 - cf["roll"].astype(float))
                   ).sum(axis=1).fillna(0) / (k * H)
        self.H = H

    def of(self, w: pd.Series) -> pd.Series:
        g = sum(self.A[j] * w.shift(j) for j in range(1, self.H + 1))
        return g - self.ec * w


def arm(s_base: pd.Series, bk: Book, w: pd.Series, fold_days: list, face, H: int) -> dict:
    """Per-fold annualised net, plus book-level Sharpe / maxDD on the pooled face."""
    s = s_base * w
    vals = np.array([ann(np.nanmean(s.reindex(d).to_numpy(dtype=float)), H) for d in fold_days])
    bb = bk.of(w).reindex(face)
    mdd, uw = dd_uw(bb)
    return dict(folds=vals, med=float(np.median(vals)), q1=float(np.sort(vals)[1]),
                min=float(vals.min()), sharpe=sharpe(bb), maxdd=mdd, uw=uw,
                expo=float(w.reindex(face).mean()))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exec", default=None)
    ap.add_argument("--cache", default="Datas/tw_strong_move_panels.pkl")
    ap.add_argument("--out", default="autoresearch/tw_breadth_sizing/reports/stage1_sizing.tsv")
    ap.add_argument("--draws", type=int, default=200, help="N1 shuffle draws")
    ap.add_argument("--seed", type=int, default=0)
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
    sig = signals(p, ex, same_track=False)
    b = breadth_series(p, ex, ok)
    u = causal_u(b)
    # N2's rolled u depends only on the offset, so build the 20 of them once
    bd = b.reindex(dev).to_numpy()
    u_roll = []
    for off in ROLL_OFFSETS:
        br = b.copy()
        br.loc[dev] = np.roll(bd, off)
        u_roll.append(causal_u(br))

    FACES = {"inner_val": [dev[f.inner_val] for f in F],      # primary (design §3)
             "test": [dev[f.test] for f in F]}                # control face
    print(f"loaded {time.time()-t0:.0f}s | DEV {len(dev)} | u valid {int(u.reindex(dev).notna().sum())} "
          f"(warmup {WARMUP}) | lambdas {LAMBDAS} main {MAIN_LAMBDA}")

    rows = []
    for carrier in CARRIERS:
        M = top_k(sig[carrier], ok, k) & day_ok.to_numpy()[:, None]
        cf = cohort_frames(R, M, H, ex["rspc"], unbuy)
        s_base = day_net(cf, COST, True, True)
        bk = Book(M, cf, p.adj_close, k, H)

        for fname, fold_days in FACES.items():
            face = fold_days[0].append(fold_days[1:]).sort_values()
            w1 = pd.Series(1.0, index=s_base.index)
            base = arm(s_base, bk, w1, fold_days, face, H)

            # P-BSZ-05 positive control: lambda = 0 must be the baseline exactly
            z = arm(s_base, bk, tilt(u, 0.0), fold_days, face, H)
            ident = bool(np.allclose(z["folds"], base["folds"], atol=1e-9, equal_nan=True))
            print(f"\n{carrier} [{fname}] n={len(face)}d  BASELINE folds "
                  f"{np.array2string(base['folds'], precision=1, floatmode='fixed')} "
                  f"med {base['med']:+.1f} Q1 {base['q1']:+.1f} Sharpe {base['sharpe']:+.2f} "
                  f"maxDD {base['maxdd']:.1f}% uw {base['uw']}d")
            print(f"  P-BSZ-05 lambda=0 identical to baseline: "
                  f"{'PASS' if ident else 'FAIL -- instrument bug, report void'}")
            rows.append(dict(carrier=carrier, face=fname, arm="baseline", lam=np.nan,
                             **{f"f{i+1}": v for i, v in enumerate(base["folds"])},
                             med=base["med"], q1=base["q1"], sharpe=base["sharpe"],
                             maxdd=base["maxdd"], uw=base["uw"], expo=base["expo"],
                             lam0_identity=ident))

            for lam in LAMBDAS:
                w = tilt(u, lam)
                r = arm(s_base, bk, w, fold_days, face, H)
                main_cell = (lam == MAIN_LAMBDA)

                # N1 shuffle: same marginal distribution of w, zero timing
                n1_net, n1_sh, n1_dd = [], [], []
                wf = w.reindex(face).to_numpy()
                for _ in range(a.draws if lam > 0 else 1):
                    wp = w.copy()
                    wp.loc[face] = rng.permutation(wf)
                    q = arm(s_base, bk, wp, fold_days, face, H)
                    n1_net.append(q["folds"]); n1_sh.append(q["sharpe"]); n1_dd.append(q["maxdd"])
                n1_net = np.array(n1_net)
                n1_p95 = np.percentile(n1_net, 95, axis=0)
                n1_medmed95 = float(np.percentile(np.median(n1_net, axis=1), 95))

                # N2 circular roll of breadth, w rebuilt from the rolled series
                n2_net, n2_sh = [], []
                for ur in u_roll:
                    q = arm(s_base, bk, tilt(ur, lam), fold_days, face, H)
                    n2_net.append(q["folds"]); n2_sh.append(q["sharpe"])
                n2_net = np.array(n2_net)
                n2_medmed95 = float(np.percentile(np.median(n2_net, axis=1), 95))

                # N3 scaled: baseline at the same realised mean exposure, zero timing
                n3 = arm(s_base, bk, pd.Series(r["expo"], index=s_base.index),
                         fold_days, face, H)
                # control: same tilt with the leverage drift stripped causally
                xn = arm(s_base, bk, exposure_neutral(w, u, face), fold_days, face, H)

                d_sh = r["sharpe"] - base["sharpe"]
                rows.append(dict(
                    carrier=carrier, face=fname, arm="tilt", lam=lam, main=main_cell,
                    **{f"f{i+1}": v for i, v in enumerate(r["folds"])},
                    med=r["med"], q1=r["q1"], sharpe=r["sharpe"], maxdd=r["maxdd"],
                    uw=r["uw"], expo=r["expo"],
                    d_sharpe=d_sh, d_q1=r["q1"] - base["q1"], d_maxdd=r["maxdd"] - base["maxdd"],
                    n1_p95_med=float(np.median(n1_p95)), n1_medmed95=n1_medmed95,
                    n1_sharpe_p95=float(np.percentile(n1_sh, 95)),
                    n1_maxdd_med=float(np.median(n1_dd)), n1_maxdd_p05=float(np.percentile(n1_dd, 5)),
                    n1_sharpe_med=float(np.median(n1_sh)),
                    n2_medmed95=n2_medmed95, n2_sharpe_p95=float(np.percentile(n2_sh, 95)),
                    n2_sharpe_med=float(np.median(n2_sh)),
                    n2_frac_above=float(np.mean(np.array(n2_sh) >= r["sharpe"])),
                    n1_frac_above=float(np.mean(np.array(n1_sh) >= r["sharpe"])),
                    n3_sharpe=n3["sharpe"], n3_maxdd=n3["maxdd"], n3_med=n3["med"],
                    xn_sharpe=xn["sharpe"], xn_maxdd=xn["maxdd"], xn_q1=xn["q1"],
                    xn_expo=xn["expo"], xn_d_sharpe=xn["sharpe"] - base["sharpe"],
                    beats_n1=bool(r["sharpe"] > np.percentile(n1_sh, 95)),
                    beats_n2=bool(r["sharpe"] > np.percentile(n2_sh, 95)),
                    folds_gt_base=int((r["folds"] > base["folds"]).sum())))
                print(f"  lam {lam:.2f} expo {r['expo']:.2f} | folds "
                      f"{np.array2string(r['folds'], precision=1, floatmode='fixed')} "
                      f"med {r['med']:+6.1f} Q1 {r['q1']:+6.1f} | Sharpe {r['sharpe']:+.2f} "
                      f"(d {d_sh:+.2f}; N1p95 {np.percentile(n1_sh,95):+.2f} N2p95 "
                      f"{np.percentile(n2_sh,95):+.2f} N3 {n3['sharpe']:+.2f}) | maxDD {r['maxdd']:6.1f}% "
                      f"(base {base['maxdd']:.1f} N1 {np.median(n1_dd):.1f} N3 {n3['maxdd']:.1f}) "
                      f"uw {r['uw']}d | xn (leverage stripped) Sharpe {xn['sharpe']:+.2f} "
                      f"(d {xn['sharpe']-base['sharpe']:+.2f}) expo {xn['expo']:.2f} "
                      f"| over N1p95 {'Y' if r['sharpe'] > np.percentile(n1_sh,95) else 'n'} "
                      f"N2p95 {'Y' if r['sharpe'] > np.percentile(n2_sh,95) else 'n'}"
                      f"{'  <-- MAIN' if main_cell else ''}", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(a.out, sep="\t", index=False, float_format="%.4f")
    print(f"\nwrote {a.out} ({len(df)} rows) in {time.time()-t0:.0f}s")

    # ── frozen predictions, main cell = mom20 / lambda 1.0 / inner_val ──────
    print("\n=== frozen predictions (design §6.1), main cell mom20 lambda=1.00 inner_val ===")
    for fname in FACES:
        bs = df[(df.carrier == "mom20") & (df.face == fname) & (df.arm == "baseline")].iloc[0]
        m = df[(df.carrier == "mom20") & (df.face == fname) & (df.lam == MAIN_LAMBDA)].iloc[0]
        p01 = (m.d_sharpe >= 0.25) and (m.maxdd >= bs.maxdd)
        grey = (0.10 <= m.d_sharpe < 0.25)
        print(f"  [{fname}] P-BSZ-01 dSharpe {m.d_sharpe:+.2f} (>= +0.25) & maxDD {m.maxdd:.1f} "
              f"vs base {bs.maxdd:.1f} (not worse): {'HIT' if p01 else 'MISS'}"
              f"{'  [GREY band]' if grey else ''}")
        lam_sh = df[(df.carrier == "mom20") & (df.face == fname) & (df.arm == "tilt")
                    & (df.lam > 0)].sort_values("lam").d_sharpe.to_numpy()
        steps = np.diff(lam_sh)
        print(f"  [{fname}] P-BSZ-03 dose-response dSharpe by lambda "
              f"{np.array2string(lam_sh, precision=2, floatmode='fixed')} -> "
              f"{int((steps > 0).sum())}/3 rising: {'HIT' if (steps > 0).sum() >= 3 else 'MISS'}")
        k2 = (m.q1 < bs.q1) and (m.maxdd < bs.maxdd)
        print(f"  [{fname}] K2 (Q1 deeper AND maxDD worse): Q1 {m.q1:+.1f} vs {bs.q1:+.1f}, "
              f"maxDD {m.maxdd:.1f} vs {bs.maxdd:.1f} -> {'TRIPPED' if k2 else 'not tripped'}")
        print(f"  [{fname}] nulls (design §5.2): Sharpe {m.sharpe:+.2f} vs N1 med/p95 "
              f"{m.n1_sharpe_med:+.2f}/{m.n1_sharpe_p95:+.2f} [{'over' if m.beats_n1 else 'UNDER'}; "
              f"{m.n1_frac_above:.1%} of draws >=] vs N2 med/p95 "
              f"{m.n2_sharpe_med:+.2f}/{m.n2_sharpe_p95:+.2f} "
              f"[{'over' if m.beats_n2 else 'UNDER'}; {m.n2_frac_above:.1%} of offsets >=]")
        print(f"  [{fname}] leverage control: raw expo {m.expo:.2f} -> dSharpe {m.d_sharpe:+.2f}; "
              f"exposure-neutral expo {m.xn_expo:.2f} -> dSharpe {m.xn_d_sharpe:+.2f}")


if __name__ == "__main__":
    main()
