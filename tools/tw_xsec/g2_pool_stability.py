"""A'-pool-stability (design.md §5.11): is the candidate pool's churn the main
driver of the holding-accounting rotation cost?

Appendix experiment to the closed tw_stock_xsec_daily campaign. Everything is
inner-val (folds.py, 4 folds); the four TEST faces and FROZEN are untouched.
Holding accounting f=0 is `g2_meta.simulate` verbatim; the nulls are
`g2_meta.sticky_random_nom` (same-persistence random selection) and
`g2_meta.roll_days` (score rolled by o days); the leg split and the 24h
yardsticks are `g2_meta.section_c`'s.

Pool axis (§5.11.1):
    a  turnover top-N                       (current; board_turnover_prev)
    b  regulars W=60,  d>=10 in turnover top-N over the last 60 days (t-1)
    c  regulars W=120, d>=20
    d  turnover top-360 (hygiene floor + aprime mask as usual; k still 3/5)

The selector is the Phase-0 arm-3 model, unchanged: label=window K_label=10,
27 columns, HGB(depth 3 / 200 / lr .05 / leaf 100 / l2 1 / seed 0). A custom
board only changes pool membership M (g2_probe.build(board=...)); the
turnover-rank features are computed from the turnover board for every pool.

    .venv/bin/python tools/tw_xsec/g2_pool_stability.py --exec Datas/tw_xsec_exec.pkl \
        --draws 100 --out <results.tsv> --cache-dir <dir>
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from tools.tw_xsec.common import LEGACY_POOL, PRIMARY_COST_BPS, board_regular_prev  # noqa: E402
from tools.tw_xsec.folds import dev_index, folds  # noqa: E402
from tools.tw_xsec.g2_meta import (ANN, K_LABEL, M_NOMINATE, OFFSETS, ann,  # noqa: E402
                                   bench_0050, fit_s1, full_rotation, nominate,
                                   roll_days, simulate, sticky_random_nom, sub)
from tools.tw_xsec.g2_probe import build, stack  # noqa: E402

C = PRIMARY_COST_BPS / 1e4
K_GRID = (3, 5)
MKT = "0050"

# (label, kind, W, d, N grid)
POOLS = {
    "a": ("turnover top-N", "turnover", None, None, (60, 100)),
    "b": ("regular W=60 d>=10", "regular", 60, 10, (60, 100)),
    "c": ("regular W=120 d>=20", "regular", 120, 20, (60, 100)),
    "d": ("turnover top-360", "turnover", None, None, (360,)),
}

# §5.11.1 current A' readings; pool (a) must reproduce these bit for bit
EXPECT_HOLD = {(60, 3): (124.0, -64.2, 4.9, 70.1), (60, 5): (153.0, -52.4, 3.4, 56.6),
               (100, 3): (55.7, -20.2, 2.4, 76.2), (100, 5): (63.2, 2.2, 40.1, 48.0)}
EXPECT_B24 = (10.5, -48.1, 33.8, 25.7)
EXPECT_BON = (11.7, -34.4, 17.8, 25.5)


# ── data ─────────────────────────────────────────────────────────────────
def load_base(exec_pkl: str, start: str) -> dict:
    from tools.tw_xsec.build_exec import to_panels
    from tools.tw_xsec.common import get_engine, load_daily_panels, pool_mask
    from tools.tw_xsec.g0_census import align
    from tools.tw_xsec.g1_baselines import flags
    t0 = time.time()
    p = load_daily_panels(start, engine=get_engine())
    p, ex = align(p, to_panels(pd.read_pickle(exec_pkl)))
    unb = flags(p, ex)["unbuyable"]
    ok = pool_mask(p, ex, "aprime", fixes=LEGACY_POOL)
    base = dict(p=p, ex=ex, unb=unb,
                W_all=(ex["vwpc"] / ex["vw15"] - 1.0).where(ok),
                # benchmark legs never inherit the pool mask (L-TWX08)
                V_raw=ex["vw15"].shift(-1) / ex["vwpc"] - 1.0,
                W_raw=ex["vwpc"] / ex["vw15"] - 1.0)
    print(f"   panels loaded in {time.time() - t0:.0f}s: {p.raw_close.shape[1]} names, "
          f"{p.raw_close.shape[0]} days, p1300={'p1300' in ex}")
    return base


def prep_pool(base: dict, pool: str, N: int, dev_ref: pd.DatetimeIndex | None,
              cache_dir: str | None) -> dict:
    """build + stack for one (pool, N); dev index forced to `dev_ref` (§5.11.3-3)."""
    cf = os.path.join(cache_dir, f"pool_{pool}_N{N}.pkl") if cache_dir else None
    if cf and os.path.exists(cf):
        return pd.read_pickle(cf)
    label, kind, W, d, _ = POOLS[pool]
    p, ex = base["p"], base["ex"]
    board = board_regular_prev(p, ex, N, W, d, "aprime", fixes=LEGACY_POOL) if kind == "regular" else None
    t0 = time.time()
    V, G, M, f = build(p, ex, N, "aprime", board=board)
    keep = M.sum(axis=1).ge(20) & V.notna().any(axis=1)
    dev_own = dev_index(V.index[keep])
    dev = dev_own if dev_ref is None else dev_ref
    Md = M.loc[dev]
    size = Md.sum(axis=1)
    churn = dict(size_mean=float(size.mean()), size_min=int(size.min()),
                 ge20_frac=float(size.ge(20).mean()),
                 entries=float((Md & ~Md.shift(1).fillna(False)).sum(axis=1).iloc[1:].mean()),
                 exits=float((Md.shift(1).fillna(False) & ~Md).sum(axis=1).iloc[1:].mean()),
                 dev_own_len=len(dev_own), dev_len=len(dev),
                 dev_same=bool(dev_own.equals(dev)))
    Vd = V.loc[dev].copy()
    Wd = base["W_all"].reindex(index=dev, columns=V.columns).copy()
    if MKT in Vd.columns:
        Vd[MKT] = base["V_raw"][MKT].reindex(dev)
        Wd[MKT] = base["W_raw"][MKT].reindex(dev)
    out = dict(pool=pool, N=N, label=label, dev=dev, cols=list(f), V=Vd, W=Wd,
               M=Md, churn=churn,
               long=stack(V, G, M, f, dev, N, K_LABEL, "window", base["unb"]))
    print(f"   [{pool} N={N}] built in {time.time() - t0:.0f}s: rows={len(out['long'])} "
          f"size mean {churn['size_mean']:.1f} (min {churn['size_min']}, >=20 on "
          f"{100 * churn['ge20_frac']:.1f}% of DEV) entries/day {churn['entries']:.2f} "
          f"exits/day {churn['exits']:.2f} | own DEV {churn['dev_own_len']} vs ref "
          f"{churn['dev_len']} same={churn['dev_same']}")
    if cf:
        pd.to_pickle(out, cf)
    return out


# ── one (pool, N) cell: 4 folds x 2 k ────────────────────────────────────
def run_cell(d: dict, seed: int, draws: int) -> list[dict]:
    rng = np.random.default_rng(seed)
    F = folds(len(d["dev"]))
    rows = []
    print(f"\n   {'pool':>4s} {'N':>4s} {'k':>2s} {'fold':>4s} | {'hold f=0':>8s} {'rot':>5s} "
          f"{'cost':>7s} {'W-leg':>7s} {'V-leg':>7s} | {'full':>7s} {'never':>7s} | "
          f"{'sticky mean':>11s} {'p95':>7s} | {'roll p95':>8s} {'med':>7s} | "
          f"{'0050 o/n':>8s} {'0050 24h':>8s} {'pool24':>7s} | {'in/out':>9s} {'size':>5s}")
    for fd in F:
        tr = sub(d["long"], d["dev"][fd.inner_train])
        iv = sub(d["long"], d["dev"][fd.inner_val])
        m1 = fit_s1(tr, d["cols"])
        p1 = pd.Series(m1.predict_proba(iv[d["cols"]])[:, 1], index=iv.index)
        nom = nominate(iv, p1, M_NOMINATE)
        Vw = d["V"].loc[d["dev"][fd.inner_val]]
        Ww = d["W"].loc[d["dev"][fd.inner_val]]
        Mw = d["M"].loc[d["dev"][fd.inner_val]]
        pool_on = iv.v.groupby(level=0).mean().reindex(Vw.index)
        mask = iv.v.unstack().reindex(index=Vw.index, columns=Vw.columns).notna()
        pool24 = ((1 + Ww.where(Vw.notna())) * (1 + Vw) - 1).where(mask).mean(axis=1)
        b_on = bench_0050(Vw)
        b24 = ann((1 + Ww[MKT]) * (1 + Vw[MKT]) - 1) if MKT in Vw.columns else np.nan
        ent = float((Mw & ~Mw.shift(1).fillna(False)).sum(axis=1).iloc[1:].mean())
        ext = float((Mw.shift(1).fillna(False) & ~Mw).sum(axis=1).iloc[1:].mean())
        size = float(Mw.sum(axis=1).mean())
        for k in K_GRID:
            always = pd.Series(True, index=nom.index)
            r0, rot = simulate(nom, always, k, Vw, Ww)
            rW, _ = simulate(nom, always, k, Vw * 0.0, Ww)
            rV, _ = simulate(nom, always, k, Vw, Ww * 0.0)
            never = simulate(nom, pd.Series(False, index=nom.index), k, Vw, Ww)[0]
            cost = -C * ANN * 100 * rot
            persist = 1.0 - rot
            st = []
            for _ in range(draws):
                nr = sticky_random_nom(iv, k, k, persist, rng)
                st.append(ann(simulate(nr, pd.Series(True, index=nr.index), k, Vw, Ww)[0]))
            rl = []
            for o in OFFSETS:
                nr = nominate(iv, roll_days(p1, o), M_NOMINATE)
                rl.append(ann(simulate(nr, pd.Series(True, index=nr.index), k, Vw, Ww)[0]))
            row = dict(pool=d["pool"], N=d["N"], k=k, fold=fd.k,
                       hold0=ann(r0), rot=float(rot), cost=cost,
                       wleg=ann(rW) - cost, vleg=ann(rV),
                       full=ann(full_rotation(nom, k, Vw)), never=ann(never),
                       sticky_mean=float(np.mean(st)), sticky_p95=float(np.percentile(st, 95)),
                       roll_p95=float(np.percentile(rl, 95)), roll_med=float(np.median(rl)),
                       b_on=b_on, b24=b24, pool24=ann(pool24), pool_on=ann(pool_on),
                       entries=ent, exits=ext, size=size, persist=persist,
                       n_rot=int(round(rot * k * len(Vw))))
            rows.append(row)
            print(f"   {row['pool']:>4s} {row['N']:4d} {k:2d} {fd.k:4d} | {row['hold0']:+8.1f} "
                  f"{rot:5.2f} {cost:+7.1f} {row['wleg']:+7.1f} {row['vleg']:+7.1f} | "
                  f"{row['full']:+7.1f} {row['never']:+7.1f} | {row['sticky_mean']:+11.1f} "
                  f"{row['sticky_p95']:+7.1f} | {row['roll_p95']:+8.1f} {row['roll_med']:+7.1f} | "
                  f"{b_on:+8.1f} {b24:+8.1f} {row['pool24']:+7.1f} | {ent:4.1f}/{ext:4.1f} "
                  f"{size:5.1f}", flush=True)
    return rows


def summarize(rows: list[dict]) -> pd.DataFrame:
    t = pd.DataFrame(rows)
    out = []
    for (pool, N, k), g in t.groupby(["pool", "N", "k"]):
        g = g.sort_values("fold")
        out.append(dict(
            pool=pool, N=N, k=k,
            hold_folds=" / ".join(f"{x:+.1f}" for x in g.hold0),
            median=float(g.hold0.median()), q1=float(g.hold0.quantile(.25)),
            rot=float(g.rot.median()), cost=float(g.cost.median()),
            wleg=float(g.wleg.median()), vleg=float(g.vleg.median()),
            full=float(g.full.median()), never=float(g.never.median()),
            sticky_mean=float(g.sticky_mean.median()), sticky_p95=float(g.sticky_p95.median()),
            folds_gt_sticky=int((g.hold0 > g.sticky_p95).sum()),
            roll_p95=float(g.roll_p95.median()), folds_gt_roll=int((g.hold0 > g.roll_p95).sum()),
            b_on=float(g.b_on.median()), b24=float(g.b24.median()),
            wins_b24=int((g.hold0 > g.b24).sum()),
            pool24=float(g.pool24.median()), pool_on=float(g.pool_on.median()),
            entries=float(g.entries.mean()), exits=float(g.exits.mean()),
            size=float(g["size"].mean()),
            kill_pass=bool(g.hold0.quantile(.25) > 30.6 and g.hold0.median() >= 44.1)))
    return pd.DataFrame(out)


def check_a(rows: list[dict]) -> bool:
    """§5.11.1: pool (a) must reproduce the A' readings bit for bit."""
    t = pd.DataFrame([r for r in rows if r["pool"] == "a"])
    okall = True
    print("\n   === sanity: pool (a) vs A' §4.1 readings ===")
    for (N, k), exp in EXPECT_HOLD.items():
        g = t[(t.N == N) & (t.k == k)].sort_values("fold")
        got = tuple(round(x, 1) for x in g.hold0)
        ok = all(abs(a - b) < 0.051 for a, b in zip(got, exp))
        okall &= ok
        print(f"   N={N:3d} k={k} hold f=0  got {' / '.join(f'{x:+.1f}' for x in got)}   "
              f"expected {' / '.join(f'{x:+.1f}' for x in exp)}   {'PASS' if ok else 'FAIL'}")
    g = t[(t.N == 60) & (t.k == 5)].sort_values("fold")
    for name, col, exp in (("0050 24h", "b24", EXPECT_B24), ("0050 o/n", "b_on", EXPECT_BON)):
        got = tuple(round(x, 1) for x in g[col])
        ok = all(abs(a - b) < 0.051 for a, b in zip(got, exp))
        okall &= ok
        print(f"   {name:9s}            got {' / '.join(f'{x:+.1f}' for x in got)}   "
              f"expected {' / '.join(f'{x:+.1f}' for x in exp)}   {'PASS' if ok else 'FAIL'}")
    print(f"   N=60 k=5 medians: rot {g.rot.median():.2f} (exp 0.67)  cost {g.cost.median():+.1f} "
          f"(exp -95.7)  V-leg {g.vleg.median():+.1f} (exp +45.9)  W-leg {g.wleg.median():+.1f} "
          f"(exp -14.1)")
    print(f"   -> pool (a) reproduction {'PASS' if okall else 'FAIL'}")
    return okall


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exec", dest="exec_pkl", default="Datas/tw_xsec_exec.pkl")
    ap.add_argument("--start", default="2015-01-01")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--draws", type=int, default=100)
    ap.add_argument("--pools", default="abcd")
    ap.add_argument("--cache-dir", default=None)
    ap.add_argument("--out", default=None, help="per-fold rows TSV (+ .summary.tsv, .churn.json)")
    a = ap.parse_args()
    if a.cache_dir:
        os.makedirs(a.cache_dir, exist_ok=True)
    print("design §5.11 A'-pool-stability -- inner-val only; TEST faces + FROZEN untouched")
    base = load_base(a.exec_pkl, a.start)

    # DEV index reference: pool (a) at the same N; (d) uses (a) N=100  (§5.11.3-3)
    dev_ref = {}
    for N in (60, 100):
        d = prep_pool(base, "a", N, None, a.cache_dir)
        dev_ref[N] = d["dev"]
        print(f"   DEV ref N={N}: {len(d['dev'])} days {d['dev'][0].date()}..{d['dev'][-1].date()}")
    dev_ref[360] = dev_ref[100]

    rows, churn = [], {}
    for pool in a.pools:
        label, _, _, _, Ns = POOLS[pool]
        for N in Ns:
            t0 = time.time()
            d = prep_pool(base, pool, N, dev_ref[N], a.cache_dir)
            churn[f"{pool}_N{N}"] = dict(d["churn"], label=label)
            print(f"\n=== pool ({pool}) {label}  N={N} ===")
            rows += run_cell(d, a.seed, a.draws)
            print(f"   cell done in {time.time() - t0:.0f}s", flush=True)
            if a.out:
                pd.DataFrame(rows).to_csv(a.out, sep="\t", index=False)
                summarize(rows).to_csv(a.out.replace(".tsv", ".summary.tsv"), sep="\t", index=False)
                with open(a.out.replace(".tsv", ".churn.json"), "w") as fh:
                    json.dump(churn, fh, indent=1, default=str)
            if pool == "a" and N == 100:
                check_a(rows)
            del d

    s = summarize(rows)
    print("\n=== medians over folds (hold f=0, ann % @58.5) ===")
    print(f"   {'pool':>4s} {'N':>4s} {'k':>2s} | {'folds':>31s} | {'median':>7s} {'Q1':>7s} | "
          f"{'rot':>4s} {'cost':>6s} {'W-leg':>6s} {'V-leg':>6s} | {'sticky p95':>10s} {'roll p95':>8s} | "
          f"{'0050 24h':>8s} {'wins':>4s} {'pool24':>6s} | {'in/out':>9s} {'size':>5s} | kill")
    for _, r in s.iterrows():
        print(f"   {r.pool:>4s} {int(r.N):4d} {int(r.k):2d} | {r.hold_folds:>31s} | {r['median']:+7.1f} "
              f"{r.q1:+7.1f} | {r.rot:4.2f} {r.cost:+6.1f} {r.wleg:+6.1f} {r.vleg:+6.1f} | "
              f"{r.sticky_p95:+10.1f} {r.roll_p95:+8.1f} | {r.b24:+8.1f} {r.wins_b24:3d}/4 "
              f"{r.pool24:+6.1f} | {r.entries:4.1f}/{r.exits:4.1f} {r['size']:5.1f} | "
              f"{'PASS' if r.kill_pass else '-'}")
    any_pass = bool(s[s.pool != "a"].kill_pass.any())
    print(f"\n   KILL CRITERION (any non-(a) cell with Q1 > +30.6 AND median >= +44.1): "
          f"{'PASSED by some cell -> pool axis stays open' if any_pass else 'no cell -> CLOSE the pool-definition axis'}")
    print("\n   FROZEN + 4 TEST faces untouched.")


if __name__ == "__main__":
    main()
