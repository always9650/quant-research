"""FROZEN single named consumption (design.md Sec.5.3, L-FT01).

Reads `reports/frozen_prereg.md`'s three named arms ONCE on 2025-01-02..2026-09-03.
Nothing here selects anything: every parameter was frozen in that file and
committed before this script was allowed to run.

    A  mom20 k=10 H=20 aprime, buy vwpc(t) sell vwpc(t+20), sticky, 58.5 + slippage
    B  same geometry, carrier mom60
    C  arm A plus the post-hoc inverse gate `breadth <= 0.40 -> no new cohort`,
       capital-neutral accounting (an abstained day earns 0)

Context computed alongside (not arms): 0050 unmasked, random-10 null, circular-roll
null, block bootstrap CI (block = H), day-portfolio path, per-year, buyability.

`--span dev` runs the identical code on the already-spent DEV faces so the
accounting can be verified against G1 before the frozen face is touched. Only
`--span frozen` passes the unlock token.

    uv run python -m tools.tw_strong_move.g4_frozen --span dev
    uv run python -m tools.tw_strong_move.g4_frozen --span frozen      # ONCE
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd

from tools.tw_strong_move.common import (ANN, MIN_NAMES, fwd_ret, load_panels,
                                         random_topk_null, signals, top_k)
from tools.tw_strong_move.g1_rules import ann, block_boot, cohort_frames, day_net
from tools.tw_strong_move.g2_5_market_gate import book, econ_gated, gate_vars, narrow
from tools.tw_strong_move.g2_tail_clf import Slice, dd_stats
from tools.tw_xsec.common import LEGACY_POOL, COST_TIERS, PRIMARY_COST_BPS, pool_mask
from tools.tw_xsec.folds import PURGE, dev_index, folds, frozen_index
from tools.tw_xsec.g1_baselines import flags

K, H = 10, 20
BOOT = 1000
N_SUB = 4                                   # presentational sub-windows, not folds
ROLL_OFFSETS = tuple(range(25, 400, 25))    # 15 offsets, all > 2H
GATE_TAU = 0.40                             # arm C, frozen in frozen_prereg.md Sec.2
ARMS = (("A", "mom20", None), ("B", "mom60", None), ("C", "mom20", GATE_TAU))

# DEV four-fold medians from g1_rules, for the --span dev sanity check only
G1_DEV = {"mom20": 34.4, "mom60": 29.7}


def summarize(x: np.ndarray) -> dict:
    v = np.sort(np.asarray(x, dtype=float))
    return {"med": float(np.median(v)), "q1": float(v[1]), "min": float(v[0])}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--span", choices=("dev", "frozen"), required=True)
    ap.add_argument("--cache", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--draws", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    t0 = time.time()
    out = a.out or f"autoresearch/tw_stock_strong_move/reports/frozen_result_{a.span}.tsv"

    kw = {"cache": a.cache} if a.cache else {}
    p, ex = load_panels(**kw)
    ok = pool_mask(p, ex, "aprime", fixes=LEGACY_POOL)
    unbuy = flags(p, ex)["unbuyable"]
    idx = p.adj_close.index
    R = fwd_ret(ex["vwpc"], p.adj_close, H)
    day_ok = ok.sum(axis=1).ge(MIN_NAMES)
    sig = signals(p, ex, same_track=False)
    Z = gate_vars(p, ex, ok)
    b0050 = R["0050"]                                   # UNMASKED (L-TWX08)

    if a.span == "frozen":
        span = frozen_index(idx, unlock="consume-frozen-test-once")
        print("*** FROZEN FACE CONSUMED -- this span is now permanently in-sample "
              "(L-FT01). Pre-registration: reports/frozen_prereg.md ***")
    else:
        span = dev_index(idx)
    days = span[day_ok.reindex(span).fillna(False).to_numpy()]
    # entries whose exit lands outside the data have no label; drop them explicitly
    days = days[R.reindex(days).notna().any(axis=1).to_numpy()]
    edges = np.linspace(0, len(days), N_SUB + 1).astype(int)
    subs = [days[edges[i]:edges[i + 1]] for i in range(N_SUB)]
    print(f"loaded {time.time()-t0:.0f}s | span={a.span} {len(days)} scoreable days "
          f"{days[0].date()}..{days[-1].date()} | pool median "
          f"{int(ok.loc[days].sum(axis=1).median())} names/day | ~{len(days)//H} independent windows")
    print("  sub-windows: " + " | ".join(f"s{i+1} {s[0].date()}..{s[-1].date()} ({len(s)}d)"
                                         for i, s in enumerate(subs)))

    S0 = Slice(p, ex, ok, unbuy, R, day_ok, days, H)
    b_all = ann(b0050.reindex(days).mean(), H)
    b_sub = np.array([ann(b0050.reindex(s).mean(), H) for s in subs])
    print(f"  0050 same window (UNMASKED): {b_all:+.1f}%/yr | sub "
          f"{np.array2string(b_sub, precision=1, floatmode='fixed')}")

    rows = []
    for tag, carrier, tau in ARMS:
        M_full = top_k(sig[carrier], ok, K) & day_ok.to_numpy()[:, None]
        cols = M_full.loc[S0.sl].any()
        cols = cols[cols].index
        Sx = narrow(S0, cols)
        M = M_full.loc[S0.sl, cols]
        gate = (Z["breadth"] <= tau) if tau is not None else None

        v, ci, s, Mg, cf = econ_gated(M, Sx, gate, H, rng, boot=True)
        sub_v = np.array([ann(np.nanmean(s.reindex(w).to_numpy(dtype=float)), H) for w in subs])
        st = summarize(sub_v)
        bk = book(Mg, cf, Sx, K, H)
        dd, uw, bann = dd_stats(bk)

        # cost ladder
        ladder = {}
        for lab, cost, sticky, slp in (("gross", 0.0, False, False),
                                       ("full58", COST_TIERS["no_discount"], False, False),
                                       ("sticky58", COST_TIERS["no_discount"], True, False),
                                       ("ss58", COST_TIERS["no_discount"], True, True),
                                       ("ss47", COST_TIERS["disc_60pct"], True, True),
                                       ("ss38", COST_TIERS["disc_28pct"], True, True)):
            sl_ = day_net(cohort_frames(Sx.R, Mg, H, Sx.rspc, Sx.unbuy), cost, sticky, slp)
            if gate is not None:
                on = gate.reindex(days).fillna(False)
                sl_ = sl_.reindex(days).mask(~on.astype(bool), 0.0)
            ladder[lab] = ann(np.nanmean(sl_.reindex(days).to_numpy(dtype=float)), H)

        # random-10 null under the same accounting
        Rp = R.where(ok)
        nul = random_topk_null(Rp.loc[days].to_numpy(), ok.loc[days].to_numpy(), K, a.draws, rng)
        slip_med = float(ex["rspc"].stack().median())
        nul_net = nul - PRIMARY_COST_BPS / 1e4 - slip_med
        null95_all = ann(np.percentile(np.nanmean(nul_net, axis=1), 95), H)
        null95_sub = np.array([ann(np.percentile(np.nanmean(nul_net[:, days.isin(w)], axis=1), 95), H)
                               for w in subs])

        # circular-roll null of the signal inside the span
        s_span = sig[carrier].reindex(days)
        roll = []
        for off in ROLL_OFFSETS:
            s_r = pd.DataFrame(np.roll(s_span.to_numpy(), off, axis=0), index=days,
                               columns=s_span.columns)
            M_r = (top_k(s_r, ok.reindex(days), K) & day_ok.reindex(days).to_numpy()[:, None]
                   ).reindex(index=Sx.sl, columns=cols).fillna(False)
            roll.append(econ_gated(M_r, Sx, gate, H, rng)[0])
        roll95 = float(np.percentile(roll, 95))

        trades = (cf["gross"] - (PRIMARY_COST_BPS / 1e4 + cf["slip"])
                  * (1.0 - cf["roll"].astype(float))).loc[days]
        per_sym = trades.mean(axis=0).dropna()
        rel_sub = sub_v - b_sub
        years = sorted({d.year for d in days})
        per_year = {y: ann(np.nanmean(s.reindex(days[days.year == y]).to_numpy(dtype=float)), H)
                    for y in years}

        rows.append(dict(arm=tag, carrier=carrier, gate_tau=tau, span=a.span,
                         n_days=len(days), net=v, ci_lo=ci[0], ci_hi=ci[1],
                         sub_med=st["med"], sub_q1=st["q1"], sub_min=st["min"],
                         **{f"s{i+1}": x for i, x in enumerate(sub_v)},
                         null95=null95_all, beats_null=bool(v > null95_all),
                         null95_sub_med=float(np.median(null95_sub)),
                         subs_gt_null=int((sub_v > null95_sub).sum()),
                         roll95=roll95, beats_roll=bool(v > roll95),
                         b0050=b_all, rel=v - b_all, subs_gt_0050=int((rel_sub > 0).sum()),
                         book_ann=bann, maxdd=dd, underwater=uw,
                         pos_days=float((s.reindex(days) > 0).mean()),
                         pos_trades=float((trades.stack() > 0).mean()),
                         med_per_sym_bps=float(per_sym.median() * 1e4), n_sym=int(len(per_sym)),
                         unbuy_share=float(cf["unbuy"].loc[days].stack().astype(float).mean()),
                         roll_share=float(cf["roll"].loc[days].stack().astype(float).mean()),
                         **{f"ladder_{k2}": v2 for k2, v2 in ladder.items()},
                         **{f"y{y}": x for y, x in per_year.items()}))

        g = f" gate breadth<={tau}" if tau else ""
        print(f"\n=== ARM {tag}: {carrier} k={K} H={H} sticky+slip 58.5{g} ===")
        print(f"  net {v:+.1f}%/yr  CI90 [{ci[0]:+.0f}, {ci[1]:+.0f}]  "
              f"| ladder gross {ladder['gross']:+.1f} -> full {ladder['full58']:+.1f} -> "
              f"sticky {ladder['sticky58']:+.1f} -> +slip {ladder['ss58']:+.1f} "
              f"| 47.1 {ladder['ss47']:+.1f} 38.0 {ladder['ss38']:+.1f}")
        print(f"  sub-windows {np.array2string(sub_v, precision=1, floatmode='fixed')} "
              f"med {st['med']:+.1f} min {st['min']:+.1f}")
        print(f"  null95 {null95_all:+.1f} ({'PASS' if v > null95_all else 'FAIL'}; "
              f"sub {int((sub_v > null95_sub).sum())}/4) | roll95 {roll95:+.1f} "
              f"({'pass' if v > roll95 else 'fail'})")
        print(f"  0050 {b_all:+.1f} -> rel {v - b_all:+.1f} pp (sub {int((rel_sub > 0).sum())}/4)")
        print(f"  book ann {bann:+.1f}% maxDD {dd:.1f}% underwater {uw}d | %days>0 "
              f"{float((s.reindex(days) > 0).mean()):.2f} %trades>0 {float((trades.stack() > 0).mean()):.2f} "
              f"| med-per-sym {per_sym.median()*1e4:+.0f} bps (n={len(per_sym)}) "
              f"| roll share {float(cf['roll'].loc[days].stack().astype(float).mean()):.2f} "
              f"unbuyable {float(cf['unbuy'].loc[days].stack().astype(float).mean()):.3f}")
        print("  per-year " + " ".join(f"{y}:{x:+.1f}" for y, x in per_year.items()))

    df = pd.DataFrame(rows)
    df.to_csv(out, sep="\t", index=False, float_format="%.4f")

    A = df[df.arm == "A"].iloc[0]
    B = df[df.arm == "B"].iloc[0]
    C = df[df.arm == "C"].iloc[0]
    if a.span == "dev":
        print("\n=== DEV sanity check (this span is already spent; G1 four-fold medians) ===")
        for tag in ("A", "B"):
            r = df[df.arm == tag].iloc[0]
            print(f"  arm {tag} {r.carrier}: pooled DEV net {r.net:+.1f} vs G1 four-fold median "
                  f"{G1_DEV[r.carrier]:+.1f} (different aggregation, same accounting)")
    else:
        print("\n=== PRE-REGISTERED PREDICTIONS (reports/frozen_prereg.md Sec.3) ===")
        p1 = (A.net > 0) and A.beats_null
        print(f"  P-FZ-01 A net > 0 and > null95: {A.net:+.1f} vs null {A.null95:+.1f} "
              f"-> {'HOLDS' if p1 else 'FAILS'}")
        p2 = 10.0 <= A.net <= 40.0
        print(f"  P-FZ-02 A net in [+10, +40]: {A.net:+.1f} -> {'HOLDS' if p2 else 'FAILS'}")
        p3 = (np.sign(A.net) == np.sign(B.net)) and abs(B.net - A.net) < 25
        print(f"  P-FZ-03 B same sign as A and |B-A| < 25 pp: A {A.net:+.1f} B {B.net:+.1f} "
              f"(diff {B.net - A.net:+.1f}) -> {'HOLDS' if p3 else 'FAILS'}")
        p4 = (C.net < A.net) and (abs(C.maxdd) < abs(A.maxdd) / 2)
        print(f"  P-FZ-04 C net < A and C maxDD shallower than half of A: "
              f"net {C.net:+.1f} vs {A.net:+.1f}; maxDD {C.maxdd:.1f} vs {A.maxdd:.1f} "
              f"-> {'HOLDS' if p4 else 'FAILS'}")
        print(f"  P-FZ-05 relative to 0050 reported, NOT a gate: A rel {A.rel:+.1f} pp "
              f"(CI width here is +-30~55 pp; this number does not resolve the DEV +12.6 pp)")
        print(f"\n=== VERDICT (arm A carries it): "
              f"{'ALIVE on the frozen face' if p1 else 'NOT ALIVE on the frozen face'} ===")
    print(f"\nwrote {out} in {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
