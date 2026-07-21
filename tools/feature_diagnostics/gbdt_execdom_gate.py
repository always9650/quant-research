"""Gate evaluation for the gbdt_execdom round (round 10) — reads the
probe's TSVs and prints the pre-registered GT-F verdict, the h30 transfer
and |score| control-arm records, and the Phase 2 bracket decision tree
(design.md sections 3.2, 3.3, 4.4; FROZEN 2026-07-21). Zero fit.

GT-F (h60, c=10, p_side main coordinate; all four must pass):
  F1  tau*-point per-fold test net@maker2 Q1 > 0    (NaN tau* -> fail)
  F2  same-point net@taker10 4-fold median > 0
  F3  per-fold test n_live >= 50
  F4  fold-0 real > round-9 label-roll null p95 (v3 wing, q-hat matched
      column; coordinate-conversion caveat reported, not gated)
Pass -> absolute-coordinate operating point FILED (upgrade of R-TQ01's
operating-point definition only; not crowned). Fail -> record item,
R-TQ01 keeps its relative top-q form.

Bracket (design 4.4; h60, cluster-first-bar unit, filled-only@maker2):
  pessimistic grid (price-through fill + worst-exit) per-fold Q1 > 0 and
  n_filled >= 30 on all folds        -> execution-domain filing UPGRADED
  optimistic median > 0, pess fail   -> UNDECIDED record + L2 data spec
  optimistic median <= 0             -> R-TQ01 DOWNGRADE record

Usage:
    uv run python tools/feature_diagnostics/gbdt_execdom_gate.py --phase 1
    uv run python tools/feature_diagnostics/gbdt_execdom_gate.py --phase 2
    uv run python tools/feature_diagnostics/gbdt_execdom_gate.py --phase all
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gbdt_3class_probe as g3
import gbdt_execdom_probe as x10


def _fmt(v):
    return "nan" if not np.isfinite(v) else f"{v:+.2f}"


def _point_readout(df, coord, h, k, tau, split="test"):
    if not np.isfinite(tau):
        return None
    return x10.point_row(df, coord, h, k, tau, split)


def phase1(out_dir):
    df = x10.read_frontier(out_dir)
    print("=" * 72)
    print("[phase 1] GT-F — absolute-coordinate operating point "
          "(design 3.2)")
    res = x10.gtf_eval(out_dir, "pside", verbose=True)

    print("\n[control arm] |score| coordinate, same rule (record only):")
    x10.gtf_eval(out_dir, "score", verbose=True)

    print("\n[h30 transfer] (record only, design 3.3 / decision D)")
    for label, tau_of in (
            ("h30 own train-tail tau* (mirror rule)",
             lambda k: x10.tau_star(df, "pside", x10.H_TRANSFER, k)),
            ("h60 tau* applied to h30 stream (sensitivity)",
             lambda k: res["taus"][k])):
        vals, ns = [], []
        taus30 = [tau_of(k) for k in g3.FOLDS]
        for k in g3.FOLDS:
            row = _point_readout(df, "pside", x10.H_TRANSFER, k, taus30[k])
            vals.append(float(row["net_maker2"]) if row is not None
                        else np.nan)
            ns.append(int(row["n_live"]) if row is not None else 0)
        print(f"  {label}:")
        print(f"    tau*={[g3._f(t, 3) for t in taus30]} "
              f"net@mk2={[_fmt(v) for v in vals]} n={ns} "
              f"med={_fmt(np.nanmedian(np.array(vals)))}")

    print("\n[calibration] test-side min-tau under the same rule "
          "(record only; train/test dual report, round-9 convention):")
    for k in g3.FOLDS:
        t_tr = res["taus"][k]
        t_te = x10.tau_star(df, "pside", x10.H_MAIN, k, split="test")
        print(f"  f{k}: tau*(train-tail)={g3._f(t_tr, 3)}  "
              f"tau*(test-side)={g3._f(t_te, 3)}")

    print("\n[GT-F verdict] "
          + ("PASS — absolute-coordinate operating point FILED "
             "(upgrade of R-TQ01's operating-point definition only; "
             "not crowned; no RL/sizing reopen)" if res["passed"] else
             "FAIL — record item; R-TQ01 keeps its relative top-q "
             "operating-point form"))
    return res


def phase2(out_dir):
    fill = pd.read_csv(os.path.join(out_dir, "results_fill.tsv"),
                       sep="\t")
    print("=" * 72)
    print("[phase 2] OHLC execution bracket (design 4.4; h60, "
          "cluster-first-bar unit)")
    sub = fill[(fill.unit == "clu") & (fill.h == x10.H_MAIN)]

    def fold_col(grid, col):
        s = sub[sub.grid == grid].sort_values("fold")
        assert list(s.fold) == [0, 1, 2, 3], list(s.fold)
        return pd.to_numeric(s[col], errors="coerce").to_numpy()

    for grid in ("opt", "pess"):
        nf = fold_col(grid, "n_filled")
        rate = fold_col(grid, "fill_rate")
        netf = fold_col(grid, "net_fill_maker2")
        adv = fold_col(grid, "adv_sel_bps")
        print(f"\n  [{grid}] n_filled={[int(v) for v in nf]} "
              f"fill_rate={[g3._f(v, 3) for v in rate]}")
        print(f"        net_fill@mk2={[_fmt(v) for v in netf]} "
              f"med={_fmt(np.nanmedian(netf))}")
        print(f"        adv_sel={[_fmt(v) for v in adv]} "
              f"med={_fmt(np.nanmedian(adv))}")
    we = fold_col("pess", "net_fill_we_maker2")
    nf_p = fold_col("pess", "n_filled")
    print(f"\n  [pess worst-exit] net={[_fmt(v) for v in we]} "
          f"Q1={_fmt(np.percentile(we, 25) if np.isfinite(we).all() else np.nan)}")
    tk_c = fold_col("opt", "net_tk_close")
    tk_o = fold_col("opt", "net_tk_nextopen")
    tk_w = fold_col("opt", "net_tk_worst")
    print(f"  [taker stress @tk10, record] close={[_fmt(v) for v in tk_c]}")
    print(f"        next-open={[_fmt(v) for v in tk_o]} "
          f"(degrade med {_fmt(np.nanmedian(tk_o - tk_c))})")
    print(f"        worst-bar={[_fmt(v) for v in tk_w]} "
          f"(degrade med {_fmt(np.nanmedian(tk_w - tk_c))})")

    cond_n = bool((nf_p >= x10.MIN_FILL_N).all())
    cond_pess = bool(np.isfinite(we).all()
                     and np.percentile(we, 25) > 0 and cond_n)
    netf_opt = fold_col("opt", "net_fill_maker2")
    opt_med = float(np.nanmedian(netf_opt))

    print("\n[bracket verdict] ", end="")
    if cond_pess:
        print("PESSIMISTIC GRID SURVIVES (Q1 "
              f"{_fmt(np.percentile(we, 25))} > 0, n_filled >= "
              f"{x10.MIN_FILL_N} all folds) -> execution-domain filing "
              "UPGRADED. Not crowned: L2 orderbook / live paper-trade is "
              "the explicit next layer (queue position, partial fills, "
              "cancel races are not OHLC-measurable).")
    elif np.isfinite(opt_med) and opt_med > 0:
        print(f"UNDECIDED (optimistic med {_fmt(opt_med)} > 0 but "
              "pessimistic grid fails) -> record item. Deliverable = L2 "
              "data-requirement spec: L1 bid/ask snapshots + trade tape "
              "(tick timestamps, aggressor side) to measure touch-vs-"
              "cross fill rates and simulate queue position.")
    else:
        print(f"OPTIMISTIC GRID ALSO NEGATIVE (med {_fmt(opt_med)} <= 0)"
              " -> R-TQ01 downgrade record: maker net does not survive "
              "even touch-fill adverse selection at OHLC granularity.")
    return dict(cond_pess=cond_pess, opt_med=opt_med)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", default="all", choices=["1", "2", "all"])
    ap.add_argument("--out-dir", default=x10.OUT_DIR)
    args = ap.parse_args()
    if args.phase in ("1", "all"):
        phase1(args.out_dir)
    if args.phase in ("2", "all"):
        phase2(args.out_dir)


if __name__ == "__main__":
    sys.exit(main())
