"""gbdt_extremum G0 gate — reads the Stage-0 TSVs only, prints verdicts.

Design (FROZEN 2026-07-23, decisions D/H): per cell (DEF x W)
  capacity : dedup event clusters (min+max) >= 500 on EVERY fold's train
             segment, else the cell is culled (per-class counts reported).
  guard    : label-perfect oracle economics at mk2 (either exit arm h60 /
             h=W) vs the vol-matched off-event null. p99 is BINDING;
             p95 is dual-reported; real in [p95, p99) -> named GREY zone
             (recorded, neither pass nor cull). capacity-only null is a
             control column, never binding.
All cells DEAD -> zero-training closure branch (NoGo). Survivors (PASS)
proceed to Stage 1 training (cap 24 fits).

Usage:
    uv run python tools/feature_diagnostics/gbdt_extremum_gate.py
"""
from __future__ import annotations

import os
import sys

import pandas as pd

OUT_DIR = os.path.join("autoresearch", "btcusdt_1min_gbdt_extremum")
MIN_CLU_FOLD = 500
DEFS = ["DEF1", "DEF2", "DEF3"]
W_GRID = [30, 240, 1440]


def main():
    g0a = pd.read_csv(os.path.join(OUT_DIR, "results_g0a.tsv"), sep="\t")
    g0c = pd.read_csv(os.path.join(OUT_DIR, "results_g0c_null.tsv"),
                      sep="\t")
    g0a = g0a[g0a["theta"] == 10]

    print("=" * 76)
    print("gbdt_extremum G0 gate (guard p99 binding, p95 dual-reported)")
    print("=" * 76)
    survivors, grey, dead = [], [], []
    for d in DEFS:
        for w in W_GRID:
            a = g0a[(g0a["def"] == d) & (g0a["W"] == w)]
            clu = a.groupby("fold")["n_clusters"].sum()
            cap_ok = bool((clu >= MIN_CLU_FOLD).all()) and len(clu) == 4
            cap_min = int(clu.min()) if len(clu) else 0

            c = g0c[(g0c["def"] == d) & (g0c["W"] == w)
                    & (g0c["cost"] == "mk2") & (g0c["level"] == "comb")]
            lines, cell_state = [], "DEAD"
            for arm in ("h60", "hW"):
                vm = c[(c["arm"] == arm) & (c["null_type"] == "volmatch")]
                co = c[(c["arm"] == arm) & (c["null_type"] == "capacity")]
                if not len(vm):
                    continue
                r = vm.iloc[0]
                state = ("PASS" if r["real"] > r["p99"] else
                         "GREY" if r["real"] > r["p95"] else "DEAD")
                lines.append(
                    f"    {arm:4s} real {r['real']:+8.2f}  vm p50/p95/p99 "
                    f"{r['p50']:+8.2f}/{r['p95']:+8.2f}/{r['p99']:+8.2f}"
                    f"  cap-only p99 {co.iloc[0]['p99']:+8.2f}  -> {state}")
                if state == "PASS":
                    cell_state = "PASS"
                elif state == "GREY" and cell_state != "PASS":
                    cell_state = "GREY"
            if not cap_ok:
                cell_state = f"CULLED (capacity, min fold clusters "\
                             f"{cap_min} < {MIN_CLU_FOLD})"
            tag = cell_state.split()[0]
            (survivors if tag == "PASS" else
             grey if tag == "GREY" else dead).append((d, w))
            print(f"[{d} W={w}] capacity min-fold clusters {cap_min} "
                  f"({'ok' if cap_ok else 'FAIL'}) -> {cell_state}")
            for ln in lines:
                print(ln)
    print("-" * 76)
    print(f"PASS {len(survivors)}: {survivors}")
    print(f"GREY {len(grey)} (named, recorded): {grey}")
    print(f"DEAD/CULLED {len(dead)}: {dead}")
    if not survivors and not grey:
        print("VERDICT: all cells dead -> zero-training closure branch "
              "(NoGo; L-TT01 terminal closure re-confirmed under the "
              "event-encoding variant).")
    elif not survivors:
        print("VERDICT: grey-only — record; Stage 1 does NOT proceed on "
              "grey cells without a named user override.")
    else:
        print("VERDICT: Stage 1 proceeds on PASS cells only "
              "(cap 24 fits, C00 frozen).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
