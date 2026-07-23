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


def _med4(g, col):
    return float(g[col].median())


def s1_verdict():
    p_st = os.path.join(OUT_DIR, "results_s1_stat.tsv")
    if not os.path.exists(p_st):
        return
    st = pd.read_csv(p_st, sep="\t")
    ta = pd.read_csv(os.path.join(OUT_DIR, "results_s1_tau.tsv"),
                     sep="\t")
    ec = pd.read_csv(os.path.join(OUT_DIR, "results_s1_econ.tsv"),
                     sep="\t")
    try:
        fr = pd.read_csv(os.path.join(
            OUT_DIR, "results_s1_taufrontier.tsv"), sep="\t")
    except FileNotFoundError:
        fr = None
    print()
    print("=" * 76)
    print("gbdt_extremum Stage-1 gate (stat GT + min-tau selection + "
          "econ GT @ h60 mk2)")
    print("=" * 76)
    survivors = []
    for (d, w), g in st.groupby(["def", "W"]):
        s_ic = _med4(g, "ic") > _med4(g, "ic_roll_p95")
        s_pi = _med4(g, "partial_ic") > _med4(g, "partial_roll_p95")
        s_st = _med4(g, "strat_med_ic") > 0
        stat_ok = s_ic and s_pi and s_st
        t = ta[(ta["def"] == d) & (ta["W"] == w)]
        n_sel = int(t["tau_star"].notna().sum())
        econ_state = "FAIL(selection: no tau meets med>=+10bps & "\
                     "n_clu>=200 on any fold)"
        if n_sel:
            e = ec[(ec["def"] == d) & (ec["W"] == w)
                   & (ec["arm"] == "h60") & (ec["cost"] == "mk2")
                   & (ec["null_type"] == "volmatch")
                   & (ec["level"] == "comb")]
            if len(e):
                r = e.iloc[0]
                econ_state = ("PASS" if r["real"] > 0
                              and r["real"] > r["p99"] else
                              "GREY" if r["real"] > 0
                              and r["real"] > r["p95"] else "FAIL")
                econ_state += (f" (real {r['real']:+.2f} vs vm "
                               f"p95/p99 {r['p95']:+.2f}/{r['p99']:+.2f})")
        best = ""
        if fr is not None:
            f_ = fr[(fr["def"] == d) & (fr["W"] == w)]
            if len(f_):
                bm = f_.groupby("fold")["med_net_mk2_h60"].max()
                best = ("  best-grid med/fold: "
                        + " ".join(f"{v:+.2f}" for v in bm.values))
        print(f"[{d} W={w}] stat {'PASS' if stat_ok else 'FAIL'} "
              f"(ic {_med4(g, 'ic'):+.4f} / partial "
              f"{_med4(g, 'partial_ic'):+.4f} / strat "
              f"{_med4(g, 'strat_med_ic'):+.4f}) | econ {econ_state}"
              f"{best}")
        if stat_ok and econ_state.startswith("PASS"):
            survivors.append((d, w))
    print("-" * 76)
    print("NOTE: the S1 econ row lives on the SAME face that selected "
          "tau* (min-tau stopping -> med ~ +10 by construction; "
          "L-XD01). The binding pre-test verdict is S1b below "
          "(A-select / B-verify, >= 3 valid folds).")

    p_sb = os.path.join(OUT_DIR, "results_s1b.tsv")
    if os.path.exists(p_sb):
        sb = pd.read_csv(p_sb, sep="\t")
        print()
        print("=" * 76)
        print("S1b A/B-hardened verdict (A selects tau, B verifies; "
              "h60 mk2; >= 3 valid folds)")
        print("=" * 76)
        hardened = []
        for (d, w), g in sb.groupby(["def", "W"]):
            c = g[(g["fold"] == "comb") & (g["arm"] == "h60")
                  & (g["cost"] == "mk2")]
            vm = c[c["null_type"] == "volmatch"]
            if not len(vm):
                continue
            r = vm.iloc[0]
            n_valid = int(r["n_clu_B"])
            if n_valid < 3:
                state = f"FAIL (valid folds {n_valid} < 3)"
            elif r["real_B"] > 0 and r["real_B"] > r["p99"]:
                state = "PASS"
            elif r["real_B"] > 0 and r["real_B"] > r["p95"]:
                state = "GREY"
            else:
                state = "FAIL"
            pf = g[(g["fold"] != "comb") & (g["arm"] == "h60")
                   & (g["cost"] == "mk2")
                   & (g["null_type"] == "volmatch")]
            folds_txt = " ".join(
                f"{row['fold']}:{row['real_B']:+.2f}/p99 {row['p99']:+.2f}"
                if pd.notna(row["real_B"]) else f"{row['fold']}:--"
                for _, row in pf.iterrows())
            print(f"[{d} W={w}] {state}  comb real {r['real_B']:+.2f} "
                  f"vs vm p95/p99 {r['p95']:+.2f}/{r['p99']:+.2f} "
                  f"(valid {n_valid}/4)\n    {folds_txt}")
            if state == "PASS":
                hardened.append((d, w))
        print("-" * 76)
        if hardened:
            print(f"S1b SURVIVORS {hardened} -> spend the one-shot "
                  "named test verification ONLY on these.")
        else:
            print("S1b VERDICT: nothing survives A/B hardening -> "
                  "NoGo closure branch; the test face stays fresh "
                  "(zero consumption).")
    elif survivors:
        print(f"S1 (unhardened) survivors {survivors} — run S1b "
              "before any test consumption.")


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
    s1_verdict()
    return 0


if __name__ == "__main__":
    sys.exit(main())
