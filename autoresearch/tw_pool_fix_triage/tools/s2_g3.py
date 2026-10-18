"""TWD-DAT-005 S2 (T1), group g3: L-TSM09 / L-TSM10 / L-TSM11 under the corrected pool.

All three readings come out of ONE original code path,
`tools/tw_strong_move/g3_intraday_census.py::main` (commit a36a314), whose pool is
the inline `am_pool` (g3:88-97; registry ruling R2). This wrapper runs that `main()`
verbatim once per pool variant, with exactly two names swapped inside this process:

  * `g3.load`    -> returns the pinned (p, ex) of `s1_census.load_inputs` (tw_daily
                    end=2026-09-04 + content sha, exec pkl sha-verified), with `ex`
                    cut to g3's EXEC_KEYS (+ px_last, which only the fixes read);
  * `g3.am_pool` -> `s1_census.am_pool(p, ex, fixes=F)`, F from VARIANTS['am_pool']
                    (old=(), full=turnover_raw+floor_raw_prev, and the two singles;
                    no lock term, R2).

Nothing under tools/ or modules/ is edited (K4). The old pool is asserted bit-equal
to g3's own `am_pool`. The random-10 null (§4 of g3) runs with the original seed 0;
its draw sequence depends only on the pool's shape (R8 note).

    uv run python autoresearch/tw_pool_fix_triage/tools/s2_g3.py
"""
from __future__ import annotations

import contextlib
import datetime as dt
import hashlib
import io
import json
import os
import re
import subprocess
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
for d in (ROOT, HERE):
    if d not in sys.path:
        sys.path.insert(0, d)

import tools.tw_strong_move.g3_intraday_census as g3  # noqa: E402
from s1_census import (CAMPAIGN, CDIR, OUT_DIR, SCRATCH, VARIANTS, am_pool,  # noqa: E402
                       load_inputs, sha256_file)

PUBLISHED_TSV = os.path.join(ROOT, "autoresearch", "tw_stock_strong_move", "reports",
                             "g3_intraday_census.tsv")
WORK = os.path.join(SCRATCH, "s2_g3")
RULES = ("gap", "mom20_prev", "volsurge_prev", "am_move", "am_volsurge", "am_move_x_vol")
ANN = g3.ANN


def code_hash() -> dict:
    w = sha256_file(os.path.abspath(__file__))
    head = subprocess.run(["git", "-C", ROOT, "rev-parse", "HEAD"], capture_output=True,
                          text=True, check=True).stdout.strip()
    return {"code_hash": hashlib.sha256(f"{w}:{head}".encode()).hexdigest(),
            "wrapper_sha256": w, "git_head": head,
            "g3_script_sha256": sha256_file(os.path.join(ROOT, "tools", "tw_strong_move",
                                                         "g3_intraday_census.py"))}


def read_tsv(path: str) -> pd.DataFrame:
    """g3's TSV has a section literally named 'null', which pandas reads as NaN."""
    return pd.read_csv(path, sep="\t", na_values={"section": []}, keep_default_na=True,
                       converters={"section": str})


def run_variant(name: str, fixes: tuple, p, ex) -> tuple[pd.DataFrame, str]:
    """g3.main() verbatim with the pool swapped; returns (its TSV, its stdout)."""
    out = os.path.join(WORK, f"g3_{name}.tsv")
    g3.load = lambda *a, **k: (p, ex)
    g3.am_pool = lambda p_, ex_, _fx=fixes, **_: am_pool(p_, ex_, _fx)
    argv, sys.argv = sys.argv, ["g3_intraday_census", "--out", out]
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            g3.main()
    finally:
        sys.argv = argv
    log = buf.getvalue()
    with open(os.path.join(WORK, f"g3_{name}.log"), "w") as fh:
        fh.write(log)
    return read_tsv(out), log


def readings(df: pd.DataFrame, log: str) -> dict:
    u = df[(df.section == "unconditional") & (df.rule == "pool_all")].set_index("leg")
    q = df[df.section == "quintile"]
    tk = df[df.section == "topk"]
    nl = df[df.section == "null"].set_index("leg")
    m = re.search(r"DEV (\d+) d \((\S+)\.\.(\S+)\), (\d+) scoreable \| pool median (\d+)", log)
    folds_am = re.search(r"am  : .*per-fold day-mean \[([^\]]*)\]", log).group(1)
    r = {"dev": int(m.group(1)), "dev_days": [m.group(2), m.group(3), int(m.group(4))],
         "pool_median_names": int(m.group(5))}
    # L-TSM09
    r["TSM09"] = {"am_mean_bps": float(u.loc["am", "mean_bps"]),
                  "am_median_bps": float(u.loc["am", "median_bps"]),
                  "am_pos": float(u.loc["am", "pos"]), "am_n": int(u.loc["am", "n"]),
                  "am_fold_daymean_bps": [float(x) for x in folds_am.split()],
                  "mid_mean_bps": float(u.loc["mid", "mean_bps"])}
    r["TSM09"]["signal"] = bool(r["TSM09"]["am_mean_bps"] < 0)
    # L-TSM10: Q5 vs min(Q1..Q4), all rules x {mean, median}; top-10 vs null p95
    qt = {}
    for rule in RULES:
        t = q[q.rule == rule].set_index("bucket")
        qt[rule] = {}
        for stat in ("mean_bps", "median_bps"):
            lo = t.loc[["Q1", "Q2", "Q3", "Q4"], stat]
            qt[rule][stat] = {"Q": {b: float(t.loc[b, stat]) for b in t.index},
                              "Q5": float(t.loc["Q5", stat]), "minQ1_4": float(lo.min()),
                              "argminQ1_4": str(lo.idxmin()),
                              "gap": float(t.loc["Q5", stat] - lo.min())}
    top10 = {}
    for rule in RULES:
        row = tk[(tk.rule == rule) & (tk.k == 10)].iloc[0]
        nul = float(nl.loc[row.leg, "gross_fold_med_bps"])
        top10[rule] = {"leg": row.leg, "gross_fold_med_bps": float(row.gross_fold_med_bps),
                       "null95_fold_med_bps": nul,
                       "margin": float(row.gross_fold_med_bps - nul)}
    av = qt["am_volsurge"]["median_bps"]
    r["TSM10"] = {"reading": av["gap"], "Q5": av["Q5"], "minQ1_4": av["minQ1_4"],
                  "argminQ1_4": av["argminQ1_4"], "quintiles": qt, "top10_vs_null": top10,
                  "null95": {k: float(v) for k, v in nl["gross_fold_med_bps"].items()},
                  "signal_parts": {
                      "Q5_most_negative_all_12": bool(all(qt[ru][s]["gap"] < 0 for ru in RULES
                                                          for s in ("mean_bps", "median_bps"))),
                      "top10_below_null95_all_6": bool(all(v["margin"] < 0
                                                           for v in top10.values()))}}
    r["TSM10"]["signal"] = all(r["TSM10"]["signal_parts"].values())
    # L-TSM11: gap k=10 short net %/yr
    gk = tk[(tk.rule == "gap") & (tk.k == 10)].iloc[0]
    r["TSM11"] = {"reading": float(gk.short_net_ann_pct),
                  "short_net58_bps": float(gk.short_net58_bps),
                  "short_noslip58_bps": float(gk.short_noslip58_bps),
                  "short_noslip_ann_pct": float(gk.short_noslip58_bps) / 1e4 * ANN * 100,
                  "gross_fold_med_bps": float(gk.gross_fold_med_bps),
                  "net58_fold_med_bps": float(gk.net58_fold_med_bps),
                  "max_short_net58_12cells": float(tk.short_net58_bps.max()),
                  "max_long_gross_fold_med_12cells": float(tk.gross_fold_med_bps.max()),
                  "signal_parts": {
                      "gap_k10_short_noslip_gt0": bool(gk.short_noslip58_bps > 0),
                      "gap_k10_short_net_lt0": bool(gk.short_net58_bps < 0),
                      "all12_short_net_lt0": bool((tk.short_net58_bps < 0).all()),
                      "all12_long_gross_lt0": bool((tk.gross_fold_med_bps < 0).all())}}
    r["TSM11"]["signal"] = all(r["TSM11"]["signal_parts"].values())
    return r


def grade(delta: float, m: float, flipped: bool) -> str:
    if flipped or abs(delta) >= m:
        return "翻"
    return "穩" if abs(delta) < 0.25 * m else "動搖"


def main() -> None:
    t0 = time.time()
    os.makedirs(WORK, exist_ok=True)
    p, ex_all, manifest = load_inputs()
    ex = {k: ex_all[k] for k in g3.EXEC_KEYS + ("px_last",)}
    del ex_all
    orig_am_pool = g3.am_pool
    assert am_pool(p, ex, ()).equals(orig_am_pool(p, ex, fixes=())), "wrapper old pool != g3 am_pool"
    print(f"inputs {p.raw_close.shape} {time.time() - t0:.0f}s; old pool bit-equal to g3.am_pool",
          flush=True)

    runs = {"old": ()} | dict(VARIANTS["am_pool"])
    R, pool_n = {}, {}
    for name, fx in runs.items():
        t1 = time.time()
        df, log = run_variant(name, fx, p, ex)
        R[name] = readings(df, log)
        if name == "old":
            pub = read_tsv(PUBLISHED_TSV)
            R[name]["tsv_equal_published"] = bool(df.round(4).equals(pub.round(4)))
            num = df.select_dtypes("number").to_numpy(float)
            pnum = pub.select_dtypes("number").to_numpy(float)
            R[name]["tsv_max_abs_diff_vs_published"] = float(np.nanmax(np.abs(num - pnum)))
        ok = am_pool(p, ex, fx)
        pool_n[name] = int(ok.values.sum())
        print(f"{name:15s} fixes={fx} {time.time() - t1:.0f}s | TSM09 {R[name]['TSM09']['am_mean_bps']:+.4f}"
              f" | TSM10 {R[name]['TSM10']['reading']:+.4f} sig={R[name]['TSM10']['signal']}"
              f" | TSM11 {R[name]['TSM11']['reading']:+.4f} sig={R[name]['TSM11']['signal']}",
              flush=True)
    g3.am_pool = orig_am_pool
    runtime = time.time() - t0

    prov = {**code_hash(), "data_manifest_hash": manifest,
            "platform_version": open(os.path.join(ROOT, "PLATFORM_VERSION")).read().strip(),
            "runtime_s": round(runtime, 1),
            "generated_at": dt.datetime.now(dt.timezone.utc).isoformat(),
            "recipe": "tools/tw_strong_move/g3_intraday_census.py::main (report_commit a36a314), "
                      "--draws 200 --seed 0, pool = s1_census.am_pool(fixes=F)",
            "scratch_outputs": WORK, "pool_symdays_all_years": pool_n,
            "dev_days_by_variant": {k: v["dev_days"] for k, v in R.items()},
            "old_tsv_equal_published": R["old"]["tsv_equal_published"],
            "old_tsv_max_abs_diff_vs_published": R["old"]["tsv_max_abs_diff_vs_published"]}
    singles = ("turnover_raw", "floor_raw_prev")
    common_notes = ("am_pool is g3's inline hygiene copy (R2); wrapper runs g3.main() verbatim with "
                    "g3.am_pool / g3.load swapped in-process. lock_same_track n/a. "
                    "dev_days (>=20 names) are pool-determined and recomputed per variant. "
                    "No 0050 leg -> K2 n/a.")

    def write(lesson, key, published, prec, reading_def, m, m_unit, signal_def, delta_def,
              k1_extra=None, notes=""):
        val = lambda v: R[v][key]["reading"] if "reading" in R[v][key] else R[v][key]["am_mean_bps"]  # noqa: E731
        sig = lambda v: R[v][key]["signal"]  # noqa: E731
        old = val("old")
        tol = prec / 2
        k1 = {"diff": old - published, "tol": tol,
              "reproduced": bool(abs(old - published) <= tol)}
        if k1_extra:
            k1.update(k1_extra)
            k1["reproduced"] = bool(k1["reproduced"] and k1_extra["reproduced_parts"])
        flipped = bool(sig("old") != sig("full"))
        d = {v: (val(v) - old) for v in ("full",) + singles}
        rec = {"campaign_id": CAMPAIGN, "stage": "S2", "lesson": lesson, "tier": "T1",
               "pool_def": "am_pool", "reading_def": reading_def, "published": published,
               "print_precision": prec, "old": old, "k1": k1,
               "variants": {"full": val("full"), "turnover_raw": val("turnover_raw"),
                            "floor_raw_prev": val("floor_raw_prev"), "lock_same_track": None},
               "delta": {"full": d["full"], "turnover_raw": d["turnover_raw"],
                         "floor_raw_prev": d["floor_raw_prev"], "lock_same_track": None},
               "delta_def": delta_def, "m": m, "m_unit": m_unit, "signal_def": signal_def,
               "signal_old": sig("old"), "signal_full": sig("full"), "flipped": flipped,
               "grade": grade(d["full"], m, flipped) if k1["reproduced"] else "無法重現",
               "k2": None,
               "detail": {v: R[v][key] for v in runs},
               "notes": (notes + " " + common_notes).strip(), **prov}
        if not k1["reproduced"]:
            rec["delta"] = None
        with open(os.path.join(OUT_DIR, f"s2_{lesson}.json"), "w") as fh:
            json.dump(rec, fh, indent=1, ensure_ascii=False, default=str)
        print(f"{lesson} | pub {published} | old {old:+.4f} | K1 {k1['reproduced']} | full "
              f"{val('full'):+.4f} | dfull {d['full']:+.4f} | dturn {d['turnover_raw']:+.4f} "
              f"dfloor {d['floor_raw_prev']:+.4f} | m {m} | flip {flipped} | {rec['grade']}",
              flush=True)

    write("L-TSM09", "TSM09", -24.3, 0.1,
          "am leg gross (vwpc/vw30-1) mean over all am_pool cells on dev_days, bps/session "
          "(g3 §1, TSV unconditional/pool_all/am mean_bps)",
          24.3, "bps/場（毛利）", "am_pool 全格平均 < 0（full 池下 >= 0 即翻）", "reading(full) - reading(old)",
          notes="Deterministic (§1 uses no rng).")
    o10 = R["old"]["TSM10"]
    parts = {"Q5": {"published": -13, "old": o10["Q5"], "diff": o10["Q5"] + 13},
             "minQ1_4": {"published": -10, "old": o10["minQ1_4"], "argmin": o10["argminQ1_4"],
                         "diff": o10["minQ1_4"] + 10}}
    write("L-TSM10", "TSM10", -3.0, 1,
          "am_volsurge (mid leg) quintile MEDIAN gap Q5 - min(Q1..Q4), bps/session; published "
          "'Q5 -13 vs Q1 -10' (gap -3); min taken over Q1..Q4 recomputed in each pool",
          3, "bps/場（毛利，分位中位差）",
          "all 6 rules x {mean, median}: Q5 < min(Q1..Q4); and all 6 rules' k=10 gross fold-median "
          "< same-leg random_k10 p95 fold-median. Any failure under full = flip",
          "(Q5_new - minQ1..4_new) - (Q5_old - minQ1..4_old), am_volsurge median",
          k1_extra={"parts": parts, "reproduced_parts": bool(abs(parts["Q5"]["diff"]) <= 0.5
                                                             and abs(parts["minQ1_4"]["diff"]) <= 0.5)},
          notes="R8: the random-10 null (seed 0, 200 draws) is part of the signal; its rng stream "
                "depends only on okn.shape (dev_days x symbols), so delta in the null includes MC "
                "resampling wherever dev_days or pool membership changes. The deciding reading "
                "(quintile median gap) is deterministic.")
    write("L-TSM11", "TSM11", -46.9, 0.1,
          "gap k=10 short-side net (43.5 bps day-trade cost + slippage), four-fold median, %/yr "
          "(= bps x 2.45; g3 §3 short_net_ann_pct)",
          46.9, "%/yr（= bps/場 × 2.45）",
          "gap k=10 short_noslip58_bps > 0 and short_net58_bps < 0; all 12 cells short_net58_bps < 0; "
          "all 12 cells long gross_fold_med_bps < 0. Any failure under full = flip",
          "reading(full) - reading(old)", notes="Deterministic (§3 uses no rng).")
    print(f"total {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
