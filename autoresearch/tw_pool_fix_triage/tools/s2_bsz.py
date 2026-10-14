"""TWD-DAT-005 S2 (T1), group g2: L-TSM06 under the corrected pool.

Decisive reading (registry): Spearman(breadth, entry-day cohort net) of the mom20
carrier on dev_wvalid, from `autoresearch/tw_breadth_sizing/tools/s1_k1_feasibility.py`
(BSZ-A, 4b952b4). This wrapper runs that script's `main()` verbatim once per pool
variant, with exactly two names swapped inside this process:

  * `s1k1.load_panels` -> the pinned (p, ex) of `s1_census.load_inputs`
                          (ex cut to tw_strong_move EXEC_KEYS + px_last);
  * `s1k1.pool_mask`   -> `functools.partial(common.pool_mask, fixes=F)`,
                          F from `s1_census.VARIANTS['aprime']`.

The signal also names the four inner-val gate x carrier Spearmans of
`g2_5_market_gate.py:main()` (:180-193, `diag_*` rows). Those are rng-free and are
recomputed here with that script's own functions (gate_vars / narrow / econ_gated,
base book, the same qcut + Spearman), pool passed as `ok`.

Nothing under tools/ or modules/ is edited (K4). Deterministic (no rng).

    uv run python autoresearch/tw_pool_fix_triage/tools/s2_bsz.py
"""
from __future__ import annotations

import contextlib
import functools
import io
import os
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
for d in (ROOT, HERE):
    if d not in sys.path:
        sys.path.insert(0, d)

import tools.tw_xsec.common as common  # noqa: E402
from s1_census import SCRATCH  # noqa: E402
from s2_g2 import POOL_VARIANTS, grade, inputs, k1, pools, write_json  # noqa: E402

import autoresearch.tw_breadth_sizing.tools.s1_k1_feasibility as s1k1  # noqa: E402

WORK = os.path.join(SCRATCH, "s2_bsz")
PUB_DIAG = os.path.join(ROOT, "autoresearch", "tw_breadth_sizing", "reports", "stageA_k1_diag.tsv")


def run_s1k1(variant: str, p, ex) -> tuple[pd.DataFrame, str]:
    out = os.path.join(WORK, f"stageA_k1_{variant}")
    s1k1.load_panels = lambda *a, **k: (p, ex)
    s1k1.pool_mask = functools.partial(common.pool_mask, fixes=POOL_VARIANTS[variant])
    argv, sys.argv = sys.argv, ["s1_k1_feasibility", "--out", out]
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            s1k1.main()
    finally:
        sys.argv = argv
    with open(out + ".log", "w") as fh:
        fh.write(buf.getvalue())
    return pd.read_csv(out + "_diag.tsv", sep="\t"), buf.getvalue()


def g25_diag(p, ex, ok) -> dict:
    """`g2_5_market_gate.main()` :146-193 (base book + entry-day diag), rng-free part."""
    from tools.tw_strong_move import g2_5_market_gate as g25
    from tools.tw_strong_move.common import MIN_NAMES, fwd_ret, signals, top_k
    from tools.tw_xsec.folds import dev_index, folds
    from tools.tw_xsec.g1_baselines import flags
    k, H = g25.MAIN_K, g25.MAIN_H
    unbuy = flags(p, ex)["unbuyable"]
    dev = dev_index(p.adj_close.index)
    F = folds(len(dev), g25.PURGE)
    R = fwd_ret(ex["vwpc"], p.adj_close, H)
    day_ok = ok.sum(axis=1).ge(MIN_NAMES)
    Z = g25.gate_vars(p, ex, ok)
    sig = signals(p, ex)
    SL = [g25.Slice(p, ex, ok, unbuy, R, day_ok, d[day_ok.reindex(d).fillna(False).to_numpy()], H)
          for d in (dev[f.inner_val] for f in F)]
    out = {}
    for carrier in g25.CARRIERS:
        M_full = top_k(sig[carrier], ok, k) & day_ok.to_numpy()[:, None]
        base_s = []
        for S in SL:
            c = M_full.loc[S.sl].any()
            c = c[c].index
            base_s.append(g25.econ_gated(M_full.loc[S.sl, c], g25.narrow(S, c), None, H)[2])
        sall = pd.concat(base_s).sort_index().dropna()
        for gname, z in Z.items():
            d = pd.DataFrame({"net": sall, "z": z.reindex(sall.index)}).dropna()
            q = pd.qcut(d.z, 5, labels=False, duplicates="drop")
            out[f"{carrier}x{gname}"] = {
                "spearman": float(d.z.corr(d.net, method="spearman")),
                "q_bps": [float(v) * 1e4 for v in d.groupby(q).net.mean()]}
    return out


def neg_steps(q: list) -> int:
    return int(sum(b < a for a, b in zip(q[:-1], q[1:])))


def signal(diag: pd.DataFrame, g25d: dict) -> dict:
    sp = lambda c, f: float(diag[(diag.carrier == c) & (diag.face == f)].spearman.iloc[0])  # noqa: E731
    qb = lambda c, f: eval(diag[(diag.carrier == c) & (diag.face == f)].q_bps.iloc[0])  # noqa: E731
    conds = {"mom20_dev_wvalid_spearman_gt0": sp("mom20", "dev_wvalid") > 0}
    for f in ("inner_val", "dev_wvalid", "dev_all"):
        conds[f"mom60_{f}_spearman_lt0"] = sp("mom60", f) < 0
        conds[f"mom60_{f}_adjdiff_neg_ge3of4"] = neg_steps(qb("mom60", f)) >= 3
    for key, v in g25d.items():
        conds[f"g2_5_inner_val_{key}_spearman_lt0"] = v["spearman"] < 0
    return {"holds": all(conds.values()), "conditions": conds,
            "spearman": {f"{c}/{f}": sp(c, f) for c in ("mom20", "mom60")
                         for f in ("dev_wvalid", "dev_all", "inner_val", "test")},
            "mom60_neg_steps": {f: neg_steps(qb("mom60", f))
                                for f in ("inner_val", "dev_wvalid", "dev_all")},
            "g2_5_inner_val": g25d}


def main() -> None:
    os.makedirs(WORK, exist_ok=True)
    t0 = time.time()
    p, ex, manifest = inputs()
    P = pools(p, ex)
    res = {}
    for v in POOL_VARIANTS:
        diag, log = run_s1k1(v, p, ex)
        g = g25_diag(p, ex, P[v])
        res[v] = {"diag": diag, "g25": g, "signal": signal(diag, g)}
        r = float(diag[(diag.carrier == "mom20") & (diag.face == "dev_wvalid")].spearman.iloc[0])
        res[v]["reading"] = r
        print(f"{v:16s} mom20/dev_wvalid spearman {r:+.4f} | signal holds "
              f"{res[v]['signal']['holds']} | {time.time()-t0:.0f}s", flush=True)
    pub = pd.read_csv(PUB_DIAG, sep="\t")
    num = ["n_q1", "top2_share", "spearman", "n_days"]
    mine = res["old"]["diag"].set_index(["carrier", "face"])[num]
    pubi = pub.set_index(["carrier", "face"])[num]
    tsv_match = bool(np.allclose(mine.loc[pubi.index].round(4).to_numpy(float),
                                 pubi.to_numpy(float), atol=1.5e-4, rtol=0))
    old, published, m = res["old"]["reading"], 0.021, 0.021
    kk = k1(old, published, 0.001)
    dv = {v: res[v]["reading"] for v in POOL_VARIANTS if v != "old"}
    delta = {v: dv[v] - old for v in dv}
    so, sf = res["old"]["signal"], res["full"]["signal"]
    flipped = bool(so["holds"] and not sf["holds"])
    rec = {
        "lesson": "L-TSM06", "tier": "T1", "pool_def": "aprime",
        "reading_def": "Spearman(breadth(t), entry-day mom20 top-10 cohort net bps) on dev_wvalid "
                       "(s1_k1_feasibility.py; breadth denominator = the pool)",
        "published": published, "print_precision": 0.001, "old": old,
        "k1": kk, "old_diag_matches_published_tsv_4dp": tsv_match,
        "variants": dv, "delta": delta, "delta_def": "spearman(full) - spearman(old)",
        "m": m, "m_unit": "Spearman ρ",
        "signal_def": "mom20 x breadth dev_wvalid Spearman > 0; AND mom60 inner_val/dev_wvalid/dev_all "
                      "Spearman < 0; AND mom60 those 3 faces adjacent quintile diffs >= 3/4 negative; "
                      "AND the 4 g2_5 inner-val combos Spearman < 0. Any one failing under full = flip",
        "signal_old": so, "signal_full": sf,
        "signal_singles": {v: res[v]["signal"] for v in POOL_VARIANTS if v not in ("old", "full")},
        "flipped": flipped,
        "grade": grade(delta["full"], m, flipped) if kk["reproduced"] else "無法重現",
        "k2": None,
        "notes": "Deterministic (no rng). The pool moves both x (breadth denominator) and y "
                 "(cohort picks). No 0050 leg in the reading (ma60 combos are signal-only "
                 "sub-conditions; 0050 unmasked) -> k2 n/a. Old diag table vs published "
                 f"stageA_k1_diag.tsv (n_q1/top2/spearman/n_days, 4 dp) match: {tsv_match}.",
    }
    if not kk["reproduced"]:
        rec["delta"] = None
    path = write_json("s2_L-TSM06.json", rec, __file__, manifest, t0)
    print(f"L-TSM06: old {old:+.4f} full {dv['full']:+.4f} d {delta['full']:+.4f} flip {flipped} "
          f"grade {rec['grade']} -> {path}")


if __name__ == "__main__":
    main()
