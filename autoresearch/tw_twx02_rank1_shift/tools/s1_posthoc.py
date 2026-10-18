"""TWD-DAT-007 S1 post-hoc (NOT pre-registered, does not gate): price-basis artefact sensitivity.

s1_decomp.json showed Δ concentrated on 4 days whose full-pool rank#1 is 8476 with a ≈ −50% label;
tw_daily raw_close for 8476 alternates by a factor ~2 day to day while the 13:00 snapshot (p1300) is
flat. Two sensitivities, both arms, same reading path as s1_decomp:

  S-a  drop name-days with |chg@c(t-1)| > 10.5% before ranking (decision-time knowable: TW ±10% limit)
  S-b  drop days on which either arm's rank#1 label |Y| > 25% (label-based, i.e. hindsight cleaning)

    uv run python autoresearch/tw_twx02_rank1_shift/tools/s1_posthoc.py
"""
from __future__ import annotations

import datetime as dt
import json
import os
import time

import numpy as np

import s1_decomp as sd

CHG_CAP = 0.105
Y_CAP = 0.25


def arm_capped(p, ex, fixes, unbuy, board):
    orig = sd.with_fixes(fixes)
    try:
        Y, rk = sd.g1.universe(p, ex, board, "V", sd.N_TOP, pool_def="aprime")
    finally:
        sd.g1.pool_mask = orig
    out = {}
    rk_ok = rk.where(sd.g1.sel(rk, None, sd.N_TOP)).where(~unbuy)
    for tag, r in (("as_quoted", rk), ("buyable_only", rk_ok)):
        g = sd.g1.basket(Y, sd.g1.sel(r, 1, sd.N_TOP))
        out[tag] = float(sd.g1.stats(g, sd.COST)["net_bps"])
    return out, Y, rk


def main() -> None:
    t0 = time.time()
    p, ex, manifest = sd.s1.load_inputs()
    assert manifest == sd.SHA, f"input pin mismatch: {manifest}"
    unbuy = sd.g1.flags(p, ex)["unbuyable"]
    chg = sd.g1.boards(p)["chg"]
    res = {k: sd.arm(p, ex, fx, unbuy) for k, fx in (("old", ()), ("full", sd.FULL))}
    rec = {"base": {k: {t: float(res[k][t]["stats"]["net_bps"]) for t in ("as_quoted", "buyable_only")}
                    for k in res}}
    # census of impossible moves inside each arm's ranked universe
    cen = {}
    for k in res:
        rk, Y = res[k]["rk"], res[k]["Y"]
        inpool = rk.notna()
        big_chg = inpool & chg.reindex_like(rk).abs().gt(CHG_CAP)
        big_y = inpool & Y.reindex_like(rk).abs().gt(Y_CAP)
        top = big_chg.sum().sort_values(ascending=False)
        cen[k] = {"name_days_in_pool": int(inpool.sum().sum()),
                  "name_days_abs_chg_gt_cap": int(big_chg.sum().sum()),
                  "name_days_abs_y_gt_cap": int(big_y.sum().sum()),
                  "symbols_abs_chg_gt_cap": int((top > 0).sum()),
                  "top_symbols_abs_chg_gt_cap": {s: int(n) for s, n in top[top > 0].head(10).items()},
                  "rank1_days_abs_chg_gt_cap": int((big_chg & sd.g1.sel(rk, 1, sd.N_TOP)).sum().sum())}
    rec["census"] = cen
    # S-a: decision-time cap on the board
    capped = chg.where(chg.abs().le(CHG_CAP))
    rec["S_a_chg_cap"] = {k: arm_capped(p, ex, fx, unbuy, capped)[0]
                          for k, fx in (("old", ()), ("full", sd.FULL))}
    # S-b: hindsight label cap on rank#1 days
    sb = {}
    for tag in ("as_quoted", "buyable_only"):
        A, B = res["old"][tag], res["full"][tag]
        D = A["g"].index.intersection(B["g"].index)
        bad = [t for t in D if abs(A["g"].at[t]) > Y_CAP or abs(B["g"].at[t]) > Y_CAP]
        keep = D.difference(bad)
        sb[tag] = {"dropped_days": [str(t.date()) for t in bad],
                   "dropped_rank1": {str(t.date()): [A["name"].at[t], B["name"].at[t]] for t in bad},
                   "old": float(A["net"].reindex(keep).mean() * 1e4),
                   "full": float(B["net"].reindex(keep).mean() * 1e4)}
    rec["S_b_label_cap"] = sb
    # 8476 trace (the 4 dominating days)
    s = "8476"
    w = p.raw_close.loc["2021-10-20":"2021-11-02", s]
    rec["trace_8476"] = {str(t.date()): {"raw_close": float(w.at[t]),
                                         "p1300": float(ex["p1300"].at[t, s]),
                                         "fac": float(ex["fac"].at[t, s]),
                                         "chg_board": float(chg.at[t, s])} for t in w.index}
    rec.update({"campaign_id": sd.CAMPAIGN, "stage": "S1", "trial": "s1_posthoc",
                "pre_registered": False, "chg_cap": CHG_CAP, "y_cap": Y_CAP,
                **sd.provenance(), "data_manifest_hash": manifest,
                "runtime_s": round(time.time() - t0, 1),
                "generated_at": dt.datetime.now(dt.timezone.utc).isoformat()})
    path = os.path.join(sd.OUT_DIR, "s1_posthoc.json")
    with open(path, "w") as fh:
        json.dump(rec, fh, indent=1, ensure_ascii=False, default=str)
    print(json.dumps({k: v for k, v in rec.items() if k != "trace_8476"}, ensure_ascii=False,
                     default=str)[:4000])
    print("wrote", path)


if __name__ == "__main__":
    main()
