"""HH-790 E1: does the Study A' reading "N100 k5 rank hold f=0 +49.6" move under the
HH-775 pool corrections?  (exploratory; inner-val 2019-2024 only, already spent)

Reading under test: `study_a_prime.md` §7.1, row `rank | 100`, column
"hold f=0 median (Q1)" = **+49.6 (+20.3)**, per fold +77.8 / +21.3 / +17.5 / +88.7
(ann %, @58.5 bps round trip, k=5, model arm) -- produced 2026-09-07 by
`tools/tw_xsec/g2_aprime_overfit.py --pool-def aprime` (830e4cb).

This wrapper changes NOTHING in the selector, labels, folds or accounting: it
re-runs that script's `fit_predict("rank", ...)` and `evaluate(...)` verbatim
(imported, not copied) on stacks rebuilt exactly like `g2_meta.load_all`, the
only difference being `pool_mask(..., fixes=<variant>)` threaded into the two
places `load_all` reaches it (`load_all` itself for the W leg, `g2_probe.build`
for X / labels / V). The `base` config is run alongside as a second
reproduction check (§7.1 base N=100 = +44.1). Only the model arm is run: for
`base` / `rank` it never touches the rng, so the junk arms are irrelevant to it.

Pins / reproduction assumptions (all recorded in the T0 JSON):
  * `tw_xsec_exec.pkl` and `us_daily.pkl` pinned to FROZEN_E_GROUP_SHA256.
  * US features: the 2026-09-07 run read `Datas/us_daily.pkl` (Alpaca cache,
    pre-HH-670); the current `fetch_us_daily` reads the DB. We feed the pinned
    pickle so the inputs match the original run.
  * `tw_daily.bars` read with `end=2026-09-04` (= last day of the exec cache;
    the original run had no `end`, but on 2026-09-07 the DB ended there), so
    the back-adjust anchor matches. `meta['content_sha256']` recorded.
  * `px_last` for the fixes comes from the exec frame itself
    (`attach_px_last(ex, p, source=exec_df)`), not from a second file.

    uv run python autoresearch/hh775_pool_fix_displacement/tools/e1_aprime_displacement.py
"""
from __future__ import annotations

import argparse
import datetime as dt
import functools
import hashlib
import json
import os
import subprocess
import sys
import time

import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from modules.input_pin import verify_file  # noqa: E402
import tools.tw_xsec.common as common  # noqa: E402
import tools.tw_xsec.g2_probe as g2_probe  # noqa: E402
from tools.tw_xsec.build_exec import to_panels  # noqa: E402
from tools.tw_xsec.folds import dev_index, folds  # noqa: E402
from tools.tw_xsec.g0_census import align  # noqa: E402
from tools.tw_xsec.g1_baselines import flags  # noqa: E402
from tools.tw_xsec.g2_aprime_overfit import K_TRADE, evaluate, fit_predict  # noqa: E402
from tools.tw_xsec.g2_meta import K_LABEL  # noqa: E402

CAMPAIGN = "hh775_pool_fix_displacement"
TRIAL = "E1"
N = 100
POOL_DEF = "aprime"
START = "2015-01-01"
END = "2026-09-04"
SEED = 42
OLD_READING = 49.6            # study_a_prime.md §7.1 rank N=100 hold f=0 median
OLD_BASE = 44.1               # same table, base N=100
TOL = 0.05                    # report rounds to 0.1
METRIC = "hold_f0_median_ann_pct_k5_innerval (rank, N=100, model arm, @58.5bps)"
VARIANTS = {
    "old": (),
    "full": tuple(common.POOL_FIXES),
    "turnover_raw": ("turnover_raw",),
    "floor_raw_prev": ("floor_raw_prev",),
    "lock_same_track": ("lock_same_track",),
}
DATAS = "/mnt/research-datas/Datas"
OUT_DIR = os.path.join(ROOT, "autoresearch", CAMPAIGN, "t0")
SCRATCH = os.path.expanduser("~/.cache/hh790")


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        h.update(f.read())
    return h.hexdigest()


def code_hash() -> dict:
    w = sha256_file(os.path.abspath(__file__))
    head = subprocess.run(["git", "-C", ROOT, "rev-parse", "HEAD"], capture_output=True,
                          text=True, check=True).stdout.strip()
    return {"code_hash": hashlib.sha256(f"{w}:{head}".encode()).hexdigest(),
            "wrapper_sha256": w, "git_head": head}


def build_stack(p, ex, unb, V_raw, W_raw, fixes: tuple) -> tuple[dict, pd.DataFrame]:
    """`g2_meta.load_all` for one N, pool_mask(fixes=) threaded through. Same logic."""
    pm = functools.partial(common.pool_mask, fixes=fixes)
    orig = g2_probe.pool_mask
    g2_probe.pool_mask = lambda p_, ex_, pool_def, **_: pm(p_, ex_, pool_def)
    try:
        ok = pm(p, ex, POOL_DEF)
        W_all = (ex["vwpc"] / ex["vw15"] - 1.0).where(ok)
        V, G, M, f = g2_probe.build(p, ex, N, POOL_DEF)
    finally:
        g2_probe.pool_mask = orig
    keep = M.sum(axis=1).ge(20) & V.notna().any(axis=1)
    dev = dev_index(V.index[keep])
    Vd = V.loc[dev].copy()
    Wd = W_all.reindex(index=dev, columns=V.columns).copy()
    if "0050" in Vd.columns:
        Vd["0050"] = V_raw["0050"].reindex(dev)
        Wd["0050"] = W_raw["0050"].reindex(dev)
    d = {"dev": dev, "cols": list(f), "V": Vd, "W": Wd,
         "long": g2_probe.stack(V, G, M, f, dev, N, K_LABEL, "window", unb),
         "ok": ok, "M": M}
    return d, ok


def run_cfg(d: dict, cfg: str) -> dict:
    rng = np.random.default_rng(SEED)        # unused by base / rank
    out = {}
    for fd in folds(len(d["dev"])):
        tr = d["long"].loc[d["long"].index.get_level_values(0).isin(d["dev"][fd.inner_train])]
        iv = d["long"].loc[d["long"].index.get_level_values(0).isin(d["dev"][fd.inner_val])]
        Vw = d["V"].loc[d["dev"][fd.inner_val]]
        Ww = d["W"].loc[d["dev"][fd.inner_val]]
        s_tr, s_iv, info = fit_predict(cfg, tr[d["cols"]], tr.y, iv[d["cols"]], rng)
        r = evaluate(tr, iv, s_tr, s_iv, Vw, Ww)
        r["n_iter"] = info.get("n_iter")
        r["iv_dates"] = [str(d["dev"][fd.inner_val][0].date()), str(d["dev"][fd.inner_val][-1].date())]
        out[fd.k] = r
    hold = np.array([out[k]["hold"] for k in sorted(out)])
    return {"median": float(np.median(hold)), "q1": float(np.percentile(hold, 25)),
            "per_fold": [round(float(x), 4) for x in hold],
            "auc_iv": [round(out[k]["auc_iv"], 5) for k in sorted(out)],
            "auc_tr": [round(out[k]["auc_tr"], 5) for k in sorted(out)],
            "rot": [round(out[k]["rot"], 4) for k in sorted(out)],
            "n_iter": [out[k]["n_iter"] for k in sorted(out)],
            "iv_dates": [out[k]["iv_dates"] for k in sorted(out)]}


def change(new: pd.DataFrame, old: pd.DataFrame, days: pd.DatetimeIndex) -> dict:
    a = old.reindex(index=days).fillna(False).astype(bool)
    b = new.reindex(index=days, columns=a.columns).fillna(False).astype(bool)
    sd = (a ^ b)
    yr = days.year
    per_year = {}
    for y in sorted(set(yr)):
        m = yr == y
        per_year[str(y)] = {"old_symdays": int(a[m].values.sum()),
                            "symdiff": int(sd[m].values.sum()),
                            "ratio": float(sd[m].values.sum() / max(a[m].values.sum(), 1))}
    return {"old_symdays": int(a.values.sum()), "new_symdays": int(b.values.sum()),
            "only_old": int((a & ~b).values.sum()), "only_new": int((b & ~a).values.sum()),
            "symdiff": int(sd.values.sum()),
            "ratio": float(sd.values.sum() / max(a.values.sum(), 1)), "per_year": per_year}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variants", default=",".join(VARIANTS))
    ap.add_argument("--force", action="store_true", help="continue even if old does not reproduce")
    a = ap.parse_args()
    variants = a.variants.split(",")
    assert variants[0] == "old", "old must run first (reproduction gate)"
    os.makedirs(OUT_DIR, exist_ok=True)
    os.makedirs(SCRATCH, exist_ok=True)
    t0 = time.time()

    exec_path = os.path.join(DATAS, "tw_xsec_exec.pkl")
    us_path = os.path.join(DATAS, "us_daily.pkl")
    manifest = {"tw_xsec_exec.pkl": verify_file(exec_path, "frozen"),
                "us_daily.pkl": verify_file(us_path, "frozen")}
    us_cache = pd.read_pickle(us_path)
    # the 2026-09-07 run's US source (the Alpaca cache that predates us_daily.bars), pinned
    g2_probe.fetch_us_daily = lambda syms, *a_, **k_: us_cache[list(syms)]

    p = common.load_daily_panels(START, engine=common.get_engine(), end=END)
    manifest["tw_daily.bars"] = p.meta["content_sha256"]
    print(f"panels: {p.meta['n_rows']} rows, {p.meta['n_symbols']} syms, "
          f"content_sha256={p.meta['content_sha256'][:16]}..  load {time.time() - t0:.0f}s",
          flush=True)
    exec_df = pd.read_pickle(exec_path)
    has_px_last = "px_last" in exec_df.columns
    p, ex = align(p, to_panels(exec_df))
    if has_px_last:
        ex = common.attach_px_last(ex, p, source=exec_df)
    else:
        cp = os.path.join(DATAS, "tw_min_close_panel.pkl")
        manifest["tw_min_close_panel.pkl"] = verify_file(cp, "frozen")
        ex = common.attach_px_last(ex, p, source=cp, sha256="frozen")
    del exec_df
    unb = flags(p, ex)["unbuyable"]
    V_raw = ex["vw15"].shift(-1) / ex["vwpc"] - 1.0
    W_raw = ex["vwpc"] / ex["vw15"] - 1.0
    print(f"aligned: {p.raw_close.shape}, px_last from "
          f"{'exec frame' if has_px_last else 'tw_min_close_panel.pkl'}", flush=True)

    ch = code_hash()
    pv = open(os.path.join(ROOT, "PLATFORM_VERSION")).read().strip()
    old = None
    for v in variants:
        fixes = VARIANTS[v]
        t1 = time.time()
        d, ok = build_stack(p, ex, unb, V_raw, W_raw, fixes)
        pd.to_pickle({"pool_def": POOL_DEF, "fixes": fixes,
                      N: {k: d[k] for k in ("dev", "cols", "V", "W", "long")}},
                     os.path.join(SCRATCH, f"tw_xsec_aprime_stack_N{N}_{v}.pkl"))
        rk = run_cfg(d, "rank")
        bs = run_cfg(d, "base")
        rec = {"campaign_id": CAMPAIGN, "trial": TRIAL, "variant": v, "fixes": list(fixes),
               "metric": METRIC, "value": round(rk["median"], 4),
               "value_q1": round(rk["q1"], 4), "rank": rk, "base_check": bs,
               "N": N, "k": K_TRADE, "pool_def": POOL_DEF,
               "dev_days": len(d["dev"]),
               "dev_range": [str(d["dev"][0].date()), str(d["dev"][-1].date())],
               "rows_long": int(len(d["long"])),
               "data_manifest_hash": manifest, "platform_version": pv,
               "assumptions": {"tw_daily_end": END, "tw_daily_start": START,
                               "us_source": "pinned Datas/us_daily.pkl (pre-HH-670)",
                               "px_last_source": "exec frame" if has_px_last
                               else "tw_min_close_panel.pkl"},
               **ch,
               "timestamp": dt.datetime.now(dt.timezone.utc).isoformat()}
        if v == "old":
            old = {"ok": ok, "M": d["M"], "dev": d["dev"], "value": rk["median"]}
            iv_days = pd.DatetimeIndex(np.concatenate(
                [d["dev"][fd.inner_val] for fd in folds(len(d["dev"]))]))
            old["iv_days"] = iv_days
            rec["delta_vs_old"] = 0.0
            rec["reproduces"] = {"rank": abs(round(rk["median"], 1) - OLD_READING) < TOL,
                                 "base": abs(round(bs["median"], 1) - OLD_BASE) < TOL,
                                 "reference": {"rank": OLD_READING, "base": OLD_BASE,
                                               "rank_per_fold": [77.8, 21.3, 17.5, 88.7]}}
        else:
            rec["delta_vs_old"] = round(rk["median"] - old["value"], 4)
        rec["period"] = {"surface": "inner-val, 4 folds (already spent)",
                         "windows": rk["iv_dates"]}
        rec["pool_change_ratio"] = change(ok, old["ok"], old["iv_days"])["ratio"]
        rec["pool_change"] = {"aprime_pool_mask": change(ok, old["ok"], old["iv_days"]),
                              "N100_members": change(d["M"], old["M"], old["iv_days"]),
                              "surface": "union of the old variant's 4 inner-val windows"}
        rec["elapsed_s"] = round(time.time() - t1, 1)
        path = os.path.join(OUT_DIR, f"e1_{v}.json")
        with open(path, "w") as fh:
            json.dump(rec, fh, indent=1, ensure_ascii=False, default=str)
        print(f"{v:16s} rank median {rk['median']:+7.2f} (Q1 {rk['q1']:+6.1f}) folds "
              f"{' '.join(f'{x:+.1f}' for x in rk['per_fold'])} | base {bs['median']:+6.2f} | "
              f"d {rec['delta_vs_old']:+6.2f} | pool chg {rec['pool_change_ratio']:.4f} "
              f"M chg {rec['pool_change']['N100_members']['ratio']:.4f} | {rec['elapsed_s']}s",
              flush=True)
        if v == "old" and not rec["reproduces"]["rank"] and not a.force:
            print("STOP: old pool does not reproduce +49.6", flush=True)
            sys.exit(3)
    print(f"total {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
