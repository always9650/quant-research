"""HH-790 E3/E5a/E5b -- displacement of the tristate hygiene pool when ONLY the turnover axis
moves from tw_daily `volume x raw_close` to the 1min track `volume x px_last` (HH-775 fixT).

Scope (exploratory, measurement only, no retraining):
  * `tools/tw_tristate/handbook_pool.hygiene` is called twice with identical inputs except
    `p.turnover`: (old) `Panels.turnover` = volume x tw_daily close (what `tw_tristate_pools.pkl`
    was built on); (raw_turnover) volume x px_last, px_last from `tw_min_close_panel.pkl["last"]`
    via PR #71's `attach_px_last` (the definition behind `pool_mask(fixes=("turnover_raw",))`).
    Only `liq_2e7` and `not_top10_weight` read p.turnover; prev close / limit-up / locks /
    lots / D1 flags are untouched. The old rebuild must equal the cached `pools["hygiene"]` bit
    for bit (sanity) before any delta is claimed.
  * E3 HD002 / HD011 (tw_stock_handbook_dl): headline = TEST-face net@38.0 four-fold median of
    the reported seed, re-evaluated from the cached score panels with the frozen iso/theta rule
    (inner-val calibration on the leg pool). The scores exist only on old-pool cells (labels are
    NaN outside the pool, `train_gbdt.stack`), so the raw-turnover read is EXIT-ONLY: cells that
    leave the pool are dropped, cells that enter are unscored. A full re-read needs retraining.
  * E5a W004 (tw_stock_microstructure): no cached scores, features are ranked inside the pool ->
    only the pool displacement on the overnight leg pool over its inner-val faces is reported.
  * E5b T001 gainer-1300 rank1-10 (tw_stock_tristate): zero-parameter rule -> fully recomputed
    (non-sticky net@38.0 DEV four-fold median), plus selection overlap with the cached mask.

Inputs are read from the READ-ONLY share (`--datas`, default /mnt/research-datas/Datas), each
pinned with `modules.input_pin.verify_file(path, "frozen")` before it is read. Nothing is written
to the share; scratch goes to ~/.cache/hh790/.

    uv run python autoresearch/hh775_pool_fix_displacement/tools/e3e5_turnover_displacement.py
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import pickle
import subprocess
import sys
import time
import warnings

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
CAMP_DIR = os.path.dirname(HERE)
PROJECT_ROOT = os.path.abspath(os.path.join(CAMP_DIR, "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)

import tools.tw_tristate.common as TC  # noqa: E402
from modules.input_pin import verify_file  # noqa: E402
from tools.tw_handbook_dl import panel as HP  # noqa: E402
from tools.tw_handbook_dl.folds_hd import Grading  # noqa: E402
from tools.tw_handbook_dl.legs import build_leg  # noqa: E402
from tools.tw_strong_move.common import load_panels  # noqa: E402
from tools.tw_tristate.handbook_pool import GAIN_FLOOR, hygiene  # noqa: E402
from tools.tw_tristate.overnight_rules import K, series_stats, simulate, top_k  # noqa: E402
from tools.tw_xsec.common import COST_TIERS, Panels, attach_px_last, get_engine  # noqa: E402
from tools.tw_xsec.folds import dev_index, folds  # noqa: E402
from tools.tw_xsec.g2_5_gate import legs as xsec_legs  # noqa: E402

CAMPAIGN = "hh775_pool_fix_displacement"
T0_DIR = os.path.join(CAMP_DIR, "t0")
SCRATCH = os.path.expanduser("~/.cache/hh790")
END_E3 = "2026-08-06"                     # tools.feature_diagnostics.tw_layer1.END (load_all)
W4_PURGE = 41
EXDIV_TOL = 0.01                          # overnight_rules.EXDIV_TOL
HEADLINE = {                              # reported values (reports cited in the T0 records)
    "e3_hd002": 28.5, "e3_hd011": 33.2, "e5a_w004": 26.9, "e5b_t001": 26.4,
}
CP_KEEP = ("vwap_c10", "vwap_c01", "rs_c10", "rs_c01", "px_last", "hi", "lo", "fac", "v_day", "n_bars")


class _TurnoverOnly:
    """`hygiene()` reads only `p.turnover`; this carries the raw-track version."""

    def __init__(self, turnover: pd.DataFrame):
        self.turnover = turnover


def _sha_frame(df: pd.DataFrame) -> str:
    h = hashlib.sha256()
    h.update(",".join(map(str, df.columns)).encode())
    h.update(",".join(map(str, df.index)).encode())
    h.update(pd.util.hash_pandas_object(df, index=False).values.tobytes())
    return h.hexdigest()


def code_hash() -> dict:
    with open(os.path.abspath(__file__), "rb") as f:
        sha = hashlib.sha256(f.read()).hexdigest()
    head = subprocess.run(["git", "-C", PROJECT_ROOT, "rev-parse", "HEAD"], capture_output=True,
                          text=True).stdout.strip()
    return {"script_sha256": sha, "git_head": head}


def change_ratio(old: pd.DataFrame, new: pd.DataFrame, days=None) -> dict:
    o, n = old.fillna(False).astype(bool), new.fillna(False).astype(bool)
    if days is not None:
        o, n = o.reindex(days).fillna(False), n.reindex(days).fillna(False)
    left, entered = (o & ~n), (n & ~o)
    per_year = {}
    for y in sorted(set(o.index.year)):
        m = o.index.year == y
        base = int(o[m].to_numpy().sum())
        sd = int(left[m].to_numpy().sum() + entered[m].to_numpy().sum())
        per_year[str(y)] = {"old_sym_days": base, "left": int(left[m].to_numpy().sum()),
                            "entered": int(entered[m].to_numpy().sum()),
                            "ratio": sd / base if base else None}
    base = int(o.to_numpy().sum())
    return {"old_sym_days": base, "new_sym_days": int(n.to_numpy().sum()),
            "left": int(left.to_numpy().sum()), "entered": int(entered.to_numpy().sum()),
            "ratio": (int(left.to_numpy().sum()) + int(entered.to_numpy().sum())) / base if base else None,
            "per_year": per_year}


# ── E3: light re-evaluation that mirrors panel.evaluate's theta path (net@main only) ──
def e3_net(L: HP.Leg, scores: list, G: Grading, cost: float) -> tuple[list[float], pd.DataFrame]:
    folds_net, Ms = [], []
    for fs in scores:
        f = G.folds[fs.k - 1]
        iv = G.days(f, "inner_val")
        sc_va = fs.inner_val.reindex(index=iv, columns=L.R.columns)
        ok_va = L.ok.loc[iv] & sc_va.notna()
        net_va = L.net(cost).loc[iv]
        hit_va = (net_va > cost / 1e4).astype(float).where(ok_va & net_va.notna())
        iso = HP.isotonic_fit(sc_va, hit_va, ok_va)
        theta = HP.theta_for_frequency(HP.apply_iso(iso, sc_va), ok_va, L.k_max)
        days = G.days(f, "test")
        score = fs.test.reindex(index=days, columns=L.R.columns)
        ok = L.ok.loc[days] & score.notna()
        keep = ok.sum(axis=1).ge(HP.MIN_NAMES).to_numpy()
        days, ok, score = days[keep], ok[keep], score[keep]
        M = HP.select_actions(score, HP.apply_iso(iso, score), ok, "theta", theta, L.k_max)
        folds_net.append(HP.per_trade_net(L.net(cost).loc[days], M)[0])
        Ms.append(M)
    return folds_net, pd.concat(Ms).fillna(False).astype(bool)


def write_t0(trial: str, variant: str, metric: str, value, delta, pool_change, period: str,
             manifest: dict, extra: dict) -> str:
    os.makedirs(T0_DIR, exist_ok=True)
    rec = {"campaign_id": CAMPAIGN, "trial": trial, "variant": variant, "metric": metric,
           "value": value, "delta_vs_old": delta, "pool_change_ratio": pool_change, "period": period,
           "code_hash": code_hash(), "data_manifest_hash": manifest,
           "platform_version": open(os.path.join(PROJECT_ROOT, "PLATFORM_VERSION")).read().strip(),
           "timestamp": pd.Timestamp.now(tz="Asia/Taipei").isoformat(timespec="seconds"), **extra}
    path = os.path.join(T0_DIR, f"{trial}_{variant}.json")
    with open(path, "w") as f:
        json.dump(rec, f, indent=2, ensure_ascii=False, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    return path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datas", default="/mnt/research-datas/Datas")
    a = ap.parse_args()
    t0 = time.time()
    D = lambda n: os.path.join(a.datas, n)  # noqa: E731
    os.makedirs(SCRATCH, exist_ok=True)
    # module-level path globals read at call time (prev_close_panel / industry_table)
    TC.CLOSE_PKL, TC.INDUSTRY_PKL = D("tw_min_close_panel.pkl"), D("tw_industry.pkl")

    manifest = {}
    for n in ("tw_strong_move_panels.pkl", "tw_tristate_panels.pkl", "tw_tristate_pools.pkl",
              "tw_min_close_panel.pkl", "tw_industry.pkl", "tw_hd_HD002_scores.pkl",
              "tw_hd_HD011_scores.pkl", "tw_tristate_t001_masks.pkl"):
        manifest[n] = verify_file(D(n), "frozen")
        print(f"  pinned {n} {manifest[n][:12]}  {time.time()-t0:.0f}s", flush=True)

    # ── rebuild hygiene: old (sanity) and raw-turnover ───────────────────
    p0, ex0 = load_panels(cache=D("tw_strong_move_panels.pkl"), cache_sha256="frozen")
    cp = pd.read_pickle(D("tw_tristate_panels.pkl"))
    assert all(k in cp for k in TC.CP_KEYS), "tw_tristate_panels.pkl lacks CP_KEYS"
    idx = cp["v_day"].index.intersection(p0.raw_close.index)
    cols = cp["v_day"].columns.intersection(p0.raw_close.columns)
    p = Panels(*(getattr(p0, f).reindex(index=idx, columns=cols) for f in
                 ("raw_close", "raw_high", "raw_low", "volume", "adj_close", "adj_open")), dict(p0.meta))
    cpH = {k: cp[k].reindex(index=idx, columns=cols) for k in ("v_day", "n_bars")}
    cp_keep = {k: cp[k] for k in CP_KEEP}
    del cp
    gc.collect()
    prev = TC.prev_close_panel(idx, cols)
    ind = TC.industry_table()
    flags = TC.load_flag_panels(idx, cols, get_engine())
    manifest["db:flags.{disposal,attention,daytrade_list} panels"] = _sha_frame(
        pd.concat({k: flags[k].astype(float) for k in ("disposal", "attention", "in_list")}, axis=1))
    print(f"  loaded panels {len(idx)} d x {len(cols)} syms  {time.time()-t0:.0f}s", flush=True)

    from tools.tw_xsec.common import bar_complete_mask  # noqa: F401 (hygiene uses it via cp)
    hyg_old, _ = hygiene(p, cpH, prev, flags, ind)
    px_last = attach_px_last({}, p, source=D("tw_min_close_panel.pkl"), sha256="frozen")["px_last"]
    hyg_new, parts_new = hygiene(_TurnoverOnly(p.volume * px_last), cpH, prev, flags, ind)
    del flags
    gc.collect()

    P = pd.read_pickle(D("tw_tristate_pools.pkl"))
    assert P["idx"].equals(idx) and P["cols"].equals(cols), "pools grid != rebuilt grid"
    cached = P["hygiene"].fillna(False).astype(bool)
    n_mis = int((cached != hyg_old).to_numpy().sum())
    sanity_pool = {"cells_mismatch_vs_cached_hygiene": n_mis, "cached_cells": int(cached.to_numpy().sum())}
    print(f"  hygiene old-rebuild vs cached: {n_mis} mismatching cells "
          f"(cached {sanity_pool['cached_cells']:,})  {time.time()-t0:.0f}s", flush=True)
    hyg_old = cached                                 # the reading's actual pool
    pd.to_pickle({"hyg_old": hyg_old, "hyg_new": hyg_new}, os.path.join(SCRATCH, "hyg_old_new.pkl"))
    hyg_change = change_ratio(hyg_old, hyg_new)
    print(f"  hygiene change ratio {hyg_change['ratio']:.4f} (left {hyg_change['left']:,} / entered "
          f"{hyg_change['entered']:,})", flush=True)

    results = {}
    # ── E3 HD002 / HD011 ─────────────────────────────────────────────────
    idx_e = idx[idx <= END_E3]
    cp_e = {k: v.reindex(index=idx_e, columns=cols) for k, v in cp_keep.items()}
    pools_e = {k: v.reindex(index=idx_e, columns=cols) for k, v in P.items() if isinstance(v, pd.DataFrame)}
    G = Grading(idx_e)
    L_old = build_leg("overnight", idx_e, cols, cp_e, pools_e)
    L_new = build_leg("overnight", idx_e, cols, cp_e, {**pools_e, "hygiene": hyg_new.reindex(index=idx_e)})
    test_days = G.dev[np.concatenate([np.arange(len(G.dev))[f.test] for f in G.folds])]
    e3_pool_change = change_ratio(L_old.ok, L_new.ok, test_days)
    for trial, fn in (("e3_hd002", "tw_hd_HD002_scores.pkl"), ("e3_hd011", "tw_hd_HD011_scores.pkl")):
        S = pickle.load(open(D(fn), "rb"))
        s_med = S["reported_seed"]
        sc = S["main_by_seed"][s_med]
        f_old, M_old = e3_net(L_old, sc, G, L_old.main)
        f_new, M_new = e3_net(L_new, sc, G, L_new.main)
        scored = pd.concat([fs.test.reindex(index=G.days(G.folds[fs.k - 1], "test"), columns=cols) for fs in sc]).notna()
        new_pool_t = L_new.ok.reindex(test_days).fillna(False)
        unscored_enter = int((new_pool_t & ~scored.reindex(test_days).fillna(False)).to_numpy().sum())
        Mo, Mn = M_old.reindex(index=test_days, columns=cols).fillna(False), M_new.reindex(index=test_days, columns=cols).fillna(False)
        traded_leave = int((Mo & ~L_new.ok.reindex(test_days).fillna(False)).to_numpy().sum())
        old_v, new_v = float(np.median(f_old)), float(np.median(f_new))
        repro = abs(old_v - HEADLINE[trial]) < 0.05 and abs(S["seed_nets"][s_med] - old_v) < 1e-6
        extra_common = {"reported_seed": int(s_med), "headline_reported": HEADLINE[trial],
                        "report": f"autoresearch/tw_stock_handbook_dl/reports/hd_{trial[-3:]}.md §1",
                        "hygiene_rebuild_sanity": sanity_pool, "hygiene_change_all_days": hyg_change}
        metric = "TEST-face net@38.0 four-fold median (bps/trade, theta selection, reported seed)"
        period = "DEV 2019-01-02..2024-12-31, four fold TEST faces"
        write_t0(trial, "old", metric, round(old_v, 3), 0.0, 0.0, period, manifest,
                 {**extra_common, "folds": [round(x, 2) for x in f_old], "reproduced": bool(repro),
                  "seed_net_in_pkl": S["seed_nets"][s_med], "traded_sym_days": int(Mo.to_numpy().sum())})
        write_t0(trial, "raw_turnover", metric + " -- EXIT-ONLY re-eval of cached scores", round(new_v, 3),
                 round(new_v - old_v, 3) if repro else None, e3_pool_change["ratio"], period, manifest,
                 {**extra_common, "folds": [round(x, 2) for x in f_new], "full_recompute_possible": False,
                  "why_not_full": "scores exist only on old-pool cells (labels NaN outside pool); entering cells "
                                  "are unscored and the training set / labels depend on the pool -> retraining needed",
                  "leg_pool_change_test_faces": e3_pool_change,
                  "new_pool_cells_unscored_test": unscored_enter,
                  "new_pool_cells_unscored_share": unscored_enter / max(int(new_pool_t.to_numpy().sum()), 1),
                  "old_traded_sym_days": int(Mo.to_numpy().sum()),
                  "old_traded_leaving_pool": traded_leave,
                  "old_traded_leaving_share": traded_leave / max(int(Mo.to_numpy().sum()), 1),
                  "new_traded_sym_days": int(Mn.to_numpy().sum()),
                  "new_traded_not_in_old_traded": int((Mn & ~Mo).to_numpy().sum())})
        results[trial] = (old_v, new_v, repro, e3_pool_change["ratio"], traded_leave / max(int(Mo.to_numpy().sum()), 1))
        print(f"  {trial}: old {old_v:+.2f} (headline {HEADLINE[trial]}, repro {repro}) -> raw exit-only "
              f"{new_v:+.2f}  folds {np.round(f_new, 1).tolist()}  {time.time()-t0:.0f}s", flush=True)
        del S, sc
        gc.collect()

    # ── E5a W004: overnight leg pool over its inner-val faces ────────────
    dev_w = dev_index(idx_e)
    FL = folds(len(dev_w), W4_PURGE)
    iv_days = dev_w[np.concatenate([np.arange(len(dev_w))[f.inner_val] for f in FL])]
    R_w = cp_e["vwap_c01"].shift(-1) / cp_e["vwap_c10"] - 1.0
    lock = pools_e["locked_1300_up"].fillna(False).astype(bool)
    ok_w_old = hyg_old.reindex(index=idx_e) & ~lock & R_w.notna()
    ok_w_new = hyg_new.reindex(index=idx_e) & ~lock & R_w.notna()
    w_change = change_ratio(ok_w_old, ok_w_new, iv_days)
    n_old_w = w_change["old_sym_days"]
    metric_w = "overnight net@38.0 inner-val four-fold median (bps/day, k=10 LightGBM tail clf)"
    period_w = "inner-val faces f1..f4 2021-03-31..2024-02-15 (tw_xsec folds, purge 41)"
    ext_w = {"report": "autoresearch/tw_stock_microstructure/reports/w004_supervised_bound.md §3",
             "headline_reported": HEADLINE["e5a_w004"], "old_pool_rows_reported": 300154,
             "old_pool_sym_days_rebuilt_full_dev": int((ok_w_old.reindex(dev_w)).to_numpy().sum()),
             "hygiene_rebuild_sanity": sanity_pool}
    write_t0("e5a_w004", "old", metric_w, None, None, 0.0, period_w, manifest,
             {**ext_w, "reproduced": None,
              "why_not": "W004 caches no scores/picks (w4_supervised_bound.py trains and evaluates in one pass); "
                         "reproducing +26.9 requires retraining"})
    write_t0("e5a_w004", "raw_turnover", metric_w, None, None, w_change["ratio"], period_w, manifest,
             {**ext_w, "full_recompute_possible": False,
              "why_not_full": "no cached scores; features are pool-relative ranks and labels pool-relative -> retraining",
              "leg_pool_change_inner_val": w_change,
              "traded_sym_days_share_leaving": None,
              "traded_note": "traded sym-days not recoverable without retraining"})
    results["e5a_w004"] = (None, None, None, w_change["ratio"], None)
    print(f"  e5a_w004: leg pool change {w_change['ratio']:.4f} on {n_old_w:,} inner-val sym-days", flush=True)

    # ── E5b T001 gainer-1300 rank1-10 (full recompute) ───────────────────
    ex = {k: v.reindex(index=idx, columns=cols) for k, v in ex0.items()}
    cpT = {k: cp_keep[k].reindex(index=idx, columns=cols) for k in ("rs_c10", "rs_c01", "px_last", "fac")}
    Vx, _, _ = xsec_legs(p0, ex0, 100, "aprime")
    dev = dev_index(Vx.index)
    fold_days = [dev[f.test] for f in folds(len(dev))]
    V = ex["vw15"].shift(-1) / ex["vwpc"] - 1.0
    Wn = (ex["vwpc"] / ex["vw15"] - 1.0).shift(-1)
    slip = 0.5 * cpT["rs_c10"] + 0.5 * cpT["rs_c01"].shift(-1)
    a_daily = p.adj_close.shift(-1) / p.adj_close - 1.0
    a_exec = (cpT["px_last"] * cpT["fac"]).shift(-1) / (cpT["px_last"] * cpT["fac"]) - 1.0
    exdiv = (a_daily - a_exec).abs().gt(EXDIV_TOL) & V.notna()
    V_clean = V.where(~exdiv)
    gain = P["gain1300"]
    lockT = P["locked_1300_up"]
    cached_sel = pd.read_pickle(D("tw_tristate_t001_masks.pkl"))["ref gainer1300 rank1-10"]
    cost38 = COST_TIERS["disc_28pct"]
    out = {}
    for var, hyg in (("old", hyg_old), ("raw_turnover", hyg_new)):
        base = hyg & ~lockT & gain.ge(GAIN_FLOOR).fillna(False)
        sel_raw, trunc = top_k(base, gain, K)
        sel = sel_raw & V_clean.notna()
        st = series_stats(simulate(sel, V_clean, Wn, slip, cost38), dev, fold_days, idx[idx >= "2025-01-02"],
                          np.random.default_rng(0))
        out[var] = dict(base=base, sel=sel, med=st["fold_med"], q1=st["fold_q1"], folds=st["folds"])
    mask_eq = int((cached_sel.reindex(index=idx, columns=cols).fillna(False) != out["old"]["sel"]).to_numpy().sum())
    t_change = change_ratio(out["old"]["base"], out["raw_turnover"]["base"], dev)
    so, sn = out["old"]["sel"].reindex(dev).fillna(False), out["raw_turnover"]["sel"].reindex(dev).fillna(False)
    n_so = int(so.to_numpy().sum())
    sel_change = {"old_selected_sym_days": n_so, "new_selected_sym_days": int(sn.to_numpy().sum()),
                  "left": int((so & ~sn).to_numpy().sum()), "entered": int((sn & ~so).to_numpy().sum()),
                  "left_share": int((so & ~sn).to_numpy().sum()) / max(n_so, 1),
                  "entered_share": int((sn & ~so).to_numpy().sum()) / max(n_so, 1)}
    repro_t = abs(out["old"]["med"] - HEADLINE["e5b_t001"]) < 0.05 and mask_eq == 0
    metric_t = "gainer-1300 rank1-10 non-sticky net@38.0 DEV four-fold median (bps/day)"
    period_t = f"DEV {dev[0].date()}..{dev[-1].date()}, four fold TEST faces"
    ext_t = {"report": "autoresearch/tw_stock_tristate/reports/t001_overnight_rules.md §2.2",
             "headline_reported": HEADLINE["e5b_t001"], "hygiene_rebuild_sanity": sanity_pool}
    write_t0("e5b_t001", "old", metric_t, round(out["old"]["med"], 3), 0.0, 0.0, period_t, manifest,
             {**ext_t, "folds": np.round(out["old"]["folds"], 2).tolist(), "q1": round(out["old"]["q1"], 3),
              "reproduced": bool(repro_t), "cells_mismatch_vs_cached_t001_mask": mask_eq})
    write_t0("e5b_t001", "raw_turnover", metric_t, round(out["raw_turnover"]["med"], 3),
             round(out["raw_turnover"]["med"] - out["old"]["med"], 3) if repro_t else None,
             t_change["ratio"], period_t, manifest,
             {**ext_t, "folds": np.round(out["raw_turnover"]["folds"], 2).tolist(),
              "q1": round(out["raw_turnover"]["q1"], 3), "full_recompute_possible": True,
              "arm_pool_change_dev": t_change, "selection_change_dev": sel_change})
    results["e5b_t001"] = (out["old"]["med"], out["raw_turnover"]["med"], repro_t, t_change["ratio"], sel_change["left_share"])
    print(f"  e5b_t001: old {out['old']['med']:+.2f} (repro {repro_t}, mask mismatch {mask_eq}) -> raw "
          f"{out['raw_turnover']['med']:+.2f} | pool chg {t_change['ratio']:.4f} | sel left {sel_change['left_share']:.3f} "
          f"entered {sel_change['entered_share']:.3f}", flush=True)
    print(json.dumps({k: [None if v is None else round(float(v), 4) for v in r] for k, r in results.items()}))
    print(f"done {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
