"""HH-781 exploratory: alternative execution for the E-group overnight legs (TWI-EXE-002).

Read-only on existing caches, DEV test folds only (2019-01-29..2024-12-31); FROZEN untouched.

  (1) auction vs window VWAP   13:30 close auction (exec `px_last`, volume>0 last print) vs 13:00-13:25 VWAP;
                               09:00 open auction (open of the first traded 1min bar <= 09:15, 5min-bin `o`)
                               vs 09:01-09:15 VWAP. Basket replays of the overnight leg with each leg swapped.
                               Open-delay proxy (claims_ledger E8): empty 1min bars in 09:01-09:05.
  (2) tick break-even          round-trip tick cost = half tick x 2 legs (tick/px) vs the zero-slip reading,
                               plus the half (0.25 x rs) and full (0.5 x rs) research slippage intensities.
  (3) TWAP residual            1min-close TWAP (exec p15 / ppc) vs window VWAP, per name and per basket-day.

    uv run --no-sync python autoresearch/tw_exec_auction/tools/auction_vs_vwap.py
"""
from __future__ import annotations

import hashlib
import json
import os
import sys

import numpy as np
import pandas as pd
import yaml

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path.insert(0, ROOT)
from tools.tw_tristate.common import limit_down, limit_up, tick_size  # noqa: E402
from tools.tw_xsec.folds import folds  # noqa: E402

DATAS = os.path.join(ROOT, "Datas")
OUT = os.path.join(ROOT, "autoresearch", "tw_exec_auction", "reports")
DEV_START, DEV_END = pd.Timestamp("2019-01-29"), pd.Timestamp("2024-12-31")
COST = 38.0                      # bps / round trip, the @38.0 tier the E-group readings quote
OPEN_BINS = 3                    # first traded bar up to 09:15 (bins 0..2) == the 09:01-09:15 sell window
INPUTS = ["tw_xsec_exec.pkl", "tw_tristate_exec.pkl", "tw_tristate_panels.pkl", "tw_tristate_pools.pkl",
          "tw_tristate_t001_masks.pkl", "tw_hd_HD002_scores.pkl", "tw_hd_HD011_scores.pkl",
          "tw_operator_short_exec_dev.pkl"] + [f"tw_5min_bins_{y}.pkl" for y in range(2019, 2025)]


def panel(df: pd.DataFrame, col: str, idx, cols) -> pd.DataFrame:
    return df.pivot_table(index="d", columns="sym", values=col, aggfunc="first").reindex(index=idx, columns=cols)


def load():
    pools = pd.read_pickle(os.path.join(DATAS, "tw_tristate_pools.pkl"))
    idx, cols = pools["idx"], pools["cols"]
    xs = pd.read_pickle(os.path.join(DATAS, "tw_xsec_exec.pkl"))
    xs = xs[(xs.d >= DEV_START - pd.Timedelta(days=10)) & (xs.d <= DEV_END + pd.Timedelta(days=10))]
    X = {c: panel(xs, c, idx, cols) for c in ("vw15", "vwpc", "fac", "p15", "ppc")}
    del xs
    ts = pd.read_pickle(os.path.join(DATAS, "tw_tristate_exec.pkl"))
    ts = ts[(ts.d >= DEV_START - pd.Timedelta(days=10)) & (ts.d <= DEV_END + pd.Timedelta(days=10))]
    ts["sym"] = ts["sym"] if "sym" in ts else ts["symbol"]
    T = {c: panel(ts, c, idx, cols) for c in ("px_last", "px_c10", "v_day")}
    del ts
    cp = pd.read_pickle(os.path.join(DATAS, "tw_tristate_panels.pkl"))
    C = {k: cp[k].reindex(index=idx, columns=cols) for k in ("rs_c10", "rs_c01", "vwap_c10", "vwap_c01")}
    del cp
    # 5min bins: open of the first traded 1min bar <= 09:15, and the 09:01-09:05 print count
    o_parts, n0_parts = [], []
    for y in range(2019, 2025):
        d = pd.read_pickle(os.path.join(DATAS, f"tw_5min_bins_{y}.pkl"))
        o = d["bins"]["o"][:, :OPEN_BINS].astype(np.float64)
        first = np.where(np.isfinite(o).any(axis=1), o[np.arange(len(o)), np.argmax(np.isfinite(o), axis=1)], np.nan)
        o_parts.append(pd.Series(first, index=d["index"]))
        n0_parts.append(pd.DataFrame({"n0": d["bins"]["n"][:, 0], "n1": d["bins"]["n"][:, 1]}, index=d["index"]))
        del d
    op = pd.concat(o_parts).unstack("sym").reindex(index=idx, columns=cols)
    n0 = pd.concat(n0_parts)
    return idx, cols, pools, X, T, C, op, n0


def fold_stats(daily: pd.Series, fold_days) -> dict:
    fm = np.array([np.nanmean(daily.reindex(f).to_numpy(dtype=float)) * 1e4 for f in fold_days])
    s = np.sort(fm)
    return {"fold_med": float(np.median(fm)), "fold_q1": float(s[1]), "folds": [round(float(v), 1) for v in fm]}


def hd_mask(name: str, ok: pd.DataFrame, k: int = 10):
    d = pd.read_pickle(os.path.join(DATAS, f"tw_hd_{name}_scores.pkl"))
    s = d["main_by_seed"][d["reported_seed"]]
    info = f"{name}: main_by_seed[{d['reported_seed']}] is {type(s).__name__}"
    if isinstance(s, pd.Series) and isinstance(s.index, pd.MultiIndex):
        s = s.unstack()
    if isinstance(s, dict):
        info += f" keys {list(s)[:6]}"
        s = next((v for v in s.values() if isinstance(v, pd.DataFrame)), None)
    if not isinstance(s, pd.DataFrame):
        return None, info
    s = s.reindex(index=ok.index, columns=ok.columns).where(ok)
    r = s.rank(axis=1, ascending=False, method="first")
    return r.le(k) & s.notna(), info + f" -> top-{k} (kind={d.get('kind')}, sel={d.get('label')})"


def main() -> None:
    idx, cols, pools, X, T, C, op, n0 = load()
    dev = idx[(idx >= DEV_START) & (idx <= DEV_END)]
    F = folds(len(dev))
    fold_days = [dev[f.test] for f in F]
    fac, fac1 = X["fac"], X["fac"].shift(-1)
    # legs on the adjusted track (same construction as T001 / handbook `overnight`)
    vw_in, vw_out = X["vwpc"], X["vw15"].shift(-1)
    cl_in = T["px_last"] * fac
    op_out = (op * fac).shift(-1)
    legs = {"vwap->vwap (research)": vw_out / vw_in - 1, "close->vwap": vw_out / cl_in - 1,
            "vwap->open": op_out / vw_in - 1, "close->open (auction both)": op_out / cl_in - 1}
    common = pd.concat([v.stack() for v in legs.values()], axis=1).notna().all(axis=1).unstack().reindex(
        index=idx, columns=cols).fillna(False)
    slip_full = 0.5 * C["rs_c10"] + 0.5 * C["rs_c01"].shift(-1)
    px_in, px_out = T["px_last"], op.shift(-1)
    tick_rt = 0.5 * tick_size(px_in.to_numpy()) / px_in + 0.5 * tick_size(px_out.to_numpy()) / px_out
    prev = T["px_last"].shift(1)                       # 1min-track previous close (L-OP07)
    lu = pd.DataFrame(limit_up(prev.to_numpy()), index=idx, columns=cols)
    ld1 = pd.DataFrame(limit_down(T["px_last"].to_numpy()), index=idx, columns=cols).shift(-1)
    close_lu = T["px_last"] >= lu - 0.5 * tick_size(lu.to_numpy())
    open_ld = px_out <= ld1 + 0.5 * tick_size(ld1.to_numpy())
    twap_rt = (X["ppc"] * fac / X["vwpc"] - 1) * -1 + (X["p15"] * fac / X["vw15"] - 1).shift(-1)

    hyg = pools["hygiene"].reindex(index=idx, columns=cols).fillna(False).astype(bool)
    base = hyg & ~pools["locked_1300_up"].reindex(index=idx, columns=cols).fillna(False).astype(bool)
    masks = pd.read_pickle(os.path.join(DATAS, "tw_tristate_t001_masks.pkl"))
    baskets = {"E5b gainer-1300 rank1-10": masks["ref gainer1300 rank1-10"],
               "E4 arm1 amp x S": masks["arm1 amp x S"],
               "pool: hygiene & ~lock1300 (E5a/E3 pool, equal-weight)": base}
    notes = []
    for name in ("HD002", "HD011"):
        m, info = hd_mask(name, base, 10)
        notes.append(info)
        if m is not None:
            baskets[f"E3 {name} top-10 (approx.)"] = m
    rows, t0 = [], []
    for bname, m in baskets.items():
        m = m.reindex(index=idx, columns=cols).fillna(False).astype(bool) & common
        nday = m.sum(axis=1)
        rec = {"basket": bname, "names_per_day": round(float(nday.loc[dev][nday.loc[dev] > 0].mean()), 2)}
        for lname, R in legs.items():
            st = fold_stats(R.where(m).mean(axis=1).loc[dev], fold_days)
            rec[lname] = st
        rec["close->open excl. close-at-LU"] = fold_stats(legs["close->open (auction both)"].where(m & ~close_lu.fillna(False)).mean(axis=1).loc[dev], fold_days)
        for tag, x in (("slip_full", slip_full), ("slip_entry", 0.5 * C["rs_c10"]), ("slip_exit", 0.5 * C["rs_c01"].shift(-1)),
                       ("tick_rt", tick_rt), ("twap_rt", twap_rt)):
            rec[tag] = fold_stats(x.where(m).mean(axis=1).loc[dev], fold_days)
        tw = twap_rt.where(m).mean(axis=1).loc[dev] * 1e4
        rec["twap_rt_daysd"] = float(tw.std())
        mm = m.loc[dev]
        rec["close_locked_up_share"] = float(close_lu.astype(float).loc[dev].where(mm).stack().mean())
        rec["open_locked_dn_share"] = float(open_ld.astype(float).loc[dev].where(mm).stack().mean())
        rows.append(rec)
    # (1) universe-level auction vs window VWAP on the pool, raw same-day ratios
    pm = base.loc[dev] & common.loc[dev]
    r_close = ((T["px_last"] * fac / X["vwpc"] - 1) * 1e4).loc[dev][pm].stack()
    r_open = ((op * fac / X["vw15"] - 1) * 1e4).loc[dev][pm].stack()
    tw_pm = ((X["ppc"] * fac / X["vwpc"] - 1) * 1e4).loc[dev][pm].stack()
    tw_am = ((X["p15"] * fac / X["vw15"] - 1) * 1e4).loc[dev][pm].stack()
    half_pm = (0.5 * C["rs_c10"] * 1e4).loc[dev][pm].stack()
    half_am = (0.5 * C["rs_c01"] * 1e4).loc[dev][pm].stack()

    def dist(s):
        return {"n": int(s.size), "mean": float(s.mean()), "median": float(s.median()), "sd": float(s.std()),
                "mad": float(s.abs().median()), "p5": float(s.quantile(.05)), "p95": float(s.quantile(.95))}
    uni = {"close_auction_vs_vwap_c10": dist(r_close), "open_auction_vs_vwap_c01": dist(r_open),
           "twap_vs_vwap_c10": dist(tw_pm), "twap_vs_vwap_c01": dist(tw_am),
           "model_slip_leg_c10 (0.5 rs)": dist(half_pm), "model_slip_leg_c01 (0.5 rs)": dist(half_am),
           "px_last_eq_px_c10_share": float((T["px_last"] == T["px_c10"]).astype(float).loc[dev].where(pm).stack().mean())}
    # E8 open-delay proxy: 1min prints in 09:01-09:05 among the pool, liquid names
    n0d = n0.loc[(n0.index.get_level_values(0) >= DEV_START) & (n0.index.get_level_values(0) <= DEV_END)]
    poolset = base.loc[dev].stack()
    n0p = n0d[n0d.index.isin(poolset[poolset].index)]
    uni["open_delay_proxy"] = {"n_cells": int(len(n0p)),
                               "bin0_empty_share (no print 09:01-09:05)": float((n0p.n0 == 0).mean()),
                               "bin0_lt5_share (>=1 empty minute 09:01-09:05)": float((n0p.n0 < 5).mean()),
                               "bin0_le2_and_bin1_full_share": float(((n0p.n0 <= 2) & (n0p.n1 == 5)).mean())}
    by_year = {}
    for y in range(2019, 2025):
        sel = n0p[n0p.index.get_level_values(0).year == y]
        by_year[y] = {"empty": float((sel.n0 == 0).mean()), "lt5": float((sel.n0 < 5).mean())}
    uni["open_delay_proxy"]["by_year"] = by_year
    # E6 route B short (gap top-10): tick cost, model slip and 13:30 cover vs 13:00-13:25 VWAP cover
    oc = pd.read_pickle(os.path.join(DATAS, "tw_operator_short_exec_dev.pkl"))["cells"]
    oc = oc[(oc.d >= DEV_START) & (oc.d <= DEV_END) & oc.top10.astype(bool)]
    e6 = {"n_cells": int(len(oc)),
          "tick_rt_bps_mean": float((0.5 * tick_size(oc.vw30.to_numpy()) / oc.vw30
                                     + 0.5 * tick_size(oc.vwpc.to_numpy()) / oc.vwpc).mean() * 1e4),
          "cover_at_close_minus_vwpc_bps_mean (short: negative = better)":
              float(((oc["last"] - oc.vwpc) / oc.vw30).mean() * 1e4),
          "cover_at_close_minus_vwpc_bps_median": float(((oc["last"] - oc.vwpc) / oc.vw30).median() * 1e4),
          "close_is_lu_share": float(oc.close_is_lu.astype(bool).mean())}
    man = yaml.safe_load(open(os.path.join(DATAS, "MANIFEST.yaml")))
    ents = {e.get("path", "").split("/")[-1]: e for e in man.get("artifacts", man.get("entries", []))}
    out = {"campaign": "TWI-EXE-002", "dev": [str(dev[0].date()), str(dev[-1].date()), len(dev)],
           "fold_test_spans": [[str(f[0].date()), str(f[-1].date())] for f in fold_days],
           "cost_bps": COST, "code_hash": hashlib.sha256(open(__file__, "rb").read()).hexdigest()[:16],
           "data_manifest_hash": man.get("data_manifest_hash"),
           "input_sha256": {k: (ents.get(k, {}).get("sha256") or "")[:16] for k in INPUTS},
           "platform_version": open(os.path.join(ROOT, "PLATFORM_VERSION")).read().strip(),
           "notes": notes, "universe": uni, "e6_route_b": e6, "baskets": rows}
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "auction_vs_vwap.json"), "w") as f:
        json.dump(out, f, indent=1, ensure_ascii=False, default=float)
    print(json.dumps(out, indent=1, ensure_ascii=False, default=float))


if __name__ == "__main__":
    main()
