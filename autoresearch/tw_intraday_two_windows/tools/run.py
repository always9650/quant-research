"""TWI-REG-001 exploratory run (HH-2452): original R1/R3 grid, time/volume controls, S x T x X factorial.

    uv run python -m autoresearch.tw_intraday_two_windows.tools.run

Reads `Datas/tw_5min_bins_{2019..2024}.pkl` + `Datas/tw_tristate_pools.pkl` (sha pinned in campaign.yaml).
Writes reports/{t0.tsv, t0_years.tsv, decomp.tsv, summary.json, fig1_cum.png, fig2_years.png, fig3_diag.png}.
"""
from __future__ import annotations

import json
import os
import subprocess

import numpy as np
import pandas as pd

from modules.input_pin import verify_file
from autoresearch.tw_intraday_two_windows.tools import events as ev

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
CAMP = os.path.join(ROOT, "autoresearch", "tw_intraday_two_windows")
OUT = os.path.join(CAMP, "reports")
DATAS = os.path.join(ROOT, "Datas")
YEARS = range(2019, 2025)                       # DEV only; 2025-26 untouched
COST_BPS = 43.5
LIMIT_NEAR = 1.095
K_S = 30
RAND_DRAWS = 30
PLATFORM_VERSION = open(os.path.join(ROOT, "PLATFORM_VERSION")).read().strip()
MANIFEST_HASH = "cd96b5db8f06f479cb6dd39d2b84e644d1b4bfe5b107f7e0cef6863d2513f3e1"
SHAS = {f"tw_5min_bins_{y}.pkl": s for y, s in zip(YEARS, (
    "bc4613c32be6045877e34497af535482527d57759e1f8093faaae3cd0f97b1df",
    "f0163323c1150edfbe3f7deb4cb588c5bcba8adbc0f65a08e79ee510993925e7",
    "a047f2fcf9bbe6f81cf1c9349222a04177d4a4bc9e844fe1e8972e08b588fd5f",
    "061091096d69180da3765d2f3fa71638d7662d3983e3f1c916b8f315aaa9f29c",
    "8356274fe6e8adb679a891171368bb7ec48506e5a7dffc16d00c153342fc24b2",
    "1af7fa7b0e8c1e4fcfac26a8d0bfadaf226803d2fe67d0557312a4bb76959f10"))}
SHAS["tw_tristate_pools.pkl"] = "0a32d57b0ed438bf623082839a33fe9da30c98545a5c45c9df06c0dd41730e60"

MOD_T = {"R1": ("box", "m2", 1), "R1c0": ("box", "m2", 0), "R1nv": ("box", "nv", 1), "none": None}
MOD_X = ("1310", "box", "sl")
CANON_AM = "mod_R1_box"


def am_cells() -> list[dict]:
    cells = [dict(name=f"grid_{z}_{m}_c{c}", group="grid" if m != "nv" else "vol_ctrl", z=z, vol=m, conf=c,
                  win="am", x="box") for z in ("box", "roll6") for m in ("m2", "m3", "nv") for c in (0, 1, 2)]
    for z, wins in (("roll3", ("open", "early", "am", "lunch", "pre")), ("roll6", ("early", "am", "lunch", "pre"))):
        cells += [dict(name=f"time_{z}_{w}", group="time", z=z, vol="m2", conf=1, win=w, x="box") for w in wins]
    for t, spec in MOD_T.items():
        for x in MOD_X:
            cells.append(dict(name=f"mod_{t}_{x}", group="mod", t=t, x=x, win="am",
                              **({} if spec is None else dict(z=spec[0], vol=spec[1], conf=spec[2]))))
    return cells


def run_year(y: int, pool_keys: pd.MultiIndex, rng) -> tuple[pd.DataFrame, list, list, np.ndarray]:
    B = ev.load_year(os.path.join(DATAS, f"tw_5min_bins_{y}.pkl"))
    ds = ev.daily_stats(B)
    rows = np.flatnonzero(pd.MultiIndex.from_arrays([B["date"], B["sym"]]).isin(pool_keys))
    P = ev.subset(B, rows)
    Z = {k: ev.zones(P, k) for k in ("box", "roll3", "roll6")}
    am, nds = [], None
    for c in am_cells():
        win = ev.WINDOWS[c["win"]]
        if c.get("t") == "none":
            t, nd = ev.am_none(P, Z["box"], c["x"], rng, c["name"])
        else:
            t, nd = ev.am_trades(P, Z[c["z"]], c["vol"], c["conf"], win, c["x"], rng, c["name"])
        if c["name"] == CANON_AM:
            nds = nd[np.isfinite(t.ret.to_numpy())] if len(nd) != len(t) else nd
        am.append(t.drop(columns="row"))
    pm = [ev.pm_features(P, tau).drop(columns="row") for tau in ev.TAUS]
    print(f"  {y}: {len(rows)} pool rows, {sum(len(a) for a in am)} am trades", flush=True)
    return ds, am, pm, nds


def daily_panel(ds: pd.DataFrame, pools: dict) -> pd.DataFrame:
    ds = ds.sort_values(["sym", "date"]).reset_index(drop=True)
    g = ds.groupby("sym", sort=False)
    ds["prev"] = g["last"].shift(1)
    ds["rngd"] = (ds.dayH - ds.dayL) / ds.prev
    ds["vol20"] = g["rngd"].transform(lambda s: s.rolling(20, min_periods=10).median().shift(1))
    ds["amt_prev"] = g["amt_day"].shift(1)
    ds["gap930"] = ds.c5 / ds.prev - 1
    ds["g1230"] = ds.c41 / ds.prev - 1
    hyg = pools["hygiene"].stack()
    on = pools["overnight_S"].shift(1).fillna(False).astype(bool).stack()
    key = pd.MultiIndex.from_arrays([ds.date, ds.sym])
    ds["pool"] = hyg.reindex(key).fillna(False).to_numpy().astype(bool)
    ds["on_prev"] = on.reindex(key).fillna(False).to_numpy().astype(bool)
    dp = ds[ds.pool & ds.date.dt.year.isin(list(YEARS))].copy()
    rk = lambda c: dp.groupby("date")[c].rank(ascending=False, method="first")
    dp["S_am_pool"] = dp["S_pm_pool"] = True
    dp["S_am_amt"], dp["S_pm_amt"] = rk("amt_prev") <= K_S, rk("amt41") <= K_S
    dp["S_am_vol"] = dp["S_pm_vol"] = rk("vol20") <= K_S
    dp["S_am_on"] = dp["S_pm_on"] = dp.on_prev
    r930 = rk("gap930")
    dp["S_am_gap_top"], dp["S_am_gap_mid"] = r930 <= K_S, (r930 > K_S) & (r930 <= 2 * K_S)
    dp["S_pm_p1230"] = rk("g1230") <= K_S
    dp["S_am_mkt"] = dp.groupby("date").gap930.transform("mean") > 0
    dp["S_pm_mkt"] = dp.groupby("date").g1230.transform("mean") > 0
    return dp.reset_index(drop=True)


def stats(t: pd.DataFrame, null: str | None = None) -> dict:
    if len(t) == 0:
        return dict(n=0, days=0)
    d = t.groupby("date").agg(ret=("ret", "mean"), slip=("slip", "mean"))
    nd = len(d)
    out = dict(n=len(t), days=nd, gross_bps=d.ret.mean() * 1e4,
               t=d.ret.mean() / (d.ret.std(ddof=1) / np.sqrt(nd)) if nd > 2 else np.nan,
               hit=float((t.ret > 0).mean()), median_bps=t.ret.median() * 1e4, slip_bps=d.slip.mean() * 1e4)
    out["net_bps"] = out["gross_bps"] - COST_BPS
    out["net_slip_bps"] = out["net_bps"] - out["slip_bps"]
    if null and null in t and t[null].notna().any():
        x = (t.ret - t[null]).groupby(t.date).mean()
        out["excess_bps"] = x.mean() * 1e4
        out["excess_t"] = x.mean() / (x.std(ddof=1) / np.sqrt(len(x)))
    out["years"] = {int(k): v * 1e4 for k, v in d.ret.groupby(d.index.year).mean().items()}
    return out


def rand_band(t: pd.DataFrame, dp: pd.DataFrame, rng) -> tuple[float, float, float]:
    """S = 30 random pool names per day (same T, X): p5 / p50 / p95 of day-clustered gross over draws."""
    pos = dp.reset_index()[["index", "date", "sym"]].merge(t[["date", "sym", "ret"]], on=["date", "sym"])
    dcode = dp.date.factorize()[0]
    order0 = np.argsort(dcode, kind="stable")
    starts = np.r_[0, np.flatnonzero(np.diff(dcode[order0])) + 1]
    grp = np.repeat(np.arange(len(starts)), np.diff(np.r_[starts, len(dcode)]))
    g = []
    for _ in range(RAND_DRAWS):
        o = np.lexsort((rng.random(len(dp)), dcode))
        rank = np.empty(len(dp), int)
        rank[o] = np.arange(len(dp)) - starts[grp]
        s = pos[rank[pos["index"].to_numpy()] < K_S]
        g.append(s.groupby("date").ret.mean().mean() * 1e4)
    return tuple(float(v) for v in np.percentile(g, [5, 50, 95]))


def git_head() -> tuple[str, bool]:
    h = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "status", "--porcelain", CAMP + "/tools"], cwd=ROOT,
                                capture_output=True, text=True).stdout.strip())
    return h, dirty


def main() -> None:
    for f, s in SHAS.items():
        verify_file(os.path.join(DATAS, f), s)
    code_hash, dirty = git_head()
    rng = np.random.default_rng(20261128)
    pools = pd.read_pickle(os.path.join(DATAS, "tw_tristate_pools.pkl"))
    pool_keys = pools["hygiene"].stack()
    pool_keys = pool_keys[pool_keys].index
    dss, ams, pms, nds = [], [], [], []
    for y in YEARS:
        ds, am, pm, nd = run_year(y, pool_keys, rng)
        dss.append(ds), ams.extend(am), pms.extend(pm), nds.append(nd)
    dp = daily_panel(pd.concat(dss, ignore_index=True), pools)
    from autoresearch.tw_intraday_two_windows.tools.readout import readout
    readout(pd.concat(ams, ignore_index=True), pd.concat(pms, ignore_index=True), np.vstack(nds), dp, rng,
            dict(code_hash=code_hash, code_dirty=dirty, data_manifest_hash=MANIFEST_HASH,
                 platform_version=PLATFORM_VERSION), am_cells())


if __name__ == "__main__":
    main()
