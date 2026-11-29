"""TWI-REG-001 follow-up (HH-2465, design_followup.md): A open-support/volume conditions, B distributions, C winners.

    uv run python -m autoresearch.tw_intraday_two_windows.tools.followup

Same data / pins / execution as tools/run.py (design.md §2-3). DEV 2019-2024 only.
Every feature is known at the close of the signal bin k (entry is bin k+conf+1); A conditions use bins 0-5 only.
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

from modules.input_pin import verify_file
from autoresearch.tw_intraday_two_windows.tools import events as ev
from autoresearch.tw_intraday_two_windows.tools.run import (DATAS, MANIFEST_HASH, PLATFORM_VERSION, SHAS, YEARS,
                                                            daily_panel, git_head)

GRID = [(z, m, c) for z in ("box", "roll6") for m in ("m2", "m3") for c in (0, 1, 2)]
V20_LOOKBACK, V20_MIN = 20, 10
LIMIT_UP = 1.10
OPEN_BINS = ev.BOX_END            # bins 0..5 = 09:00-09:30


def open_features(P: dict) -> pd.DataFrame:
    """Per (symbol, day) row: box and the A continuous measures, all from bins 0..5 (design_followup §2)."""
    h, l, c, v = P["h"][:, :OPEN_BINS], P["l"][:, :OPEN_BINS], P["c"][:, :OPEN_BINS], np.nan_to_num(P["v"][:, :OPEN_BINS])
    H, L = np.nanmax(h, 1), np.nanmin(l, 1)
    width = H - L
    width = np.where(width > 0, width, np.nan)
    first3, last3 = v[:, :3].mean(1), v[:, 3:].mean(1)
    lo_bin = np.argmin(np.where(np.isfinite(l), l, np.inf), 1)
    after_low = np.where(np.arange(OPEN_BINS)[None, :] >= lo_bin[:, None], c, np.nan)
    return pd.DataFrame({"boxw": width / ((H + L) / 2), "pos": (c[:, -1] - L) / width,
                         "reb": (np.nanmax(after_low, 1) - L) / width,
                         "vlate": np.where(first3 > 0, last3 / np.where(first3 > 0, first3, 1.0), np.nan),
                         "c0": c[:, 0]})


def cross_section(P: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """amt_pct[row, k]: pct rank of cumulative turnover to bin k within the pool that day; mkt[row, k]:
    pool equal-weight return from bin 0 close to bin k close (same day, broadcast to every row);
    cum[row, k]: cumulative turnover (amt) from bin 0 through bin k."""
    cum = np.cumsum(P["amt"], 1)
    dcode = pd.factorize(P["date"])[0]
    amt_pct = pd.DataFrame(cum).groupby(dcode).rank(pct=True).to_numpy()
    rel = P["c"] / P["c"][:, [0]] - 1.0
    mkt_d = pd.DataFrame(rel).groupby(dcode).mean().to_numpy()
    return amt_pct, mkt_d[dcode], cum


def r1_trades(P: dict, Z: dict, X: dict) -> list[pd.DataFrame]:
    """R1 original 12 cells (design.md §4), exit = close below zone low -> next bin, else bin 49."""
    out = []
    for z, m, conf in GRID:
        Zk = Z[z]
        k = ev.first_breakout(P, Zk, m, conf, ev.WINDOWS["am"])
        rows = np.flatnonzero(k >= 0)
        k = k[rows]
        e = k + conf + 1
        sub = {kk: (vv[rows] if isinstance(vv, np.ndarray) and vv.ndim == 2 else vv) for kk, vv in P.items()}
        x = ev.exit_bins(sub, e, Zk[1][rows, k])
        t = ev.trade_frame(P, rows, e, x, cell=f"grid_{z}_{m}_c{conf}", k=k,
                           vr=P["v"][rows, k] / Zk[2][rows, k])
        out.append(add_bin_features(t, P, X))
    return out


def r3_trades(P: dict, X: dict) -> pd.DataFrame:
    t = ev.pm_features(P, "1245")
    t["k"] = ev.TAUS["1245"]
    return add_bin_features(t, P, X)


def add_bin_features(t: pd.DataFrame, P: dict, X: dict) -> pd.DataFrame:
    r, k = t.row.to_numpy(), t.k.to_numpy()
    of = X["open"].iloc[r].reset_index(drop=True)
    t = pd.concat([t.reset_index(drop=True), of], axis=1)
    t["ck"] = P["c"][r, k]
    t["amt_rk"] = X["amt_pct"][r, k]
    t["mkt"] = X["mkt"][r, k]
    t["amt_sig"] = X["cum"][r, k]
    return t.drop(columns="row")


def run_year(y: int, pool_keys: pd.MultiIndex) -> tuple[pd.DataFrame, list, pd.DataFrame]:
    B = ev.load_year(os.path.join(DATAS, f"tw_5min_bins_{y}.pkl"))
    ds = ev.daily_stats(B)
    ds["openvol"] = np.nansum(B["v"][:, :OPEN_BINS], 1)
    rows = np.flatnonzero(pd.MultiIndex.from_arrays([B["date"], B["sym"]]).isin(pool_keys))
    P = ev.subset(B, rows)
    Z = {k: ev.zones(P, k) for k in ("box", "roll6")}
    amt_pct, mkt, cum = cross_section(P)
    X = dict(open=open_features(P), amt_pct=amt_pct, mkt=mkt, cum=cum)
    am, pm = r1_trades(P, Z, X), r3_trades(P, X)
    print(f"  {y}: {len(rows)} pool rows, {sum(len(a) for a in am)} R1 trades, {len(pm)} R3 candidates", flush=True)
    return ds, am, pm


def add_v20(ds: pd.DataFrame) -> pd.DataFrame:
    """09:00-09:30 volume / mean of the previous 20 trading days (t-1 back, same symbol, all rows)."""
    ds = ds.sort_values(["sym", "date"]).reset_index(drop=True)
    prior = ds.groupby("sym", sort=False).openvol.transform(
        lambda s: s.rolling(V20_LOOKBACK, min_periods=V20_MIN).mean().shift(1))
    ds["v20"] = np.where(prior > 0, ds.openvol / prior.where(prior > 0, 1.0), np.nan)
    return ds


def finalize(t: pd.DataFrame, dp: pd.DataFrame) -> pd.DataFrame:
    """Join daily features, apply the limit-near filter (design §3), derive prev-close features."""
    from autoresearch.tw_intraday_two_windows.tools.readout import attach
    t = attach(t, dp, ["vol20", "on_prev", "v20"])
    t["gap"] = t.c0 / t.prev - 1
    t["runup"] = t.ck / t.prev - 1
    t["dlim"] = t.prev * LIMIT_UP / t.ck - 1
    t["lpx"] = np.log(t.ck)
    t["on"] = t.on_prev.astype(float)
    return t


def main() -> None:
    for f, s in SHAS.items():
        verify_file(os.path.join(DATAS, f), s)
    code_hash, dirty = git_head()
    pools = pd.read_pickle(os.path.join(DATAS, "tw_tristate_pools.pkl"))
    pool_keys = pools["hygiene"].stack()
    pool_keys = pool_keys[pool_keys].index
    dss, ams, pms = [], [], []
    for y in YEARS:
        ds, am, pm = run_year(y, pool_keys)
        dss.append(ds), ams.extend(am), pms.append(pm)
    dp = daily_panel(add_v20(pd.concat(dss, ignore_index=True)), pools)
    am = finalize(pd.concat(ams, ignore_index=True), dp)
    pm = finalize(pd.concat(pms, ignore_index=True), dp)
    pm["rk_amt"] = pm.groupby("date").amt_tau.rank(ascending=False, method="first")
    from autoresearch.tw_intraday_two_windows.tools.followup_readout import readout
    readout(am, pm, dict(code_hash=code_hash, code_dirty=dirty, data_manifest_hash=MANIFEST_HASH,
                         platform_version=PLATFORM_VERSION))


if __name__ == "__main__":
    main()
