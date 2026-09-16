"""Pools, states and lock flags for tw_stock_tristate (design.md §3, frozen).

Everything here is a (date x sym) boolean / float panel decidable at its
decision point (09:30 for the day-trade side, 13:00 for the overnight side):

  hygiene(t)      §3.1 : 20d median turnover >= 2e7 (daily panel; the tw_xsec floor)
                         & 20d median volume >= 2,000 lots (1min-track v_day)
                         & prev close (1min track) in [10, 500]
                         & not ETF, not industry 17, not top-10 by 20d median turnover
                         & 20-day 1min completeness
                         & D1: not disposal(t) & in daytrade_list(t) & not attention(t-1)
  amp(t)          §3.2 : mean over t-30..t-1 of (hi - lo) / close(t-1) >= 3%
  hot_strong_A    §3.2 P-A: turnover-share z >= 1 top-3 industries; inside them the
                         tau-gain top-5 with cumulative volume >= 20d same-window median
  hot_strong_B    §3.2 P-B: (cond A | cond B | cond C) & cumulative turnover rank <= 30;
                         subsets new_face (first top-30 in 60 days) and group_rally
  locked_am(t)    §3.4 : every volume>0 bar of 09:01-09:30 has low >= LU - tol (or high <= LD + tol)
  locked_1300(t)  §3.4 : |p1300 - LU| <= tol & min low 12:45-13:00 >= LU - tol (LD mirror)
  lockdown_open(t)§3.4 : 09:01-09:15 max high <= LD + tol  (row t = day t's own open; A1 uses t+1)
  S(t)            §4.2 : p1300 >= sessVWAP1300 & p1300 >= 0.995 hi1300 & vmid >= median(vmid t-20..t-1)
                         & gain1300 >= -7% & not locked_1300
  daytrade(t)     §3.2 : hygiene & (amp | hsA_0930 | hsB_0930) & ~locked_am & |gain0930| <= 7%
  overnight(t)    §3.2 : hygiene & (amp | hsA_1300 | hsB_1300) & ~locked_1300_up & gain1300 >= -7%

Turnover inside the day uses the 1min track (sum vwap_i * v_i * 1000, lots -> TWD);
the 2e7 hygiene floor keeps the daily-panel definition so the pool nests inside
tw_xsec's `aprime` and the 0050 / A' sanity numbers stay comparable.

    uv run --no-sync python -m tools.tw_tristate.handbook_pool \
        --out autoresearch/tw_stock_tristate/reports/m000_pools.md
"""
from __future__ import annotations

import argparse
import os
import time

import numpy as np
import pandas as pd

from tools.tw_strong_move.common import load_panels
from tools.tw_tristate.common import (CLOSE_PKL, POOLS_PKL, WINDOWS, industry_table, is_etf,  # noqa: F401
                                      limit_panels, load_cp_panels, load_flag_panels, md,
                                      prev_close_panel)
from tools.tw_xsec.common import LIQ_WINDOW, MIN_LIQ_TWD, bar_complete_mask, get_engine

MIN_LOTS = 2000
PX_LO, PX_HI = 10.0, 500.0
TOP_WEIGHT = 10
AMP_WIN, AMP_MIN = 30, 0.03
HOT_Z, HOT_TOP_IND, HOT_TOP_GAIN = 1.0, 3, 5
PB_RANK, PB_GAIN, PB_VOL_X, PB_GAP, NEW_FACE_WIN = 30, 0.05, 2.0, 0.02, 60
GAIN_CAP_DAY, GAIN_FLOOR = 0.07, -0.07
TAU = {"0930": "c02", "1300": "c09"}          # last checkpoint completed at tau


# ── building blocks ───────────────────────────────────────────────────────
def cum_turnover(cp: dict, upto: str) -> pd.DataFrame:
    """TWD traded 09:01 .. end of window `upto` on the 1min track (lots x 1000)."""
    tags = list(WINDOWS)
    tags = tags[: tags.index(upto) + 1]
    out = None
    for t in tags:
        x = (cp[f"vwap_{t}"] * cp[f"v_{t}"]).fillna(0.0) * 1000.0
        out = x if out is None else out + x
    return out


def px_at(cp: dict, tau: str) -> pd.DataFrame:
    """Last print at tau: 09:30 -> last of c02 (fallback c01); 13:00 -> p1300."""
    if tau == "1300":
        return cp["p1300"]
    return cp["px_c02"].fillna(cp["px_c01"])


def rolling_prev(x: pd.DataFrame, w: int, fn: str = "median", minp: int | None = None) -> pd.DataFrame:
    """Statistic over t-w..t-1 (shift(1) AFTER rolling, so row t never sees t)."""
    r = x.rolling(w, min_periods=minp or max(5, w // 2))
    return getattr(r, fn)().shift(1)


def hygiene(p, cp: dict, prev: pd.DataFrame, flags: dict, ind: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    liq = p.turnover.rolling(LIQ_WINDOW).median()
    lots = cp["v_day"].rolling(LIQ_WINDOW, min_periods=LIQ_WINDOW).median()
    cols = cp["v_day"].columns
    code = ind["ind"].reindex(cols)
    static_ok = ~is_etf(cols) & code.ne("17").fillna(True)
    heavy = liq.rank(axis=1, ascending=False, method="first").le(TOP_WEIGHT)
    parts = {
        "liq_2e7": liq.ge(MIN_LIQ_TWD),
        "lots_2000": lots.ge(MIN_LOTS),
        "px_10_500": prev.ge(PX_LO) & prev.le(PX_HI),
        "not_etf_fin": pd.DataFrame(np.broadcast_to(static_ok.to_numpy(), cp["v_day"].shape),
                                    index=cp["v_day"].index, columns=cols),
        "not_top10_weight": ~heavy,
        "bars_complete_20": bar_complete_mask(cp),
        "d1_not_disposal": ~flags["disposal"],
        "d1_in_list": flags["in_list"],
        "d1_not_attention_t1": ~flags["attention"].shift(1).fillna(False).astype(bool),
    }
    ok = None
    for m in parts.values():
        m = m.fillna(False).astype(bool)
        ok = m if ok is None else ok & m
    return ok, parts


def amplitude_pool(cp: dict, prev: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = (cp["hi"] - cp["lo"]) / prev
    amp30 = rolling_prev(rng, AMP_WIN, "mean", minp=20)
    return amp30.ge(AMP_MIN).fillna(False), rng


def hot_industry(cp: dict, ind_code: pd.Series, tau: str, eligible: pd.DataFrame) -> pd.DataFrame:
    """(date x industry) bool: turnover-share z >= HOT_Z and among the top-3 z."""
    to = cum_turnover(cp, TAU[tau]).where(eligible)
    grp = to.T.groupby(ind_code.reindex(to.columns).fillna("--")).sum().T   # date x ind
    share = grp.div(grp.sum(axis=1).replace(0, np.nan), axis=0)
    med = rolling_prev(share, 20, "median", minp=10)
    mad = (share - med).abs().rolling(20, min_periods=10).median().shift(1) * 1.4826
    z = (share - med) / mad.replace(0, np.nan)
    hot = z.ge(HOT_Z) & z.rank(axis=1, ascending=False, method="first").le(HOT_TOP_IND)
    hot = hot.drop(columns=[c for c in ("--", "17") if c in hot.columns], errors="ignore")
    return hot.fillna(False)


def hot_strong_A(cp: dict, prev: pd.DataFrame, ind_code: pd.Series, tau: str,
                 eligible: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    hot = hot_industry(cp, ind_code, tau, eligible)
    codes = ind_code.reindex(prev.columns).fillna("--")
    in_hot = pd.DataFrame(hot.reindex(columns=codes.to_numpy(), fill_value=False).to_numpy(),
                          index=hot.index, columns=prev.columns).reindex(index=prev.index).fillna(False)
    gain = px_at(cp, tau) / prev - 1.0
    cumv = cp[f"cumv_{TAU[tau]}"]
    vol_ok = cumv.ge(rolling_prev(cumv, 20, "median", minp=10))
    cand = in_hot & eligible & vol_ok & gain.notna()
    # top-5 by gain inside EACH hot industry
    g = gain.where(cand)
    pick = pd.DataFrame(False, index=g.index, columns=g.columns)
    for code in codes.unique():
        if code in ("--", "17"):
            continue
        cs = codes.index[codes == code]
        sub = g[cs]
        pick[cs] = sub.rank(axis=1, ascending=False, method="first").le(HOT_TOP_GAIN)
    return pick.fillna(False) & cand, in_hot


def hot_strong_B(cp: dict, prev: pd.DataFrame, ind_code: pd.Series, tau: str,
                 eligible: pd.DataFrame) -> dict[str, pd.DataFrame]:
    upto = TAU[tau]
    gain = px_at(cp, tau) / prev - 1.0
    cumv = cp[f"cumv_{upto}"]
    cond_a = gain.gt(PB_GAIN) & cumv.gt(PB_VOL_X * cumv.shift(1))
    # cond B: tau price above the prior-20-day high on the SAME back-adjusted track
    hi_a = cp["hi"] * cp["fac"]
    hi20 = hi_a.rolling(20, min_periods=10).max().shift(1)
    cond_b = (px_at(cp, tau) * cp["fac"]).gt(hi20) & cumv.gt(cumv.shift(1))
    v5 = cp["v5_0930"] if tau == "0930" else cp["v5_1300"]
    gap = cp["px_first"] / prev - 1.0
    cond_c = v5.gt(PB_VOL_X * rolling_prev(v5, 20, "median", minp=10)) | gap.ge(PB_GAP)
    to = cum_turnover(cp, upto).where(eligible)
    top30 = to.rank(axis=1, ascending=False, method="first").le(PB_RANK)
    hs = (cond_a | cond_b | cond_c).fillna(False) & top30 & eligible
    seen60 = top30.astype(float).rolling(NEW_FACE_WIN, min_periods=1).sum().shift(1).fillna(0)
    new_face = hs & seen60.eq(0)
    codes = ind_code.reindex(prev.columns).fillna("--")
    up2 = gain.gt(0.02).astype(float).where(eligible)
    rally_share = up2.T.groupby(codes.to_numpy()).mean().T           # date x ind
    rs = pd.DataFrame(rally_share.reindex(columns=codes.to_numpy()).to_numpy(),
                      index=rally_share.index, columns=prev.columns)
    group_rally = hs & rs.ge(0.5).fillna(False)
    return {"hsB": hs, "new_face": new_face, "group_rally": group_rally,
            "cond_a": cond_a.fillna(False) & top30, "cond_b": cond_b.fillna(False) & top30,
            "cond_c": cond_c.fillna(False) & top30, "top30": top30}


def lock_flags(cp: dict, prev: pd.DataFrame) -> dict[str, pd.DataFrame]:
    L = limit_panels(prev)
    LU, LD, tU, tD = L["LU"], L["LD"], L["tolU"], L["tolD"]
    wrap = lambda arr, ref: pd.DataFrame(arr, index=ref.index, columns=ref.columns)  # noqa: E731
    lo30 = wrap(np.fmin(cp["lo_c01"].to_numpy(), cp["lo_c02"].to_numpy()), prev)
    hi30 = wrap(np.fmax(cp["hi_c01"].to_numpy(), cp["hi_c02"].to_numpy()), prev)
    n30 = cp["n_c01"].fillna(0) + cp["n_c02"].fillna(0)
    am_up = lo30.ge(LU - tU) & n30.gt(0)
    am_dn = hi30.le(LD + tD) & n30.gt(0)
    p13 = cp["p1300"]
    s_up = (p13 - LU).abs().le(tU) & cp["lo_1245"].ge(LU - tU)
    s_dn = (p13 - LD).abs().le(tD) & cp["hi_1245"].le(LD + tD)
    open_dn = cp["hi_c01"].le(LD + tD) & cp["n_c01"].gt(0)
    open_up = cp["lo_c01"].ge(LU - tU) & cp["n_c01"].gt(0)
    f = lambda x: x.fillna(False).astype(bool)  # noqa: E731
    return {"LU": LU, "LD": LD, "locked_am_up": f(am_up), "locked_am_dn": f(am_dn),
            "locked_1300_up": f(s_up), "locked_1300_dn": f(s_dn),
            "lockdown_open": f(open_dn), "lockup_open": f(open_up)}


def state_S(cp: dict, prev: pd.DataFrame, locks: dict) -> tuple[pd.DataFrame, dict]:
    p13 = cp["p1300"]
    vmid = sum(cp[f"v_c{i:02d}"].fillna(0) for i in range(3, 10))
    vmid = vmid.where(cp["p1300"].notna())
    parts = {
        "above_vwap": p13.ge(cp["svwap1300"]),
        "near_high": p13.ge(0.995 * cp["hi1300"]),
        "vol_up": vmid.ge(rolling_prev(vmid, 20, "median", minp=10)),
        "gain_floor": (p13 / prev - 1.0).ge(GAIN_FLOOR),
        "not_locked_1300": ~locks["locked_1300_up"],
    }
    S = None
    for m in parts.values():
        m = m.fillna(False).astype(bool)
        S = m if S is None else S & m
    return S, parts


# ── assembly ──────────────────────────────────────────────────────────────
def build_pools(engine=None, verbose: bool = True, cp_pkl: str | None = None,
                cache: str | None = "default") -> dict:
    t0 = time.time()
    engine = engine or get_engine()
    p, ex = load_panels()
    cp = (load_cp_panels() if cp_pkl is None else
          load_cp_panels(cp_pkl, None if cache == "default" else cache))
    idx = cp["v_day"].index.intersection(p.raw_close.index)
    cols = cp["v_day"].columns.intersection(p.raw_close.columns)
    cp = {k: v.reindex(index=idx, columns=cols) for k, v in cp.items()}
    from tools.tw_xsec.common import Panels
    p = Panels(*(getattr(p, f).reindex(index=idx, columns=cols) for f in
                 ("raw_close", "raw_high", "raw_low", "volume", "adj_close", "adj_open")), dict(p.meta))
    prev = prev_close_panel(idx, cols)
    ind = industry_table()
    ind_code = ind["ind"].reindex(cols)
    flags = load_flag_panels(idx, cols, engine)
    if verbose:
        print(f"  loaded panels {len(idx)} days x {len(cols)} syms  {time.time()-t0:.0f}s", flush=True)

    hyg, hyg_parts = hygiene(p, cp, prev, flags, ind)
    hyg_ex_att = None                      # hygiene WITHOUT the attention(t-1) exclusion
    for k, m in hyg_parts.items():
        if k == "d1_not_attention_t1":
            continue
        m = m.fillna(False).astype(bool)
        hyg_ex_att = m if hyg_ex_att is None else hyg_ex_att & m
    amp, rng = amplitude_pool(cp, prev)
    locks = lock_flags(cp, prev)
    S, S_parts = state_S(cp, prev, locks)
    gain0930 = px_at(cp, "0930") / prev - 1.0
    gain1300 = px_at(cp, "1300") / prev - 1.0
    out = {"idx": idx, "cols": cols, "hygiene": hyg, "hygiene_ex_att": hyg_ex_att,
           "hyg_parts": hyg_parts, "amp": amp,
           "range": rng, "S": S, "S_parts": S_parts, "gain0930": gain0930, "gain1300": gain1300,
           "prev": prev, "in_hot": {}, **locks}
    for tau in ("0930", "1300"):
        elig = hyg & gain0930.notna() if tau == "0930" else hyg & gain1300.notna()
        hsA, in_hot = hot_strong_A(cp, prev, ind_code, tau, elig)
        B = hot_strong_B(cp, prev, ind_code, tau, elig)
        out[f"hsA_{tau}"] = hsA
        out["in_hot"][tau] = in_hot
        for k, v in B.items():
            out[f"{k}_{tau}"] = v
    out["daytrade"] = (hyg & (amp | out["hsA_0930"] | out["hsB_0930"])
                       & ~locks["locked_am_up"] & ~locks["locked_am_dn"]
                       & gain0930.abs().le(GAIN_CAP_DAY).fillna(False))
    out["overnight"] = (hyg & (amp | out["hsA_1300"] | out["hsB_1300"])
                        & ~locks["locked_1300_up"] & gain1300.ge(GAIN_FLOOR).fillna(False))
    out["overnight_S"] = out["overnight"] & S
    # post-publication features (t-1 use): day-trade share and margin flow, hygiene names
    dts = flags["dt_shares"] / (cp["v_day"] * 1000.0)
    out["dt_share_t1"] = dts.shift(1)
    out["attention13_t1"] = flags["attention13"].shift(1).fillna(False).astype(bool)
    if verbose:
        print(f"  pools built {time.time()-t0:.0f}s", flush=True)
    return out


def yearly_table(masks: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    for name, m in masks.items():
        m = m.fillna(False).astype(bool)
        for y, g in m.groupby(m.index.year):
            rows.append(dict(layer=name, year=int(y), names=int(g.any(axis=0).sum()),
                             cells=int(g.to_numpy().sum()), per_day=float(g.sum(axis=1).mean())))
    df = pd.DataFrame(rows)
    return df


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=os.path.join(os.path.dirname(POOLS_PKL), "..",
                                                   "autoresearch", "tw_stock_tristate", "reports", "m000_pools.md"))
    ap.add_argument("--pools", default=POOLS_PKL)
    ap.add_argument("--cp", default=None, help="checkpoint pkl override (debug slices)")
    a = ap.parse_args()
    P = build_pools(cp_pkl=a.cp)
    layers = {
        "universe(1min bars)": P["prev"].notna() & P["gain0930"].notna(),
        "hygiene": P["hygiene"], "amp": P["hygiene"] & P["amp"],
        "hsA_0930": P["hsA_0930"], "hsB_0930": P["hsB_0930"],
        "hsB_0930 new_face": P["new_face_0930"], "hsB_0930 group_rally": P["group_rally_0930"],
        "locked_am (up|dn) in hygiene": P["hygiene"] & (P["locked_am_up"] | P["locked_am_dn"]),
        "daytrade candidates": P["daytrade"],
        "hsA_1300": P["hsA_1300"], "hsB_1300": P["hsB_1300"],
        "hsB_1300 new_face": P["new_face_1300"], "hsB_1300 group_rally": P["group_rally_1300"],
        "locked_1300_up in hygiene": P["hygiene"] & P["locked_1300_up"],
        "overnight candidates": P["overnight"], "overnight & S": P["overnight_S"],
        "S (hygiene)": P["hygiene"] & P["S"],
    }
    yt = yearly_table(layers)
    hp = yearly_table({k: v for k, v in P["hyg_parts"].items()})
    lines = ["# M000 pools — yearly names / cells (design §3, frozen definitions)", "",
             f"> built {pd.Timestamp.now():%Y-%m-%d %H:%M}; days {P['idx'][0].date()}..{P['idx'][-1].date()}; "
             f"symbols {len(P['cols'])}. `cells` = (t, sym) pairs, `per_day` = mean names/day.", "",
             "## Layers", "", md(yt.pivot_table(index="layer", columns="year", values="per_day").round(1)
                                .reindex(list(layers)), index=True), "",
             "### names per year", "", md(yt.pivot_table(index="layer", columns="year", values="names")
                                       .reindex(list(layers)), index=True), "",
             "## Hygiene conditions (per-day mean names passing each one alone)", "",
             md(hp.pivot_table(index="layer", columns="year", values="per_day").round(1), index=True), "",
             "## S conditions (per-day mean names in hygiene passing each alone)", "",
             md(yearly_table({k: P["hygiene"] & v.fillna(False).astype(bool) for k, v in P["S_parts"].items()})
                .pivot_table(index="layer", columns="year", values="per_day").round(1), index=True), ""]
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w") as f:
        f.write("\n".join(lines))
    keep = {k: v for k, v in P.items() if k not in ("hyg_parts", "S_parts", "in_hot")}
    pd.to_pickle(keep, a.pools)
    print("\n".join(lines))
    print(f"saved {a.pools}; report {a.out}")


if __name__ == "__main__":
    main()
