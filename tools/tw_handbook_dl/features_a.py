"""A-layer features (design.md §3.1): handbook entries turned into state features computable at
the decision time tau from the 5-min bin cache, each tagged with its ledger HB-ID, plus the W2 t-1
mirror family (user decision 5) taken read-only from `tools.feature_diagnostics.tw_layer1`.
C-layer context (§3.3) is derived at train time from these panels (`c_layer()`).

Red lines honoured here: only bins `(09:00, tau]` are read (bin arrays are truncated to
TAU_BINS[tau] before any computation); post-publication data enter as t-1 (tw_layer1 already
shifts them); price denominators are the 1min-track previous close; volume statistics use the
volume>0 bins only.  Bins with no print carry the last price (ffill) and zero volume.

Output: `Datas/tw_hd_features_{tau_tag}.pkl` =
  {"A": {name: DataFrame(date x sym, float32)}, "spec": DataFrame(name, source, tau, family, layer, note),
   "industry": Series(sym -> exchange industry code), "tau": tau}

    uv run --no-sync python -m tools.tw_handbook_dl.features_a --tau 13:00
    uv run --no-sync python -m tools.tw_handbook_dl.features_a --tau 09:30
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np
import pandas as pd

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from tools.feature_diagnostics.tw_layer1 import FEATURE_WINDOW, TAU_ORDER, build_features, db_panels  # noqa: E402
from tools.tw_tristate.common import industry_table, load_flag_panels, prev_close_panel, tick_size  # noqa: E402
from tools.tw_xsec.common import get_engine  # noqa: E402
from tools.tw_handbook_dl.build_bins import OUT_PREFIX, TAU_BINS, load_year, year_path  # noqa: E402
from tools.tw_handbook_dl.legs import load_base  # noqa: E402

DATAS = os.path.join(PROJECT_ROOT, "Datas")
YEARS = range(2019, 2027)
ENTRY_OF_TAU = {"09:30": "c03", "10:00": "c04", "13:00": "c10"}
# tw_layer1 features that are pool constants inside hygiene or non-tradable flags -> never A-layer inputs
W2_EXCLUDE = {"attention13_t1", "attention_t1", "in_list_t", "disposal_t", "locked_1300_up", "locked_am_up",
              "intra_t", "close_pos_t", "vratio_t", "ret1_t"}     # the last four are 13:30 (after every tau)
ROUND_STEP = ((10, 1.0), (50, 5.0), (100, 10.0), (500, 50.0), (1000, 100.0), (np.inf, 500.0))

# (name, HB source, family, note) for the bin-derived features; tau is attached at build time
SPEC_BINS = [
    ("vwap_dist", "HB-07-10/HB-08-10", "均價線", "c_tau / session VWAP - 1"),
    ("above_vwap_run", "HB-07-10/HB-08-10", "均價線", "trailing bins with close above session VWAP / n_bins"),
    ("vwap_cross_n", "HB-08-10", "均價線", "sign changes of (close - session VWAP) / n_bins"),
    ("since_up_cross", "HB-07-10", "均價線", "bins since last below->above cross / n_bins (1 = never)"),
    ("maxvol_hi_dist", "HB-08-09", "關鍵兩條線", "c_tau / high of the max-volume bin - 1"),
    ("maxvol_lo_dist", "HB-08-09", "關鍵兩條線", "c_tau / low of the max-volume bin - 1"),
    ("maxvol_broke", "HB-08-09/HB-07-23", "關鍵兩條線", "1 if c_tau above max-volume-bin high and a later bin volume >= 0.5 x that bin"),
    ("maxvol_pos", "HB-08-09", "關鍵兩條線", "position of the max-volume bin / n_bins"),
    ("n_newhigh", "HB-08-07/HB-07-09", "量價三階段", "count of bins making a new session high / n_bins"),
    ("newhigh_vol_ratio", "HB-08-07/HB-07-22", "量價三階段", "volume of the last new-high bin / median bin volume"),
    ("bins_since_high", "HB-07-09", "量價三階段", "bins since the session high / n_bins"),
    ("stage3", "HB-08-07", "量價三階段", "0..3 stage score (up on volume -> pullback on shrinking volume holding the low -> new high on volume); hb_approx"),
    ("dist_prev_hi", "HB-07-23", "關鍵價位", "(c_tau - prev-day high) in ticks / 100"),
    ("dist_prev_lo", "HB-07-23", "關鍵價位", "(c_tau - prev-day low) in ticks / 100"),
    ("dist_open", "HB-07-23", "關鍵價位", "(c_tau - first print) in ticks / 100"),
    ("dist_early_hi", "HB-07-23/HB-08-01", "關鍵價位", "(c_tau - 09:01-09:30 high) in ticks / 100 (NaN at tau = 09:30)"),
    ("dist_early_lo", "HB-07-23/HB-08-01", "關鍵價位", "(c_tau - 09:01-09:30 low) in ticks / 100 (NaN at tau = 09:30)"),
    ("dist_round", "HB-07-23", "關鍵價位", "(c_tau - nearest round level) in ticks / 100"),
    ("range_vs_amp20", "HB-08-23/HB-06-03", "走勢四類", "session range / prev close, divided by 20-day mean daily range"),
    ("dir_eff", "HB-08-23", "走勢四類", "|c_tau - open| / sum |Δclose| (directional efficiency)"),
    ("trend_r2", "HB-08-23/HB-06-01", "走勢四類", "R² of close on bin index (signed by slope)"),
    ("range_expansion", "HB-06-03", "走勢四類", "range of last third of bins / range of first third"),
    ("amp_tau", "HB-07-11", "振幅門檻", "(session high - session low) / prev close"),
    ("amp_tau_vs_amp30", "HB-07-11/HB-07-07", "振幅門檻", "amp_tau / 30-day mean daily range"),
    ("ret_tau", "HB-07-07", "振幅門檻", "c_tau / prev close - 1"),
    ("cumv_ratio20", "HB-07-21/HB-07-12", "資金與熱度", "cumulative volume at tau / median of the same over the prior 20 days"),
    ("cumamt_ratio20", "HB-07-21/HB-07-12", "資金與熱度", "cumulative amount at tau / prior-20-day median"),
    ("last_bin_vol_ratio", "HB-07-22", "資金與熱度", "volume of the last bin / mean of earlier bins"),
    ("empty_share", "-", "資料品質", "share of bins with no print (2025 前無成交分鐘未回補)"),
    ("ind_amt_share_z", "HB-07-21/HB-10-01/HB-08-06", "資金與熱度", "industry share of pool amount at tau, z vs own prior-20-day median/MAD, clipped ±10"),
]
SPEC_TAIL = [    # tau = 13:00 only (state S continuous versions)
    ("p_vs_hi", "HB-02-01/HB-08-16/HB-08-18", "尾盤狀態", "c_tau / session high"),
    ("vmid_ratio", "HB-02-01/HB-08-18", "尾盤狀態", "volume 09:30-13:00 / prior-20-day median"),
    ("lo1245_dist", "HB-02-01", "尾盤狀態", "c_tau / min low of 12:45-13:00 - 1"),
]


# ── per-cell scalars from one year of bins ─────────────────────────────────
def _nan_argmax(a: np.ndarray) -> np.ndarray:
    return np.nanargmax(np.where(np.isnan(a), -np.inf, a), axis=1)


def bin_scalars(B: dict, prev: np.ndarray, nb: int) -> dict[str, np.ndarray]:
    """Vectorised over cells; every array (N, nb) already truncated to (09:00, tau]."""
    c, h, l, o, v, cv, n = (B[k] for k in ("c", "h", "l", "o", "v", "cv", "n"))
    N = c.shape[0]
    idx = np.arange(nb)
    with np.errstate(invalid="ignore", divide="ignore"):
        cum_v, cum_cv = np.cumsum(v, axis=1), np.cumsum(cv, axis=1)
        svwap = np.where(cum_v > 0, cum_cv / np.where(cum_v > 0, cum_v, 1), np.nan)
        c_tau, sv = c[:, -1], svwap[:, -1]
        out = {"vwap_dist": c_tau / sv - 1.0}
        above = (c > svwap)
        # trailing run of 'above'
        rev = above[:, ::-1]
        run = np.where(rev.all(axis=1), nb, np.argmin(rev, axis=1))
        out["above_vwap_run"] = run / nb
        sgn = np.sign(np.nan_to_num(c - svwap))
        out["vwap_cross_n"] = (np.diff(sgn, axis=1) != 0).sum(axis=1) / nb
        up_cross = (~above[:, :-1]) & above[:, 1:]
        last_up = np.where(up_cross.any(axis=1), nb - 1 - _nan_argmax(up_cross[:, ::-1].astype(float)), -1)
        out["since_up_cross"] = np.where(last_up >= 0, (nb - 1 - last_up) / nb, 1.0)
        # max-volume bin (關鍵兩條線)
        mv = _nan_argmax(v)
        rows = np.arange(N)
        h_mv, l_mv, v_mv = h[rows, mv], l[rows, mv], v[rows, mv]
        out["maxvol_hi_dist"] = c_tau / h_mv - 1.0
        out["maxvol_lo_dist"] = c_tau / l_mv - 1.0
        after = idx[None, :] > mv[:, None]
        v_after_max = np.where(after, v, 0).max(axis=1)
        out["maxvol_broke"] = ((c_tau > h_mv) & (v_after_max >= 0.5 * v_mv)).astype(float)
        out["maxvol_pos"] = mv / nb
        # new highs (量價三階段)
        hh = np.where(np.isnan(h), -np.inf, h)
        cm = np.maximum.accumulate(hh, axis=1)
        newhigh = np.zeros_like(above)
        newhigh[:, 1:] = hh[:, 1:] > cm[:, :-1]
        out["n_newhigh"] = newhigh.sum(axis=1) / nb
        last_nh = np.where(newhigh.any(axis=1), nb - 1 - _nan_argmax(newhigh[:, ::-1].astype(float)), 0)
        v_pos = np.where(n > 0, v, np.nan)
        med_v = np.nanmedian(v_pos, axis=1)
        out["newhigh_vol_ratio"] = v[rows, last_nh] / med_v
        out["bins_since_high"] = (nb - 1 - _nan_argmax(hh)) / nb
        t1, t2 = max(1, nb // 3), max(2, 2 * nb // 3)
        r1 = c[:, t1 - 1] / o[:, 0] - 1.0
        v1, v2, v3 = v[:, :t1].sum(axis=1), v[:, t1:t2].sum(axis=1), v[:, t2:].sum(axis=1)
        lo1, lo2 = np.nanmin(l[:, :t1], axis=1), np.nanmin(l[:, t1:t2], axis=1)
        r2 = c[:, t2 - 1] / c[:, t1 - 1] - 1.0
        hi12, hi3 = np.nanmax(h[:, :t2], axis=1), np.nanmax(h[:, t2:], axis=1)
        s1 = (r1 > 0) & (v1 > 0)
        s2 = s1 & (r2 <= 0) & (v2 < v1) & (lo2 >= lo1)
        s3 = s2 & (hi3 > hi12) & (v3 > v2)
        out["stage3"] = s1.astype(float) + s2.astype(float) + s3.astype(float)
        # key levels in ticks (關鍵價位)
        tick = tick_size(c_tau)
        out["dist_open"] = (c_tau - o[:, 0]) / tick / 100.0
        if nb > 6:
            out["dist_early_hi"] = (c_tau - np.nanmax(h[:, :6], axis=1)) / tick / 100.0
            out["dist_early_lo"] = (c_tau - np.nanmin(l[:, :6], axis=1)) / tick / 100.0
        else:
            out["dist_early_hi"] = np.full(N, np.nan)
            out["dist_early_lo"] = np.full(N, np.nan)
        step = np.select([c_tau < lim for lim, _ in ROUND_STEP], [s for _, s in ROUND_STEP])
        out["dist_round"] = (c_tau - np.round(c_tau / step) * step) / tick / 100.0
        # 走勢四類
        hi_s, lo_s = np.nanmax(h, axis=1), np.nanmin(l, axis=1)
        rng_s = (hi_s - lo_s) / prev
        dc = np.abs(np.diff(np.nan_to_num(c), axis=1)).sum(axis=1)
        out["dir_eff"] = np.abs(c_tau - o[:, 0]) / np.where(dc > 0, dc, np.nan)
        x = idx - idx.mean()
        cc = np.where(np.isnan(c), np.nanmean(c, axis=1, keepdims=True), c)
        cm_ = cc - cc.mean(axis=1, keepdims=True)
        slope = (cm_ * x).sum(axis=1) / (x ** 2).sum()
        ss_tot = (cm_ ** 2).sum(axis=1)
        ss_res = ((cm_ - slope[:, None] * x[None, :]) ** 2).sum(axis=1)
        r2v = np.where(ss_tot > 0, 1.0 - ss_res / np.where(ss_tot > 0, ss_tot, 1), np.nan)
        out["trend_r2"] = np.sign(slope) * r2v
        rf = (np.nanmax(h[:, :t1], axis=1) - np.nanmin(l[:, :t1], axis=1))
        rl = (np.nanmax(h[:, t2:], axis=1) - np.nanmin(l[:, t2:], axis=1))
        out["range_expansion"] = rl / np.where(rf > 0, rf, np.nan)
        # 振幅門檻
        out["amp_tau"] = rng_s
        out["ret_tau"] = c_tau / prev - 1.0
        # 資金與熱度 (ratios to prior-20-day medians are finished on the panel side)
        out["cumv_tau"] = cum_v[:, -1]
        out["cumamt_tau"] = np.cumsum(B["amt"], axis=1)[:, -1]
        earlier = v[:, :-1].mean(axis=1)
        out["last_bin_vol_ratio"] = v[:, -1] / np.where(earlier > 0, earlier, np.nan)
        out["empty_share"] = (n <= 0).mean(axis=1)
        out["_range_raw"] = rng_s
        if nb >= 48:      # tau = 13:00 tail state
            out["p_vs_hi"] = c_tau / hi_s
            out["vmid_raw"] = v[:, 6:48].sum(axis=1)
            out["lo1245_dist"] = c_tau / np.nanmin(l[:, 45:48], axis=1) - 1.0
    return out


def rolling_prev_median(p: pd.DataFrame, w: int = 20, minp: int = 10) -> pd.DataFrame:
    return p.rolling(w, min_periods=minp).median().shift(1)


def build(tau: str, prefix: str = OUT_PREFIX, years=YEARS, verbose: bool = True) -> dict:
    t0 = time.time()
    nb = TAU_BINS[tau]
    idx, cols, cp, pools, adj = load_base()
    prev_panel = prev_close_panel(idx, cols)
    prev_stack = prev_panel.stack(future_stack=True)
    parts = []
    for y in years:
        if not os.path.exists(year_path(y, prefix)):
            continue
        d = load_year(y, prefix, n_bins=nb, ffill=True)
        cells = d["index"]
        prev = prev_stack.reindex(cells).to_numpy(dtype=float)
        sc = bin_scalars(d["bins"], prev, nb)
        parts.append(pd.DataFrame(sc, index=cells))
        if verbose:
            print(f"  {y}: cells {len(cells):,} ({time.time()-t0:.0f}s)", flush=True)
    S = pd.concat(parts).sort_index()
    S = S[~S.index.duplicated()]
    P = {k: S[k].unstack("sym").reindex(index=idx, columns=cols) for k in S.columns}
    # panel-side finishing (rolling references only look at t-20..t-1)
    hygiene = pools["hygiene"].fillna(False).astype(bool)
    px = cp["px_last"]
    rng_d = (cp["hi"] - cp["lo"]) / px.shift(1)
    amp20 = rng_d.shift(1).rolling(20, min_periods=10).mean()
    amp30 = rng_d.shift(1).rolling(30, min_periods=20).mean()
    A = {k: P[k] for k in P if not k.startswith("_") and k not in ("cumv_tau", "cumamt_tau", "vmid_raw")}
    A["range_vs_amp20"] = P["_range_raw"] / amp20
    A["amp_tau_vs_amp30"] = P["amp_tau"] / amp30
    A["cumv_ratio20"] = P["cumv_tau"] / rolling_prev_median(P["cumv_tau"])
    A["cumamt_ratio20"] = P["cumamt_tau"] / rolling_prev_median(P["cumamt_tau"])
    prevhi, prevlo = cp["hi"].shift(1), cp["lo"].shift(1)
    c_tau = (P["ret_tau"] + 1.0) * prev_panel
    tick = pd.DataFrame(tick_size(c_tau.to_numpy()), index=idx, columns=cols)
    A["dist_prev_hi"] = (c_tau - prevhi) / tick / 100.0
    A["dist_prev_lo"] = (c_tau - prevlo) / tick / 100.0
    if "vmid_raw" in P:
        A["vmid_ratio"] = P["vmid_raw"] / rolling_prev_median(P["vmid_raw"])
    ind = industry_table()["ind"].reindex(cols).fillna("--")
    amt_pool = P["cumamt_tau"].where(hygiene).fillna(0.0)
    grp = amt_pool.T.groupby(ind).sum().T                           # date x industry
    share = grp.div(grp.sum(axis=1).replace(0, np.nan), axis=0)
    med = share.rolling(20, min_periods=10).median().shift(1)
    mad = (share - med).abs().rolling(20, min_periods=10).median().shift(1)
    z = ((share - med) / mad.where(mad > 1e-6)).clip(-10.0, 10.0)      # tiny industries: MAD ~ 0 -> clipped
    A["ind_amt_share_z"] = z.reindex(columns=ind.values).set_axis(cols, axis=1)
    # P-A / P-B flags from the pools cache (09:30 or 13:00 snapshots; 10:00 borrows 09:30)
    snap = "1300" if tau == "13:00" else "0930"
    A["hsA_flag"] = pools[f"hsA_{snap}"].astype(float)
    A["hsB_flag"] = pools[f"hsB_{snap}"].astype(float)
    spec = [dict(name=n, source=s, tau=tau, family=f, layer="A-bins", note=note)
            for n, s, f, note in SPEC_BINS + (SPEC_TAIL if nb >= 48 else [])]
    spec += [dict(name="hsA_flag", source="HB-07-21/HB-10-01 (tristate P-A)", tau=snap, family="資金與熱度", layer="A-pools", note="hot_strong_A"),
             dict(name="hsB_flag", source="HB-07-12/HB-08-06 (tristate P-B)", tau=snap, family="資金與熱度", layer="A-pools", note="hot_strong_B")]
    # W2 t-1 family + tw_layer1 tau-legal features (user decision 5), read-only
    engine = get_engine()
    db = db_panels(idx, cols, engine)
    db["flags"] = load_flag_panels(idx, cols, engine)
    us = pd.read_pickle(os.path.join(DATAS, "tw_us_prevnight.pkl"))["prevnight"].reindex(index=idx, columns=cols)
    F = build_features(idx, cols, cp, pools, adj, db, us)
    entry = ENTRY_OF_TAU[tau]
    for name, (ftau, panel) in F.items():
        if name in W2_EXCLUDE or TAU_ORDER.get(ftau, 99) > TAU_ORDER[tau]:
            continue
        if FEATURE_WINDOW.get(name) == entry:           # entry-window overlap (mechanical IC), W2 rule
            continue
        A[f"w2_{name}"] = panel
        spec.append(dict(name=f"w2_{name}", source="W2 tw_layer1", tau=ftau, family="W2/t-1 家族" if ftau == "t-1" else "W2/盤中",
                         layer="A-w2", note=""))
    A = {k: v.astype("float32") for k, v in A.items()}
    out = {"A": A, "spec": pd.DataFrame(spec), "industry": ind, "tau": tau, "n_bins": nb,
           "built": str(pd.Timestamp.now())}
    if verbose:
        print(f"  A-layer features: {len(A)} (bins {sum(1 for s in spec if s['layer']=='A-bins')}, pools 2, "
              f"w2 {sum(1 for s in spec if s['layer']=='A-w2')}) | {time.time()-t0:.0f}s", flush=True)
    return out


def c_layer(A: dict[str, pd.DataFrame], ok: pd.DataFrame, industry: pd.Series, names: list[str],
            pool_mean_of=("ret_tau", "amp_tau", "cumv_ratio20")) -> dict[str, pd.DataFrame]:
    """C-layer context (design §3.3): same-day pool rank-pct of every A feature, industry code,
    and the pool mean of a few state features broadcast to every name."""
    C = {f"rk_{n}": A[n].where(ok).rank(axis=1, pct=True) for n in names}
    codes = pd.Categorical(industry.reindex(ok.columns).fillna("--")).codes
    C["industry_code"] = pd.DataFrame(np.tile(codes, (len(ok.index), 1)), index=ok.index, columns=ok.columns).astype(float)
    for n in pool_mean_of:
        if n in A:
            m = A[n].where(ok).mean(axis=1)
            C[f"pool_mean_{n}"] = pd.DataFrame(np.tile(m.to_numpy()[:, None], (1, len(ok.columns))), index=ok.index, columns=ok.columns)
    return C


def out_path(tau: str) -> str:
    return os.path.join(DATAS, f"tw_hd_features_{tau.replace(':', '')}.pkl")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tau", default="13:00", choices=list(TAU_BINS))
    ap.add_argument("--prefix", default=OUT_PREFIX)
    a = ap.parse_args()
    out = build(a.tau, a.prefix)
    pd.to_pickle(out, out_path(a.tau))
    sp = out["spec"]
    print(f"saved {out_path(a.tau)} | features {len(out['A'])}")
    print(sp.groupby("layer").size().to_string())


if __name__ == "__main__":
    main()
