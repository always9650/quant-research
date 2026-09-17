"""TW Layer-1 feature map: cross-sectional Spearman IC / IR / MI x horizon x regime
(tw_stock_microstructure design §5.1, frozen 2026-09-17).

Port of ic_analyzer / regime_split / info_loss (BTC single series, time-series
IC) to the TW daily panel (date x name).  Differences that are deliberate:

  * IC is the daily cross-sectional Spearman over the hygiene pool, averaged
    over days; IR = mean / std; t = IR * sqrt(N_days); BH-FDR over all cells.
  * "folds" = 4 contiguous equal blocks of DEV (sign stability only); the
    already-consumed 2025-01-02..2026-08-06 face is reported but not judged.
  * regime = market level (0050 on the 1min track) through
    modules.processors.core.regime_features.compute_regime_metadata, windows
    20 / 60 days, ATR percentile window 250, high-vol quantile 0.66.
  * every feature carries a decision time tau; a (feature, target) cell exists
    only when tau_feature <= tau_target.
  * inputs are raw panels (exec / pools / panels caches, DB tables) -- never a
    processed npy cache (force_raw convention).

Targets   intra_0915 (vwap_c10/vwap_c01-1), intra_1000 (vwap_c10/vwap_c03-1),
          over (vwap_c01(t+1)/vwap_c10(t)-1), h24 (vwap_c01(t+1)/vwap_c01(t)-1),
          h5 / h20 (adj_close daily track, same-track ratio)
Flags     no_power |IC|<0.005 ; regime_flipped (block signs disagree, both >0.005) ;
          strong_test |IC|>=0.02 & 4 blocks same sign & q<0.05 ; regime_unstable (quadrants)

    uv run --no-sync python -m tools.feature_diagnostics.tw_layer1
"""
from __future__ import annotations

import argparse
import math
import os
import time

import numpy as np
import pandas as pd
from sqlalchemy import text

from modules.processors.core.regime_features import QUADRANT_LABELS, compute_regime_metadata
from tools.feature_diagnostics._lib import benjamini_hochberg, mutual_information
from tools.tw_strong_move.common import load_panels
from tools.tw_tristate.common import (CP_PANELS, POOLS_PKL, industry_table, load_cp_panels,
                                      load_flag_panels, md)
from tools.tw_tristate.handbook_pool import rolling_prev
from tools.tw_xsec.common import get_engine, norm_symbol

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
OUT_DIR = os.path.join(PROJECT_ROOT, "autoresearch", "feature_diag", "tw_stock")
DATAS = os.path.join(PROJECT_ROOT, "Datas")
END = "2026-08-06"
DEV_START, DEV_END = "2019-01-29", "2024-12-31"
SPENT_START = "2025-01-02"
MIN_NAMES = 30
MIN_REGIME_DAYS = 60
IC_NOPOWER, IC_STRONG, FDR_ALPHA = 0.005, 0.02, 0.05
TAU_ORDER = {"t-1": 0, "09:15": 1, "09:30": 2, "10:00": 3, "13:00": 4, "13:30": 5}
TARGET_TAU = {"intra_0915": "09:15", "intra_1000": "10:00", "over": "13:00", "h24": "09:15",
              "h5": "13:30", "h20": "13:30"}
REGIME_WINDOWS = (20, 60)
# entry-window overlap: the target's entry price is a window VWAP; a feature computed from
# the same window (e.g. last print of c01 vs vwap_c01) is known at tau but its IC is partly
# the mechanical (last print - VWAP) term, not a tradable signal -> flagged, excluded from W4.
ENTRY_WINDOW = {"intra_0915": "c01", "h24": "c01", "intra_1000": "c03", "over": "c10"}
FEATURE_WINDOW = {"pos_c01": "c01", "rs_c01": "c01", "v_c01_ratio": "c01", "gap_0915": "c01",
                  "ret_0915_1000": "c03", "cumv_c03_ratio": "c03"}


# ── loading ──────────────────────────────────────────────────────────────
def load_all():
    P = pd.read_pickle(POOLS_PKL)
    idx, cols = P["idx"], P["cols"]
    idx = idx[idx <= END]
    cp = load_cp_panels()
    cp = {k: v.reindex(index=idx, columns=cols) for k, v in cp.items()}
    pools = {k: v.reindex(index=idx, columns=cols) for k, v in P.items() if isinstance(v, pd.DataFrame)}
    p, _ = load_panels()
    adj = p.adj_close.reindex(index=idx, columns=cols)
    return idx, cols, cp, pools, adj


def db_panels(idx, cols, engine) -> dict[str, pd.DataFrame]:
    """Post-publication tables -> (date x sym) panels, all as-of publication date t
    (callers shift by one day)."""
    q = lambda sql, **kw: pd.read_sql(text(sql), engine, params=kw or None)  # noqa: E731
    mg = q("SELECT date, symbol, fin_balance, fin_limit, short_balance, sbl_sell FROM margin.daily "
           "WHERE date >= :s", s="2018-11-01")
    mg["sym"], mg["date"] = mg["symbol"].map(norm_symbol), pd.to_datetime(mg["date"])
    pv = lambda df, c: (df.pivot_table(index="date", columns="sym", values=c, aggfunc="first")  # noqa: E731
                        .reindex(index=idx, columns=cols))
    out = {c: pv(mg, c) for c in ("fin_balance", "fin_limit", "short_balance", "sbl_sell")}
    # cnyes news count per (name, day) with Taipei 09:00 cutoff: news published in
    # (09:00 of previous calendar day, 09:00 of day t] counts for day t.
    nw = q("SELECT ns.code, n.publish_at FROM theme.news_symbol ns JOIN theme.news n ON n.news_id = ns.news_id")
    ts = pd.to_datetime(nw["publish_at"], utc=True).dt.tz_convert("Asia/Taipei")
    eff = (ts - pd.Timedelta(hours=9)).dt.tz_localize(None).dt.normalize() + pd.Timedelta(days=1)
    nw = nw.assign(day=eff.values)
    cnt = nw.groupby(["day", "code"]).size().unstack()
    # map calendar day -> next trading day in idx
    pos = idx.searchsorted(cnt.index.values)
    keep = pos < len(idx)
    cnt = cnt[keep]
    cnt.index = idx[pos[keep]]
    out["news_0900"] = cnt.groupby(level=0).sum().reindex(index=idx, columns=cols).fillna(0.0)
    # monthly revenue yoy, usable from the 11th of the following month (D004)
    rv = q("SELECT year_month, symbol, yoy_pct FROM theme.monthly_revenue")
    rv["sym"] = rv["symbol"].map(norm_symbol)
    ym = pd.to_datetime(rv["year_month"] + "01", format="%Y%m%d")
    rv["avail"] = (ym + pd.offsets.MonthBegin(1)) + pd.Timedelta(days=10)
    rv = rv.sort_values("avail")
    piv = rv.pivot_table(index="avail", columns="sym", values="yoy_pct", aggfunc="last")
    out["rev_yoy"] = piv.reindex(index=idx.union(piv.index)).sort_index().ffill().reindex(index=idx, columns=cols)
    # stock futures: near-month OI (sum over single-month contracts) per underlying
    fu = q("SELECT d.date, c.underlying AS sym, sum(d.oi) AS oi, sum(d.volume) AS fv FROM futures.daily d "
           "JOIN futures.stock_contracts c ON c.code = d.code WHERE d.session = 'regular' "
           "AND d.contract_month NOT LIKE '%%/%%' GROUP BY d.date, c.underlying")
    fu["date"] = pd.to_datetime(fu["date"])
    out["fut_oi"] = pv(fu, "oi")
    out["fut_v"] = pv(fu, "fv")
    return out


# ── features (tau-tagged) ────────────────────────────────────────────────
def build_features(idx, cols, cp, pools, adj, db, us) -> dict[str, tuple[str, pd.DataFrame]]:
    px = cp["px_last"]
    prev = px.shift(1)
    v = cp["v_day"]
    rng = (cp["hi"] - cp["lo"]) / prev
    L = cp["vwap_c10"] / cp["vwap_c01"] - 1.0
    ret1 = px / prev - 1.0
    v20 = v.rolling(20, min_periods=10).median().shift(1)
    liq = (cp["amt_day"]).rolling(20, min_periods=10).median().shift(1)
    F = {}
    # t-1 : known before the open
    F["ret1_t1"] = ("t-1", ret1.shift(1))
    F["ret5_t1"] = ("t-1", adj.shift(1) / adj.shift(6) - 1.0)
    F["ret20_t1"] = ("t-1", adj.shift(1) / adj.shift(21) - 1.0)
    F["ret60_t1"] = ("t-1", adj.shift(1) / adj.shift(61) - 1.0)
    F["intra_t1"] = ("t-1", L.shift(1))
    F["over_t1"] = ("t-1", (cp["vwap_c01"] / cp["vwap_c10"].shift(1) - 1.0).shift(1))
    F["rs_t1"] = ("t-1", rng.shift(1))
    F["amp30"] = ("t-1", rolling_prev(rng, 30, "mean", minp=20))
    F["vol20_t1"] = ("t-1", ret1.rolling(20, min_periods=10).std().shift(1))
    F["vratio_t1"] = ("t-1", v.shift(1) / v20)
    F["liq20_rank"] = ("t-1", liq.rank(axis=1, pct=True))
    F["price_t1"] = ("t-1", prev)
    F["hi20_prox_t1"] = ("t-1", prev / cp["hi"].rolling(20, min_periods=10).max().shift(1))
    F["dt_share_t1"] = ("t-1", pools["dt_share_t1"])
    F["attention13_t1"] = ("t-1", pools["attention13_t1"].astype(float))
    fl = db["flags"]
    F["attention_t1"] = ("t-1", fl["attention"].shift(1).fillna(False).astype(float))
    F["in_list_t"] = ("t-1", fl["in_list"].astype(float))
    F["disposal_t"] = ("t-1", fl["disposal"].astype(float))
    F["fin_util_t1"] = ("t-1", (db["fin_balance"] / db["fin_limit"].replace(0, np.nan)).shift(1))
    F["dfin5_t1"] = ("t-1", (db["fin_balance"].shift(1) - db["fin_balance"].shift(6)) / (v20 * 1000.0))
    F["short_ratio_t1"] = ("t-1", db["short_balance"].shift(1) / (v20 * 1000.0))
    F["sbl_ratio_t1"] = ("t-1", (db["sbl_sell"] / (v * 1000.0)).shift(1))
    F["locked_up_t1"] = ("t-1", pools["locked_1300_up"].shift(1).fillna(False).astype(float))
    F["us_prevnight"] = ("t-1", us)
    F["news_0900"] = ("t-1", db["news_0900"])
    F["rev_yoy"] = ("t-1", db["rev_yoy"])
    F["has_fut"] = ("t-1", db["fut_oi"].shift(1).notna().astype(float))
    F["fut_doi5_t1"] = ("t-1", (db["fut_oi"].shift(1) / db["fut_oi"].shift(6) - 1.0))
    F["fut_v_ratio_t1"] = ("t-1", db["fut_v"].shift(1) / db["fut_v"].rolling(20, min_periods=10).median().shift(1))
    ind = industry_table()["ind"].reindex(cols).fillna("--")
    r5 = F["ret5_t1"][1]
    F["ind_ret5_t1"] = ("t-1", r5.T.groupby(ind).transform("mean").T)
    # 09:15
    F["gap_0915"] = ("09:15", cp["vwap_c01"] / prev - 1.0)
    F["rs_c01"] = ("09:15", cp["rs_c01"])
    F["v_c01_ratio"] = ("09:15", cp["v_c01"] / rolling_prev(cp["v_c01"], 20, "median", minp=10))
    F["pos_c01"] = ("09:15", (cp["px_c01"] - cp["lo_c01"]) / (cp["hi_c01"] - cp["lo_c01"]).replace(0, np.nan))
    # 09:30
    F["gain0930"] = ("09:30", pools["gain0930"])
    F["hsA_0930"] = ("09:30", pools["hsA_0930"].astype(float))
    F["hsB_0930"] = ("09:30", pools["hsB_0930"].astype(float))
    F["cumv_c02_ratio"] = ("09:30", cp["cumv_c02"] / rolling_prev(cp["cumv_c02"], 20, "median", minp=10))
    F["locked_am_up"] = ("09:30", pools["locked_am_up"].astype(float))
    # 10:00
    F["ret_0915_1000"] = ("10:00", cp["vwap_c03"] / cp["vwap_c01"] - 1.0)
    F["cumv_c03_ratio"] = ("10:00", cp["cumv_c03"] / rolling_prev(cp["cumv_c03"], 20, "median", minp=10))
    # 13:00
    F["gain1300"] = ("13:00", pools["gain1300"])
    F["S_1300"] = ("13:00", pools["S"].astype(float))
    F["p1300_vs_svwap"] = ("13:00", cp["p1300"] / cp["svwap1300"] - 1.0)
    F["p1300_vs_hi"] = ("13:00", cp["p1300"] / cp["hi1300"])
    F["intra_sofar_1300"] = ("13:00", cp["vwap_c09"] / cp["vwap_c01"] - 1.0)
    F["cumv_c09_ratio"] = ("13:00", cp["cumv_c09"] / rolling_prev(cp["cumv_c09"], 20, "median", minp=10))
    F["hsA_1300"] = ("13:00", pools["hsA_1300"].astype(float))
    F["hsB_1300"] = ("13:00", pools["hsB_1300"].astype(float))
    F["locked_1300_up"] = ("13:00", pools["locked_1300_up"].astype(float))
    # 13:30
    F["intra_t"] = ("13:30", L)
    F["close_pos_t"] = ("13:30", (px - cp["lo"]) / (cp["hi"] - cp["lo"]).replace(0, np.nan))
    F["vratio_t"] = ("13:30", v / v20)
    F["ret1_t"] = ("13:30", ret1)
    return {k: (tau, x.reindex(index=idx, columns=cols).astype(float)) for k, (tau, x) in F.items()}


def build_targets(cp, adj) -> dict[str, pd.DataFrame]:
    return {
        "intra_0915": cp["vwap_c10"] / cp["vwap_c01"] - 1.0,
        "intra_1000": cp["vwap_c10"] / cp["vwap_c03"] - 1.0,
        "over": cp["vwap_c01"].shift(-1) / cp["vwap_c10"] - 1.0,
        "h24": cp["vwap_c01"].shift(-1) / cp["vwap_c01"] - 1.0,
        "h5": adj.shift(-5) / adj - 1.0,
        "h20": adj.shift(-20) / adj - 1.0,
    }


# ── cross-sectional IC ───────────────────────────────────────────────────
def daily_ic(x: pd.DataFrame, y: pd.DataFrame, mask: pd.DataFrame) -> pd.Series:
    """Per-day Spearman across names in mask (NaN when < MIN_NAMES)."""
    ok = mask & x.notna() & y.notna()
    xr = x.where(ok).rank(axis=1)
    yr = y.where(ok).rank(axis=1)
    n = ok.sum(axis=1)
    xm = xr.sub(xr.mean(axis=1), axis=0)
    ym = yr.sub(yr.mean(axis=1), axis=0)
    num = (xm * ym).sum(axis=1)
    den = np.sqrt((xm ** 2).sum(axis=1) * (ym ** 2).sum(axis=1))
    ic = num / den.replace(0, np.nan)
    return ic.where(n >= MIN_NAMES)


def block_index(idx: pd.DatetimeIndex) -> pd.Series:
    """0..3 for the four DEV blocks, 4 for the spent face, -1 otherwise."""
    dev = idx[(idx >= DEV_START) & (idx <= DEV_END)]
    b = pd.Series(-1, index=idx)
    edges = np.linspace(0, len(dev), 5).astype(int)
    for k in range(4):
        b.loc[dev[edges[k]:edges[k + 1]]] = k
    b.loc[idx[(idx >= SPENT_START) & (idx <= END)]] = 4
    return b


def summarize(ic: pd.Series, blocks: pd.Series) -> dict:
    d = ic[blocks.isin([0, 1, 2, 3])].dropna()
    out = {"ic": float(d.mean()) if len(d) else np.nan, "n_days": int(len(d))}
    sd = float(d.std()) if len(d) > 2 else np.nan
    out["ir"] = out["ic"] / sd if sd and sd > 1e-12 else np.nan
    out["t"] = out["ir"] * math.sqrt(len(d)) if np.isfinite(out["ir"]) else np.nan
    out["p"] = 2 * (1 - 0.5 * (1 + math.erf(abs(out["t"]) / math.sqrt(2)))) if np.isfinite(out["t"]) else np.nan
    for k in range(4):
        s = ic[blocks == k].dropna()
        out[f"b{k + 1}"] = float(s.mean()) if len(s) >= 20 else np.nan
    s = ic[blocks == 4].dropna()
    out["spent"] = float(s.mean()) if len(s) >= 20 else np.nan
    out["spent_days"] = int(len(s))
    return out


def market_regime(cp, idx) -> dict[int, pd.Series]:
    m = pd.DataFrame({"Close": cp["px_last"]["0050"], "High": cp["hi"]["0050"], "Low": cp["lo"]["0050"]},
                     index=idx).ffill()
    meta = compute_regime_metadata(m, window_sizes=list(REGIME_WINDOWS), atr_pct_window=250,
                                   atr_high_quantile=0.66)
    return {w: meta[f"Regime_Quadrant_{w}"].astype(int) for w in REGIME_WINDOWS}


# ── main ─────────────────────────────────────────────────────────────────
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=os.path.join(OUT_DIR, "feature_diag_report.md"))
    a = ap.parse_args()
    t0 = time.time()
    idx, cols, cp, pools, adj = load_all()
    engine = get_engine()
    db = db_panels(idx, cols, engine)
    db["flags"] = load_flag_panels(idx, cols, engine)
    us = pd.read_pickle(os.path.join(DATAS, "tw_us_prevnight.pkl"))["prevnight"].reindex(index=idx, columns=cols)
    F = build_features(idx, cols, cp, pools, adj, db, us)
    T = build_targets(cp, adj)
    hyg = pools["hygiene"].fillna(False).astype(bool)
    blocks = block_index(idx)
    reg = market_regime(cp, idx)
    print(f"loaded {time.time()-t0:.0f}s | features {len(F)} | days {len(idx)} | hygiene/day {hyg.sum(axis=1)[hyg.any(axis=1)].mean():.0f}", flush=True)

    # target sanity (pool means, bps) -- must line up with M000
    dev_mask = blocks.isin([0, 1, 2, 3])
    sanity = {k: float(T[k].where(hyg)[dev_mask].stack().mean() * 1e4) for k in T}
    print("target pool means (bps, DEV):", {k: round(v, 1) for k, v in sanity.items()}, flush=True)

    rows, reg_rows, daily = [], [], {}
    for fname, (tau, x) in F.items():
        for tname, y in T.items():
            if TAU_ORDER[tau] > TAU_ORDER[TARGET_TAU[tname]]:
                continue
            ic = daily_ic(x, y, hyg)
            daily[(fname, tname)] = ic
            s = summarize(ic, blocks)
            # MI on within-day rank pct, DEV cells
            xr = x.where(hyg).rank(axis=1, pct=True)[dev_mask].to_numpy().ravel()
            yr = y.where(hyg).rank(axis=1, pct=True)[dev_mask].to_numpy().ravel()
            s["mi"] = mutual_information(xr, yr, bins=20)
            for w, qd in reg.items():
                for qi, ql in QUADRANT_LABELS.items():
                    sel = ic[dev_mask & (qd == qi)].dropna()
                    if len(sel) >= MIN_REGIME_DAYS:
                        reg_rows.append({"feature": fname, "target": tname, "window": w, "quadrant": ql,
                                         "n_days": len(sel), "ic": float(sel.mean())})
            rows.append({"feature": fname, "tau": tau, "target": tname, **s})
    df = pd.DataFrame(rows)
    df["q"] = benjamini_hochberg(df["p"])
    bl = df[["b1", "b2", "b3", "b4"]]
    same_sign = (np.sign(bl).nunique(axis=1) == 1) & bl.notna().all(axis=1)
    flipped = bl.apply(lambda r: (r > IC_NOPOWER).any() and (r < -IC_NOPOWER).any(), axis=1)
    df["flag"] = np.where(df["ic"].abs() < IC_NOPOWER, "no_power",
                          np.where((df["ic"].abs() >= IC_STRONG) & same_sign & (df["q"] < FDR_ALPHA), "strong_test",
                                   np.where(flipped, "regime_flipped", "ok")))
    rg = pd.DataFrame(reg_rows)
    unstable = set()
    for (f, t), g in rg.groupby(["feature", "target"]):
        if (g["ic"] > IC_NOPOWER).any() and (g["ic"] < -IC_NOPOWER).any():
            unstable.add((f, t))
    df["regime_unstable"] = [((f, t) in unstable) for f, t in zip(df["feature"], df["target"])]
    df["entry_overlap"] = [FEATURE_WINDOW.get(f) is not None and FEATURE_WINDOW.get(f) == ENTRY_WINDOW.get(t)
                           for f, t in zip(df["feature"], df["target"])]
    df.loc[df["entry_overlap"] & (df["flag"] == "strong_test"), "flag"] = "strong_test_overlap"
    print(f"cells {len(df)} | strong_test {(df.flag == 'strong_test').sum()} | no_power {(df.flag == 'no_power').sum()} | {time.time()-t0:.0f}s", flush=True)

    os.makedirs(OUT_DIR, exist_ok=True)
    df.to_csv(os.path.join(OUT_DIR, "ic_map.tsv"), sep="\t", index=False, float_format="%.5f")
    rg.to_csv(os.path.join(OUT_DIR, "regime_ic.tsv"), sep="\t", index=False, float_format="%.5f")
    st = df[df.flag == "strong_test"].sort_values(["target", "ic"], key=lambda s: s if s.name == "target" else -s.abs())
    st.to_csv(os.path.join(OUT_DIR, "strong_test.tsv"), sep="\t", index=False, float_format="%.5f")
    pd.DataFrame({f"{f}|{t}": s for (f, t), s in daily.items()}).to_pickle(os.path.join(OUT_DIR, "daily_ic.pkl"))

    # ── report ──
    fmt = df.copy()
    for c in ("ic", "ir", "b1", "b2", "b3", "b4", "spent", "mi"):
        fmt[c] = fmt[c].round(4)
    fmt["q"] = fmt["q"].map(lambda v: f"{v:.2g}" if np.isfinite(v) else "")
    lines = [f"# TW Layer-1 feature map (auto-generated {pd.Timestamp.now():%Y-%m-%d %H:%M})", "",
             f"Universe {len(cols)} names × {len(idx)} days (cut {END}); IC = daily cross-sectional Spearman on the hygiene pool "
             f"(≥ {MIN_NAMES} names/day), mean over DEV {DEV_START}..{DEV_END} split into 4 contiguous blocks b1..b4; "
             f"`spent` = {SPENT_START}..{END} (already consumed, not judged). IR = mean/std of daily IC; q = BH-FDR over all "
             f"{len(df)} cells. MI = histogram MI (20 bins) of within-day rank-pct, DEV cells. "
             f"Flags: no_power |IC| < {IC_NOPOWER}; strong_test |IC| ≥ {IC_STRONG} ∧ b1..b4 same sign ∧ q < {FDR_ALPHA}; "
             "regime_flipped = blocks disagree with both sides > 0.005; regime_unstable = 0050 MA×ATR quadrant ICs disagree; "
             "strong_test_overlap = passes the strong_test bar but the feature is computed on the target's entry-VWAP window "
             "(mechanical last-print-vs-VWAP term, not tradable) -> excluded from the W4 list. "
             "**No return claim; candidates only.** A cell exists only when tau_feature ≤ tau_target.", "",
             "## 0. Target sanity (hygiene pool mean, bps, DEV)", "",
             md(pd.DataFrame([{"target": k, "tau": TARGET_TAU[k], "pool_mean_bps": round(v, 1)} for k, v in sanity.items()])), "",
             "## 1. Flag summary per target", "",
             md(df.groupby("target")["flag"].value_counts().unstack().fillna(0).astype(int).reset_index()), "",
             "## 2. strong_test cells (W4 input)", "",
             md(fmt.loc[st.index, ["feature", "tau", "target", "ic", "ir", "b1", "b2", "b3", "b4", "spent", "q", "mi", "regime_unstable"]]) if len(st) else "_none_", "",
             "### 2b. strong_test_overlap (entry-window artefact, not in W4 list)", "",
             md(fmt[fmt.flag == "strong_test_overlap"][["feature", "tau", "target", "ic", "b1", "b2", "b3", "b4", "spent"]]) if (fmt.flag == "strong_test_overlap").any() else "_none_", ""]
    for tname in T:
        sub = fmt[fmt.target == tname].copy()
        sub["abs"] = sub["ic"].abs()
        sub = sub.sort_values("abs", ascending=False).head(15)
        lines += [f"## 3.{list(T).index(tname) + 1} {tname} (tau {TARGET_TAU[tname]}) — top 15 by |IC|", "",
                  md(sub[["feature", "tau", "ic", "ir", "b1", "b2", "b3", "b4", "spent", "q", "mi", "flag", "regime_unstable"]]), ""]
    # regime table for strong_test cells
    if len(st):
        rs = rg.merge(st[["feature", "target"]], on=["feature", "target"])
        piv = rs.pivot_table(index=["feature", "target", "window"], columns="quadrant", values="ic").round(4).reset_index()
        lines += ["## 4. Regime (0050 MA×ATR quadrants) IC of strong_test cells", "", md(piv), ""]
    nd = {w: qd[dev_mask].value_counts().rename(index=QUADRANT_LABELS).to_dict() for w, qd in reg.items()}
    lines += ["Regime day counts (DEV): " + "; ".join(f"w={w}: {v}" for w, v in nd.items()), ""]
    lines += ["## 5. Feature registry (decision time)", "",
              md(pd.DataFrame([{"feature": k, "tau": v[0]} for k, v in F.items()])), ""]
    with open(a.out, "w") as f:
        f.write("\n".join(lines))
    print(f"wrote {a.out} ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
