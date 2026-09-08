"""well_gen12 — shared layer for the new-observation-modality gate (spec: autoresearch/well_gen12/design.md, frozen 88abcf8).

Dev-only (W1 segments with ts + 24h <= 2024-12-11). Zero RL, zero frozen read.
  * segments / folds / K1 / readout : wg8_common (load_segments, seg_folds, sigma_ratio, daily_feats, readout) — not copied
  * cs24 label                      : wg10_common.add_labels (same-ts U9 cross-sectional excess sign)
  * vs5 label                       : wg7 daily vs5 (P["vs5"][D, asset]) mapped to the segment's daily row, fold-train terciles
  * decision time                   : dec_time = ts + 4h (segment bar close); every modality value must be *published* <= dec_time
  * PIT rules (per modality)
      C1 DVOL   : hourly bar (open ts) complete at ts + 1h  → last bar with ts + 1h <= dec_time
      C2 COT    : as_of Tuesday, released Friday 20:30 UTC  → last report with as_of + 3d 20:30 <= dec_time, ffill
      C3 stable : daily D (00:00 UTC snapshot)              → last D with D + 1d <= dec_time (shift 1 day)
      C4 chain  : daily D (aggregate final after day end)    → D + 1d + 4h <= dec_time (one 4h bar of processing slack) ; mempool 15-min → last ts <= dec_time
      C5 depth  : 4h bar ending at bar_end (snapshots <= bar_end) → last bar_end <= dec_time (own symbol; BTC fallback recorded)
  * features are pre-registered (design table); features the source cannot provide are omitted and listed in OMITTED.
  * isomorphic null: modality feature rows circularly shifted within symbol by 30–90 segments (≈ 30–90 days).
Flag-gated, standalone; nothing in the training pipeline imports this file.
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np, pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from wg8_common import (ROOT, NC, CRYPTO, PRICE_FEATS, DEV_END, SEG_DEV_END, load_daily, load_segments, seg_folds, sigma_ratio,   # noqa: F401
                        map_daily_rows, daily_feats, fit_readout, basket, stats_block, shuffle_null, wg2_keep, readout, wf_folds,
                        tercile, hgb, mi_lb, entropy, MAKER, TAKER, sharpe, L168, fomc_window_mask)
from wg10_common import add_labels
from wg9_common import load_ohlc

OUTD = ROOT / "autoresearch" / "well_gen12"; DATA = ROOT / "Datas" / "external" / "wg12"
MODALITIES = ["C1", "C2", "C3", "C4", "C5"]
FEATS = {
    "C1": ["dvol_z250", "dvol_chg_24h", "dvol_chg_168h", "ivrv", "dvol_eth_btc"],
    "C2": ["lev_net", "am_net", "dealer_net", "lev_net_chg_4w", "oi_chg_4w", "crowd_z"],
    "C3": ["supply_chg_7d", "supply_chg_30d", "supply_z_90d", "usdt_share_chg_30d", "supply_accel"],
    "C4": ["addr_z_90d", "txvol_usd_z_90d", "hashrate_chg_30d", "fees_z_90d", "mempool_z_30d", "nvt_proxy"],
    "C5": ["depth_imb_5", "depth_total_z"],
}
OMITTED = {"C1": ["dvol_term (API has no tenor data)"],
           "C5": ["liq_notional_24h/σ, liq_long_share_24h, liq_burst_z (liquidationSnapshot not on Vision)", "spread_z (bookDepth is %-bucket cumulative notional, no top-of-book)"]}
LABELS = ["y_net", "cs24", "vs5"]
K1_NAMES = ["sigma_ratio", "mom_strength", "trend_r6", "breadth", "flip_age"] + list(PRICE_FEATS) + ["vol_size"]

# ─────────────────────────── base table ───────────────────────────
def load_base():
    """→ (P, seg, folds, di, ai): daily panel, segment table with cs24 / dec_time / vs5_raw, wg8 folds, daily-row mapping."""
    P = load_daily(); seg = add_labels(load_segments()); folds = seg_folds(P, seg)
    di, ai = map_daily_rows(seg, P["days"]); v = np.full(len(seg), np.nan); m = di >= 0; v[m] = P["vs5"][di[m], ai[m]]
    seg["vs5_raw"] = v; seg["dec_time"] = seg.ts + pd.Timedelta(hours=4)
    return P, seg, folds, di, ai

def k1_matrix(P, seg, di, ai, tr, idx):
    """wg8 K1 = sigma_ratio (fold-train σ*) + 4 segment feats + 14 daily own feats + vol_size, rows `idx`."""
    base = seg[["mom_strength", "trend_r6", "breadth", "flip_age"]].to_numpy(np.float32)
    Xd = daily_feats(P, di, ai); vs = seg.vol_size.to_numpy()[:, None].astype(np.float32)
    return np.column_stack([sigma_ratio(seg, tr, idx), base[idx], Xd[idx], vs[idx]]).astype(np.float32)

def labels_for_fold(seg, tr, va):
    out = {"y_net": (seg.y_net.to_numpy()[tr], seg.y_net.to_numpy()[va]), "cs24": (seg.cs24.to_numpy()[tr], seg.cs24.to_numpy()[va])}
    v = seg.vs5_raw.to_numpy(); out["vs5"] = (tercile(v[tr], v[tr]), tercile(v[tr], v[va]))
    return out

def classes_of(label): return (0, 1, 2) if label == "vs5" else (0, 1)

# ─────────────────────────── alignment helpers ───────────────────────────
def _asof_idx(avail, dec):
    """index of the last element of sorted `avail` (publication times) <= each `dec`; −1 if none."""
    return np.searchsorted(avail, dec, side="right") - 1

def _rz(x, w, minp=None):
    s = pd.Series(x); return ((s - s.rolling(w, min_periods=minp or w // 2).mean()) / s.rolling(w, min_periods=minp or w // 2).std()).to_numpy()

def _rv24(sym):
    """RV of the last 24 4h log returns ending at bar i (bar close known at ts_i + 4h) → Series indexed by bar open ts."""
    c = np.log(load_ohlc(sym).C); return c.diff().rolling(24, min_periods=24).std()

# ─────────────────────────── C1 Deribit DVOL ───────────────────────────
def build_c1(seg):
    d = pd.read_parquet(DATA / "c1_dvol_1h.parquet"); out = np.full((len(seg), len(FEATS["C1"])), np.nan); stale = np.full(len(seg), np.nan)
    ser = {}
    for cur, g in d.groupby("cur"):
        g = g.sort_values("ts").reset_index(drop=True); lv = np.log(g.close.to_numpy())
        f = pd.DataFrame({"ts": g.ts, "pub": g.ts + pd.Timedelta(hours=1), "dvol": g.close.to_numpy(),
                          "z250": _rz(lv, 24 * 250, 24 * 30), "chg24": lv - np.roll(lv, 24), "chg168": lv - np.roll(lv, 168)})
        f.loc[:23, "chg24"] = np.nan; f.loc[:167, "chg168"] = np.nan; ser[cur] = f
    both = ser["BTC"].merge(ser["ETH"][["ts", "dvol"]].rename(columns={"dvol": "dvol_eth"}), on="ts", how="left")
    both["eth_btc"] = np.log(both.dvol_eth / both.dvol)
    dec = seg.dec_time.to_numpy()
    for sym, g in seg.groupby("sym"):
        cur = "ETH" if sym == "ETHUSDT" else "BTC"; f = ser[cur]; pub = f.pub.to_numpy(); j = _asof_idx(pub, dec[g.index]); ok = j >= 0
        rv = _rv24(sym); rv_a = rv.reindex(pd.DatetimeIndex(g.ts)).to_numpy()          # bar open ts = segment ts (close known at dec_time)
        rows = g.index[ok]; jj = j[ok]
        out[rows, 0] = f.z250.to_numpy()[jj]; out[rows, 1] = f.chg24.to_numpy()[jj]; out[rows, 2] = f.chg168.to_numpy()[jj]
        daily_iv = f.dvol.to_numpy()[jj] / 100.0 / np.sqrt(365.0); daily_rv = rv_a[ok] * np.sqrt(6.0)
        with np.errstate(divide="ignore", invalid="ignore"): out[rows, 3] = np.log(daily_iv / daily_rv)
        jb = _asof_idx(both.pub.to_numpy(), dec[g.index]); okb = jb >= 0; out[g.index[okb], 4] = both.eth_btc.to_numpy()[jb[okb]]
        stale[rows] = (dec[rows] - pub[jj]) / np.timedelta64(1, "h")
    return out, stale

# ─────────────────────────── C2 CFTC COT ───────────────────────────
MICRO_RATIO = 1.0 / 50.0                                   # micro = 0.1 BTC, standard = 5 BTC

def cot_weekly():
    d = pd.read_parquet(DATA / "c2_cot_tff.parquet"); d["w"] = np.where(d.market.str.startswith("MICRO"), MICRO_RATIO, 1.0)
    cols = [c for c in d.columns if c.endswith("_All")]
    for c in cols: d[c] = d[c] * d.w
    w = d.groupby("as_of")[cols].sum().sort_index()
    oi = w.Open_Interest_All.replace(0, np.nan)
    f = pd.DataFrame(index=w.index)
    f["lev_net"] = (w.Lev_Money_Positions_Long_All - w.Lev_Money_Positions_Short_All) / oi
    f["am_net"] = (w.Asset_Mgr_Positions_Long_All - w.Asset_Mgr_Positions_Short_All) / oi
    f["dealer_net"] = (w.Dealer_Positions_Long_All - w.Dealer_Positions_Short_All) / oi
    f["lev_net_chg_4w"] = f.lev_net - f.lev_net.shift(4); f["oi_chg_4w"] = np.log(oi / oi.shift(4))
    f["crowd_z"] = (f.lev_net - f.lev_net.rolling(52, min_periods=26).mean()) / f.lev_net.rolling(52, min_periods=26).std()
    f["release"] = f.index + pd.Timedelta(days=3, hours=20, minutes=30)          # Tuesday as_of → Friday 20:30 UTC (15:30 ET)
    return f.reset_index()

def build_c2(seg):
    f = cot_weekly(); pub = f.release.to_numpy(); dec = seg.dec_time.to_numpy(); j = _asof_idx(pub, dec); ok = j >= 0
    out = np.full((len(seg), len(FEATS["C2"])), np.nan); stale = np.full(len(seg), np.nan)
    out[ok] = f[FEATS["C2"]].to_numpy()[j[ok]]; stale[ok] = (dec[ok] - pub[j[ok]]) / np.timedelta64(1, "h")
    build_c2.asof_lag_h = (dec[ok] - f.as_of.to_numpy()[j[ok]]) / np.timedelta64(1, "h")      # audit: lag since position date
    return out, stale

# ─────────────────────────── C3 stablecoins ───────────────────────────
def build_c3(seg):
    d = pd.read_parquet(DATA / "c3_stablecoins.parquet").sort_values("date").reset_index(drop=True); lt = np.log(d.total_usd.to_numpy())
    f = pd.DataFrame({"pub": d.date + pd.Timedelta(days=1)})
    f["supply_chg_7d"] = lt - np.roll(lt, 7); f["supply_chg_30d"] = lt - np.roll(lt, 30); f.loc[:6, "supply_chg_7d"] = np.nan; f.loc[:29, "supply_chg_30d"] = np.nan
    f["supply_z_90d"] = _rz(lt, 90, 45); share = (d.usdt / d.total_usd).to_numpy(); f["usdt_share_chg_30d"] = share - np.roll(share, 30); f.loc[:29, "usdt_share_chg_30d"] = np.nan
    f["supply_accel"] = f.supply_chg_7d - f.supply_chg_30d
    pub = f.pub.to_numpy(); dec = seg.dec_time.to_numpy(); j = _asof_idx(pub, dec); ok = j >= 0
    out = np.full((len(seg), len(FEATS["C3"])), np.nan); stale = np.full(len(seg), np.nan)
    out[ok] = f[FEATS["C3"]].to_numpy()[j[ok]]; stale[ok] = (dec[ok] - pub[j[ok]]) / np.timedelta64(1, "h")
    return out, stale

# ─────────────────────────── C4 on-chain ───────────────────────────
def build_c4(seg):
    d = pd.read_parquet(DATA / "c4_chain_daily.parquet").sort_values("date").reset_index(drop=True)
    d = d[d.date >= "2015-01-01"].reset_index(drop=True)
    btc = load_ohlc("BTCUSDT").C; px = btc.reindex(pd.DatetimeIndex(d.date) + pd.Timedelta(hours=20)).to_numpy()   # last 4h bar open of day D (close at D+1 00:00)
    f = pd.DataFrame({"pub": d.date + pd.Timedelta(days=1, hours=4)})
    f["addr_z_90d"] = _rz(np.log(d.addr.to_numpy()), 90, 45); f["txvol_usd_z_90d"] = _rz(np.log(d.txvol_usd.to_numpy()), 90, 45)
    lh = np.log(d.hashrate.to_numpy()); f["hashrate_chg_30d"] = lh - np.roll(lh, 30); f.loc[:29, "hashrate_chg_30d"] = np.nan
    f["fees_z_90d"] = _rz(np.log(d.fees_usd.to_numpy()), 90, 45)
    with np.errstate(divide="ignore", invalid="ignore"): f["nvt_proxy"] = np.log(px * d.supply.to_numpy() / d.txvol_usd.to_numpy())
    pub = f.pub.to_numpy(); dec = seg.dec_time.to_numpy(); j = _asof_idx(pub, dec); ok = j >= 0
    out = np.full((len(seg), len(FEATS["C4"])), np.nan); stale = np.full(len(seg), np.nan)
    daily_cols = ["addr_z_90d", "txvol_usd_z_90d", "hashrate_chg_30d", "fees_z_90d", "nvt_proxy"]
    for c in daily_cols: out[ok, FEATS["C4"].index(c)] = f[c].to_numpy()[j[ok]]
    stale[ok] = (dec[ok] - pub[j[ok]]) / np.timedelta64(1, "h")
    m = pd.read_parquet(DATA / "c4_mempool_15m.parquet").sort_values("ts").reset_index(drop=True); lm = np.log(m.mempool_bytes.to_numpy().clip(1.0))
    mz = _rz(lm, 96 * 30, 96 * 7); jm = _asof_idx(m.ts.to_numpy(), dec); okm = jm >= 0
    out[okm, FEATS["C4"].index("mempool_z_30d")] = mz[jm[okm]]
    return out, stale

# ─────────────────────────── C5 bookDepth ───────────────────────────
def build_c5(seg):
    p = DATA / "c5_bookdepth_4h.parquet"; out = np.full((len(seg), len(FEATS["C5"])), np.nan); stale = np.full(len(seg), np.nan); fallback = np.zeros(len(seg), bool)
    if not p.exists(): return out, stale, fallback
    d = pd.read_parquet(p); dec = seg.dec_time.to_numpy(); have = set(d.sym.unique())
    for sym, g in seg.groupby("sym"):
        src = sym if sym in have else "BTCUSDT"; fallback[g.index] = src != sym
        b = d[d.sym == src].sort_values("bar_end")
        if b.duplicated("bar_end").any():                                                   # day-file boundary split → n_snap-weighted merge
            wcols = ["imb1_mean", "imb5_mean", "logtot5_mean", "logtot1_mean"]; b = b.copy()
            for c in wcols: b[c] = b[c] * b.n_snap
            b = b.groupby("bar_end").agg({**{c: "sum" for c in wcols}, "n_snap": "sum", "imb5_last": "last", "logtot5_last": "last"}).reset_index()
            for c in wcols: b[c] = b[c] / b.n_snap
        b = b.reset_index(drop=True); be = b.bar_end.to_numpy()
        tz = _rz(b.logtot5_mean.to_numpy(), 42, 21); j = _asof_idx(be, dec[g.index]); ok = j >= 0
        fresh = ok & (((dec[g.index] - be[np.maximum(j, 0)]) / np.timedelta64(1, "h")) <= 24)        # stale > 24h = gap → NaN
        rows = g.index[fresh]; jj = j[fresh]
        out[rows, 0] = b.imb5_mean.to_numpy()[jj]; out[rows, 1] = tz[jj]; stale[rows] = (dec[rows] - be[jj]) / np.timedelta64(1, "h")
    return out, stale, fallback

def build_all(seg):
    """→ dict modality → (X (n_seg, n_feat), staleness hours), plus C5 fallback flag."""
    X = {}; X["C1"] = build_c1(seg); X["C2"] = build_c2(seg); X["C3"] = build_c3(seg); X["C4"] = build_c4(seg)
    x5, s5, fb = build_c5(seg); X["C5"] = (x5, s5); return X, fb

# ─────────────────────────── isomorphic null ───────────────────────────
def shift_within_sym(X, seg, rng, lo=30, hi=90):
    """Circularly roll the modality rows of each symbol by k ∈ [lo, hi] segments (segments ≈ 24h → 30–90 days)."""
    Y = X.copy(); sym = seg.sym.to_numpy()
    for s in np.unique(sym):
        ix = np.where(sym == s)[0]; Y[ix] = np.roll(X[ix], int(rng.integers(lo, hi + 1)), axis=0)
    return Y
