"""well_gen10 — shared layer for the path-signature × relational-label well (spec: autoresearch/well_gen10/design.md, frozen bc1316a).

Dev-only (W1 segments with ts + 24h <= 2024-12-11). Zero RL, zero frozen read.
  * segments : wg8_common.load_segments (U9, 24h W1 segments; seg_fwd = C[i+6]/C[i] − 1 from Datas/universal/{SYM}_4hour.npy)
  * path     : trailing W bars of the SAME 4h close series ending at bar i (close known at the decision time ts + 4h);
               BTC channel aligned on the asset's timestamps (ffill, never ahead).
  * labels   : cs24  = 1[seg_fwd_i − mean_j seg_fwd_j > 0]  (members at the same ts, need ≥ 5)      [primary, relational]
               ll24  = 1[seg_fwd_i − seg_fwd_BTC > 0]       (alts only)                               [secondary]
               csrank24 = fold-train terciles of the cross-sectional rank pct of seg_fwd               [secondary, 3-class]
               dir24 = 1[seg_fwd_i > 0]                                                              [known-null reference]
  * encoding : log-signature (all coordinates, level 3) of the 4-channel path (t, logP_asset/σ, logP_BTC/σ_BTC, vol clock)
               over W=42 bars (84 dims) + level-2 log-signature over W=6 bars (20 dims) — pure numpy, Chen's identity.
  * arms     : S0 (summary stats, same windows) / SIG / SIG+S0.
Flag-gated, standalone; nothing in the training pipeline imports this file.
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np, pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from wg8_common import (ROOT, NC, CRYPTO, DEV_END, SEG_DEV_END, load_daily, load_segments, seg_folds, sigma_ratio,   # noqa: F401
                        fit_readout, basket, stats_block, shuffle_null, wg2_keep, readout, wf_folds, tercile, hgb,
                        mi_lb, entropy, MAKER, TAKER, sharpe, L168)
from wg9_common import load_ohlc

OUTD = ROOT / "autoresearch" / "well_gen10"
W_LONG, W_SHORT = 42, 6
LABELS = ["cs24", "ll24", "csrank24", "dir24"]
S0_FEATS = ["r6", "r18", "r42", "rb6", "rb18", "rb42", "rel6", "rel18", "rel42", "rv_ratio", "range42", "dd42", "cs_z42",
            "breadth", "mom_strength", "vol_size", "flip_age", "sigma_ratio"]

# ─────────────────────────── signature (pure numpy) ───────────────────────────
def signature3(dX):
    """Truncated (level 3) signature of piecewise-linear paths. dX: (n, W, d) increments → (S1 (n,d), S2 (n,d,d), S3 (n,d,d,d))."""
    n, W, d = dX.shape
    S1 = np.zeros((n, d)); S2 = np.zeros((n, d, d)); S3 = np.zeros((n, d, d, d))
    for k in range(W):
        e = dX[:, k]                                              # segment increment; exp(e) = 1 + e + e⊗e/2 + e⊗e⊗e/6
        E2 = np.einsum("ni,nj->nij", e, e) / 2.0; E3 = np.einsum("ni,nj,nk->nijk", e, e, e) / 6.0
        S3 = S3 + np.einsum("nij,nk->nijk", S2, e) + np.einsum("ni,njk->nijk", S1, E2) + E3
        S2 = S2 + np.einsum("ni,nj->nij", S1, e) + E2
        S1 = S1 + e
    return S1, S2, S3

def logsig3(dX):
    """Truncated tensor log of the level-3 signature (all coordinates, redundant basis)."""
    X1, X2, X3 = signature3(dX)
    L2 = X2 - np.einsum("ni,nj->nij", X1, X1) / 2.0
    L3 = X3 - (np.einsum("ni,njk->nijk", X1, X2) + np.einsum("nij,nk->nijk", X2, X1)) / 2.0 + np.einsum("ni,nj,nk->nijk", X1, X1, X1) / 3.0
    return np.concatenate([X1, L2.reshape(len(X1), -1), L3.reshape(len(X1), -1)], 1)

def logsig2(dX):
    X1, X2, _ = signature3(dX)
    L2 = X2 - np.einsum("ni,nj->nij", X1, X1) / 2.0
    return np.concatenate([X1, L2.reshape(len(X1), -1)], 1)

def levy_area(dX, i=1, j=2):
    """Lévy area between channels i and j = antisymmetric part of level 2."""
    _, S2, _ = signature3(dX); return 0.5 * (S2[:, i, j] - S2[:, j, i])

# ─────────────────────────── path windows ───────────────────────────
def build_paths(seg, W=W_LONG):
    """→ dict with dX (n, W, 4) increments for the long window, dXs (n, 6, 4), S0 feature matrix (n, len(S0_FEATS)-1 [sigma_ratio added per fold]),
    plus btc_shock flag (|r_btc,24h| > 1.5 σ_btc at decision time). NaN rows where the history is short."""
    n = len(seg); dX = np.full((n, W, 4), np.nan); dXs = np.full((n, W_SHORT, 4), np.nan); S0 = np.full((n, len(S0_FEATS) - 1), np.nan); shock = np.zeros(n, bool)
    btc = load_ohlc("BTCUSDT").C; lb = np.log(btc); rb = lb.diff(); sig_b = rb.ewm(span=180, min_periods=60).std()
    for s, g in seg.groupby("sym"):
        px = load_ohlc(s); C = px.C.to_numpy(); Hh, Ll = px.H.to_numpy(), px.L.to_numpy(); lc = np.log(C); pos = {t: i for i, t in enumerate(px.index)}
        r = np.diff(lc, prepend=np.nan); lb_a = lb.reindex(px.index).ffill().to_numpy(); rb_a = np.diff(lb_a, prepend=np.nan)
        sb_a = sig_b.reindex(px.index).ffill().to_numpy(); rb24 = (lb.shift(0) - lb.shift(6)).reindex(px.index).ffill().to_numpy()
        idx = np.array([pos.get(t, -1) for t in g.ts]); sig_t = g.sigma_t.to_numpy()
        for row, (i, st) in zip(g.index, zip(idx, sig_t)):
            if i < W or not np.isfinite(st) or st <= 0: continue
            sl = slice(i - W + 1, i + 1)                              # W increments: bars i−W+1 .. i (each increment = bar close − prev close)
            ra, rbb = r[sl], rb_a[sl]
            if not (np.isfinite(ra).all() and np.isfinite(rbb).all() and np.isfinite(sb_a[i])): continue
            sbt = sb_a[i] if sb_a[i] > 0 else np.nan
            dt = np.full(W, 1.0 / W); xa = ra / st; xb = rbb / sbt; vc = (ra ** 2) / (W * st ** 2)
            dX[row] = np.stack([dt, xa, xb, vc], 1); dXs[row] = dX[row, -W_SHORT:]
            dXs[row, :, 0] = 1.0 / W_SHORT
            # summary stats on the same windows (all /σ)
            def rr(k): return (lc[i] - lc[i - k]) / (st * np.sqrt(k))
            def rbk(k): return (lb_a[i] - lb_a[i - k]) / (sbt * np.sqrt(k))
            rv6 = np.std(ra[-6:]); rv42 = np.std(ra)
            S0[row, :13] = [rr(6), rr(18), rr(42), rbk(6), rbk(18), rbk(42), rr(6) - rbk(6), rr(18) - rbk(18), rr(42) - rbk(42),
                            np.log(rv6 / rv42) if rv42 > 0 and rv6 > 0 else 0.0, np.mean((Hh[sl] - Ll[sl]) / C[sl]) / st,
                            (lc[i] - lc[sl].max()) / st, np.nan]                           # cs_z42 filled below (needs cross-section)
            S0[row, 13:] = [g.at[row, "breadth"], g.at[row, "mom_strength"], g.at[row, "vol_size"], g.at[row, "flip_age"]]
            shock[row] = abs(rb24[i]) > 1.5 * sbt * np.sqrt(6) if np.isfinite(rb24[i]) else False
    # cross-sectional z of the 42-bar backward return among ALL U9 members at the same ts (own series, /own σ)
    U = np.full((n, NC), np.nan); ts_index = pd.DatetimeIndex(seg.ts)
    for a, s in enumerate(CRYPTO):
        c = np.log(load_ohlc(s).C); sg = c.diff().ewm(span=180, min_periods=60).std()
        U[:, a] = ((c - c.shift(W)) / (sg * np.sqrt(W))).reindex(ts_index).to_numpy()
    mu, sd = np.nanmean(U, 1), np.nanstd(U, 1); S0[:, 12] = np.nan_to_num((S0[:, 2] - mu) / np.where(sd > 0, sd, np.nan))
    return dict(dX=dX, dXs=dXs, S0=S0, shock=shock)

def sig_feats(paths):
    ok = np.isfinite(paths["dX"]).all((1, 2)); n = len(ok); X = np.full((n, 84 + 20), np.nan)
    X[ok] = np.concatenate([logsig3(paths["dX"][ok]), logsig2(paths["dXs"][ok])], 1)
    return X

# ─────────────────────────── relational labels ───────────────────────────
def universe_fwd24(ts_index):
    """(len(ts), NC) 24h forward simple returns C[i+6]/C[i] − 1 of every U9 member evaluated at the SAME timestamps (own 4h series)."""
    out = np.full((len(ts_index), NC), np.nan)
    for a, s in enumerate(CRYPTO):
        c = load_ohlc(s).C; f = (c.shift(-6) / c - 1.0)
        out[:, a] = f.reindex(ts_index).to_numpy()
    return out

def add_labels(seg):
    """Cross-section = all U9 members' 24h forward return at the segment's ts (not only members with a rebalance at that ts —
    segment phases differ per symbol, so same-ts rebalance members are only 2 or 5; P0 finding). seg_fwd_i is identical to its own column."""
    seg = seg.copy(); U = universe_fwd24(pd.DatetimeIndex(seg.ts)); ai = np.array([CRYPTO.index(s) for s in seg.sym])
    own = U[np.arange(len(seg)), ai]; assert np.nanmax(np.abs(own - seg.seg_fwd.to_numpy())) < 1e-9
    cnt = np.isfinite(U).sum(1); mean = np.nanmean(U, 1)
    seg["n_members"] = cnt
    seg["cs_excess"] = np.where(cnt >= 5, seg.seg_fwd - mean, np.nan)
    seg["cs24"] = np.where(np.isfinite(seg.cs_excess), (seg.cs_excess > 0).astype(int), -1)
    rank = (U < own[:, None]).sum(1) + 0.5 * ((U == own[:, None]).sum(1) - 1)
    seg["cs_rankpct"] = np.where(cnt >= 5, (rank + 1) / cnt, np.nan)
    fb = U[:, CRYPTO.index("BTCUSDT")]
    seg["ll_excess"] = np.where((seg.sym != "BTCUSDT") & np.isfinite(fb), seg.seg_fwd - fb, np.nan)
    seg["ll24"] = np.where(np.isfinite(seg.ll_excess), (seg.ll_excess > 0).astype(int), -1)
    seg["dir24"] = (seg.seg_fwd > 0).astype(int)
    return seg

def labels_for_fold(seg, tr, va):
    out = {k: (seg[k].to_numpy()[tr], seg[k].to_numpy()[va]) for k in ("cs24", "ll24", "dir24")}
    rp = seg.cs_rankpct.to_numpy(); out["csrank24"] = (tercile(rp[tr], rp[tr]), tercile(rp[tr], rp[va]))
    return out
