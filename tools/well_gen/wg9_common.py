"""well_gen9 — shared layer for the SL-only first-passage meta-label well (spec: autoresearch/well_gen9/design.md, frozen 87fa19a).

Dev-only (W1 segments with ts + h <= 2024-12-11; daily panel D <= 2024-12-10). Zero RL, zero frozen read.
  * segments  : wg8_common.load_segments (wg7_common.load_w1_segments → wf1_run.build_segments_full, U9, funding realised)
  * path      : Datas/universal/{SYM}_4hour.npy  (ts, O, H, L, C, V) — the SAME series W1 uses for Close, so segment
                accounting (seg_fwd = C[i+6]/C[i] − 1) and the intra-segment High/Low path share one source.
  * σ_d       : sigma_t · sqrt(6) — W1v2's EWMA(span 180) 4h log-return σ scaled to the 24h segment horizon.
  * labels    : sl_hit_{k}_{h} = 1[ adverse excursion within the next h hours (bars i+1 .. i+h/4) >= k · σ_d ]
                   adverse excursion (long) = 1 − min(Low)/C_i ; (short) = max(High)/C_i − 1 ; time barrier → 0.
                   Lower barrier only — NO take-profit (the only upper barrier is time).
                mae24 = adverse excursion over the next 24h / σ_d (continuous, secondary; P1 reads it as fold-train terciles)
  * arms      : A     = 14 daily own feats (panel_7d_s1 row mapped to the decision time) + [mom_strength, vol_size, flip_age]
                Apath = A + 4h path feats known at bar i close:
                   mae_p24, mfe_p24  (excursions over bars i−5..i relative to C_{i−6}, signed by the CURRENT sig1) / σ_d
                   mae_p72, mfe_p72  (bars i−17..i relative to C_{i−18}) / σ_d
                   prev_hit          (sl_hit_1.5_24 of the previous segment, whose window i−5..i is already closed)
                   hl_ratio          (mean (H−L)/C over bars i−5..i) / σ_d
                   weekend           (decision time ts+4h falls on Sat/Sun; raw 0/1)
  * folds     : wg8 seg_folds with purge = label horizon (72h) + 1 day for every label (identical valid rows per arm)
Flag-gated, standalone; nothing in the training pipeline imports this file.
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np, pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from wg8_common import (ROOT, NC, CRYPTO, PRICE_FEATS, DEV_END, SEG_DEV_END, load_daily, load_segments,        # noqa: F401
                        map_daily_rows, daily_feats, fit_readout, basket, stats_block, shuffle_null, wg2_keep,
                        sigma_ratio, readout, wf_folds, tercile, hgb, mi_lb, entropy, MAKER, TAKER, sharpe, L168)
from tools.universal_probe.tsmom_scan import UNIVERSE9, DATA_DIR

OUTD = ROOT / "autoresearch" / "well_gen9"
H_BARS = 6                                    # 24h segment = 6 × 4h bars (wf1_run.H)
KS = (1.0, 1.5); HS = (24, 72)
PRIMARY = "sl_hit_1.5_24"
LABELS = [f"sl_hit_{k}_{h}" for h in HS for k in KS] + ["mae24"]
A_SEG_FEATS = ["mom_strength", "vol_size", "flip_age"]
PATH_FEATS = ["mae_p24", "mfe_p24", "mae_p72", "mfe_p72", "prev_hit", "hl_ratio", "weekend"]
MAX_H_HOURS = max(HS)

# ─────────────────────────── 4h OHLC path ───────────────────────────
def load_ohlc(sym):
    arr = np.load(DATA_DIR / f"{sym}_4hour.npy")
    idx = pd.to_datetime(arr[:, 0], unit="s")
    return pd.DataFrame(arr[:, 1:5], index=idx, columns=["O", "H", "L", "C"])

def _excursions(sig, C0, H, L, lo, hi):
    """adverse / favourable excursion (simple returns, >= 0) of a position of sign `sig` opened at C0 over bars lo..hi (inclusive)."""
    if hi < lo or lo < 0: return np.nan, np.nan
    hmax, lmin = H[lo:hi + 1].max(), L[lo:hi + 1].min()
    if sig > 0: return 1.0 - lmin / C0, hmax / C0 - 1.0
    return hmax / C0 - 1.0, 1.0 - lmin / C0

def _first_touch(sig, C0, H, L, lo, hi, thr):
    """bar offset (1-based) of the first bar whose adverse excursion >= thr, else 0."""
    for j in range(lo, hi + 1):
        adv = (1.0 - L[j] / C0) if sig > 0 else (H[j] / C0 - 1.0)
        if adv >= thr: return j - lo + 1
    return 0

def add_path(seg):
    """Append forward labels (sl_hit_k_h, mae24, mfe24, hit_bar) and backward path feats to the segment table."""
    seg = seg.copy()
    cols = {c: np.full(len(seg), np.nan) for c in LABELS + ["mfe24", "mae72", "hit_bar_1.5_24"] + PATH_FEATS}
    for s, g in seg.groupby("sym"):
        px = load_ohlc(s); pos = {t: i for i, t in enumerate(px.index)}
        H, L, C = px.H.to_numpy(), px.L.to_numpy(), px.C.to_numpy(); n = len(C)
        idx = np.array([pos.get(t, -1) for t in g.ts]); sig = g.sig1.to_numpy(); sd = (g.sigma_t.to_numpy() * np.sqrt(H_BARS))
        ts = g.ts.to_numpy()
        for r, (i, sg, s_d, t) in enumerate(zip(idx, sig, sd, ts)):
            if i < 0 or sg == 0 or not np.isfinite(s_d) or s_d <= 0: continue
            gi = g.index[r]
            # forward labels (dev discipline: ts + h <= SEG_DEV_END, else undefined)
            for h in HS:
                nb = h // 4; hi = i + nb
                if hi >= n or pd.Timestamp(t) + pd.Timedelta(hours=h) > SEG_DEV_END: continue
                adv, fav = _excursions(sg, C[i], H, L, i + 1, hi)
                for k in KS: cols[f"sl_hit_{k}_{h}"][gi] = float(adv >= k * s_d)
                if h == 24:
                    cols["mae24"][gi] = adv / s_d; cols["mfe24"][gi] = fav / s_d
                    cols["hit_bar_1.5_24"][gi] = _first_touch(sg, C[i], H, L, i + 1, hi, 1.5 * s_d)
                else: cols["mae72"][gi] = adv / s_d
            # backward path feats (bars <= i only)
            if i - 6 >= 0:
                a, f = _excursions(sg, C[i - 6], H, L, i - 5, i); cols["mae_p24"][gi], cols["mfe_p24"][gi] = a / s_d, f / s_d
                cols["hl_ratio"][gi] = float(np.mean((H[i - 5:i + 1] - L[i - 5:i + 1]) / C[i - 5:i + 1])) / s_d
                # previous segment (decision at i−6, same H/L window i−5..i, its own sign) hit the 1.5σ_d barrier?
                sg_prev = np.sign(C[i - 6] - C[i - 6 - L168]) if i - 6 - L168 >= 0 else 0.0
                if sg_prev != 0: cols["prev_hit"][gi] = float(_excursions(sg_prev, C[i - 6], H, L, i - 5, i)[0] >= 1.5 * s_d)
            if i - 18 >= 0:
                a, f = _excursions(sg, C[i - 18], H, L, i - 17, i); cols["mae_p72"][gi], cols["mfe_p72"][gi] = a / s_d, f / s_d
            cols["weekend"][gi] = float((pd.Timestamp(t) + pd.Timedelta(hours=4)).weekday() >= 5)
    for c, v in cols.items(): seg[c] = v
    seg["sigma_d"] = seg.sigma_t * np.sqrt(H_BARS)
    return seg

def load_segments_path():
    return add_path(load_segments())

# ─────────────────────────── folds (purge = max label horizon + 1 day) ───────────────────────────
def seg_folds_h(P, seg, K=3, horizon_hours=MAX_H_HOURS, purge_days=1):
    from wg8_common import seg_folds
    out = []
    for tr_i, va_i, cut, end in seg_folds(P, seg, K):
        tr_i = np.where((seg.ts + pd.Timedelta(hours=horizon_hours) <= cut - pd.Timedelta(days=purge_days)).to_numpy())[0]
        out.append((tr_i, va_i, cut, end))
    return out

def labels_for_fold(seg, tr_i, va_i):
    """→ dict label → (ytr, yva) ints with −1 = undefined; mae24 as fold-train terciles (3-class)."""
    y = {}
    for lab in LABELS:
        v = seg[lab].to_numpy()
        if lab == "mae24": y[lab] = (tercile(v[tr_i], v[tr_i]), tercile(v[tr_i], v[va_i]))
        else: y[lab] = (np.where(np.isfinite(v[tr_i]), v[tr_i], -1).astype(int), np.where(np.isfinite(v[va_i]), v[va_i], -1).astype(int))
    return y

# ─────────────────────────── arms ───────────────────────────
def arm_feats(P, seg):
    """→ dict arm → (n_seg, F) float32 with NaN where undefined (A ⊂ Apath, column order stable)."""
    di, ai = map_daily_rows(seg, P["days"]); Xd = daily_feats(P, di, ai)
    A = np.column_stack([Xd, seg[A_SEG_FEATS].to_numpy(np.float32)])
    Ap = np.column_stack([A, seg[PATH_FEATS].to_numpy(np.float32)])
    return {"A": A, "Apath": Ap}, di

def r168_strata(seg, tr_i, va_i):
    q = np.nanquantile(seg.abs_r168.to_numpy()[tr_i], [1 / 3, 2 / 3]); t3 = np.digitize(seg.abs_r168.to_numpy()[va_i], q)
    return {"r168_lo": t3 == 0, "r168_mid": t3 == 1, "r168_hi": t3 == 2}, q

# ─────────────────────────── mechanical stop control (P2) ───────────────────────────
def basket_stop(seg, pos, k, cost_enter=MAKER, cost_stop=TAKER, funding=True, hit=None):
    """Segment P&L with an execution-layer stop at −k·σ_d (first touch by High/Low inside the 24h segment):
    stopped segments realise −k·σ_d·|pos| (barrier price) + a taker exit; the position is flat until the next
    rebalance so the next segment pays a full entry. Funding is charged for the whole segment (conservative).
    `hit` may be overridden (shuffled-hit null)."""
    if hit is None: hit = (seg["sl_hit_%s_24" % k].to_numpy() == 1.0)
    sd = seg.sigma_d.to_numpy(); sig = seg.sig1.to_numpy()
    fwd_eff = np.where(hit, -sig * k * sd, seg.seg_fwd.to_numpy())              # pos·fwd_eff = −|pos|·k·σ_d when hit
    pos_end = np.where(hit, 0.0, pos)                                             # position carried into the next segment
    prev_end = pd.Series(pos_end, index=seg.index).groupby(seg.sym).shift(1).fillna(0.0).to_numpy()
    net = pos * fwd_eff - np.abs(pos - prev_end) * cost_enter - np.where(hit, np.abs(pos) * cost_stop, 0.0) \
          - (pos * seg.fund_sum.to_numpy() if funding else 0.0)
    return pd.Series(net, index=seg.index).groupby(seg.day).mean()
