"""well_gen8 — shared layer for the abstain meta-label well (spec: autoresearch/well_gen8/design.md, frozen e800990).

Dev-only (W1 segments with ts + 24h <= 2024-12-11; daily panel D <= 2024-12-10). Zero RL, zero frozen read.
  * segments  : wg7_common.load_w1_segments  (wf1_run.build_segments_full, U9, funding realised per segment)
  * labels    : y_net = 1[sig1·seg_fwd − |Δpos|·MAKER − sig1·fund_sum > 0]           (primary, binary)
                y_mag = fold-train terciles of sig1·seg_fwd (loss / flat / gain)     (secondary, 3-class)
  * arms      : K0 = wg2 5 segment feats (sigma_ratio per-fold train σ*, mom_strength, trend_r6, breadth, flip_age)
                K1 = K0 + 14 daily own feats (panel_7d_s1 row mapped to the segment decision time) + vol_size
                K2 = K1 + wg7 OOS P(vs5 low/mid/high), P(rev24), P(rev72)  (stacking; only rows with OOS probs)
  * folds     : WF K=3 expanding on the *daily* grid (same cuts as wg7 / xasset / ssl), segments assigned by ts;
                train = segments with ts + 24h <= cut − purge(1 day)
  * mapping   : segment decision time = ts + 4h; daily row D with D+1 00:00 <= decision time (wg7 P2 rule)
  * readout   : tools/xasset_daily/probe_three_arm.readout (HGB + 85/15 chronological temperature calibration)
Flag-gated, standalone; nothing in the training pipeline imports this file.
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import log_loss

sys.path.insert(0, str(Path(__file__).resolve().parent))
from wg7_common import (ROOT, NC, CRYPTO, PRICE_FEATS, DEV_END, SEG_DEV_END, load_daily, load_w1_segments,   # noqa: F401
                        fomc_window_mask)
from probe_three_arm import readout, wf_folds, tercile, build_A, hgb, mi_lb, entropy                         # noqa: F401
from tools.well_gen.wf1_run import MAKER, TAKER, sharpe, L168                                                # noqa: F401

OUTD = ROOT / "autoresearch" / "well_gen8"
K0_FEATS = ["sigma_ratio", "mom_strength", "trend_r6", "breadth", "flip_age"]
PURGE_DAYS = 1
WG7_PROB_COLS = ["p_vs5_low", "p_vs5_mid", "p_vs5_high", "p_rev24", "p_rev72"]

# ─────────────────────────── segments + labels ───────────────────────────
def load_segments():
    """W1 dev segments with previous-position, per-segment accounting and both labels (raw)."""
    d = load_w1_segments().sort_values(["sym", "ts"]).reset_index(drop=True)
    d["prev1"] = d.groupby("sym").sig1.shift(1).fillna(0.0)
    d["dpos"] = (d.sig1 - d.prev1).abs()
    d["gross"] = d.sig1 * d.seg_fwd
    d["net_maker"] = d.gross - d.dpos * MAKER                         # wg2 keep label accounting (no funding)
    d["net_mf"] = d.net_maker - d.sig1 * d.fund_sum                   # maker + realised funding (this well)
    d["y_net"] = np.where(d.sig1 != 0, (d.net_mf > 0).astype(int), -1)
    d["y_wg2"] = np.where(d.sig1 != 0, (d.net_maker > 0).astype(int), -1)
    d["mag"] = np.where(d.sig1 != 0, d.gross, np.nan)                  # y_mag continuous target (terciles per fold-train)
    d["abs_r168"] = d.mom_strength * d.sigma_t * np.sqrt(L168)          # |log C_t / C_{t−168h}| (un-normalised)
    d["dec_time"] = d.ts + pd.Timedelta(hours=4)
    return d

def seg_folds(P, seg, K=3, purge_daily=5):
    """Daily-grid WF folds (wg7 cuts) → segment folds. Returns list of (train_idx, valid_idx, cut, end)."""
    days = P["days"]; dev_idx = np.where(days <= DEV_END)[0]; nd = len(dev_idx); out = []
    fl = wf_folds(nd, K, purge_daily)
    for k, (tr, va) in enumerate(fl):
        cut = pd.Timestamp(days[dev_idx[va[0]]]).tz_localize(None)
        end = pd.Timestamp(days[dev_idx[fl[k + 1][1][0]]]).tz_localize(None) if k + 1 < K else SEG_DEV_END
        tr_i = np.where((seg.ts + pd.Timedelta(hours=24) <= cut - pd.Timedelta(days=PURGE_DAYS)).to_numpy())[0]
        va_i = np.where(((seg.ts >= cut) & (seg.ts < end)).to_numpy())[0]
        out.append((tr_i, va_i, cut, end))
    return out

def sigma_ratio(seg, tr_i, idx):
    """wg2 C1 discipline: σ* = per-symbol median of sigma_t on the fold-train window only."""
    sstar = seg.iloc[tr_i].groupby("sym").sigma_t.median()
    return (seg.sigma_t.iloc[idx] / seg.sym.iloc[idx].map(sstar)).to_numpy()

def labels_for_fold(seg, tr_i, va_i):
    """→ dict label → (ytr, yva) ints with −1 = undefined. y_mag terciles from fold-train pooled distribution."""
    y = {"y_net": (seg.y_net.to_numpy()[tr_i], seg.y_net.to_numpy()[va_i])}
    m = seg.mag.to_numpy(); y["y_mag"] = (tercile(m[tr_i], m[tr_i]), tercile(m[tr_i], m[va_i]))
    return y

# ─────────────────────────── daily mapping ───────────────────────────
def map_daily_rows(seg, days):
    """→ (di, ai): daily row index per segment (−1 if none) and asset index. D = (ts+4h).normalize() − 1d."""
    d_naive = pd.DatetimeIndex(days).tz_localize(None); pos = {d: i for i, d in enumerate(d_naive)}
    D = seg.dec_time.dt.normalize() - pd.Timedelta(days=1)
    di = np.array([pos.get(d, -1) for d in D]); ai = np.array([CRYPTO.index(s) for s in seg.sym])
    return di, ai

def daily_feats(P, di, ai):
    """(n_seg, 14) daily own feats of the mapped row; NaN where unmapped."""
    X = np.full((len(di), len(PRICE_FEATS)), np.nan, np.float32); ok = di >= 0
    X[ok] = P["X"][di[ok], ai[ok], :]
    return X

# ─────────────────────────── wg7 OOS second-order probabilities (arm A) ───────────────────────────
def wg7_oos_probs(P, K=3, log=print):
    """Re-derive wg7 P2 arm-A OOS probabilities (vs5 terciles, rev24, rev72) on the daily grid, valid folds only.
    Identical procedure to wg7_p2_econ.oos_probs(arm='A') without importing the ssl stack."""
    days = P["days"]; n = len(days); dev_idx = np.where(days <= DEV_END)[0]; nd = len(dev_idx)
    out = np.full((n, NC, 5), np.nan)
    for lab, kind, sl in (("vs5", "terc", slice(0, 3)), ("rev24", "bin", slice(3, 4)), ("rev72", "bin", slice(4, 5))):
        classes = (0, 1, 2) if kind == "terc" else (0, 1); tg = P[lab]
        for k, (tr_d, va_d) in enumerate(wf_folds(nd, K, 5)):
            tr_days, va_days = dev_idx[tr_d], dev_idx[va_d]
            di_tr, ai_tr, Xtr = build_A(P, tr_days); di_va, ai_va, Xva = build_A(P, va_days)
            ytr = np.full(len(di_tr), -1, int)
            for a in range(NC):
                m = ai_tr == a
                if kind == "terc": ytr[m] = tercile(tg[tr_days, a], tg[di_tr[m], a])
                else: v = tg[di_tr[m], a]; ytr[m] = np.where(np.isfinite(v), v, -1).astype(int)
            ytr = np.where(np.isfinite(Xtr).all(1), ytr, -1); okva = np.isfinite(Xva).all(1)
            pred, _ = fit_readout(np.nan_to_num(Xtr), ytr, classes, seed=k)
            pv = pred(np.nan_to_num(Xva[okva]))
            out[di_va[okva], ai_va[okva], sl] = pv if kind == "terc" else pv[:, 1:2]
            log(f"  [wg7 {lab} fold{k}] n_tr={int((ytr>=0).sum())} n_va={int(okva.sum())}")
    return out

# ─────────────────────────── readout with calibration-slice access (P2) ───────────────────────────
def fit_readout(Xtr, ytr, classes, seed=0):
    """probe_three_arm.readout split into (predict_fn, cal-slice probs) so τ_q / MSP bands are set on the calibration slice."""
    m = ytr >= 0; idx = np.where(m)[0]; cut = int(len(idx) * 0.85); fit_i, cal_i = idx[:cut], idx[cut:]
    clf = hgb(seed).fit(Xtr[fit_i], ytr[fit_i])
    def proba(X):
        p = np.full((len(X), len(classes)), 1e-9); pp = clf.predict_proba(X)
        for j, c in enumerate(clf.classes_): p[:, list(classes).index(c)] = pp[:, j]
        return p
    lp_cal = np.log(np.clip(proba(Xtr[cal_i]), 1e-9, None)); ycal = ytr[cal_i]
    def soft(lp, tau):
        z = lp / tau; z -= z.max(1, keepdims=True); q = np.exp(z); return q / q.sum(1, keepdims=True)
    taus = np.exp(np.linspace(np.log(0.5), np.log(20.0), 25))
    tau = taus[int(np.argmin([log_loss(ycal, soft(lp_cal, t), labels=list(classes)) for t in taus]))]
    pred = lambda X: soft(np.log(np.clip(proba(X), 1e-9, None)), tau)
    return pred, pred(Xtr[cal_i])

# ─────────────────────────── economics (wg7 P2 accounting, imported semantics) ───────────────────────────
def basket(seg, pos, cost, funding=True):
    prev = pd.Series(pos, index=seg.index).groupby(seg.sym).shift(1).fillna(0.0).to_numpy()
    net = pos * seg.seg_fwd.to_numpy() - np.abs(pos - prev) * cost - (pos * seg.fund_sum.to_numpy() if funding else 0.0)
    return pd.Series(net, index=seg.index).groupby(seg.day).mean(), np.abs(pos - prev)

def stats_block(seg, pos, name, base_daily=None):
    g, _ = basket(seg, pos, 0.0, funding=False); mk, _ = basket(seg, pos, MAKER, funding=False); tk, _ = basket(seg, pos, TAKER, funding=False); mf, turn = basket(seg, pos, MAKER, funding=True)
    r = dict(arm=name, sharpe_gross=sharpe(g), sharpe_maker=sharpe(mk), sharpe_taker=sharpe(tk), sharpe_mf=sharpe(mf), ann_mf_pct=float(mf.mean() * 365 * 100),
             median_bps=float(mf.median() * 1e4), pos_frac=float((mf > 0).mean()), sharpe_mf_ex2021=sharpe(mf[mf.index.year != 2021]),
             expo=float((pos != 0).mean()), abs_pos=float(np.abs(pos).mean()), turn=float(turn.mean() * 365), cvar5=float(mf[mf <= mf.quantile(0.05)].mean() * 1e4),
             yearly={int(y): round(sharpe(s), 3) for y, s in mf.groupby(mf.index.year)})
    if base_daily is not None:
        j = pd.concat([base_daily, mf], axis=1, keys=["b", "o"]).dropna(); wb = j.b <= j.b.quantile(0.05)
        r["tail_cooccur"] = float((j.o[wb] <= j.o.quantile(0.05)).mean()); r["tail_mean_on_base_worst5_bps"] = float(j.o[wb].mean() * 1e4); r["base_tail_bps"] = float(j.b[wb].mean() * 1e4)
    return r, mf

def shuffle_null(seg, base_pos, mult, n_draw, rng):
    """ΔSharpe(mf) null: multiplier permuted within symbol (destroys timing, keeps marginal keep rate).
    Returns (all-window Δ draws, ex-2021 Δ draws)."""
    b, _ = basket(seg, base_pos, MAKER); sb = sharpe(b); m21 = b.index.year != 2021; sb21 = sharpe(b[m21])
    sym = seg.sym.to_numpy(); groups = {s: np.where(sym == s)[0] for s in np.unique(sym)}; out, out21 = [], []
    for _ in range(n_draw):
        m2 = mult.copy()
        for s, ix in groups.items(): m2[ix] = mult[ix][rng.permutation(len(ix))]
        o, _ = basket(seg, base_pos * m2, MAKER); out.append(sharpe(o) - sb); out21.append(sharpe(o[m21]) - sb21)
    return np.array(out), np.array(out21)

def wg2_keep(seg):
    """wg2 meta-keep on the dev segment table (yearly walk-forward, wg2_run.fit_keep; keep NaN before 2021 → 1)."""
    from tools.well_gen.wg2_run import fit_keep
    k = fit_keep(seg[["sym", "ts", "sig1", "seg_fwd", "sigma_t", "mom_strength", "trend_r6", "breadth", "flip_age"]].copy())
    return seg.merge(k[["sym", "ts", "keep"]], on=["sym", "ts"], how="left").keep.to_numpy()
