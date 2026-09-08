"""well_clock1 — shared data layer for the two-clock well (spec: autoresearch/well_clock1/design.md, frozen 3908bbb).

Dev-only (1-min series cut at 2024-12-10 23:59; W1 segments ts + 24h <= 2024-12-11). Zero RL, zero frozen read.
  * 1-min OHLCV  : Datas/{SYM}_1min_OHLCV.npy (U9) → regular minute grid, gaps ffilled (gap stats reported by P0)
  * price rule   : P(t) = Close of the 1-min bar whose open time is t − 1min (= the price known at wall-clock t)
  * W1 segments  : wg7_common.load_w1_segments (dev, funding attached); dec_time = ts + 4h
  * folds        : wg8 seg_folds daily cuts (valid 2021-01-01 / 2022-04-26 / 2023-08-19, purge 1 day) hard-coded
  * BTC 1-min v5 : Datas/BTCUSDT_1min_v5.npy (144 cols: Date + OHLC + 139 features), mmap
Flag-gated, standalone; nothing in the training pipeline imports this file.
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tools" / "xasset_daily")); sys.path.insert(0, str(ROOT / "tools" / "well_gen"))
from tools.universal_probe.tsmom_scan import UNIVERSE9                                  # noqa: E402
from tools.well_gen.wf1_run import MAKER, TAKER, sharpe, L168, L720, H                   # noqa: E402
from tools.well_gen.wf1_funding_supp import load_funding                                  # noqa: E402
from probe_three_arm import hgb, mi_lb, entropy                                          # noqa: E402

OUTD = ROOT / "autoresearch" / "well_clock1"; REP = OUTD / "reports"; REP.mkdir(parents=True, exist_ok=True)
DATA = ROOT / "Datas"
DEV_END_MIN = pd.Timestamp("2024-12-10 23:59:00")      # last minute used anywhere
SEG_DEV_END = pd.Timestamp("2024-12-11")
FOLD_CUTS = [pd.Timestamp("2021-01-01"), pd.Timestamp("2022-04-26"), pd.Timestamp("2023-08-19")]
PURGE = pd.Timedelta(days=1)
MIN = pd.Timedelta(minutes=1); H4 = pd.Timedelta(hours=4); H24 = pd.Timedelta(hours=24)
H168 = pd.Timedelta(hours=168); H720 = pd.Timedelta(hours=720)
PHASES_MIN = [-240, -120, -60, -15, -5, -1, 0, 1, 5, 15, 60, 120, 240]
DELAYS_MIN = [0, 1, 5, 15, 60, 120, 240]

# vol-family columns removed in the "no-vol" reading of P2 Q_B (spec Q5; Regime_Quad added: it encodes the vol half)
VOL_PREFIXES = ("BB_Width", "Volatility", "Gap_Volatility", "Regime_VolHigh", "Regime_Quad", "MS_Range", "Band_Power",
                "Resid_", "Trailing_RV", "MTF_MS_Range", "MTF_Regime_VolHigh", "MTF_BB_Width")
def is_vol_col(c): return c.startswith(VOL_PREFIXES) or (c.startswith("Wavelet_") and c.endswith("_Energy"))

# ─────────────────────────── 1-min price grid ───────────────────────────
_CACHE = {}
def load_1min(sym, cols=("Close",)):
    """Regular 1-min grid (open-time index) up to DEV_END_MIN, ffilled. Returns DataFrame + gap stats dict."""
    key = (sym, tuple(cols))
    if key in _CACHE: return _CACHE[key]
    arr = np.load(DATA / f"{sym}_1min_OHLCV.npy", allow_pickle=True)
    names = open(DATA / f"{sym}_1min_OHLCV.txt").read().split()
    ts = pd.to_datetime(arr[:, 0]); df = pd.DataFrame({c: arr[:, names.index(c)].astype(float) for c in cols}, index=ts)
    df = df[~df.index.duplicated(keep="last")].sort_index(); df = df[df.index <= DEV_END_MIN]
    grid = pd.date_range(df.index[0], df.index[-1], freq="min")
    full = df.reindex(grid); miss = full[cols[0]].isna()
    runs = (miss != miss.shift()).cumsum()[miss]; longest = int(runs.value_counts().max()) if miss.any() else 0
    stats = dict(sym=sym, n_raw=len(df), n_grid=len(grid), n_missing=int(miss.sum()), longest_gap_min=longest,
                 start=str(grid[0]), end=str(grid[-1]))
    full = full.ffill()
    if "Volume" in cols: full.loc[miss, "Volume"] = 0.0
    _CACHE[key] = (full, stats); return full, stats

def price_fn(sym):
    """→ P(t_array) vectorised: Close of bar with open time t − 1min; NaN outside range."""
    full, _ = load_1min(sym); close = full["Close"].to_numpy(); t0 = full.index[0] + MIN; n = len(close)
    def P(t):
        t = pd.DatetimeIndex(t); k = ((t - t0) / MIN).astype(int).to_numpy()
        out = np.full(len(k), np.nan); ok = (k >= 0) & (k < n); out[ok] = close[k[ok]]; return out
    return P

# ─────────────────────────── segments / folds ───────────────────────────
def load_segments():
    from tools.well_gen.wg7_common import load_w1_segments
    d = load_w1_segments().sort_values(["sym", "ts"]).reset_index(drop=True)
    d["dec_time"] = d.ts + H4; d["day"] = d.ts.dt.floor("D")
    return d

def seg_fold_masks(seg):
    """→ list of (train_mask, valid_mask, cut, end) on the segment table (wg8 discipline)."""
    out = []
    for k, cut in enumerate(FOLD_CUTS):
        end = FOLD_CUTS[k + 1] if k + 1 < len(FOLD_CUTS) else SEG_DEV_END
        tr = ((seg.ts + H24) <= cut - PURGE).to_numpy(); va = ((seg.ts >= cut) & (seg.ts < end)).to_numpy()
        out.append((tr, va, cut, end))
    return out

def time_folds(idx):
    """Same cuts on an arbitrary DatetimeIndex → list of (train_mask, valid_mask, cut, end)."""
    out = []
    for k, cut in enumerate(FOLD_CUTS):
        end = FOLD_CUTS[k + 1] if k + 1 < len(FOLD_CUTS) else SEG_DEV_END
        out.append(((idx <= cut - PURGE), (idx >= cut) & (idx < end), cut, end))
    return out

VALID_START = FOLD_CUTS[0]

# ─────────────────────────── funding ───────────────────────────
_FUND = {}
def funding_sum(sym, t_open, t_close):
    """Σ funding rate of events in (t_open, t_close] per row (vectorised)."""
    if sym not in _FUND:
        f = load_funding(sym); _FUND[sym] = (f.index.to_numpy(), np.concatenate([[0.0], np.cumsum(f.to_numpy())]))
    ft, cum = _FUND[sym]
    lo = np.searchsorted(ft, pd.DatetimeIndex(t_open).to_numpy(), side="right")
    hi = np.searchsorted(ft, pd.DatetimeIndex(t_close).to_numpy(), side="right")
    return cum[hi] - cum[lo]

# ─────────────────────────── accounting ───────────────────────────
def daily_portfolio(seg_like, net):
    """segment-level net → equal-weight daily portfolio return (mean over segments starting that day; wg7 basket semantics)."""
    return pd.Series(net, index=seg_like.index).groupby(seg_like.day.to_numpy()).mean()

def sharpe_ex2021(s): return sharpe(s[s.index.year != 2021])

def block_bootstrap_delta(dA, dB, n=1000, block_days=7, seed=0):
    """paired block bootstrap of Sharpe(A) − Sharpe(B) on aligned daily series → (delta, lo95, hi95)."""
    a, b = dA.align(dB, join="inner"); a = a.fillna(0).to_numpy(); b = b.fillna(0).to_numpy(); nd = len(a)
    nb = int(np.ceil(nd / block_days)); rng = np.random.default_rng(seed); out = np.empty(n)
    starts_all = np.arange(0, nd - block_days + 1)
    for i in range(n):
        st = rng.choice(starts_all, nb); idx = (st[:, None] + np.arange(block_days)[None, :]).ravel()[:nd]
        out[i] = sharpe(pd.Series(a[idx])) - sharpe(pd.Series(b[idx]))
    return float(sharpe(pd.Series(a)) - sharpe(pd.Series(b))), float(np.quantile(out, 0.025)), float(np.quantile(out, 0.975))

# ─────────────────────────── v5 cache ───────────────────────────
def load_v5():
    arr = np.load(DATA / "BTCUSDT_1min_v5.npy", mmap_mode="r"); names = open(DATA / "BTCUSDT_1min_v5.txt").read().split()
    ts = pd.to_datetime(np.asarray(arr[:, 0]), unit="s"); keep = np.where(ts <= DEV_END_MIN)[0]
    return arr, names, ts, keep

# ─────────────────────────── readout (wg8 semantics) ───────────────────────────
def readout_mi(Xtr, ytr, Xva, yva, seed=0, fast=False):
    """HGB fit on first 85 % of train rows, temperature on last 15 %, mi_lb + one-vs-rest AUC on valid."""
    from sklearn.metrics import log_loss, roc_auc_score
    classes = np.unique(np.concatenate([ytr, yva]))
    if len(ytr) < 120 or len(yva) < 40 or len(np.unique(ytr)) < 2 or len(np.unique(yva)) < 2: return np.nan, np.nan
    cut = int(len(ytr) * 0.85); clf = hgb(seed, fast).fit(Xtr[:cut], ytr[:cut])
    def proba(X):
        p = np.full((len(X), len(classes)), 1e-9); pp = clf.predict_proba(X)
        for j, c in enumerate(clf.classes_): p[:, list(classes).index(c)] = pp[:, j]
        return p
    lp_cal = np.log(np.clip(proba(Xtr[cut:]), 1e-9, None)); ycal = ytr[cut:]
    def soft(lp, tau):
        z = lp / tau; z -= z.max(1, keepdims=True); q = np.exp(z); return q / q.sum(1, keepdims=True)
    taus = np.exp(np.linspace(np.log(0.5), np.log(20.0), 25))
    if len(np.unique(ycal)) < 2: tau = 1.0
    else: tau = taus[int(np.argmin([log_loss(ycal, soft(lp_cal, t), labels=list(classes)) for t in taus]))]
    p = soft(np.log(np.clip(proba(Xva), 1e-9, None)), tau)
    mi = mi_lb(yva, p, classes)
    auc = roc_auc_score(yva == classes[-1], p[:, -1]) if len(classes) == 2 else np.nan
    return float(mi), float(auc)

def write_tsv(rows, path):
    pd.DataFrame(rows).to_csv(path, sep="\t", index=False)

def md(df, floatfmt=4):
    """minimal markdown table (no tabulate dependency)."""
    df = df.reset_index() if not isinstance(df.index, pd.RangeIndex) else df
    cols = list(df.columns); f = lambda v: (f"{v:.{floatfmt}f}" if isinstance(v, (float, np.floating)) else str(v))
    return "\n".join(["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)] + ["| " + " | ".join(f(v) for v in r) + " |" for r in df.itertuples(index=False)])
