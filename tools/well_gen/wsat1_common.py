"""well_sat1 — shared data layer for the W1-core + intra-segment satellite overlay well
(spec: autoresearch/well_sat1/design.md, frozen 28fdf3b).

Zero RL, zero frozen read: W1 dev segments only (ts + 24h <= 2024-12-11, wg7/wg8 discipline).
  * core       : tools/well_gen/wf1_run.build_segments_full  (U9 x 4h, sig1 = sign r_168h, H = 24h)
  * path       : Datas/{SYM}_1min_raw.npy  (Date = 1-min open time, O/H/L/C)  -> cached as minute ints
  * TF bars    : calendar-floor resample of the 1-min path (left-closed), Wilder ATR(20) per TF, backward-only
  * segment    : wall-clock (ts + 4h, ts + 28h]; a segment is kept for a TF only if all n = 1440/TF bars exist
Flag-gated, standalone; nothing in the training pipeline imports this file.
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.well_gen.wf1_run import build_segments_full, MAKER, TAKER, sharpe   # noqa: E402,F401
from tools.universal_probe.tsmom_scan import UNIVERSE9                          # noqa: E402

OUTD = ROOT / "autoresearch" / "well_sat1"
REP = OUTD / "reports"
CACHE = ROOT / "Datas" / "wsat1_cache"
SEG_DEV_END = pd.Timestamp("2024-12-11")
TFS = [1, 5, 15, 30, 60, 120, 240]            # minutes
KS = [0.5, 1.0, 2.0]
ATR_PERIOD = 20
SEG_MIN = 1440
BAR_OFFSET_MIN = 240                          # 4h bar open ts -> segment start (its close) = ts + 4h


# ─────────────────────────── 1-min path (cached) ───────────────────────────
def load_1min(sym: str) -> dict:
    """{'m': minute-int open time (int64, minutes since epoch), 'o','h','l','c': float64}. Sorted, deduplicated."""
    CACHE.mkdir(parents=True, exist_ok=True)
    f = CACHE / f"{sym}_1min.npz"
    if f.exists():
        z = np.load(f)
        return {k: z[k] for k in ("m", "o", "h", "l", "c")}
    arr = np.load(ROOT / "Datas" / f"{sym}_1min_raw.npy", allow_pickle=True)
    m = (pd.DatetimeIndex(arr[:, 0]).asi8 // 60_000_000_000).astype(np.int64)
    o, h, l, c = (arr[:, i].astype(np.float64) for i in (1, 2, 3, 4))
    order = np.argsort(m, kind="stable")
    m, o, h, l, c = m[order], o[order], h[order], l[order], c[order]
    keep = np.concatenate([[True], np.diff(m) > 0])
    d = dict(m=m[keep], o=o[keep], h=h[keep], l=l[keep], c=c[keep])
    np.savez(f, **d)
    return d


# ─────────────────────────── TF bars + ATR ───────────────────────────
def wilder_atr(h, l, c, period=ATR_PERIOD):
    prev_c = np.concatenate([[c[0]], c[:-1]])
    tr = np.maximum(h - l, np.maximum(np.abs(h - prev_c), np.abs(l - prev_c)))
    atr = pd.Series(tr).ewm(alpha=1.0 / period, adjust=False).mean().to_numpy()
    atr[:period] = np.nan
    return atr


def tf_bars(p: dict, tf: int) -> dict:
    """Calendar-floor resample of the 1-min path. Returns open-time (minute int, multiple of tf), o/h/l/c, atr (bar's own, closed)."""
    if tf == 1:
        bo = p["m"]; o, h, l, c = p["o"], p["h"], p["l"], p["c"]
    else:
        key = (p["m"] // tf) * tf
        bo, starts = np.unique(key, return_index=True)
        o = p["o"][starts]
        h = np.maximum.reduceat(p["h"], starts)
        l = np.minimum.reduceat(p["l"], starts)
        ends = np.concatenate([starts[1:], [len(key)]]) - 1
        c = p["c"][ends]
    return dict(bo=bo, o=o, h=h, l=l, c=c, atr=wilder_atr(h, l, c))


# ─────────────────────────── W1 dev segments ───────────────────────────
def load_segments() -> pd.DataFrame:
    d = build_segments_full()
    d = d[d.ts + pd.Timedelta(hours=24) <= SEG_DEV_END].reset_index(drop=True)
    d["s0"] = (d.ts.astype("int64") // 60_000_000_000 + BAR_OFFSET_MIN).astype(np.int64)   # segment start minute (close of bar ts)
    prev = d.groupby("sym").sig1.shift(1).fillna(0.0)
    d["core_net_maker"] = d.sig1 * d.seg_fwd - (d.sig1 - prev).abs() * MAKER
    d["year"] = d.ts.dt.year
    return d


def segment_matrix(seg_sym: pd.DataFrame, bars: dict, tf: int):
    """For one symbol and TF: (C matrix n_seg x n, atr0 vector, keep mask). C[i, j] = close of TF bar j of segment i
    (open time s0 + j*tf). atr0 = ATR of the last TF bar closed at or before s0. Segments with any missing bar or NaN ATR
    are dropped (keep=False)."""
    n = SEG_MIN // tf
    s0 = seg_sym.s0.to_numpy()
    bo = bars["bo"]
    first = np.searchsorted(bo, s0)                                   # index of bar with open == s0 (if present)
    want = s0[:, None] + np.arange(n)[None, :] * tf                   # (n_seg, n) expected open times
    idx = first[:, None] + np.arange(n)[None, :]
    ok = idx[:, -1] < len(bo)
    idx_c = np.minimum(idx, len(bo) - 1)
    ok &= (bo[idx_c] == want).all(axis=1)
    prev_bar = first - 1                                              # last bar with open < s0 -> closed at <= s0
    ok &= prev_bar >= 0
    atr0 = np.where(prev_bar >= 0, bars["atr"][np.maximum(prev_bar, 0)], np.nan)
    ok &= np.isfinite(atr0)
    C = bars["c"][idx_c]
    return C, atr0, ok


# ─────────────────────────── overlay state machines ───────────────────────────
def overlay_pb(Y: np.ndarray, thr: np.ndarray) -> np.ndarray:
    """Pullback arm. Y (n_seg, n) = v*(C_j - C_0); thr (n_seg,). on_j <=> within the current drawdown episode
    (since the last running high) dd has reached thr at some i <= j; off when a new running high is made (dd == 0).
    Returns A (n_seg, n) in {0, 1} (unit state; caller scales by +-0.5). A[:, -1] forced 0 (segment end)."""
    n_seg, n = Y.shape
    M = np.maximum.accumulate(Y, axis=1)
    dd = M - Y
    j = np.arange(n)[None, :]
    new_high = dd <= 0.0
    epi_start = np.maximum.accumulate(np.where(new_high, j, 0), axis=1)
    hit = dd >= thr[:, None]
    last_hit = np.maximum.accumulate(np.where(hit, j, -1), axis=1)
    A = (last_hit >= epi_start).astype(np.float64)
    A[:, -1] = 0.0
    return A


def overlay_bo(Y: np.ndarray, thr: np.ndarray) -> np.ndarray:
    """Breakout arm with trailing stop, vectorised across segments, looped over bars.
    off -> on when y - ref_min >= thr (ref_min = running min since the last stop-out / segment start);
    on -> off when run_max - y >= thr (run_max = running max since entry); on stop-out ref_min resets to y."""
    n_seg, n = Y.shape
    A = np.zeros((n_seg, n))
    on = np.zeros(n_seg, dtype=bool)
    ref_min = Y[:, 0].copy()
    run_max = np.full(n_seg, -np.inf)
    for j in range(n - 1):
        y = Y[:, j]
        was_on = on.copy()
        # on-state: update trailing max, check stop
        run_max = np.where(was_on, np.maximum(run_max, y), run_max)
        stop = was_on & (run_max - y >= thr)
        on = np.where(stop, False, on)
        ref_min = np.where(stop, y, ref_min)
        # off-state (before this bar): update ref_min, check trigger
        off = ~was_on
        ref_min = np.where(off, np.minimum(ref_min, y), ref_min)
        trig = off & (y - ref_min >= thr)
        on = np.where(trig, True, on)
        run_max = np.where(trig, y, run_max)
        A[:, j] = on
    A[:, -1] = 0.0
    return A


def legs(A: np.ndarray) -> np.ndarray:
    """Number of unit legs per segment: |Δa| summed, including entry from 0 and forced exit at the end."""
    Ap = np.concatenate([np.zeros((A.shape[0], 1)), A], axis=1)
    return np.abs(np.diff(Ap, axis=1)).sum(axis=1)


def shift_gross_all(A: np.ndarray, R: np.ndarray) -> np.ndarray:
    """G[i, s] = sum_j R[i, j] * A[i, (j - s) mod m]  for all circular shifts s (s = 0 is the actual overlay)."""
    m = R.shape[1]
    FA = np.fft.rfft(A, axis=1); FR = np.fft.rfft(R, axis=1)
    return np.fft.irfft(FR * np.conj(FA), n=m, axis=1)


def md(df: pd.DataFrame, index: bool = False, nd: int = 3) -> str:
    """Minimal markdown table (avoids the optional `tabulate` dependency)."""
    d = df.reset_index() if index else df
    cols = [str(c) for c in d.columns]
    def fmt(x):
        if isinstance(x, (float, np.floating)):
            return "nan" if not np.isfinite(x) else f"{x:.{nd}f}"
        return str(x)
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in d.iterrows():
        out.append("| " + " | ".join(fmt(x) for x in r.tolist()) + " |")
    return "\n".join(out)
