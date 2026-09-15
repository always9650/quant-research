"""well_carry1 — shared data layer for the funding carry / basis well (spec: autoresearch/well_carry1/design.md).

Zero RL, zero training, zero frozen read (dev <= 2024-12-10; W1 segments ts + 24h <= 2024-12-11; perp klines <= 2024-12).
  * W1 segments : wf1_run.build_segments_full (U9 x 4h spot grid, sig1, seg_fwd on spot)  + fund_sum / fund_cnt (wf1_funding_supp)
  * funding     : Datas/universal/funding_{SYM}.csv, 8h settlements (settle time index, rate per 8h)
  * perp 4h     : Datas/universal/perp4h_{SYM}.csv (wcr1_fetch), open_time index; perp seg_fwd = P[ts+24h]/P[ts] - 1
  * signal PIT  : fbar_k(ts) = mean of the last k settlements with settle time <= ts + 3h  (08:00 coincident settlement excluded)
Flag-gated, standalone; nothing in the training pipeline imports this file.
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.well_gen.wf1_run import build_segments_full, MAKER, TAKER, sharpe, SEG_PER_YEAR    # noqa: E402,F401
from tools.well_gen.wf1_funding_supp import load_funding, seg_funding_sum                      # noqa: E402
from tools.universal_probe.tsmom_scan import UNIVERSE9, load_close                             # noqa: E402

OUTD = ROOT / "autoresearch" / "well_carry1"
REP = OUTD / "reports"
DATA = ROOT / "Datas" / "universal"
SEG_DEV_END = pd.Timestamp("2024-12-11")
DEV_END = pd.Timestamp("2024-12-11")
KS = [1, 3, 9, 21]
NEUTRAL = 1e-4                                   # default funding 0.01% / 8h
SIG_LAG = pd.Timedelta(hours=3)                   # settlements with time <= ts + 3h are known at the ts+4h decision
FOLD_CUTS = [pd.Timestamp("2021-01-01"), pd.Timestamp("2022-04-26"), pd.Timestamp("2023-08-19"), SEG_DEV_END]   # wg8 cuts
SPOT_FEE = 10.0 / 1e4
SPOT_FEE_BNB = 7.5 / 1e4


# ─────────────────────────── perp klines ───────────────────────────
def load_perp(sym: str) -> pd.Series:
    f = DATA / f"perp4h_{sym}.csv"
    if not f.exists():
        return pd.Series(dtype=float)
    d = pd.read_csv(f, parse_dates=["open_time_utc"])
    return pd.Series(d.close.to_numpy(), index=pd.DatetimeIndex(d.open_time_utc), name=sym).sort_index()


# ─────────────────────────── funding signal ───────────────────────────
def fbar_at(dec_times: pd.DatetimeIndex, fund: pd.Series, k: int) -> np.ndarray:
    """Mean of the last k settled rates with settle time <= dec_time. NaN if fewer than k settlements."""
    ft = fund.index.to_numpy(); fv = fund.to_numpy()
    cum = np.concatenate([[0.0], np.cumsum(fv)])
    hi = np.searchsorted(ft, dec_times.to_numpy(), side="right")
    lo = hi - k
    out = np.full(len(dec_times), np.nan)
    ok = lo >= 0
    out[ok] = (cum[hi[ok]] - cum[lo[ok]]) / k
    return out


def shifted_funding(fund: pd.Series, rng, min_days: int = 30) -> pd.Series:
    """Circular shift of the rate values along the settlement grid by an offset >= min_days (null for signal alignment)."""
    n = len(fund); off = int(rng.integers(min_days * 3, n - min_days * 3))
    return pd.Series(np.roll(fund.to_numpy(), off), index=fund.index)


# ─────────────────────────── W1 dev segments + funding + perp ───────────────────────────
def load_segments(fund_override: dict | None = None) -> pd.DataFrame:
    d = build_segments_full()
    d = d[d.ts + pd.Timedelta(hours=24) <= SEG_DEV_END].sort_values(["sym", "ts"]).reset_index(drop=True)
    d["dec"] = d.ts + SIG_LAG
    d["day"] = d.ts.dt.floor("D"); d["year"] = d.ts.dt.year
    fund = fund_override or {s: load_funding(s) for s in UNIVERSE9}
    fs = np.empty(len(d)); fc = np.empty(len(d)); fb = {k: np.empty(len(d)) for k in KS}; pf = np.full(len(d), np.nan)
    for s, g in d.groupby("sym"):
        a, b = seg_funding_sum(pd.DatetimeIndex(g.ts), fund[s]); fs[g.index], fc[g.index] = a, b
        for k in KS:
            fb[k][g.index] = fbar_at(pd.DatetimeIndex(g.dec), fund[s], k)
        P = load_perp(s)
        if len(P):
            p0 = P.reindex(g.ts).to_numpy(); p1 = P.reindex(g.ts + pd.Timedelta(hours=24)).to_numpy()
            pf[g.index] = p1 / p0 - 1.0
    d["fund_sum"], d["fund_cnt"] = fs, fc
    for k in KS:
        d[f"fbar{k}"] = fb[k]
    d["seg_fwd_perp"] = pf
    prev = d.groupby("sym").sig1.shift(1).fillna(0.0)
    d["w1_net_mf"] = d.sig1 * d.seg_fwd - (d.sig1 - prev).abs() * MAKER - d.sig1 * d.fund_sum
    return d


def net_mf(seg: pd.DataFrame, pos: np.ndarray, price_col: str = "seg_fwd_perp", cost: float = MAKER) -> dict:
    """Segment-level accounting for a position vector: price leg, funding leg, cost leg (all per segment)."""
    prev = pd.Series(pos, index=seg.index).groupby(seg.sym).shift(1).fillna(0.0).to_numpy()
    price = pos * seg[price_col].fillna(0.0).to_numpy()
    fund = -pos * seg.fund_sum.to_numpy()
    c = -np.abs(pos - prev) * cost
    return dict(net=price + fund + c, price=price, fund=fund, cost=c)


def daily_basket(seg: pd.DataFrame, x: np.ndarray) -> pd.Series:
    return pd.Series(x, index=seg.index).groupby(seg.day).mean().sort_index()


def folds(seg: pd.DataFrame):
    """(train_mask, valid_mask, cut, end) x 3 — train strictly before the cut (purge 1 day)."""
    out = []
    for i in range(3):
        cut, end = FOLD_CUTS[i], FOLD_CUTS[i + 1]
        tr = (seg.ts + pd.Timedelta(hours=24) <= cut - pd.Timedelta(days=1)).to_numpy()
        va = ((seg.ts >= cut) & (seg.ts < end)).to_numpy()
        out.append((tr, va, cut, end))
    return out


def md(df: pd.DataFrame, index: bool = False, nd: int = 3) -> str:
    d = df.reset_index() if index else df
    cols = [str(c) for c in d.columns]
    def fmt(x):
        if isinstance(x, (float, np.floating)):
            return "nan" if not np.isfinite(x) else f"{x:.{nd}f}"
        return str(x)
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in d.iterrows():
        out.append("| " + " | ".join(fmt(v) for v in r.tolist()) + " |")
    return "\n".join(out)
