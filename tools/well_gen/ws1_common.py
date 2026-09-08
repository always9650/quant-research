"""well_session1 — shared layer for the session-execution x density-hole well
(spec: autoresearch/well_session1/PROMPT_well_session1.md).

Dev-only (W1 segments ts + 24h <= 2024-12-11; 1-min series <= 2024-12-10 23:59). Zero RL,
zero training, zero frozen read. Flag-gated / standalone: nothing in the training pipeline
imports this file.

  * W1 segments   : wg7_common.load_w1_segments (wf1_run.build_segments_full, dev + funding)
                    decision wall-clock = ts + 4h (wc1 convention) -> hour phase in {0,4,8,12,16,20}
  * dual clock    : every hour-of-day reading is reported twice, indexed by UTC hour and by
                    America/New_York local hour (DST natural experiment, spec point 6)
  * bookDepth 1h  : Datas/external/ws1/c5_bookdepth_1h.parquet (ws1_fetch.py)
  * nulls         : circular shift of the hour-of-day profile + W1 rebalance-phase jitter
                    (L-WC1-01 methodology (iii))
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tools" / "well_gen"))
from tools.universal_probe.tsmom_scan import UNIVERSE9                                    # noqa: E402
from tools.well_gen.wf1_run import MAKER, TAKER, sharpe, L168, L720, H                     # noqa: E402

OUTD = ROOT / "autoresearch" / "well_session1"; REP = OUTD / "reports"
REP.mkdir(parents=True, exist_ok=True)
BD = ROOT / "Datas" / "external" / "ws1" / "c5_bookdepth_1h.parquet"
SEG_DEV_END = pd.Timestamp("2024-12-11")
DEV_END_MIN = pd.Timestamp("2024-12-10 23:59:00")
NY = "America/New_York"
H4 = pd.Timedelta(hours=4)
PHASES = (0, 4, 8, 12, 16, 20)
# ±1 % / ±5 % piecewise-linear book: price offset (in %) at cumulative notional q
BANDS = (1.0, 5.0)


# ─────────────────────────── clocks ───────────────────────────
def hour_index(ts, tz=None):
    """hour-of-day of a tz-naive UTC DatetimeIndex, optionally converted to `tz` first."""
    idx = pd.DatetimeIndex(ts)
    if tz is None:
        return idx.hour.to_numpy()
    return idx.tz_localize("UTC").tz_convert(tz).hour.to_numpy()


def is_dst(ts, tz=NY):
    """True where the tz-naive UTC timestamp falls in `tz`'s daylight-saving period."""
    idx = pd.DatetimeIndex(ts).tz_localize("UTC").tz_convert(tz)
    return np.asarray([t.dst() != pd.Timedelta(0) for t in idx])


def dst_transitions(tz=NY, lo="2020-01-01", hi="2024-12-11"):
    """UTC instants at which `tz` switches DST state (hourly resolution; spring / fall)."""
    d = pd.date_range(lo, hi, freq="h")
    s = is_dst(d, tz)
    ch = np.where(s[1:] != s[:-1])[0] + 1
    return pd.DataFrame({"utc": d[ch], "tz": tz, "to_dst": s[ch]})


# ─────────────────────────── W1 segments ───────────────────────────
_SEG = {}
def load_segments():
    """W1 dev segment table + decision wall-clock and its hour phase (UTC / NY)."""
    if "d" in _SEG: return _SEG["d"]
    from tools.well_gen.wg7_common import load_w1_segments
    d = load_w1_segments().sort_values(["sym", "ts"]).reset_index(drop=True)
    d["dec_time"] = d.ts + H4
    d["hour_utc"] = hour_index(d.dec_time)
    d["hour_ny"] = hour_index(d.dec_time, NY)
    d["dst"] = is_dst(d.dec_time)
    d["day"] = d.ts.dt.floor("D")
    _SEG["d"] = d
    return d


def w1_positions(d, use_size=True, use_agree=True, use_keep=False, cost=MAKER):
    """W1 overlay position / traded notional fraction per segment (wf1_run.arm_net semantics,
    keep off = the live W1v2 recipe minus the meta-keep leg, which needs a fitted model)."""
    pos = d.sig1.to_numpy().astype(float).copy()
    if use_agree: pos = np.where(d.sig1 == d.sig7, pos, 0.0)
    if use_size: pos = pos * d.vol_size.to_numpy()
    prev = d.assign(_p=pos).groupby("sym")._p.shift(1).fillna(0.0).to_numpy()
    turn = np.abs(pos - prev)
    net = pos * d.seg_fwd.to_numpy() - turn * cost
    return pos, turn, net


# ─────────────────────────── bookDepth ───────────────────────────
def load_bookdepth():
    """hourly bookDepth panel -> sym, hour(UTC), bid/ask notional per band, + clock columns."""
    b = pd.read_parquet(BD)
    b["hour"] = pd.to_datetime(b.hour)
    b = b[b.hour < SEG_DEV_END].reset_index(drop=True)
    b["hour_utc"] = b.hour.dt.hour
    b["hour_ny"] = hour_index(b.hour, NY)
    b["dst"] = is_dst(b.hour)
    return b


def slip_bps(Q, n1, n5):
    """Average taker concession vs mid (bps) for notional Q against a piecewise-linear book:
    density is uniform in price over [0, 1 %] holding n1, then uniform over (1 %, 5 %] holding
    n5 - n1.  f(q) = q/n1 %  for q <= n1;  1 + 4 (q-n1)/(n5-n1) %  beyond.  Returns NaN if the
    order would exhaust the +-5 % band (never happens at the clip sizes reported)."""
    Q = np.asarray(Q, float); n1 = np.asarray(n1, float); n5 = np.asarray(n5, float)
    out = np.full(np.broadcast(Q, n1, n5).shape, np.nan)
    ok = np.isfinite(n1) & np.isfinite(n5) & (n1 > 0) & (n5 > n1)
    inner = ok & (Q <= n1)
    out = np.where(inner, 100.0 * 0.5 * Q / np.where(n1 > 0, n1, np.nan), out)
    outer = ok & (Q > n1) & (Q <= n5)
    if np.any(outer):
        d = n5 - n1
        area = 0.5 * n1 + (Q - n1) * 1.0 + 4.0 * 0.5 * (Q - n1) ** 2 / np.where(d > 0, d, np.nan)  # in %*notional
        out = np.where(outer, 100.0 * area / np.where(Q > 0, Q, np.nan), out)
    return out


def hour_profile(b, clock="hour_utc", clip=1e6, side="both"):
    """per (sym, hour-of-day) median depth + slip_bps(clip). side in {bid, ask, both}."""
    cols = {"bid": ["bid1_med", "bid5_med"], "ask": ["ask1_med", "ask5_med"]}
    rows = []
    for sym, g in b.groupby("sym"):
        for h, gg in g.groupby(clock):
            rec = {"sym": sym, "hour": int(h), "n_obs": len(gg)}
            sl = []
            for sd in (("bid", "ask") if side == "both" else (side,)):
                n1, n5 = gg[cols[sd][0]].median(), gg[cols[sd][1]].median()
                rec[f"{sd}1"] = n1; rec[f"{sd}5"] = n5
                sl.append(float(slip_bps(clip, n1, n5)))
            rec["slip_bps"] = float(np.mean(sl)); rows.append(rec)
    return pd.DataFrame(rows)


# ─────────────────────────── nulls ───────────────────────────
def circular_shift_null(profile, stat_fn, n=24, rng=None):
    """profile: (n_sym, 24) hour-of-day cost matrix. Null = independent circular shift of each
    symbol's own curve (destroys the alignment between clock and cost, preserves curve shape)."""
    rng = rng or np.random.default_rng(0)
    P = np.asarray(profile, float); out = np.empty(n)
    for i in range(n):
        k = rng.integers(0, 24, size=P.shape[0])
        Q = np.stack([np.roll(P[j], int(k[j])) for j in range(P.shape[0])])
        out[i] = stat_fn(Q)
    return out


def phase_jitter_null(profile, phases_actual, stat_fn, n=200, rng=None):
    """Null over the 6 admissible W1 rebalance offsets: each symbol's phase set is shifted by
    4*r hours, r ~ U{0..5} (L-WC1-01 (iii): a clock arm's null must contain rebalance jitter)."""
    rng = rng or np.random.default_rng(0)
    P = np.asarray(profile, float); out = np.empty(n)
    for i in range(n):
        r = rng.integers(0, 6, size=P.shape[0])
        ph = [(np.asarray(phases_actual[j]) + 4 * int(r[j])) % 24 for j in range(P.shape[0])]
        out[i] = stat_fn(P, ph)
    return out


# ─────────────────────────── io ───────────────────────────
def write_tsv(rows, path):
    df = rows if isinstance(rows, pd.DataFrame) else pd.DataFrame(rows)
    df.to_csv(path, sep="\t", index=False); return df


def md(df, floatfmt=4):
    df = df.reset_index() if not isinstance(df.index, pd.RangeIndex) else df
    cols = list(df.columns)
    f = lambda v: (f"{v:.{floatfmt}f}" if isinstance(v, (float, np.floating)) else str(v))
    return "\n".join(["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
                     + ["| " + " | ".join(f(v) for v in r) + " |" for r in df.itertuples(index=False)])
