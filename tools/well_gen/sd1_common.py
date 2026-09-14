"""session_drift1 — shared data layer (spec: autoresearch/session_drift1/design.md). Zero RL / training / frozen read (dev <= 2024-12-10).
  * 1-min path : Datas/{SYM}_1min_raw.npy (Binance spot; Date = open time) -> minute-int cache Datas/wsat1_cache/{SYM}_1min.npz (shared with well_sat1)
  * sessions   : UTC-fixed ASIA 00-08 / EU 08-13:30 / US 13:30-20 / LATE 20-24 ; NY-clock US = 09:30-16:00 America/New_York
  * W1 segments: wf1_run.build_segments_full (dev)
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.well_gen.wf1_run import build_segments_full, MAKER, TAKER, sharpe        # noqa: E402,F401
from tools.universal_probe.tsmom_scan import UNIVERSE9                              # noqa: E402

OUTD = ROOT / "autoresearch" / "session_drift1"; REP = OUTD / "reports"
CACHE = ROOT / "Datas" / "wsat1_cache"
DEV_END = pd.Timestamp("2024-12-11")
MAIN_START = pd.Timestamp("2020-01-01")
SESS_UTC = {"ASIA": (0.0, 8.0), "EU": (8.0, 13.5), "US": (13.5, 20.0), "LATE": (20.0, 24.0)}   # hours, [start, end)


def load_1min(sym: str) -> dict:
    CACHE.mkdir(parents=True, exist_ok=True)
    f = CACHE / f"{sym}_1min.npz"
    if f.exists():
        z = np.load(f); return {k: z[k] for k in ("m", "o", "h", "l", "c")}
    arr = np.load(ROOT / "Datas" / f"{sym}_1min_raw.npy", allow_pickle=True)
    m = (pd.DatetimeIndex(arr[:, 0]).asi8 // 60_000_000_000).astype(np.int64)
    o, h, l, c = (arr[:, i].astype(np.float64) for i in (1, 2, 3, 4))
    order = np.argsort(m, kind="stable"); m, o, h, l, c = m[order], o[order], h[order], l[order], c[order]
    keep = np.concatenate([[True], np.diff(m) > 0])
    d = dict(m=m[keep], o=o[keep], h=h[keep], l=l[keep], c=c[keep]); np.savez(f, **d); return d


def hourly_close(sym: str) -> pd.Series:
    """Close at each UTC hour boundary H (close of the 1-min bar with open H-1min), dev only."""
    p = load_1min(sym)
    ts = pd.to_datetime(p["m"] * 60, unit="s")
    s = pd.Series(p["c"], index=ts)
    # close at boundary H := close of bar open H-1min -> shift index by +1 minute and keep whole hours
    s.index = s.index + pd.Timedelta(minutes=1)
    s = s[(s.index.minute == 0) & (s.index < DEV_END)]
    return s[~s.index.duplicated()]


def half_hour_close(sym: str) -> pd.Series:
    p = load_1min(sym)
    ts = pd.to_datetime(p["m"] * 60, unit="s") + pd.Timedelta(minutes=1)
    s = pd.Series(p["c"], index=ts)
    s = s[(s.index.minute.isin([0, 30])) & (s.index < DEV_END)]
    return s[~s.index.duplicated()]


def session_returns(sym: str, offset_h: float = 0.0, ny_clock: bool = False) -> pd.DataFrame:
    """Per-day session log returns (columns = sessions) from half-hour closes. offset_h rotates the UTC clock (null 1).
    ny_clock=True replaces US with 09:30-16:00 America/New_York (DST-aware) and leaves the other sessions UTC-fixed."""
    s = half_hour_close(sym); lc = np.log(s)
    idx = s.index
    if ny_clock:
        loc = idx.tz_localize("UTC").tz_convert("America/New_York")
        hod = loc.hour + loc.minute / 60.0
        us = (hod >= 9.5) & (hod < 16.0)
        day = pd.DatetimeIndex(loc.tz_localize(None)).floor("D")
        lab = np.where(us, "US", "OTHER")
    else:
        hod = ((idx.hour + idx.minute / 60.0 - offset_h) % 24.0)
        day = (idx - pd.Timedelta(hours=offset_h)).floor("D")
        lab = np.full(len(idx), "", dtype=object)
        for k, (a, b) in SESS_UTC.items():
            lab[(hod >= a) & (hod < b)] = k
    df = pd.DataFrame({"day": day, "lab": lab, "lc": lc.to_numpy()}, index=idx)
    # session return = log close at session end - log close at session start; approximate with first/last half-hour close in the session
    g = df.groupby(["day", "lab"]).lc.agg(["first", "last", "count"])
    r = (g["last"] - g["first"]).unstack("lab")
    return r
