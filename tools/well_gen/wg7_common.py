"""well_gen7 — shared data layer for the vol-state label well (spec: autoresearch/well_gen7/design.md, frozen b261ee0).

Everything here is dev-only (calendar day D <= 2024-12-10; W1 segments with ts + 24h <= 2024-12-11). Zero RL, zero frozen read.
  * daily panel     : tools/xasset_daily/build_panel.py  panel_7d_s1 (9 pool coins, 14 own feats, Binance 1d close, fapi funding)
  * labels          : vs5  = log(RV_fwd5 / RV_60)  → fold-train terciles (probe side)      [primary, vol state]
                      rev24 / rev72 = W1 signal sign(r_168h) at D flips within the next 1 / 3 days (binary) [secondary]
  * scheduled flags : FOMC / CPI / NFP / Fed-board speeches / monthly expiry (last Friday) — ex-ante calendars, files in
                      autoresearch/event_news_probe/dates_*.txt (+ Datas/FOMC_events.csv); rows D are flagged by the
                      *calendar* offset D − E (PIT: all calendars are published ahead of time). CPI surprise is NOT used
                      (no PIT consensus archive available offline) — recorded in the P0 report.
  * W1 carrier      : tools/well_gen/wf1_run.build_segments_full (4H sign r168, reb 24h, U9, vol_size = clip(σ*/σ, .25, 1.5))
Flag-gated, standalone; nothing in the training pipeline imports this file.
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tools" / "xasset_daily")); sys.path.insert(0, str(ROOT / "tools" / "ssl_pretrain"))
from build_panel import load_panel, CRYPTO, PRICE_FEATS, DEV_END          # noqa: E402

OUTD = ROOT / "autoresearch" / "well_gen7"; EVD = ROOT / "autoresearch" / "event_news_probe"
NC = len(CRYPTO)
SEG_DEV_END = pd.Timestamp("2024-12-11")          # W1 segment discipline (ts + 24h <= this)
FOMC_HOUR_UTC = 18                                  # statement release (14:00 ET)

# ─────────────────────────── calendars ───────────────────────────
def _dates(name, col=0):
    out = []
    for ln in (EVD / name).read_text().splitlines():
        ln = ln.strip()
        if not ln or ln.startswith("#"): continue
        out.append(pd.Timestamp(ln.split()[col]))
    return sorted(set(out))

def load_calendars(dev_end=DEV_END.tz_localize(None)):
    fomc = pd.read_csv(ROOT / "Datas" / "FOMC_events.csv", parse_dates=["announce_date"])
    fomc = fomc[fomc.meeting_type == "scheduled"] if "meeting_type" in fomc else fomc
    cal = {
        "fomc": sorted(set(fomc.announce_date.dt.normalize())),
        "cpi": _dates("dates_cpi_bls.txt"), "nfp": _dates("dates_nfp_bls.txt"),
        "speech": _dates("dates_fed_board_speeches.txt"),
    }
    sp = [(pd.Timestamp(l.split()[0]), l.split()[1]) for l in (EVD / "dates_fed_board_speeches.txt").read_text().splitlines() if l.strip()]
    cal["powell"] = sorted({d for d, who in sp if who.lower() == "powell"})
    # monthly expiry: last Friday of each month (Deribit / CME), deterministic
    months = pd.period_range("2017-01", dev_end.to_period("M"), freq="M")
    cal["expiry"] = [m.to_timestamp(how="end").normalize() - pd.Timedelta(days=(m.to_timestamp(how="end").weekday() - 4) % 7) for m in months]
    raw_counts = {k: len(v) for k, v in cal.items()}
    cal = {k: [d for d in v if d <= dev_end] for k, v in cal.items()}
    return cal, raw_counts

FLAG_NAMES = ([f"fomc_rel{r:+d}" for r in range(-2, 3)] + [f"cpi_rel{r:+d}" for r in range(-1, 2)] + [f"nfp_rel{r:+d}" for r in range(-1, 2)]
              + ["speech_d0", "speech_d1", "powell_d0", "expiry_d0", "expiry_d1", "days_to_fomc", "days_since_fomc", "days_to_cpi", "days_to_nfp"])

def flag_matrix(days, cal):
    """(n_days, len(FLAG_NAMES)) float features; all derived from calendar offsets (ex-ante)."""
    d = pd.DatetimeIndex(days).tz_localize(None) if getattr(days, "tz", None) is not None else pd.DatetimeIndex(days)
    n = len(d); F = np.zeros((n, len(FLAG_NAMES)), np.float32); col = {f: i for i, f in enumerate(FLAG_NAMES)}
    def rel_onehot(key, rng_):
        ev = pd.DatetimeIndex(cal[key])
        for r in rng_:
            F[:, col[f"{key}_rel{r:+d}"]] = d.isin(ev + pd.Timedelta(days=r)).astype(np.float32)   # D − E = r
    rel_onehot("fomc", range(-2, 3)); rel_onehot("cpi", range(-1, 2)); rel_onehot("nfp", range(-1, 2))
    for key in ("speech", "powell", "expiry"):
        ev = pd.DatetimeIndex(cal[key]); F[:, col[f"{key}_d0"]] = d.isin(ev).astype(np.float32)
        if f"{key}_d1" in col: F[:, col[f"{key}_d1"]] = d.isin(ev + pd.Timedelta(days=1)).astype(np.float32)
    def dist(key, ahead=True, clip=45):
        ev = np.array(sorted(cal[key]), dtype="datetime64[D]"); dd = d.values.astype("datetime64[D]")
        if ahead:
            j = np.searchsorted(ev, dd, side="left"); j = np.minimum(j, len(ev) - 1); out = (ev[j] - dd).astype(int); out[out < 0] = clip
        else:
            j = np.searchsorted(ev, dd, side="right") - 1; out = np.where(j >= 0, (dd - ev[np.maximum(j, 0)]).astype(int), clip)
        return np.clip(out, 0, clip) / clip
    F[:, col["days_to_fomc"]] = dist("fomc"); F[:, col["days_since_fomc"]] = dist("fomc", ahead=False)
    F[:, col["days_to_cpi"]] = dist("cpi", clip=35); F[:, col["days_to_nfp"]] = dist("nfp", clip=35)
    return F

def fomc_window_mask(days, cal, rels=(-1, 0)):
    """Stratum 'fomc_window in' = D − E ∈ rels (default D−1, D0: the record's only distinguishable adverse window)."""
    d = pd.DatetimeIndex(days).tz_localize(None) if getattr(days, "tz", None) is not None else pd.DatetimeIndex(days)
    ev = pd.DatetimeIndex(cal["fomc"]); m = np.zeros(len(d), bool)
    for r in rels: m |= np.asarray(d.isin(ev + pd.Timedelta(days=r)))
    return m

# ─────────────────────────── labels ───────────────────────────
def vol_state_targets(close, h=5, w=60):
    """Continuous vs_h = log(RV_fwd_h / RV_w) per (day, asset). RV = std of daily log returns (ddof 0)."""
    lc = np.log(close); lr = np.diff(lc, axis=0, prepend=np.nan); n = lr.shape[0]
    rv_b = pd.DataFrame(lr).rolling(w, min_periods=w).std(ddof=0).values
    fwd = np.full_like(lr, np.nan)
    for t in range(n - h):
        seg = lr[t + 1:t + 1 + h]
        if np.isfinite(seg).all(): fwd[t] = seg.std(axis=0, ddof=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.log(fwd / rv_b)

def reversal_targets(close, L=7, hs=(1, 3)):
    """W1 signal s_D = sign(log C_D − log C_{D−L}); rev_h[D] = 1 if s_{D+k} ≠ s_D for some k ≤ h (binary, NaN if unavailable)."""
    lc = np.log(close); r = lc - np.roll(lc, L, axis=0); r[:L] = np.nan; s = np.sign(r); n = len(s)
    out = {}
    for h in hs:
        y = np.full(s.shape, np.nan)
        for t in range(n - h):
            fut = s[t + 1:t + 1 + h]; ok = np.isfinite(s[t]) & (s[t] != 0) & np.isfinite(fut).all(0)
            y[t] = np.where(ok, (fut != s[t]).any(0).astype(float), np.nan)
        out[h] = y
    return out, s

def load_daily(grid="7d", shift=1):
    P = load_panel(grid, shift); days = P["days"]
    cal, raw = load_calendars()
    P["cal"], P["cal_raw_counts"] = cal, raw
    P["flags"] = flag_matrix(days, cal); P["fomc_in"] = fomc_window_mask(days, cal)
    P["vs5"] = vol_state_targets(P["close"], 5, 60)
    rev, s7 = reversal_targets(P["close"]); P["rev24"], P["rev72"], P["sign7"] = rev[1], rev[3], s7
    return P

# ─────────────────────────── W1 carrier (dev) ───────────────────────────
def load_w1_segments():
    from tools.well_gen.wf1_run import build_segments_full
    from tools.well_gen.wf1_funding_supp import load_funding, seg_funding_sum
    from tools.universal_probe.tsmom_scan import UNIVERSE9
    d = build_segments_full()
    d = d[d.ts + pd.Timedelta(hours=24) <= SEG_DEV_END].reset_index(drop=True)
    fs = np.empty(len(d)); fc = np.empty(len(d))
    for s, g in d.groupby("sym"):
        a, b = seg_funding_sum(pd.DatetimeIndex(g.ts), load_funding(s)); fs[g.index], fc[g.index] = a, b
    d["fund_sum"], d["fund_cnt"] = fs, fc
    d["day"] = d.ts.dt.floor("D")
    return d
