"""well_vol1 — shared layer for the short-horizon vol frontier well (spec: autoresearch/well_vol1/design.md, frozen 3b67bf0).

Zero RL, zero training-pipeline coupling, zero frozen read: every decision bar used has dec_time + 24h <= DEV_END (2024-12-11).
  * clocks    : "4h" (decision at 4h bar close, Datas/universal/{SYM}_4hour.npy) and "1h" (1h bar close, {SYM}_1hour.npy); C = bar Close
  * 1-min     : Datas/wsat1_cache/{SYM}_1min.npz via s6m_engine.load_1min, cut at DEV_END (minute open < DEV_END)
  * targets   : y_rv_t = log RV_fwd (sqrt of the sum of squared 1-min log returns over the next t minutes; NaN if > 10 % minutes missing)
                y_rng_t = 1[range_fwd_t / C >= u_t], range_fwd from the next t/bar clock bars (H max − L min), u_t = trailing 7-day median
                of the trailing t-range / C (42 × 4h bars or 168 × 1h bars) → base rate ≈ 0.5
  * ladder    : L0 persistence (log RV of the trailing t window), L1 HAR-RV (OLS on log RV: lag-t, 24h mean, w × 4h mean, w ∈ SLIDE),
                L2 HGB (wsw1 pyramid 51 cols + symbol one-hot; sub-arms +1m / +ivrv / N0 / PLANT), L3 Deribit DVOL implied
                (iv_t = DVOL/100 · sqrt(t_h / 8760), PIT = hourly bar ts + 1h <= dec_time; BTC / ETH from 2021-03-24 only)
  * carrier   : short-vol reverse bracket = OCO limit pair at C(1 ± g); first fill wins, other side cancelled; TP = limit back to C (maker),
                stop = s · g beyond the entry price (taker, market), expiry = 1-min close at t (taker); same-minute ties resolve stop first;
                g = k × trailing 42-bar median (H − L)/C of the g-clock (4h bars for arms "4h" / "H1", 1h bars for arm "H1n")
  * 4h book   : the same bracket judged on clock-bar H/L (surrogate layer; bias vs the 1-min engine reported on the real path)
  * surrogate : year-wise 7-day block bootstrap of clock bars (log return + intra-bar H/L/O ratios), g recomputed on the surrogate
  * folds     : valid starts 2021-01-01 / 2022-04-26 / 2023-08-19 (wsw1 cuts), purge 2 d + embargo 1 d (longest horizon 24h)
  * costs     : maker 2 / taker 7 bps per leg (BTC, ETH); other U9 symbols add ws1 slip_1M_bps to both legs (conservative)
Flag-gated, standalone; nothing in the training pipeline imports this file.
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tools" / "well_gen"))
import wsw1_common as W                                                    # noqa: E402
from wsw1_common import U9, load_bars, pyramid, block_bootstrap_path, md, WS1_SLIP   # noqa: E402,F401
from s6m_engine import load_1min                                           # noqa: E402

SPEC = "3b67bf0"
OUTD = ROOT / "autoresearch" / "well_vol1"; REP = OUTD / "reports"; CACHE = REP / "cache"
DEV_END = pd.Timestamp("2024-12-11"); STAT_START = pd.Timestamp("2020-01-01")
DEV_END_MIN = int(DEV_END.value // 60_000_000_000)
FOLD_CUTS = [pd.Timestamp("2021-01-01"), pd.Timestamp("2022-04-26"), pd.Timestamp("2023-08-19")]
PURGE = pd.Timedelta(days=2) + pd.Timedelta(days=1)
YEARS = [2020, 2021, 2022, 2023, 2024]
MAKER, TAKER = 2.0 / 1e4, 7.0 / 1e4
K_LIST = [0.5, 1.0, 1.5]; S_LIST = [2, 1]; Q_LIST = [0.7, 0.8, 0.9]; SLIDE = [20, 60, 120, 180, 240]
N_NOISE = 6
BAR_MIN = {"4h": 240, "1h": 60}
T_H = {"4h": [4, 24], "1h": [1, 4]}                                     # P0 ladder horizons per clock
TRAIL = {"4h": 42, "1h": 168}                                           # 7-day trailing window in bars
ARMS = {"4h": dict(clock="4h", g_clock="4h", t_h=[4, 24]),              # main arm
        "H1": dict(clock="1h", g_clock="4h", t_h=[4]),                  # 1h clock, 4h geometry (single-variable: decision frequency)
        "H1n": dict(clock="1h", g_clock="1h", t_h=[1, 4])}               # 1h clock, 1h geometry (geometry changed together)
COST = {s: dict(maker=(2.0 + (0.0 if s in ("BTCUSDT", "ETHUSDT") else WS1_SLIP[s])) / 1e4,
                taker=(7.0 + (0.0 if s in ("BTCUSDT", "ETHUSDT") else WS1_SLIP[s])) / 1e4) for s in U9}
BE = ["BTCUSDT", "ETHUSDT"]
FEATS_1M = ["m1_rv_1h_24h", "m1_rv_30m_24h", "m1_jumps_4h"]
DVOL_FILE = ROOT / "Datas" / "external" / "wg12" / "c1_dvol_1h.parquet"


# ─────────────────────────── 1-min path (dev cut) ───────────────────────────
_P1 = {}
def path_1min(sym: str) -> dict:
    """1-min path cut at DEV_END (minute open < DEV_END) + cumulative sums of squared log returns (cs2[j] = Σ_{u<j} lr[u]²)."""
    if sym in _P1: return _P1[sym]
    p = load_1min(sym); keep = p["m"] < DEV_END_MIN
    d = {k: p[k][keep] for k in ("m", "o", "h", "l", "c")}
    lr = np.concatenate([[0.0], np.diff(np.log(d["c"]))]); d["lr"] = lr
    d["cs2"] = np.concatenate([[0.0], np.cumsum(lr * lr)]); d["cs1"] = np.concatenate([[0.0], np.cumsum(lr)])
    _P1[sym] = d; return d

def _idx(m, minute):
    """index of the first 1-min bar with open minute >= minute (bars i0..i1−1 cover [a, b) when i0 = _idx(a), i1 = _idx(b))."""
    return np.searchsorted(m, minute, side="left")

def window_rv(p, a_min, b_min, min_frac=0.9):
    """sqrt Σ lr² over 1-min bars with open in [a_min, b_min); NaN when fewer than min_frac of the minutes exist or the window exceeds the data."""
    a_min = np.asarray(a_min, np.int64); b_min = np.asarray(b_min, np.int64); m = p["m"]
    i0, i1 = _idx(m, a_min), _idx(m, b_min); n = i1 - i0; need = (b_min - a_min) * min_frac
    ok = (n >= need) & (b_min <= m[-1] + 1)
    rv = np.sqrt(np.maximum(p["cs2"][i1] - p["cs2"][i0], 0.0))
    return np.where(ok, rv, np.nan), n


# ─────────────────────────── clock frame (labels, trailing quantities, HAR lags) ───────────────────────────
def clock_frame(sym: str, clock: str, bars: pd.DataFrame | None = None, p: dict | None = None) -> pd.DataFrame:
    """One row per clock bar (dec_time = bar close). Columns: sym, ts, dec_time, dec_min, C, year, bar_range, rv_bar (1-min RV of the bar),
    for t in T_H[clock]: y_rv_{t} (log RV_fwd), rng_fwd_{t} (range / C over the next tb bars), u_{t}, y_rng_{t}, rv_trail_{t} (log), u_rv_{t} (log),
    x24_{t}, xw{w}_{t} (HAR lags on the t scale), plus rv168 (trailing 168h RV), prev_range (last bar (H−L)/C), g_med (trailing median bar range / C)."""
    b = load_bars(sym, clock) if bars is None else bars; p = path_1min(sym) if p is None else p; bm = BAR_MIN[clock]; tr = TRAIL[clock]
    ts = b.index; dec = b.close_time; dec_min = (dec.astype("int64") // 60_000_000_000).to_numpy(); open_min = dec_min - bm
    O, H, L, C = (b[k].to_numpy(float) for k in "ohlc"); N = len(C)
    rv_bar, n_bar = window_rv(p, open_min, dec_min)                       # per-bar RV (NaN if the bar has < 90 % minutes)
    rv2 = pd.Series(rv_bar ** 2)
    df = pd.DataFrame({"sym": sym, "ts": ts, "dec_time": dec.to_numpy(), "dec_min": dec_min, "C": C, "year": dec.dt.year.to_numpy(),
                       "bar_range": (H - L) / C, "rv_bar": rv_bar, "n_min_bar": n_bar}, index=dec)
    df["prev_range"] = df.bar_range.to_numpy()                            # last completed bar (known at dec_time)
    df["g_med"] = pd.Series((H - L) / C).rolling(tr, min_periods=tr).median().to_numpy()
    rv168 = np.sqrt(rv2.rolling(int(168 * 60 / bm), min_periods=int(168 * 60 / bm)).sum())
    df["rv168"] = np.log(rv168.to_numpy())
    bars24 = int(24 * 60 / bm)
    for t_h in T_H[clock]:
        tb = int(t_h * 60 / bm); tmin = t_h * 60
        y_rv, _ = window_rv(p, dec_min, dec_min + tmin); df[f"y_rv_{t_h}"] = np.log(y_rv)
        # forward range over the next tb clock bars (bar H / L), NaN if the window does not fit before DEV_END
        Hf = pd.Series(H[::-1]).rolling(tb, min_periods=tb).max().to_numpy()[::-1]; Lf = pd.Series(L[::-1]).rolling(tb, min_periods=tb).min().to_numpy()[::-1]
        rng_fwd = np.full(N, np.nan); rng_fwd[:N - tb] = (Hf[1:N - tb + 1] - Lf[1:N - tb + 1]) / C[:N - tb]
        fits = (np.arange(N) + tb) < N
        df[f"rng_fwd_{t_h}"] = np.where(fits, rng_fwd, np.nan)
        # trailing t-range (bars i−tb+1..i) and its 7-day median u_t
        Ht = pd.Series(H).rolling(tb, min_periods=tb).max().to_numpy(); Lt = pd.Series(L).rolling(tb, min_periods=tb).min().to_numpy()
        rng_tr = (Ht - Lt) / C; u = pd.Series(rng_tr).rolling(tr, min_periods=tr).median().to_numpy()
        df[f"u_{t_h}"] = u; df[f"y_rng_{t_h}"] = np.where(np.isfinite(df[f"rng_fwd_{t_h}"]) & np.isfinite(u), (df[f"rng_fwd_{t_h}"] >= u).astype(float), np.nan)
        # trailing RV on the t scale: lag-t (persistence), 24h mean, w × 4h mean (all normalised to a t-horizon std)
        def trail_log(Wb):
            s = rv2.rolling(Wb, min_periods=Wb).sum(); return np.log(np.sqrt(s * (tb / Wb))).to_numpy()
        df[f"rv_trail_{t_h}"] = trail_log(tb); df[f"x24_{t_h}"] = trail_log(bars24)
        for w in SLIDE: df[f"xw{w}_{t_h}"] = trail_log(int(w * 240 / bm))
        df[f"u_rv_{t_h}"] = pd.Series(df[f"rv_trail_{t_h}"]).rolling(tr, min_periods=tr).median().to_numpy()
    df["row"] = np.arange(N)
    num = df.columns.difference(["sym", "ts", "dec_time"]); df[num] = df[num].replace([np.inf, -np.inf], np.nan)   # log(0) windows (flat minutes) → NaN
    return df


def feats_1min(sym: str, dec_min: np.ndarray) -> pd.DataFrame:
    """Sub-arm +1m (L-W1R1-01 C6 subset, OHLC-only): rv_1h/24h, rv_30m/24h (log, scaled), jumps_4h (count of |lr| > 3σ_1min over the last 4h)."""
    p = path_1min(sym); m = p["m"]; cs2 = p["cs2"]; lr = p["lr"]
    hi = _idx(m, dec_min)                                                   # bars with open < dec (close <= dec)
    def back(k): return np.maximum(hi - k, 0)
    i24, i4, i1, i30 = back(1440), back(240), back(60), back(30)
    rv24 = cs2[hi] - cs2[i24]; rv1 = cs2[hi] - cs2[i1]; rv30 = cs2[hi] - cs2[i30]
    with np.errstate(divide="ignore", invalid="ignore"):
        f0 = np.log(rv1 / rv24 * 24.0); f1 = np.log(rv30 / rv24 * 48.0)
    sig = np.sqrt(rv24 / 1440.0); jumps = np.full(len(hi), np.nan)
    for j, (a, bb) in enumerate(zip(i4, hi)):
        if bb - a >= 200 and np.isfinite(sig[j]) and sig[j] > 0: jumps[j] = float((np.abs(lr[a:bb]) > 3.0 * sig[j]).sum())
    X = pd.DataFrame({FEATS_1M[0]: f0, FEATS_1M[1]: f1, FEATS_1M[2]: jumps})
    X[hi < 1441] = np.nan; X = X.replace([np.inf, -np.inf], np.nan)
    return X


# ─────────────────────────── DVOL (L3) ───────────────────────────
_DV = {}
def dvol_series(cur: str) -> pd.DataFrame:
    """hourly DVOL bars (annualised %, bar open ts); pub = ts + 1h (bar complete). cur in {BTC, ETH}."""
    if cur in _DV: return _DV[cur]
    d = pd.read_parquet(DVOL_FILE); g = d[d.cur == cur].sort_values("ts").reset_index(drop=True)
    g["pub"] = g.ts + pd.Timedelta(hours=1); _DV[cur] = g; return g

def dvol_at(sym: str, dec_time: pd.DatetimeIndex):
    """→ (dvol_close (annualised %), pub_time) of the last hourly bar with pub <= dec_time; NaN / NaT outside BTC / ETH or before coverage."""
    n = len(dec_time); out = np.full(n, np.nan); pub_out = np.full(n, np.datetime64("NaT"), dtype="datetime64[ns]")
    if sym not in BE: return out, pub_out
    g = dvol_series("ETH" if sym == "ETHUSDT" else "BTC"); pub = g.pub.to_numpy(); j = np.searchsorted(pub, dec_time.to_numpy(), side="right") - 1; ok = j >= 0
    out[ok] = g.close.to_numpy()[j[ok]]; pub_out[ok] = pub[j[ok]]
    return out, pub_out

def iv_log(dvol_pct: np.ndarray, t_h: float) -> np.ndarray:
    """log of the DVOL-implied std over a t_h-hour horizon: DVOL/100 · sqrt(t_h / (365·24))."""
    with np.errstate(divide="ignore", invalid="ignore"): return np.log(dvol_pct / 100.0 * np.sqrt(t_h / 8760.0))


# ─────────────────────────── short-vol reverse bracket: 1-min OCO engine ───────────────────────────
def bracket_1min(p: dict, dec_min: np.ndarray, C: np.ndarray, g: np.ndarray, t_min: int, s: float, side: np.ndarray | None = None):
    """OCO limit pair at C(1 ± g) placed at dec_min, live for t_min minutes (1-min bars with open in [dec_min, dec_min + t_min)).
    Fill = strict crossing (buy limit: low < level; sell limit: high > level); both in one minute → the unfavourable side (short if the minute
    closes >= C else long). TP = limit back to C (strict crossing), stop = entry · (1 ∓ s·g) touched (market), stop checked first within a minute
    (entry minute included); expiry = last minute close. side (optional, ±1 / 0): arm only the buy limit (+1) or only the sell limit (−1).
    Returns dict of arrays: pos (+1 long / −1 short / 0 none), kind (0 none, 1 TP, 2 stop, 3 expiry), gross (return units, unit notional),
    adverse_bps (side · (fill-minute close / entry − 1) · 1e4), entry_i / exit_i (1-min indices), hold_min, ok (window fits)."""
    m, h, l, c = p["m"], p["h"], p["l"], p["c"]; n = len(dec_min)
    pos = np.zeros(n, int); kind = np.zeros(n, int); gross = np.full(n, np.nan); adv = np.full(n, np.nan)
    ei = np.full(n, -1); xi = np.full(n, -1); hold = np.full(n, np.nan); ok = np.zeros(n, bool); Ea = np.full(n, np.nan)
    side = np.zeros(n, int) if side is None else np.asarray(side, int)
    i0s = _idx(m, dec_min); i1s = _idx(m, dec_min + t_min); need = t_min * 0.9
    for q in range(n):
        i0, i1 = i0s[q], i1s[q]
        if i1 - i0 < need or dec_min[q] + t_min > m[-1] + 1 or not np.isfinite(g[q]) or g[q] <= 0: continue
        ok[q] = True; C0 = C[q]; gq = g[q]; hh, ll, cc = h[i0:i1], l[i0:i1], c[i0:i1]
        up, dn = C0 * (1 + gq), C0 * (1 - gq)
        mu = hh > up if side[q] != 1 else np.zeros(len(hh), bool); md_ = ll < dn if side[q] != -1 else np.zeros(len(ll), bool)
        iu = int(np.argmax(mu)) if mu.any() else -1; idn = int(np.argmax(md_)) if md_.any() else -1
        if iu < 0 and idn < 0: continue
        if iu >= 0 and idn >= 0 and iu == idn: D = -1 if cc[iu] >= C0 else 1; ie = iu
        elif idn < 0 or (iu >= 0 and iu < idn): D, ie = -1, iu
        else: D, ie = 1, idn
        E = up if D == -1 else dn
        stop_lvl = E * (1 + s * gq) if D == -1 else E * (1 - s * gq)
        h2, l2, c2 = hh[ie:], ll[ie:], cc[ie:]
        ms = (h2 >= stop_lvl) if D == -1 else (l2 <= stop_lvl); mt = (l2 < C0) if D == -1 else (h2 > C0)
        js = int(np.argmax(ms)) if ms.any() else -1; jt = int(np.argmax(mt)) if mt.any() else -1
        if js >= 0 and (jt < 0 or js <= jt): X, kd, jx = stop_lvl, 2, js
        elif jt >= 0: X, kd, jx = C0, 1, jt
        else: X, kd, jx = c2[-1], 3, len(c2) - 1
        pos[q] = D; kind[q] = kd; gross[q] = D * (X / E - 1.0); adv[q] = D * (cc[ie] / E - 1.0) * 1e4; Ea[q] = E
        ei[q] = i0 + ie; xi[q] = i0 + ie + jx; hold[q] = jx + 1
    return dict(pos=pos, kind=kind, gross=gross, adverse_bps=adv, entry_i=ei, exit_i=xi, hold_min=hold, ok=ok, E=Ea)


def net_of(res: dict, cost_maker: float, cost_taker: float) -> np.ndarray:
    """net return per placed bracket (NaN where not filled): entry maker + TP maker / stop-expiry taker."""
    exit_cost = np.where(res["kind"] == 1, cost_maker, cost_taker)
    return np.where(res["pos"] != 0, res["gross"] - cost_maker - exit_cost, np.nan)


def daily_pnl(p: dict, res: dict, net: np.ndarray) -> pd.Series:
    """unit-notional per-bracket P&L attributed by mark-to-market at UTC midnight boundaries (1-min close vs entry price); entry cost on the
    entry day, exit cost + remainder on the exit day. Same-day brackets land entirely on that day. Returns a daily Series (UTC days)."""
    m, c = p["m"], p["c"]; filled = np.where(res["pos"] != 0)[0]; acc = {}
    if len(filled) == 0: return pd.Series(dtype=float)
    day_e = m[res["entry_i"][filled]] // 1440; day_x = m[res["exit_i"][filled]] // 1440; one = day_e == day_x
    for q, d in zip(filled[one], day_e[one]): acc[d] = acc.get(d, 0.0) + net[q]
    for q, d0, d1 in zip(filled[~one], day_e[~one], day_x[~one]):
        D = res["pos"][q]; E = res["E"][q]; assigned = 0.0; prev = E
        for d in range(d0 + 1, d1 + 1):                                   # boundaries at the start of days d0+1 .. d1
            jb = _idx(m, d * 1440) - 1; cb = c[max(jb, 0)]; v = D * (cb / prev - 1.0); acc[d - 1] = acc.get(d - 1, 0.0) + v; assigned += v; prev = cb
        acc[d1] = acc.get(d1, 0.0) + (net[q] - assigned)
    ser = pd.Series(acc); ser.index = pd.to_datetime(ser.index.to_numpy() * 1440 * 60, unit="s")
    return ser.sort_index()


# ─────────────────────────── bracket on clock bars (4h accounting; surrogate layer) ───────────────────────────
def bracket_bars(O, H, L, C, g, tb: int, s: float, entry_tp: str = "none"):
    """Same OCO reverse bracket judged on clock bars i+1..i+tb (H / L only). Entry bar: both sides touched → unfavourable (short if bar close >= C).
    Stop checked before TP within a bar, entry bar included for the stop. entry_tp = "none" (default, pessimistic: a TP touch cannot be ordered
    after the entry inside the entry bar because the bar opens near C, so no TP on the entry bar) or "same_bar" (optimistic: TP allowed on the
    entry bar after the stop check). Expiry at the close of bar i+tb. Returns pos / kind / gross (NaN = no fill)."""
    N = len(C); K = np.arange(N); pos = np.zeros(N, int); kind = np.zeros(N, int); gross = np.full(N, np.nan)
    up, dn = C * (1 + g), C * (1 - g); entered = np.zeros(N, bool); alive = np.zeros(N, bool); E = np.full(N, np.nan); stop_lvl = np.full(N, np.nan)
    fits = (K + tb) < N
    for k in range(1, tb + 1):
        j = np.minimum(K + k, N - 1); okk = fits & np.isfinite(g) & (g > 0)
        Hj, Lj, Cj = H[j], L[j], C[j]
        ne = okk & ~entered
        tu, td = ne & (Hj > up), ne & (Lj < dn); both = tu & td
        D = np.where(both, np.where(Cj >= C, -1, 1), np.where(tu, -1, 1)); ent = tu | td
        pos[ent] = D[ent]; entered[ent] = True; alive[ent] = True
        E[ent] = np.where(D[ent] == -1, up[ent], dn[ent]); stop_lvl[ent] = E[ent] * (1 - pos[ent] * s * g[ent])            # short: E(1+sg) ; long: E(1−sg)
        act = alive & okk
        hs = act & np.where(pos == -1, Hj >= stop_lvl, Lj <= stop_lvl)
        gross[hs] = pos[hs] * (stop_lvl[hs] / E[hs] - 1.0); kind[hs] = 2; alive[hs] = False
        act2 = act & ~hs & (np.ones(N, bool) if entry_tp == "same_bar" else ~ent)
        ht = act2 & np.where(pos == -1, Lj < C, Hj > C)
        gross[ht] = pos[ht] * (C[ht] / E[ht] - 1.0); kind[ht] = 1; alive[ht] = False
    exp_ = alive & fits
    Cx = C[np.minimum(K + tb, N - 1)]
    gross[exp_] = pos[exp_] * (Cx[exp_] / E[exp_] - 1.0); kind[exp_] = 3
    return dict(pos=pos, kind=kind, gross=gross)


def block_bootstrap_bars(bars: pd.DataFrame, rng: np.random.Generator, block: int):
    """Year-wise 7-day block bootstrap of clock bars: blocks of (log return, H/C, L/C, O/C) chained from the real first close. Returns O, H, L, C arrays."""
    lc = np.log(bars.c.to_numpy(float)); r = np.diff(lc, prepend=lc[0]); hr = (bars.h / bars.c).to_numpy(float); lr_ = (bars.l / bars.c).to_numpy(float); orr = (bars.o / bars.c).to_numpy(float)
    yrs = bars.index.year.to_numpy(); out_r = np.empty(len(lc)); out_h = np.empty(len(lc)); out_l = np.empty(len(lc)); out_o = np.empty(len(lc))
    for y in np.unique(yrs):
        ix = np.where(yrs == y)[0]; n = len(ix); nb = int(np.ceil(n / block)); starts = ix[0] + rng.integers(0, max(n - block, 1), size=nb)
        pick = np.concatenate([np.arange(st, st + block) for st in starts])[:n]; pick = np.minimum(pick, ix[-1])
        out_r[ix] = r[pick]; out_h[ix] = hr[pick]; out_l[ix] = lr_[pick]; out_o[ix] = orr[pick]
    C = np.exp(lc[0] + np.cumsum(out_r) - out_r[0])
    return C * out_o, C * out_h, C * out_l, C


# ─────────────────────────── folds ───────────────────────────
def fold_masks(dec_time: pd.Series):
    """→ list of (train_mask, valid_mask, cut, end): train dec_time <= cut − 3 d (purge 2 d + embargo 1 d); valid cut <= dec_time < end."""
    out = []
    for k, cut in enumerate(FOLD_CUTS):
        end = FOLD_CUTS[k + 1] if k + 1 < len(FOLD_CUTS) else DEV_END
        tr = (dec_time <= cut - PURGE).to_numpy(); va = ((dec_time >= cut) & (dec_time < end)).to_numpy()
        out.append((tr, va, cut, end))
    return out


def g_for_arm(arm: str, sym: str, dec_time: pd.DatetimeIndex, k: float) -> np.ndarray:
    """bracket half-width g = k × trailing 42-bar median (H−L)/C of the arm's g-clock, PIT (last g-clock bar with close_time <= dec_time)."""
    gc = ARMS[arm]["g_clock"]; b = load_bars(sym, gc); med = pd.Series((b.h - b.l) / b.c).rolling(TRAIL[gc], min_periods=TRAIL[gc]).median()
    ser = pd.Series(med.to_numpy(), index=b.close_time.to_numpy()).sort_index()
    j = np.searchsorted(ser.index.to_numpy(), dec_time.to_numpy(), side="right") - 1
    out = np.full(len(dec_time), np.nan); ok = j >= 0; out[ok] = ser.to_numpy()[j[ok]]
    return k * out


def sharpe_daily(x: pd.Series) -> float:
    x = x.dropna(); return float(x.mean() / x.std() * np.sqrt(365)) if len(x) > 10 and x.std() > 0 else np.nan


def block_boot_delta(a: pd.Series, b: pd.Series, rng, n: int = 1000, block: int = 7) -> np.ndarray:
    """paired 7-day block bootstrap of ΔSharpe(b − a) on two aligned daily series."""
    idx = np.arange(len(a)); nb = int(np.ceil(len(a) / block)); out = np.empty(n); av, bv = a.to_numpy(), b.to_numpy()
    for q in range(n):
        st = rng.integers(0, max(len(a) - block, 1), nb); ii = np.concatenate([idx[s:s + block] for s in st])[:len(a)]
        xa, xb = av[ii], bv[ii]
        sa = xa.mean() / xa.std() * np.sqrt(365) if xa.std() > 0 else np.nan; sb = xb.mean() / xb.std() * np.sqrt(365) if xb.std() > 0 else np.nan
        out[q] = sb - sa
    return out


# ─────────────────────────── cached pooled frames ───────────────────────────
def build_clock(clock: str, force: bool = False) -> pd.DataFrame:
    """U9 pooled clock frame (labels, trailing, HAR lags, pyramid, +1m, DVOL) restricted to dec_time >= STAT_START and dec_time + 24h <= DEV_END. Cached as parquet."""
    CACHE.mkdir(parents=True, exist_ok=True); f = CACHE / f"frame_{clock}.parquet"
    if f.exists() and not force: return pd.read_parquet(f)
    frames = []
    for s in U9:
        d = clock_frame(s, clock)
        keep = (d.dec_time >= STAT_START) & (d.dec_time + pd.Timedelta(hours=24) <= DEV_END)
        d = d[keep.to_numpy()]
        X = pyramid(s, pd.DatetimeIndex(d.index)); X.index = d.index
        M = feats_1min(s, d.dec_min.to_numpy()); M.index = d.index
        dv, pub = dvol_at(s, pd.DatetimeIndex(d.index)); d["dvol"] = dv; d["dvol_pub"] = pub
        frames.append(pd.concat([d, X, M], axis=1))
    DF = pd.concat(frames, ignore_index=True).sort_values(["dec_time", "sym"]).reset_index(drop=True)
    DF.to_parquet(f); return DF


PYR_COLS = None
def pyramid_cols(DF: pd.DataFrame):
    return [c for c in DF.columns if any(c.startswith(p) for p in ("1h_", "4h_", "1D_", "1W_", "vr_"))]


# ─────────────────────────── readout (shared by P0 / P2 LOSO) ───────────────────────────
def fit_clf(Xtr, ytr, seed=0, fast=False):
    """HGB classifier (probe_three_arm.hgb) on the chronologically first 85 % of train rows, binary temperature fitted on the last 15 %
    (calibration slice). Returns (pred_fn → calibrated P(y=1), p_cal) or (None, None) when degenerate. Identical to the wsw1 P2 readout."""
    from sklearn.metrics import log_loss
    from tools.xasset_daily.probe_three_arm import hgb
    n = len(ytr); cut = int(n * 0.85); fi, ci = np.arange(cut), np.arange(cut, n)
    if ytr[fi].sum() < 50 or (1 - ytr[fi]).sum() < 50 or len(ci) < 100: return None, None
    clf = hgb(seed, fast).fit(Xtr[fi], ytr[fi])
    def raw(X): return np.clip(clf.predict_proba(X)[:, 1], 1e-6, 1 - 1e-6)
    lp = np.log(raw(Xtr[ci]) / (1 - raw(Xtr[ci]))); yc = ytr[ci]; taus = np.exp(np.linspace(np.log(0.5), np.log(20.0), 25))
    def ll(tau): return log_loss(yc, 1 / (1 + np.exp(-lp / tau)), labels=[0, 1]) if 0 < yc.mean() < 1 else 9.0
    tau = taus[int(np.argmin([ll(t) for t in taus]))]
    pred = lambda X: 1 / (1 + np.exp(-np.log(raw(X) / (1 - raw(X))) / tau))
    return pred, pred(Xtr[ci])


def l2_feature_sets(DF: pd.DataFrame, t_first: int, clock: str):
    """→ dict variant → column list (L2 / L2+1m / L2+ivrv / N0); adds oh_*, N0_*, ivrv columns to DF in place (same construction as P0)."""
    PYR = pyramid_cols(DF); OH = [f"oh_{s}" for s in U9]
    for s in U9: DF[f"oh_{s}"] = (DF.sym == s).astype(float)
    nz = np.random.default_rng(12345).standard_normal((len(DF), N_NOISE)); NOISE = [f"N0_{j}" for j in range(N_NOISE)]
    for j in range(N_NOISE): DF[f"N0_{j}"] = nz[:, j]
    bm = BAR_MIN[clock]; bars24 = int(24 * 60 / bm); tb0 = int(t_first * 60 / bm)
    DF["ivrv"] = iv_log(DF.dvol.to_numpy(), 24) - (DF[f"x24_{t_first}"].to_numpy() - 0.5 * np.log(tb0 / bars24))
    return {"L2": PYR + OH, "L2+1m": PYR + OH + FEATS_1M, "L2+ivrv": PYR + OH + ["ivrv"], "N0": PYR + OH + NOISE}
