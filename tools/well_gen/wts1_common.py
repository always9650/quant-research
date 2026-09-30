"""well_trendsess1 — shared layer: trend (168h / 720h / agree, from closed 4h bars) x volume-defined hot / cold sessions x
Stage 6b entry sources (donch N20 / zz kz3 @15min) x exit families (he_W60 / he_W300 / tp1 / tp2 / mfe_W300).
Spec: autoresearch/well_trendsess1/design.md (frozen d5d2a36). Zero RL / training / frozen read (dev < 2024-12-11).

Conventions
  * 1-min path  : Datas/wsat1_cache/{SYM}_1min_ohlcv.npz (m = open-time minute int, o/h/l/c/v); Date = open time.
                  The npz must carry the sha256 of the Datas/{SYM}_1min_OHLCV.npy it was built from (HH-119); a
                  pre-HH-108 cache raises instead of being used silently.
  * trend       : Datas/universal/{SYM}_4hour.npy, index = open time; a 4h bar is *closed* at open + 240 min.
                  T(minute m) = trend of the last 4h bar closed at or before m (causal).
  * session     : per symbol, per UTC day, trailing 60-day (exclusive) mean volume per hour-of-day -> rank ->
                  hot = top 8 hours, cold = bottom 8, mid = rest. Class of a trade = class of its entry minute.
  * entries     : s6_ta_scanner.card_scan on calendar-floor 15min bars; 15min bar k confirmed at close -> executed at the
                  close of the next 1-min bar (e0 = close_idx[k] + 1). Greedy non-overlap per (src, W) on the *unfiltered*
                  rule stream; the trend filter is then a pure subset selection (so N1 is a re-selection, trades fixed).
  * accounting  : v * (ln C_exit - ln C_entry) in bps; 2 legs x MAKER 2 / TAKER 7 bps. Daily basket = per-symbol daily sum
                  of trade nets (0 on no-trade days) averaged across the symbols alive that day; Sharpe * sqrt(365).
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.mcts_oracle.s6_ta_scanner import card_scan, tf_resample, wilder_atr, BASE_PARAMS   # noqa: E402
from tools.universal_probe.tsmom_scan import UNIVERSE9                                         # noqa: E402
from tools.well_gen import ohlcv_npz                                                           # noqa: E402

OUTD = ROOT / "autoresearch" / "well_trendsess1"; REP = OUTD / "reports"
REP.mkdir(parents=True, exist_ok=True)
DATA_DIR = ROOT / "Datas"
CACHE = DATA_DIR / "wsat1_cache"
MAKER, TAKER = 2.0, 7.0                     # bps per leg
LOAD_START = pd.Timestamp("2019-09-01")     # warm-up for 60-day volume ranking / 15min scanner / 4h trend
STAT_START = pd.Timestamp("2020-01-01")
DEV_END = pd.Timestamp("2024-12-11")
L168, L720 = 42, 180                        # 4h bars
TF_MIN = 15
W60, W300 = 60, 300
TP_K = (1.0, 2.0)
N_HOT = 8
VOL_LOOKBACK_DAYS = 60
SESS_UTC = {"ASIA": (0.0, 8.0), "EU": (8.0, 13.5), "US": (13.5, 20.0), "LATE": (20.0, 24.0)}
TRENDS = ("T168", "Tagree", "T720")
SRCS = ("donch", "zz")
EXITS = ("he_W60", "he_W300", "tp1_W300", "tp2_W300")
MFE = "mfe_W300"
CLS = {0: "hot", 1: "cold", 2: "mid"}


def sharpe(x) -> float:
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    sd = x.std(ddof=1)
    return float(x.mean() / sd * np.sqrt(365.0)) if len(x) > 2 and sd > 1e-12 else np.nan


# ─────────────────────────── 1-min path ───────────────────────────
def load_1min(sym: str) -> dict:
    """npz 必須帶與現行 {SYM}_1min_OHLCV.npy 相符的 sha256，否則 raise（防線見 `ohlcv_npz`）。

    只讀不建：建檔者是 `w1r1_c6.load_1min_ohlcv()`。HH-108 重產來源後既有 npz 已與來源不符，
    沒有這道檢查的話本井會安靜地沿用舊值——與 `w1r1_c6` 共用同一套檢查，兩邊才不會一個 raise、
    一個安靜通過（HH-120 複驗點出的不對稱）。
    """
    p = ohlcv_npz.load_checked(ohlcv_npz.npz_path(CACHE, sym), ohlcv_npz.src_path(DATA_DIR, sym))
    m = p["m"].astype(np.int64)
    lo = int(LOAD_START.value // 60_000_000_000); hi = int(DEV_END.value // 60_000_000_000)
    k = (m >= lo) & (m < hi)
    return {q: p[q][k] for q in ohlcv_npz.PAYLOAD_KEYS}


def minute_frame(p: dict) -> dict:
    m = p["m"]
    day = m // 1440; hour = (m % 1440) // 60
    return dict(day=day, hour=hour, day0=int(day[0]))


# ─────────────────────────── trend ───────────────────────────
def trend_per_minute(sym: str, m: np.ndarray) -> dict:
    """T168 / T720 / Tagree at every minute of `m`, from the last 4h bar closed at or before that minute."""
    a = np.load(ROOT / "Datas" / "universal" / f"{sym}_4hour.npy")
    open_min = (a[:, 0].astype(np.int64) // 60); C = a[:, 4].astype(float)
    o = np.argsort(open_min, kind="stable"); open_min, C = open_min[o], C[o]
    close_min = open_min + 240
    n = len(C)
    t168 = np.zeros(n); t720 = np.zeros(n)
    t168[L168:] = np.sign(C[L168:] - C[:-L168]); t720[L720:] = np.sign(C[L720:] - C[:-L720])
    idx = np.searchsorted(close_min, m, side="right") - 1
    ok = idx >= 0; idx = np.maximum(idx, 0)
    T168 = np.where(ok, t168[idx], 0.0); T720 = np.where(ok, t720[idx], 0.0)
    Tagree = np.where(T168 == T720, T168, 0.0)
    return dict(T168=T168, T720=T720, Tagree=Tagree, close_min=close_min, C4=C)


# ─────────────────────────── sessions ───────────────────────────
def session_class_map(p: dict) -> tuple[np.ndarray, int]:
    """(n_days x 24) int8 class map {0 hot, 1 cold, 2 mid, -1 undefined} using trailing VOL_LOOKBACK_DAYS days (exclusive)."""
    fr = minute_frame(p); day = fr["day"] - fr["day0"]; hour = fr["hour"]
    nd = int(day.max()) + 1
    V = np.zeros((nd, 24)); np.add.at(V, (day, hour), p["v"])
    cnt = np.zeros((nd, 24)); np.add.at(cnt, (day, hour), 1.0)
    cs = np.cumsum(V, axis=0); cc = np.cumsum(cnt, axis=0)
    cmap = np.full((nd, 24), -1, dtype=np.int8)
    L = VOL_LOOKBACK_DAYS
    for d in range(L, nd):
        vol = cs[d - 1] - (cs[d - 1 - L] if d - 1 - L >= 0 else 0.0)
        n = cc[d - 1] - (cc[d - 1 - L] if d - 1 - L >= 0 else 0.0)
        if (n < 30 * L).any():                      # need >= half the minutes present in every hour
            continue
        mean = vol / n
        order = np.argsort(-mean, kind="stable")
        row = np.full(24, 2, dtype=np.int8); row[order[:N_HOT]] = 0; row[order[-N_HOT:]] = 1
        cmap[d] = row
    return cmap, fr["day0"]


def sess_utc_label(hour_float: np.ndarray) -> np.ndarray:
    lab = np.full(len(hour_float), "", dtype=object)
    for k, (a, b) in SESS_UTC.items():
        lab[(hour_float >= a) & (hour_float < b)] = k
    return lab


# ─────────────────────────── entries / trades ───────────────────────────
def rule_entries(p: dict, src: str):
    """15min canonical entries [(k_tf, dir)] + per-TF-bar close 1-min index + ATR15 (Wilder 20) per TF bar."""
    ts = (p["m"] * 60).astype("datetime64[s]")
    O, H, L, C, cidx = tf_resample(ts, p["o"], p["h"], p["l"], p["c"], TF_MIN)
    atr = wilder_atr(H, L, C)
    card, var = ("donch", "N20") if src == "donch" else ("zz", "kz3")
    _, entries = card_scan(card, var, O, H, L, C, atr, BASE_PARAMS)
    return entries, cidx, atr, C


def greedy(entries, cidx, n_min: int, W: int):
    """Greedy non-overlap on the unfiltered stream: keep an entry only if its exec bar is >= previous kept exit (e0 + W)."""
    kept = []; busy_until = -1
    for k, d in entries:
        e0 = cidx[k] + 1
        if e0 + W >= n_min: break
        if e0 < busy_until: continue
        kept.append((k, e0, d)); busy_until = e0 + W
    return kept


def trade_table(sym: str, p: dict, tr: dict, cmap: np.ndarray, day0: int) -> pd.DataFrame:
    lc = np.log(p["c"]); n = len(lc); fr = minute_frame(p)
    rows = []
    for src in SRCS:
        entries, cidx, atr15, C15 = rule_entries(p, src)
        for W in (W60, W300):
            for k, e0, d in greedy(entries, cidx, n, W):
                m = p["m"][e0]
                if m < STAT_START.value // 60_000_000_000: continue
                seg = d * (lc[e0 + 1:e0 + W + 1] - lc[e0]) * 1e4          # bps, u = e0+1..e0+W
                rec = dict(sym=sym, src=src, W=W, e0=e0, m=m, d=int(d),
                           day=int(fr["day"][e0]), hour=int(fr["hour"][e0]), minute=int(p["m"][e0] % 1440),
                           T168=tr["T168"][e0], T720=tr["T720"][e0], Tagree=tr["Tagree"][e0],
                           cls=int(cmap[fr["day"][e0] - day0, fr["hour"][e0]]),
                           he=float(seg[-1]), atr_bps=float(atr15[k] / C15[k] * 1e4))
                if W == W300:
                    rec["mfe"] = float(seg.max())
                    for kk in TP_K:
                        thr = kk * rec["atr_bps"]
                        hit = np.flatnonzero(seg >= thr)
                        rec[f"tp{int(kk)}"] = float(seg[hit[0]]) if len(hit) else float(seg[-1])
                        rec[f"tp{int(kk)}_hit"] = bool(len(hit))
                        rec[f"tp{int(kk)}_len"] = int(hit[0] + 1) if len(hit) else W
                rows.append(rec)
    df = pd.DataFrame(rows)
    df["year"] = pd.to_datetime(df.m * 60, unit="s").dt.year
    df["sess_utc"] = sess_utc_label(df.hour + df.minute % 60 / 60.0)
    return df


def sess_open_table(sym: str, p: dict, tr: dict, cmap: np.ndarray, day0: int) -> pd.DataFrame:
    """Hold the trend direction through every contiguous hot / cold hour-run; direction = T at run start (causal)."""
    fr = minute_frame(p); lc = np.log(p["c"]); m = p["m"]
    cls_min = cmap[fr["day"] - day0, fr["hour"]]
    rows = []
    # run boundaries where (day, class) changes
    key = (fr["day"] - day0) * 3 + np.where(cls_min >= 0, cls_min, 2)
    chg = np.flatnonzero(np.diff(key)) + 1
    starts = np.concatenate([[0], chg]); ends = np.concatenate([chg, [len(m)]]) - 1
    for s, e in zip(starts, ends):
        c = int(cls_min[s])
        if c not in (0, 1) or e <= s or m[s] < STAT_START.value // 60_000_000_000: continue
        # require the run to be a whole hour-run with no minute gaps > 5
        if (m[e] - m[s]) < 55: continue
        for tn in TRENDS:
            d = tr[tn][s]
            if d == 0: continue
            rows.append(dict(sym=sym, src="sess_open", trend=tn, cls=c, e0=s, m=m[s], d=int(d), day=int(fr["day"][s]),
                             hour=int(fr["hour"][s]), len_min=int(m[e] - m[s]), he=float(d * (lc[e] - lc[s]) * 1e4)))
    df = pd.DataFrame(rows)
    if len(df): df["year"] = pd.to_datetime(df.m * 60, unit="s").dt.year
    return df


# ─────────────────────────── basket statistics ───────────────────────────
def daily_basket(net: np.ndarray, day: np.ndarray, sym: np.ndarray, alive: pd.DataFrame) -> pd.Series:
    """net per trade (bps) -> per-symbol daily sum (0 on no-trade days within the symbol's alive window) -> cross-symbol mean."""
    df = pd.DataFrame({"net": net, "day": day, "sym": sym}).groupby(["day", "sym"]).net.sum()
    panel = df.unstack("sym").reindex(alive.index)
    panel = panel.where(alive[panel.columns], np.nan).fillna(0.0).where(alive[panel.columns])
    return panel.mean(axis=1, skipna=True).dropna()


def alive_panel(days_by_sym: dict) -> pd.DataFrame:
    d0 = min(v[0] for v in days_by_sym.values()); d1 = max(v[1] for v in days_by_sym.values())
    idx = np.arange(d0, d1 + 1)
    return pd.DataFrame({s: (idx >= a) & (idx <= b) for s, (a, b) in days_by_sym.items()}, index=idx)


def cell_stats(t: pd.DataFrame, gross_col: str, alive: pd.DataFrame) -> dict:
    if len(t) < 20:
        return dict(n=len(t))
    g = t[gross_col].to_numpy(float)
    out = dict(n=len(t), gross_bps=float(g.mean()), net_maker_bps=float(g.mean() - 2 * MAKER), net_taker_bps=float(g.mean() - 2 * TAKER),
               hit=float((g > 0).mean()))
    for lab, cost in (("gross", 0.0), ("maker", MAKER), ("taker", TAKER)):
        db = daily_basket(g - 2 * cost, t.day.to_numpy(), t.sym.to_numpy(), alive)
        out[f"sh_{lab}"] = sharpe(db)
        if lab == "taker":
            dday = pd.to_datetime(db.index * 1440 * 60, unit="s")
            yr = db.groupby(dday.year).sum()
            out["years_pos"] = int((yr > 0).sum()); out["years_n"] = int(len(yr))
            sy = t.assign(net=g - 2 * cost).groupby("sym").net.sum()
            out["syms_pos"] = int((sy > 0).sum()); out["syms_n"] = int(len(sy))
            out["_daily_taker"] = db
    return out


def md(df: pd.DataFrame, nd: int = 3) -> str:
    cols = [str(c) for c in df.columns]
    def f(x):
        if isinstance(x, (float, np.floating)):
            return "nan" if not np.isfinite(x) else f"{x:.{nd}f}"
        return str(x)
    return "\n".join(["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)] + ["| " + " | ".join(f(x) for x in r) + " |" for r in df.itertuples(index=False)])
