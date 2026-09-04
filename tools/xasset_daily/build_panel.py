"""Build the aligned daily token panel for xasset_daily_attention (Phase 0).

Grid: calendar days D (UTC). A crypto bar D = [D 00:00, D+1 00:00) UTC; the decision point is the
close of bar D (D+1 00:00 UTC). Everything in row D must be known by then:
  * crypto / PAXG features   : computed from bars ≤ D (own close).
  * macro daily carriers      : US close of day D is ~21:00 UTC < D+1 00:00, i.e. legal at shift 0;
                                pre-registered conservative default `--macro-shift 1` uses bar D-1.
                                Weekend/holiday rows ffill the last bar and set fresh=0.
  * FRED conditioning         : value dated D usable at D + publication lag (DGS*=1, WALCL=2, M2SL=30),
                                then the same macro shift on top.
Targets are stored *continuous* (h-day forward log return / trailing σ etc.); tercile discretisation
happens inside the probe with fold-train quantiles (no test leakage).

Three grid variants (weekend handling, pre-registered):
  7d       : every calendar day; macro ffilled + fresh mask.
  5d       : business days only; crypto Fri→Mon move kept (close-to-close across the weekend).
  drop_wkd : business days only; Sat/Sun crypto moves *deleted* (price spliced) — control arm.

Output: Datas/external/xasset_daily/panel_{grid}.npz
"""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "Datas" / "external" / "xasset_daily"
CRYPTO = ["BTCUSDT", "ETHUSDT", "BNBUSDT", "XRPUSDT", "ADAUSDT", "TRXUSDT", "DOGEUSDT", "SOLUSDT", "AVAXUSDT"]
# tradable macro carriers by factor role (ETF total return via AdjClose)
MACRO = {"PAXGUSDT": "safe", "GLD": "safe", "TLT": "safe", "IEF": "safe", "UUP": "safe",
         "SPY": "risk_on", "QQQ": "risk_on", "ACWI": "risk_on", "USO": "real"}
COND_TOKEN = "COND"
PRICE_FEATS = ["ret1", "ret5", "ret20", "ret60", "vol20", "vol60", "tsmom20", "tsmom60",
               "rsi14", "ma50_dist", "ma200_dist", "hl20", "dd60", "carry7"]
COND_FEATS = ["term_spread", "d_term5", "real_yield", "d_real5", "walcl_4w", "m2_yoy",
              "vix_log", "d_vix5", "tnx_d5"]
F = max(len(PRICE_FEATS), len(COND_FEATS))
HS = (5, 20)
DEV_END = pd.Timestamp("2024-12-10", tz="UTC")   # saga OOS_START 2024-12-11 stays untouched
COST_RT = 2 * 0.0005                              # secondary label: 2×taker 5bps

def _rd(name): return pd.read_parquet(SRC / name)

def daily_grid(start, end, grid):
    days = pd.date_range(start, end, freq="D", tz="UTC")
    if grid in ("5d", "drop_wkd"):
        days = days[days.weekday < 5]
    return days

def crypto_close(sym, days, grid):
    df = _rd(f"{sym}_1d.parquet").set_index("ts").sort_index()
    df = df[~df.index.duplicated()]
    full = pd.date_range(df.index.min(), days[-1], freq="D", tz="UTC")
    px = df.reindex(full)[["Open", "High", "Low", "Close", "Volume"]]
    if grid == "drop_wkd":
        # delete weekend moves: splice log-price so Sat/Sun returns are removed
        lr = np.log(px.Close).diff().fillna(0.0)
        lr[full.weekday >= 5] = 0.0
        spl = np.exp(np.log(px.Close.iloc[0]) + lr.cumsum())
        ratio = spl / px.Close
        for c in ["Open", "High", "Low", "Close"]: px[c] = px[c] * ratio
        px = px[full.weekday < 5]
    elif grid == "5d":
        px = px[full.weekday < 5]
    return px.reindex(days)

def macro_px(tk, days, shift):
    df = _rd(f"YF_{tk}.parquet").set_index("ts").sort_index() if tk != "PAXGUSDT" else _rd("PAXGUSDT_1d.parquet").set_index("ts").sort_index()
    df = df[~df.index.duplicated()]
    if "AdjClose" in df: df = df.assign(Close=df.AdjClose)  # total return carrier
    df = df[["Open", "High", "Low", "Close", "Volume"]]
    cal = pd.date_range(min(df.index.min(), days[0]), days[-1], freq="D", tz="UTC")
    on_cal = df.reindex(cal)
    fresh = on_cal.Close.notna().astype(float)
    ff = on_cal.ffill()
    if tk != "PAXGUSDT":           # PAXG trades 24/7 on the crypto clock → no shift needed
        ff = ff.shift(shift); fresh = fresh.shift(shift).fillna(0.0)
    return ff.reindex(days), fresh.reindex(days).fillna(0.0)

def price_feats(px, carry7=None):
    c = px.Close; lr = np.log(c).diff()
    out = pd.DataFrame(index=px.index)
    out["ret1"] = lr
    for k in (5, 20, 60): out[f"ret{k}"] = np.log(c / c.shift(k))
    out["vol20"] = lr.rolling(20).std(); out["vol60"] = lr.rolling(60).std()
    out["tsmom20"] = out.ret20 / (out.vol20 * np.sqrt(20)); out["tsmom60"] = out.ret60 / (out.vol60 * np.sqrt(60))
    d = c.diff(); up = d.clip(lower=0).rolling(14).mean(); dn = (-d).clip(lower=0).rolling(14).mean()
    out["rsi14"] = 100 - 100 / (1 + up / dn.replace(0, np.nan)) - 50
    out["ma50_dist"] = np.log(c / c.rolling(50).mean()); out["ma200_dist"] = np.log(c / c.rolling(200).mean())
    out["hl20"] = np.log(px.High / px.Low).rolling(20).mean()
    out["dd60"] = np.log(c / c.rolling(60).max())
    out["carry7"] = carry7 if carry7 is not None else 0.0
    return out[PRICE_FEATS]

def funding_daily(sym, days):
    """Daily carry paid by a long (sum of the 8h rates whose timestamp falls in [D, D+1) UTC)."""
    try: f = _rd(f"{sym}_funding.parquet")
    except FileNotFoundError: return pd.Series(0.0, index=days)
    f["day"] = f.ts.dt.floor("D")
    s = f.groupby("day").funding_rate.sum()
    return s.reindex(days).fillna(0.0)

def cond_feats(days, shift):
    def fr(name, lag):
        s = _rd(f"FRED_{name}.parquet").set_index("ts").value
        s.index = s.index + pd.Timedelta(days=lag)          # publication lag
        cal = pd.date_range(s.index.min(), days[-1], freq="D", tz="UTC")
        return s.reindex(cal).ffill()
    d10, d2, dfii, walcl, m2 = fr("DGS10", 1), fr("DGS2", 1), fr("DFII10", 1), fr("WALCL", 2), fr("M2SL", 30)
    vix, _ = macro_px("VIX", days, 0); tnx, _ = macro_px("TNX", days, 0)
    cal = d10.index
    out = pd.DataFrame(index=cal)
    out["term_spread"] = d10 - d2.reindex(cal); out["d_term5"] = out.term_spread.diff(5)
    out["real_yield"] = dfii.reindex(cal); out["d_real5"] = out.real_yield.diff(5)
    out["walcl_4w"] = np.log(walcl.reindex(cal)).diff(28); out["m2_yoy"] = np.log(m2.reindex(cal)).diff(365)
    vixc = vix.Close.reindex(cal) if False else None
    out = out.shift(shift).reindex(days)
    out["vix_log"] = np.log(vix.Close); out["d_vix5"] = out.vix_log.diff(5); out["tnx_d5"] = tnx.Close.diff(5)
    # VIX/TNX come through macro_px with shift 0 above → apply the macro shift here
    for c in ("vix_log", "d_vix5", "tnx_d5"): out[c] = out[c].shift(shift)
    return out[COND_FEATS]

def build(grid, shift, start="2019-09-10", end=None):
    last = min(_rd(f"{s}_1d.parquet").ts.max() for s in CRYPTO)
    end = pd.Timestamp(end, tz="UTC") if end else last - pd.Timedelta(days=1)
    days = daily_grid(pd.Timestamp(start, tz="UTC"), end, grid)
    tokens = CRYPTO + list(MACRO) + [COND_TOKEN]
    n, T = len(days), len(tokens)
    X = np.full((n, T, F), np.nan, np.float32); fresh = np.zeros((n, T), np.float32)
    close = np.full((n, len(CRYPTO)), np.nan); fund = np.zeros((n, len(CRYPTO)))
    for i, s in enumerate(CRYPTO):
        px = crypto_close(s, days, grid)
        fd = funding_daily(s, days); fund[:, i] = fd.values
        carry7 = fd.rolling(7).mean() * 365
        ft = price_feats(px, carry7)
        X[:, i, :len(PRICE_FEATS)] = ft.values; fresh[:, i] = px.Close.notna().values
        close[:, i] = px.Close.values
    for j, tk in enumerate(MACRO):
        px, fr_ = macro_px(tk, days, shift)
        X[:, len(CRYPTO) + j, :len(PRICE_FEATS)] = price_feats(px).values; fresh[:, len(CRYPTO) + j] = fr_.values
    cf = cond_feats(days, shift)
    X[:, -1, :len(COND_FEATS)] = cf.values; fresh[:, -1] = cf.notna().any(axis=1).values
    # ── continuous targets ──
    lc = np.log(close); lr1 = np.diff(lc, axis=0, prepend=np.nan)
    sig60 = pd.DataFrame(lr1).rolling(60).std().values
    tg = {}
    for h in HS:
        r = np.roll(lc, -h, axis=0) - lc; r[-h:] = np.nan                 # forward h-bar log return
        fh = np.array([np.nansum(fund[k + 1:k + 1 + h], axis=0) if k + h < n else np.full(len(CRYPTO), np.nan) for k in range(n)])
        tg[f"r{h}"] = r / (sig60 * np.sqrt(h))
        cs = r - np.nanmean(r, axis=1, keepdims=True)
        tg[f"cs{h}"] = cs / (sig60 * np.sqrt(h))
        tg[f"pool{h}"] = np.nanmean(r, axis=1)
        tg[f"net{h}"] = (r - COST_RT - fh) / (sig60 * np.sqrt(h))        # secondary (pre-registered)
        tg[f"raw{h}"] = r; tg[f"fund{h}"] = fh
    out = SRC / f"panel_{grid}_s{shift}.npz"
    np.savez_compressed(out, X=X, fresh=fresh, close=close, fund=fund, sig60=sig60,
                        days=days.strftime("%Y-%m-%d").values.astype("U10"), tokens=np.array(tokens),
                        price_feats=np.array(PRICE_FEATS), cond_feats=np.array(COND_FEATS),
                        dev_end=np.array(DEV_END.strftime("%Y-%m-%d")), **tg)
    print(f"{out.name}: days={n} tokens={T} F={F} valid_frac(X)={np.isfinite(X).mean():.3f} "
          f"first_all_crypto={days[np.where(np.isfinite(close).all(1))[0][0]].date()}")
    return out

def load_panel(grid="7d", shift=1):
    z = np.load(SRC / f"panel_{grid}_s{shift}.npz", allow_pickle=False)
    d = {k: z[k] for k in z.files}
    d["days"] = pd.to_datetime(d["days"], utc=True)
    return d

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--grids", nargs="+", default=["7d", "5d", "drop_wkd"])
    ap.add_argument("--macro-shift", type=int, default=1)
    a = ap.parse_args()
    for g in a.grids: build(g, a.macro_shift)
