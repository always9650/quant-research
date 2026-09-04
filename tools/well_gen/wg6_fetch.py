"""wg6 (PIT universe well) — data landing.
Roster: S3 listing of data.binance.vision (data/futures/um/monthly/klines/<SYM>/) = every USDT-M symbol that ever
had klines (incl. delisted) ∪ fapi exchangeInfo (status/onboardDate). Klines: fapi /fapi/v1/klines 4h full history
per symbol (fapi keeps delisted history; first bar = listing, last bar = delisting).
Output: Datas/external/pit_universe/{SYM}_4h.parquet, roster.tsv, fetch_log.tsv
"""
from __future__ import annotations
import re, sys, time, datetime as dt
from pathlib import Path
import pandas as pd, requests
ROOT = Path(__file__).resolve().parents[2]; OUT = ROOT / "Datas" / "external" / "pit_universe"; OUT.mkdir(parents=True, exist_ok=True)
S3 = "https://s3-ap-northeast-1.amazonaws.com/data.binance.vision"

def s3_roster():
    syms, marker = [], None
    while True:
        u = f"{S3}?delimiter=/&prefix=data/futures/um/monthly/klines/" + (f"&marker={marker}" if marker else "")
        t = requests.get(u, timeout=30).text
        page = re.findall(r"<Prefix>data/futures/um/monthly/klines/([A-Za-z0-9_]+)/</Prefix>", t); syms += page
        if "<IsTruncated>true</IsTruncated>" not in t or not page: break
        marker = f"data/futures/um/monthly/klines/{page[-1]}/"
    return sorted(set(syms))

def klines(sym, interval="4h"):
    rows, start = [], 0
    while True:
        for attempt in range(6):
            r = requests.get("https://fapi.binance.com/fapi/v1/klines", params=dict(symbol=sym, interval=interval, startTime=start, limit=1500), timeout=30)
            if r.status_code in (418, 429): time.sleep(20 * (attempt + 1)); continue
            break
        if r.status_code != 200: return None, f"http{r.status_code}:{r.text[:60]}"
        js = r.json()
        if not js: break
        rows += js
        if len(js) < 1500: break
        start = js[-1][0] + 1; time.sleep(0.25)
    if not rows: return pd.DataFrame(), "empty"
    df = pd.DataFrame(rows, columns=["open_ms","Open","High","Low","Close","Volume","close_ms","qv","trades","tbb","tbq","x"])
    df = df.astype({c: float for c in ["Open","High","Low","Close","Volume","qv"]}); df["ts"] = pd.to_datetime(df.open_ms, unit="ms", utc=True)
    return df[["ts","Open","High","Low","Close","Volume","qv","trades"]].drop_duplicates("ts"), "ok"

def main():
    roster = [s for s in s3_roster() if s.endswith("USDT")]
    ex = requests.get("https://fapi.binance.com/fapi/v1/exchangeInfo", timeout=30).json()["symbols"]
    info = {x["symbol"]: x for x in ex}
    print(f"roster USDT symbols from S3: {len(roster)}; in exchangeInfo: {sum(s in info for s in roster)}", flush=True)
    log = []
    for i, s in enumerate(roster):
        f = OUT / f"{s}_4h.parquet"
        if f.exists():
            df = pd.read_parquet(f); st = "cached"
        else:
            df, st = klines(s)
            if df is not None and len(df): df.to_parquet(f)
        x = info.get(s, {})
        n = 0 if df is None else len(df)
        log.append(dict(symbol=s, status=st, n_bars=n, first=str(df.ts.min())[:10] if n else "", last=str(df.ts.max())[:10] if n else "",
                        ex_status=x.get("status", "DELISTED"), contract=x.get("contractType", ""), onboard=str(pd.to_datetime(x["onboardDate"], unit="ms", utc=True))[:10] if x.get("onboardDate") else ""))
        if i % 25 == 0: print(f"[{i}/{len(roster)}] {s} {st} n={n}", flush=True); pd.DataFrame(log).to_csv(OUT / "roster.tsv", sep="\t", index=False)
    pd.DataFrame(log).to_csv(OUT / "roster.tsv", sep="\t", index=False); print("done", len(log), flush=True)

if __name__ == "__main__": main()
