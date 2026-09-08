"""well_gen12 — fetch the five candidate observation modalities (spec: autoresearch/well_gen12/design.md, frozen 88abcf8).

Raw (un-aligned) series are stored under Datas/external/wg12/ (gitignored) with a fetch_log.tsv (source / window / rows /
fetched_at). Nothing here reads prices or labels; alignment / PIT rules live in wg12_common.py. Data may extend to today,
but every consumer restricts itself to the dev window (segment ts + 24h <= 2024-12-11).

  c1  Deribit DVOL (BTC, ETH)          public/get_volatility_index_data, resolution 3600, paged by `continuation`
  c2  CFTC TFF (CME Bitcoin + Micro)   files/dea/history/fut_fin_txt_{YYYY}.zip (+ dea/newcot/FinFutWk.txt for the latest week)
  c3  DefiLlama stablecoins            stablecoincharts/all (total peggedUSD) + stablecoin/1 (USDT) + stablecoin/2 (USDC)
  c4  blockchain.info charts           n-unique-addresses / hash-rate / estimated-transaction-volume-usd / transaction-fees-usd /
                                       total-bitcoins (daily) + mempool-size (15-min)
  c5  Binance Vision USDT-M bookDepth  data/futures/um/daily/bookDepth/{SYM}/{SYM}-bookDepth-{D}.zip (DNS poisoning → --resolve),
                                       aggregated to 4h bars on the fly (zips deleted unless --keep-zips).
                                       liquidationSnapshot: prefix empty on data.binance.vision (daily + monthly) → NOT AVAILABLE.
Run:  python tools/well_gen/wg12_fetch.py c1 c2 c3 c4 c5     (each sub-command is idempotent; --force refetches)
"""
from __future__ import annotations
import argparse, io, json, subprocess, sys, time, zipfile
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from urllib.request import urlopen, Request
import numpy as np, pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from wg8_common import ROOT, CRYPTO                                                        # noqa: E402

DATA = ROOT / "Datas" / "external" / "wg12"; DATA.mkdir(parents=True, exist_ok=True)
LOG = DATA / "fetch_log.tsv"
VISION_IP = "65.9.180.6"                                   # modality_gate_probe.M1_IP_DEFAULT (public-DNS resolved)
C5_START, C5_END = "2023-01-01", "2024-12-11"              # bookDepth begins 2023-01-01 on Vision; dev end (segment ts + 24h)

def log_row(modality, source, start, end, n, note=""):
    hdr = not LOG.exists()
    with open(LOG, "a") as f:
        if hdr: f.write("modality\tsource\twindow_start\twindow_end\tn_rows\tfetched_at_utc\tnote\n")
        f.write(f"{modality}\t{source}\t{start}\t{end}\t{n}\t{datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M')}\t{note}\n")

def curl_bytes(url, timeout=120):
    """curl fallback (cftc.gov's chain is not in the venv's CA bundle; curl uses the system store)."""
    r = subprocess.run(["curl", "-s", "--max-time", str(timeout), "--retry", "3", "-A", "wg12/0.1", url], capture_output=True, check=False)
    if r.returncode != 0 or len(r.stdout) < 100: raise RuntimeError(f"curl failed rc={r.returncode} len={len(r.stdout)}")
    return r.stdout

def get_json(url, tries=4, sleep=1.0):
    for t in range(tries):
        try:
            with urlopen(Request(url, headers={"User-Agent": "wg12/0.1"}), timeout=60) as r: return json.load(r)
        except Exception as e:
            if t == tries - 1: raise
            time.sleep(sleep * (t + 1))

# ─────────────────────────── C1 Deribit DVOL ───────────────────────────
def fetch_c1(force=False):
    out = DATA / "c1_dvol_1h.parquet"
    if out.exists() and not force: print("c1 exists", out); return
    frames = []
    for cur in ("BTC", "ETH"):
        start = int(pd.Timestamp("2021-03-01", tz="UTC").timestamp() * 1000); end = int(time.time() * 1000); rows = []
        while True:
            u = (f"https://www.deribit.com/api/v2/public/get_volatility_index_data?currency={cur}&start_timestamp={start}"
                 f"&end_timestamp={end}&resolution=3600")
            r = get_json(u)["result"]; d = r["data"]
            if not d: break
            rows.extend(d)
            if not r.get("continuation"): break
            end = int(r["continuation"]); time.sleep(0.15)
        df = pd.DataFrame(rows, columns=["ms", "open", "high", "low", "close"]).drop_duplicates("ms").sort_values("ms")
        df["ts"] = pd.to_datetime(df.ms, unit="ms"); df["cur"] = cur; frames.append(df[["cur", "ts", "open", "high", "low", "close"]])
        print(f"c1 {cur}: {len(df)} hourly points {df.ts.iloc[0]} .. {df.ts.iloc[-1]}")
    df = pd.concat(frames, ignore_index=True); df.to_parquet(out)
    log_row("C1", "deribit get_volatility_index_data res=3600", str(df.ts.min()), str(df.ts.max()), len(df), "BTC+ETH; ts = hour-bar open (UTC)")

# ─────────────────────────── C2 CFTC TFF ───────────────────────────
def fetch_c2(force=False):
    out = DATA / "c2_cot_tff.parquet"
    if out.exists() and not force: print("c2 exists", out); return
    frames = []; years = range(2017, datetime.now().year + 1)
    for y in years:
        u = f"https://www.cftc.gov/files/dea/history/fut_fin_txt_{y}.zip"
        try:
            raw = curl_bytes(u)
            with zipfile.ZipFile(io.BytesIO(raw)) as zf: txt = zf.open(zf.namelist()[0]).read().decode("latin1")
        except Exception as e:
            print(f"c2 {y}: unavailable ({e})"); continue
        df = pd.read_csv(io.StringIO(txt), low_memory=False); df = df[df.iloc[:, 0].str.contains("BITCOIN - CHICAGO MERCANTILE", na=False)]
        frames.append(df); print(f"c2 {y}: {len(df)} bitcoin rows")
    # latest week (newcot has no header → reuse the yearly header)
    try:
        txt = curl_bytes("https://www.cftc.gov/dea/newcot/FinFutWk.txt").decode("latin1")
        wk = pd.read_csv(io.StringIO(txt), header=None, low_memory=False); wk.columns = frames[-1].columns[:wk.shape[1]]
        wk = wk[wk.iloc[:, 0].str.contains("BITCOIN - CHICAGO MERCANTILE", na=False)]; frames.append(wk); print(f"c2 newcot: {len(wk)} rows")
    except Exception as e: print("c2 newcot failed", e)
    df = pd.concat(frames, ignore_index=True)
    df.columns = [c.strip() for c in df.columns]
    df["market"] = df.iloc[:, 0].str.strip(); df["as_of"] = pd.to_datetime(df["Report_Date_as_YYYY-MM-DD"])
    keep = ["market", "as_of", "Open_Interest_All", "Dealer_Positions_Long_All", "Dealer_Positions_Short_All",
            "Asset_Mgr_Positions_Long_All", "Asset_Mgr_Positions_Short_All", "Lev_Money_Positions_Long_All", "Lev_Money_Positions_Short_All",
            "Other_Rept_Positions_Long_All", "Other_Rept_Positions_Short_All", "NonRept_Positions_Long_All", "NonRept_Positions_Short_All"]
    df = df[keep].drop_duplicates(["market", "as_of"]).sort_values(["market", "as_of"]).reset_index(drop=True)
    for c in keep[2:]: df[c] = pd.to_numeric(df[c], errors="coerce")
    df.to_parquet(out)
    log_row("C2", "cftc fut_fin_txt_{YYYY}.zip + newcot/FinFutWk.txt (TFF futures-only)", str(df.as_of.min().date()), str(df.as_of.max().date()), len(df),
            "markets: " + " | ".join(sorted(df.market.unique())) + "; as_of = Tuesday position date; release = Friday 20:30 UTC (applied in wg12_common)")

# ─────────────────────────── C3 DefiLlama stablecoins ───────────────────────────
def fetch_c3(force=False):
    out = DATA / "c3_stablecoins.parquet"
    if out.exists() and not force: print("c3 exists", out); return
    a = get_json("https://stablecoins.llama.fi/stablecoincharts/all")
    tot = pd.DataFrame({"date": pd.to_datetime([int(x["date"]) for x in a], unit="s"), "total_usd": [x["totalCirculating"].get("peggedUSD", np.nan) for x in a]})
    for sid, name in ((1, "usdt"), (2, "usdc")):
        d = get_json(f"https://stablecoins.llama.fi/stablecoin/{sid}")["tokens"]
        s = pd.Series([x["circulating"].get("peggedUSD", np.nan) for x in d], index=pd.to_datetime([int(x["date"]) for x in d], unit="s"), name=name)
        tot = tot.merge(s.rename(name).reset_index().rename(columns={"index": "date"}), on="date", how="left")
    tot = tot.sort_values("date").reset_index(drop=True); tot.to_parquet(out)
    print(f"c3: {len(tot)} daily rows {tot.date.iloc[0].date()} .. {tot.date.iloc[-1].date()}")
    log_row("C3", "defillama stablecoincharts/all + stablecoin/1 + stablecoin/2", str(tot.date.min().date()), str(tot.date.max().date()), len(tot), "daily 00:00 UTC snapshot; consumer shifts 1 day")

# ─────────────────────────── C4 blockchain.info ───────────────────────────
C4_DAILY = {"addr": "n-unique-addresses", "hashrate": "hash-rate", "txvol_usd": "estimated-transaction-volume-usd", "fees_usd": "transaction-fees-usd", "supply": "total-bitcoins"}

def fetch_c4(force=False):
    out = DATA / "c4_chain_daily.parquet"; outm = DATA / "c4_mempool_15m.parquet"
    if out.exists() and outm.exists() and not force: print("c4 exists"); return
    ser = {}
    for k, chart in C4_DAILY.items():
        d = get_json(f"https://api.blockchain.info/charts/{chart}?timespan=all&format=json&sampled=false")
        s = pd.Series([v["y"] for v in d["values"]], index=pd.to_datetime([v["x"] for v in d["values"]], unit="s"), name=k)
        s = s[~s.index.duplicated()].sort_index()
        if len(s) > 20000: s = s.resample("1D").last()                        # total-bitcoins is per-block; take the day's last value
        else: s.index = s.index.normalize(); s = s[~s.index.duplicated(keep="last")]
        ser[k] = s; print(f"c4 {chart}: {len(s)} {s.index[0].date()} .. {s.index[-1].date()}")
    df = pd.concat(ser.values(), axis=1); df.index.name = "date"; df = df.reset_index(); df.to_parquet(out)
    d = get_json("https://api.blockchain.info/charts/mempool-size?timespan=all&format=json&sampled=false")
    m = pd.DataFrame({"ts": pd.to_datetime([v["x"] for v in d["values"]], unit="s"), "mempool_bytes": [v["y"] for v in d["values"]]}).drop_duplicates("ts").sort_values("ts")
    m.to_parquet(outm); print(f"c4 mempool: {len(m)} {m.ts.iloc[0]} .. {m.ts.iloc[-1]}")
    log_row("C4", "blockchain.info charts (" + ",".join(C4_DAILY.values()) + ")", str(df.date.min().date()), str(df.date.max().date()), len(df), "daily; consumer shifts 1 day")
    log_row("C4", "blockchain.info charts mempool-size (15-min)", str(m.ts.min()), str(m.ts.max()), len(m), "last value before decision time")

# ─────────────────────────── C5 Binance Vision bookDepth ───────────────────────────
def _c5_one(sym, day, tmp, keep):
    fz = tmp / f"{sym}-bookDepth-{day}.zip"; url = f"https://data.binance.vision/data/futures/um/daily/bookDepth/{sym}/{sym}-bookDepth-{day}.zip"
    if not fz.exists() or fz.stat().st_size < 100:
        subprocess.run(["curl", "-s", "--max-time", "120", "--retry", "3", "--resolve", f"data.binance.vision:443:{VISION_IP}", "-o", str(fz), url], check=False)
    if not fz.exists() or fz.stat().st_size < 100:
        if fz.exists(): fz.unlink()
        return sym, day, None
    try:
        with zipfile.ZipFile(fz) as zf: df = pd.read_csv(zf.open(zf.namelist()[0]))
    except Exception:
        fz.unlink(missing_ok=True); return sym, day, None
    df["timestamp"] = pd.to_datetime(df.timestamp); p = df.pivot_table(index="timestamp", columns="percentage", values="notional", aggfunc="last")
    need = [-5, -1, 1, 5]
    if not all(c in p.columns for c in need): return sym, day, None
    bid1, ask1, bid5, ask5 = p[-1], p[1], p[-5], p[5]
    snap = pd.DataFrame({"imb1": (bid1 - ask1) / (bid1 + ask1), "imb5": (bid5 - ask5) / (bid5 + ask5), "logtot5": np.log(bid5 + ask5), "logtot1": np.log(bid1 + ask1)})
    bar_end = (snap.index - pd.Timedelta(nanoseconds=1)).ceil("4h"); g = snap.groupby(bar_end)
    agg = g.mean(); agg.columns = [c + "_mean" for c in agg.columns]; last = g.last(); last.columns = [c + "_last" for c in last.columns]
    o = pd.concat([agg, last, g.size().rename("n_snap")], axis=1); o.index.name = "bar_end"; o = o.reset_index(); o.insert(0, "sym", sym)
    if not keep: fz.unlink(missing_ok=True)
    return sym, day, o

def fetch_c5(force=False, keep_zips=False, workers=8, syms=None):
    out = DATA / "c5_bookdepth_4h.parquet"; tmp = DATA / "_c5_tmp"; tmp.mkdir(exist_ok=True); part = DATA / "_c5_parts"; part.mkdir(exist_ok=True)
    if out.exists() and not force: print("c5 exists", out); return
    days = pd.date_range(C5_START, C5_END, freq="D").strftime("%Y-%m-%d"); syms = syms or CRYPTO; jobs = []
    for s in syms:
        pf = part / f"{s}.parquet"
        if pf.exists() and not force: print(f"c5 {s}: part exists"); continue
        t0 = time.time(); miss = []; frames = []
        with ThreadPoolExecutor(workers) as ex:
            for sym, day, o in ex.map(lambda d: _c5_one(s, d, tmp, keep_zips), days):
                if o is None: miss.append(day)
                else: frames.append(o)
        if frames:
            df = pd.concat(frames, ignore_index=True).sort_values("bar_end"); df.to_parquet(pf)
            print(f"c5 {s}: {len(df)} 4h bars, missing days {len(miss)} {miss[:5]}  ({(time.time()-t0)/60:.1f} min)")
            log_row("C5", f"binance vision futures/um/daily/bookDepth/{s}", C5_START, C5_END, len(df), f"missing_days={len(miss)}; 4h agg of ~30s snapshots (±1%/±5% cumulative notional)")
        else:
            print(f"c5 {s}: nothing fetched"); log_row("C5", f"binance vision futures/um/daily/bookDepth/{s}", C5_START, C5_END, 0, "UNAVAILABLE")
    parts = [pd.read_parquet(p) for p in sorted(part.glob("*.parquet"))]
    if parts: pd.concat(parts, ignore_index=True).to_parquet(out); print("c5 →", out)
    log_row("C5", "binance vision futures/um/daily/liquidationSnapshot", "-", "-", 0, "UNAVAILABLE: prefix empty on data.binance.vision (daily and monthly listings, 2026-09-08)")

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("what", nargs="+", choices=["c1", "c2", "c3", "c4", "c5"]); ap.add_argument("--force", action="store_true")
    ap.add_argument("--keep-zips", action="store_true"); ap.add_argument("--workers", type=int, default=8); ap.add_argument("--syms", nargs="*", default=None)
    a = ap.parse_args()
    for w in a.what:
        {"c1": lambda: fetch_c1(a.force), "c2": lambda: fetch_c2(a.force), "c3": lambda: fetch_c3(a.force), "c4": lambda: fetch_c4(a.force),
         "c5": lambda: fetch_c5(a.force, a.keep_zips, a.workers, a.syms)}[w]()
