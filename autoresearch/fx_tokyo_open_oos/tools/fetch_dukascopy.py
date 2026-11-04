"""Throttled, resumable Dukascopy candle fetcher (FX1H-EVT-002).

Stage A (default): hourly BID + ASK candles, one LZMA file per (pair, month, side):
    https://datafeed.dukascopy.com/datafeed/<PAIR>/<YYYY>/<MM0>/<SIDE>_candles_hour_1.bi5   (MM0 = month - 1)
Stage B (--minute DATES_FILE): 1-min BID + ASK candles for the listed UTC dates only (P5 15m split):
    .../<PAIR>/<YYYY>/<MM0>/<DD>/<SIDE>_candles_min_1.bi5

Record = 6 x big-endian int32/float32: seconds from file start, open, close, low, high (price x 1e5), volume.
Dukascopy answers 503 under load (HH-1628 probe: serial 13-48 s/file, any concurrency -> 503), so the fetcher is
strictly serial with exponential backoff; files already on disk and decodable are skipped (rerun = resume).

Output: <out>/raw/... (bi5 as served), <out>/<PAIR>_1h_bidask.csv.gz, <out>/MANIFEST.json (per-file sha256 +
data_manifest_hash = sha256 over sorted "<name> <sha>" lines of the csv.gz files).
"""
import argparse, hashlib, json, lzma, sys, time, urllib.error, urllib.request
from pathlib import Path
import numpy as np, pandas as pd

URL = "https://datafeed.dukascopy.com/datafeed"
REC = np.dtype([("t", ">i4"), ("o", ">i4"), ("c", ">i4"), ("l", ">i4"), ("h", ">i4"), ("v", ">f4")])
SCALE = {"EURUSD": 1e5, "GBPUSD": 1e5}


def get(url, dest, tries=8):
    if dest.exists():
        try:
            if dest.stat().st_size == 0 or lzma.decompress(dest.read_bytes()):
                return "cached"
        except lzma.LZMAError:
            dest.unlink()
    dest.parent.mkdir(parents=True, exist_ok=True)
    for k in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=120) as r:
                body = r.read()
            if body:
                lzma.decompress(body)          # reject truncated / HTML bodies
            dest.write_bytes(body)
            return "ok" if body else "empty"
        except urllib.error.HTTPError as e:
            if e.code == 404:
                dest.write_bytes(b"")
                return "404"
            err = f"http {e.code}"
        except (urllib.error.URLError, TimeoutError, lzma.LZMAError, ConnectionError, OSError) as e:
            err = type(e).__name__
        wait = min(30 * 2 ** k, 600)
        print(f"  retry {k + 1}/{tries} {err} sleep {wait}s {url}", flush=True)
        time.sleep(wait)
    raise RuntimeError(f"giving up: {url}")


def decode(path, t0, pair):
    b = path.read_bytes()
    if not b:
        return pd.DataFrame()
    a = np.frombuffer(lzma.decompress(b), dtype=REC)
    df = pd.DataFrame({k: a[k].astype(float) / SCALE[pair] for k in "oclh"})
    df["v"] = a["v"].astype(float)
    df.index = t0 + pd.to_timedelta(a["t"].astype(np.int64), unit="s")
    return df


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--pairs", default="EURUSD,GBPUSD")
    ap.add_argument("--start", default="2014-07")   # 6 months warm-up for the past-only adj mean
    ap.add_argument("--end", default="2023-12")
    ap.add_argument("--minute", type=Path, default=None, help="file with one YYYY-MM-DD per line (stage B)")
    ap.add_argument("--pause", type=float, default=3.0)
    a = ap.parse_args()
    raw = a.out / "raw"
    stats = {}
    for pair in a.pairs.split(","):
        frames = {"BID": [], "ASK": []}
        if a.minute is None:
            jobs = [(m.start_time.tz_localize("UTC"), f"{URL}/{pair}/{m.year}/{m.month - 1:02d}/{{s}}_candles_hour_1.bi5",
                     raw / pair / f"{m.year}_{m.month:02d}_{{s}}_h1.bi5") for m in pd.period_range(a.start, a.end, freq="M")]
        else:
            days = [pd.Timestamp(l.strip(), tz="UTC") for l in a.minute.read_text().split() if l.strip()]
            jobs = [(d, f"{URL}/{pair}/{d.year}/{d.month - 1:02d}/{d.day:02d}/{{s}}_candles_min_1.bi5",
                     raw / pair / f"{d:%Y_%m_%d}_{{s}}_m1.bi5") for d in days]
        for i, (t0, url, dest) in enumerate(jobs):
            for side in frames:
                st = get(url.format(s=side), Path(str(dest).format(s=side)))
                stats[st] = stats.get(st, 0) + 1
                if st != "cached":
                    time.sleep(a.pause)
                frames[side].append(decode(Path(str(dest).format(s=side)), t0, pair))
            if i % 12 == 0:
                print(f"{pair} {i + 1}/{len(jobs)} {t0:%Y-%m-%d} {stats}", flush=True)
        bid, ask = pd.concat(frames["BID"]), pd.concat(frames["ASK"])
        out = bid.add_prefix("bid_").join(ask.add_prefix("ask_"), how="outer")
        out.index.name = "time_utc"
        tag = "1h" if a.minute is None else "1m"
        out.to_csv(a.out / f"{pair}_{tag}_bidask.csv.gz", float_format="%.6g")
    files = sorted(a.out.glob("*_bidask.csv.gz"))
    per = {p.name: sha(p) for p in files}
    man = dict(source="Dukascopy datafeed candles (BID/ASK)", fetched_utc=pd.Timestamp.now("UTC").isoformat(),
               code_hash=sha(Path(__file__))[:12], range=[a.start, a.end], fetch_stats=stats, files=per,
               data_manifest_hash=hashlib.sha256("\n".join(f"{k} {v}" for k, v in per.items()).encode()).hexdigest())
    (a.out / "MANIFEST.json").write_text(json.dumps(man, indent=1))
    print(json.dumps(man, indent=1))


if __name__ == "__main__":
    sys.exit(main())
