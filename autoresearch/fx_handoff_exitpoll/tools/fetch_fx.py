"""Snapshot yfinance FX bars (1h/730d and 15m/60d) into data/ with a sha256 manifest.

yfinance windows roll, so the snapshot is the reproducibility anchor (rerun = new snapshot)."""
import hashlib, json, sys, time
from pathlib import Path
import yfinance as yf

OUT = Path(__file__).resolve().parents[1] / "data"
H1 = ["EURUSD=X", "GBPUSD=X", "JPY=X", "ILS=X", "KRW=X", "MXN=X",          # Q1/Q2 universe
      "INR=X", "CAD=X", "AUDUSD=X", "PLN=X", "TWD=X", "IDR=X", "SEK=X", "BRL=X", "HUF=X"]  # Q3 event pairs
M15 = ["ILS=X", "SEK=X", "BRL=X", "HUF=X", "EURUSD=X", "JPY=X"]


def snap(tk, interval, period):
    d = yf.download(tk, period=period, interval=interval, progress=False, auto_adjust=False)
    d.columns = [c[0] if isinstance(c, tuple) else c for c in d.columns]
    d = d[["Open", "High", "Low", "Close"]].dropna()
    d.index = d.index.tz_convert("UTC")
    p = OUT / f"{tk.replace('=X', '')}_{interval}.csv.gz"
    d.to_csv(p, float_format="%.6f", compression={"method": "gzip", "mtime": 0})
    return p.name, len(d), str(d.index.min()), str(d.index.max())


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    man = {"fetched_utc": time.strftime("%Y-%m-%dT%H:%MZ", time.gmtime()), "source": f"yfinance {yf.__version__}", "files": {}}
    for iv, per, tks in (("1h", "730d", H1), ("15m", "60d", M15)):
        for tk in tks:
            name, n, a, b = snap(tk, iv, per)
            man["files"][name] = {"rows": n, "start": a, "end": b,
                                  "sha256": hashlib.sha256((OUT / name).read_bytes()).hexdigest()}
            print(name, n, a, b, file=sys.stderr)
    blob = json.dumps(man["files"], sort_keys=True).encode()
    man["data_manifest_hash"] = hashlib.sha256(blob).hexdigest()
    (OUT / "MANIFEST.json").write_text(json.dumps(man, indent=1))
    print(man["data_manifest_hash"])
