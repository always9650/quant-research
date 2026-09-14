"""well_carry1 P0a — fetch Binance USDT-M perpetual 4h klines (monthly zips, data.binance.vision, --resolve DNS bypass)
for U9, from listing month to 2024-12 (dev only; frozen window never touched). Cache: Datas/universal/perp4h_{SYM}.csv
(open_time_utc, open, high, low, close, volume). Idempotent: months already present are skipped."""
from __future__ import annotations
import io, subprocess, sys, zipfile
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.universal_probe.tsmom_scan import UNIVERSE9   # noqa: E402

DATA = ROOT / "Datas" / "universal"
VISION_IP = "65.9.180.6"
END = pd.Period("2024-12", freq="M")
START = {"BTCUSDT": "2019-09", "ETHUSDT": "2019-11", "BNBUSDT": "2020-02", "ADAUSDT": "2020-01", "XRPUSDT": "2020-01",
         "TRXUSDT": "2020-01", "DOGEUSDT": "2020-07", "SOLUSDT": "2020-09", "AVAXUSDT": "2020-09"}
COLS = ["open_time", "open", "high", "low", "close", "volume", "close_time", "qv", "n", "tbb", "tbq", "ig"]


def fetch_month(sym: str, month: str) -> pd.DataFrame | None:
    url = f"https://data.binance.vision/data/futures/um/monthly/klines/{sym}/4h/{sym}-4h-{month}.zip"
    r = subprocess.run(["curl", "-s", "--max-time", "120", "--retry", "3", "--resolve", f"data.binance.vision:443:{VISION_IP}", url],
                       capture_output=True, check=False)
    if r.returncode != 0 or len(r.stdout) < 100:
        return None
    try:
        z = zipfile.ZipFile(io.BytesIO(r.stdout)); name = z.namelist()[0]
        df = pd.read_csv(z.open(name), header=None, names=COLS)
    except Exception:
        return None
    if df.iloc[0, 0] == "open_time":            # some months carry a header row
        df = df.iloc[1:].reset_index(drop=True)
    df = df.astype({"open_time": "int64", "open": float, "high": float, "low": float, "close": float, "volume": float})
    df["open_time_utc"] = pd.to_datetime(df.open_time, unit="ms")
    return df[["open_time_utc", "open", "high", "low", "close", "volume"]]


def main():
    DATA.mkdir(parents=True, exist_ok=True)
    for sym in UNIVERSE9:
        f = DATA / f"perp4h_{sym}.csv"
        have = pd.read_csv(f, parse_dates=["open_time_utc"]) if f.exists() else pd.DataFrame(columns=["open_time_utc", "open", "high", "low", "close", "volume"])
        got = set(pd.to_datetime(have.open_time_utc).dt.to_period("M").astype(str)) if len(have) else set()
        months = [str(p) for p in pd.period_range(START[sym], END, freq="M") if str(p) not in got]
        parts, miss = [], []
        for mth in months:
            d = fetch_month(sym, mth)
            (parts.append(d) if d is not None else miss.append(mth))
        if parts:
            have = pd.concat([have] + parts, ignore_index=True)
        have = have.drop_duplicates("open_time_utc").sort_values("open_time_utc").reset_index(drop=True)
        have.to_csv(f, index=False)
        print(f"{sym}: rows {len(have)} months_new {len(parts)} missing {miss[:6]}{'...' if len(miss) > 6 else ''}", flush=True)


if __name__ == "__main__":
    main()
