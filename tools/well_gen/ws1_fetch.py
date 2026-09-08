"""well_session1 — hourly bookDepth fetch for P1 (session execution cost).

wg12 only kept a 4h aggregate (imbalance + log total), which cannot resolve an hour-of-day
profile; this re-downloads the same Binance Vision USDT-M `bookDepth` daily zips and
aggregates them to **hourly** buckets, keeping bid and ask notional separately at the
±1 % / ±2 % / ±5 % cumulative bands (there is no top-of-book in this product — see the P1
report for the spread proxy that replaces it).

  source : data/futures/um/daily/bookDepth/{SYM}/{SYM}-bookDepth-{D}.zip
           (DNS poisoning on data.binance.vision → curl --resolve, L-MG01 intel)
  window : 2023-01-01 .. 2024-12-11 (bookDepth starts 2023-01-01; dev end)
  output : Datas/external/ws1/c5_bookdepth_1h.parquet  (+ per-symbol parts, fetch_log.tsv)
           columns: sym, hour (UTC hour start), bid1/ask1/bid2/ask2/bid5/ask5 (median notional
           over the hour), *_mean, n_snap
Zips are deleted after aggregation unless --keep-zips.

Run:  uv run python tools/well_gen/ws1_fetch.py            (idempotent; --force refetches)
"""
from __future__ import annotations
import argparse, subprocess, sys, time, zipfile
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.universal_probe.tsmom_scan import UNIVERSE9                                    # noqa: E402

DATA = ROOT / "Datas" / "external" / "ws1"; DATA.mkdir(parents=True, exist_ok=True)
LOG = DATA / "fetch_log.tsv"
VISION_IP = "65.9.180.6"
START, END = "2023-01-01", "2024-12-11"
PCTS = (1, 2, 5)


def log_row(source, start, end, n, note=""):
    hdr = not LOG.exists()
    with open(LOG, "a") as f:
        if hdr: f.write("source\twindow_start\twindow_end\tn_rows\tfetched_at_utc\tnote\n")
        f.write(f"{source}\t{start}\t{end}\t{n}\t{datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M')}\t{note}\n")


def _one(sym, day, tmp, keep):
    fz = tmp / f"{sym}-{day}.zip"
    url = f"https://data.binance.vision/data/futures/um/daily/bookDepth/{sym}/{sym}-bookDepth-{day}.zip"
    if not fz.exists() or fz.stat().st_size < 100:
        subprocess.run(["curl", "-s", "--max-time", "120", "--retry", "3", "--resolve",
                        f"data.binance.vision:443:{VISION_IP}", "-o", str(fz), url], check=False)
    if not fz.exists() or fz.stat().st_size < 100:
        fz.unlink(missing_ok=True); return day, None
    try:
        with zipfile.ZipFile(fz) as zf: df = pd.read_csv(zf.open(zf.namelist()[0]))
    except Exception:
        fz.unlink(missing_ok=True); return day, None
    if not keep: fz.unlink(missing_ok=True)
    df["timestamp"] = pd.to_datetime(df.timestamp)
    p = df.pivot_table(index="timestamp", columns="percentage", values="notional", aggfunc="last")
    need = [s * q for q in PCTS for s in (-1, 1)]
    if not all(c in p.columns for c in need): return day, None
    snap = pd.DataFrame({f"{side}{q}": p[sgn * q] for q in PCTS for side, sgn in (("bid", -1), ("ask", 1))})
    hour = snap.index.floor("h"); g = snap.groupby(hour)
    med = g.median(); med.columns = [c + "_med" for c in med.columns]
    mean = g.mean(); mean.columns = [c + "_mean" for c in mean.columns]
    o = pd.concat([med, mean, g.size().rename("n_snap")], axis=1)
    o.index.name = "hour"; o = o.reset_index(); o.insert(0, "sym", sym)
    return day, o


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true"); ap.add_argument("--keep-zips", action="store_true")
    ap.add_argument("--workers", type=int, default=8); ap.add_argument("--syms", nargs="*", default=None)
    a = ap.parse_args()
    out = DATA / "c5_bookdepth_1h.parquet"; tmp = DATA / "_tmp"; tmp.mkdir(exist_ok=True)
    part = DATA / "_parts"; part.mkdir(exist_ok=True)
    days = pd.date_range(START, END, freq="D").strftime("%Y-%m-%d")
    for s in (a.syms or UNIVERSE9):
        pf = part / f"{s}.parquet"
        if pf.exists() and not a.force: print(f"{s}: part exists", flush=True); continue
        t0 = time.time(); miss, frames = [], []
        with ThreadPoolExecutor(a.workers) as ex:
            for day, o in ex.map(lambda d: _one(s, d, tmp, a.keep_zips), days):
                (frames if o is not None else miss).append(o if o is not None else day)
        if not frames:
            print(f"{s}: nothing fetched", flush=True); log_row(f"bookDepth/{s}", START, END, 0, "UNAVAILABLE"); continue
        df = pd.concat(frames, ignore_index=True).sort_values("hour").reset_index(drop=True)
        df.to_parquet(pf)
        print(f"{s}: {len(df)} hourly rows, missing days {len(miss)} {miss[:4]} ({(time.time()-t0)/60:.1f} min)", flush=True)
        log_row(f"bookDepth/{s}", START, END, len(df),
                f"missing_days={len(miss)}; hourly agg of ~30s snapshots; bands ±{'/±'.join(map(str, PCTS))}%")
    parts = [pd.read_parquet(p) for p in sorted(part.glob("*.parquet"))]
    if parts:
        allp = pd.concat(parts, ignore_index=True).sort_values(["sym", "hour"]).reset_index(drop=True)
        allp.to_parquet(out); print("→", out, len(allp), "rows")


if __name__ == "__main__":
    main()
