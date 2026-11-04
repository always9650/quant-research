"""Stage-A data gate (design.md section 4.1). Reads quotes only; computes no returns and no corr.

Trading day = UTC Mon-Thu all 24 hours + Fri 00:00-20:00 UTC, excluding 12-25 and 01-01, years 2015-2023.
Gap day = any hour of that day whose BID or ASK row is missing / NaN, or whose BID or ASK tick volume is 0.
GATE: gap-day share > 5% for any pair -> stop (report data problem only).
Descriptive: gap-day share of the Tokyo handoff window [h-12h, h+4h), h = 00:00 UTC Mon-Fri.
"""
import argparse, hashlib, json, sys
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PAIRS = ("EURUSD", "GBPUSD")
LIMIT = 0.05
H = pd.Timedelta("1h")


def code_hash():
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:12]


def load_quotes(src, pair):
    """Load <pair>_1h_bidask.csv.gz from src after checking its sha256 against data/MANIFEST.json."""
    man = json.loads((ROOT / "data" / "MANIFEST.json").read_text())
    f = src / f"{pair}_1h_bidask.csv.gz"
    if hashlib.sha256(f.read_bytes()).hexdigest() != man["files"][f.name]:
        sys.exit(f"sha256 mismatch: {f}")
    df = pd.read_csv(f, index_col=0)
    df.index = pd.to_datetime(df.index, utc=True)
    return df, man


def bad_hours(df):
    """Boolean Series on the full hourly grid: True where the hour is missing / NaN / zero-volume on either side."""
    grid = pd.date_range("2014-07-01", "2024-01-01", freq="1h", inclusive="left", tz="UTC")
    q = df.reindex(grid)
    return q.isna().any(axis=1) | (q.bid_v <= 0) | (q.ask_v <= 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path.home() / "jobs/hh1628-fetch/out")
    a = ap.parse_args()
    (ROOT / "t0").mkdir(exist_ok=True)
    rows, ok = [], True
    for pair in PAIRS:
        df, man = load_quotes(a.data, pair)
        bad = bad_hours(df)
        t = bad.index
        trade = (t.year >= 2015) & (t.year <= 2023) & ((t.dayofweek <= 3) | ((t.dayofweek == 4) & (t.hour < 20))) \
            & ~(((t.month == 12) & (t.day == 25)) | ((t.month == 1) & (t.day == 1)))
        day = pd.Series(bad[trade].to_numpy(), index=t[trade].normalize())
        gday = day.groupby(level=0).any()
        # Tokyo handoff window, one per weekday h in 2015-2023
        hs = pd.date_range("2015-01-01", "2023-12-31", freq="D", tz="UTC")
        hs = hs[hs.dayofweek <= 4]
        win = np.array([bad.loc[h - 12 * H:h + 3 * H].any() for h in hs])
        tue_fri = hs.dayofweek >= 1
        share = gday.mean()
        ok &= share <= LIMIT
        rows.append(dict(pair=pair, trading_days=len(gday), gap_days=int(gday.sum()), gap_share=share,
                         limit=LIMIT, gate="PASS" if share <= LIMIT else "FAIL",
                         tokyo_win_days=len(hs), tokyo_win_gap_share=win.mean(),
                         tokyo_win_gap_share_tue_fri=win[tue_fri].mean(), tokyo_win_gap_share_mon=win[~tue_fri].mean(),
                         gap_days_by_year=";".join(f"{y}:{int(v)}" for y, v in gday.groupby(gday.index.year).sum().items()),
                         code_hash=code_hash(), data_manifest_hash=man["data_manifest_hash"][:12],
                         platform_version=(ROOT.parents[1] / "PLATFORM_VERSION").read_text().strip()))
    out = pd.DataFrame(rows)
    out.to_csv(ROOT / "t0" / "gate_a.tsv", sep="\t", index=False, float_format="%.4f")
    print(out.T.to_string())
    print("GATE", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 3)


if __name__ == "__main__":
    main()
