"""Q3: follow-the-move after election exit polls / first results (exploratory, FX1H-EVT-001).

Signal (issue HH-1620): |event-window return| > 3 x normal same-time amplitude -> enter in that direction.
1h data: event window = hourly bar containing the event time; normal = median |r| of the same UTC hour, prior 60 weekdays.
15m data (last 60 days only): event window = first 15 min after the event; normal = same 15-min slot, prior 40 weekdays.
Weekend votes: FX is shut at the exit poll -> window = Friday close -> close of the first hour after reopen;
normal = median |same| over all non-event weekends of that pair. Event times are UTC, from memory (verify before confirmatory).
Null band: the same rule fired on every bar of every pair (no event), same forward horizons.
"""
import hashlib, json
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA, RUNS = ROOT / "data", ROOT / "runs"
COST = {"EURUSD": .5, "GBPUSD": .8, "JPY": .7, "AUDUSD": .8, "CAD": .8, "SEK": 3, "PLN": 3, "HUF": 4, "MXN": 3,
        "ILS": 5, "KRW": 5, "INR": 5, "TWD": 5, "IDR": 8, "BRL": 5}
HZ = [1, 3, 6, 24, 48]
# (id, pair, time_utc, kind) kind: open = result released while FX trades; weekend = vote while FX shut (gap)
EVENTS = [
    ("ID-pres-2024 quick count", "IDR", "2024-02-14 08:00", "open"),
    ("KR-leg-2024 exit poll", "KRW", "2024-04-10 09:00", "open"),
    ("MX-gen-2024 exit polls", "MXN", "2024-06-03 02:00", "open"),     # Sunday vote, FX reopened 21:00 UTC Sun
    ("IN-gen-2024 counting", "INR", "2024-06-04 03:00", "open"),
    ("UK-gen-2024 exit poll", "GBPUSD", "2024-07-04 21:00", "open"),
    ("JP-LDP-2024 runoff", "JPY", "2024-09-27 06:00", "open"),
    ("US-pres-2024 polls close", "JPY", "2024-11-06 00:00", "open"),
    ("US-pres-2024 polls close", "MXN", "2024-11-06 00:00", "open"),
    ("US-pres-2024 polls close", "EURUSD", "2024-11-06 00:00", "open"),
    ("CA-gen-2025 polls close", "CAD", "2025-04-29 02:00", "open"),
    ("KR-pres-2025 exit poll", "KRW", "2025-06-03 11:00", "open"),
    ("IL-knesset-2026 exit poll", "ILS", "2026-10-27 20:00", "open"),   # hub "10-28" is Taipei date (04:00 TPE)
    ("TW-pres-2024", "TWD", "2024-01-13 12:00", "weekend"),
    ("EU-parl-2024 / FR dissolution", "EURUSD", "2024-06-09 18:00", "weekend"),
    ("FR-leg-2024 R1", "EURUSD", "2024-06-30 18:00", "weekend"),
    ("FR-leg-2024 R2", "EURUSD", "2024-07-07 18:00", "weekend"),
    ("JP-gen-2024", "JPY", "2024-10-27 11:00", "weekend"),
    ("DE-gen-2025", "EURUSD", "2025-02-23 17:00", "weekend"),
    ("AU-gen-2025", "AUDUSD", "2025-05-03 09:00", "weekend"),
    ("PL-pres-2025 R2", "PLN", "2025-06-01 19:00", "weekend"),
    ("JP-upper-2025", "JPY", "2025-07-20 11:00", "weekend"),
    ("JP-LDP-2025 (Sat)", "JPY", "2025-10-04 06:00", "weekend"),
    ("HU-gen-2026", "HUF", "2026-04-12 17:00", "weekend"),
    ("SE-gen-2026", "SEK", "2026-09-13 18:00", "weekend"),
    ("BR-gen-2026 R1", "BRL", "2026-10-04 20:00", "weekend"),
    ("BR-gen-2026 R2", "BRL", "2026-10-25 20:00", "weekend"),
]
EV15 = [e for e in EVENTS if e[2] >= "2026-08-08" and e[3] == "open"]


def load(pair, iv="1h"):
    df = pd.read_csv(DATA / f"{pair}_{iv}.csv.gz", index_col=0, parse_dates=True)
    df.index = pd.to_datetime(df.index, utc=True)
    return df


def fwd(lc, i, hz_bars):
    out = {}
    for k, b in hz_bars.items():
        j = min(i + b, len(lc) - 1)
        out[k] = (lc[j] - lc[i]) * 1e4 if i + b < len(lc) else np.nan
    return out


def weekday_norm(df, step):
    lc = np.log(df.Close.to_numpy())
    r = pd.Series(np.r_[np.nan, np.diff(lc)], index=df.index)
    r[df.index.to_series().diff() > step] = np.nan
    slot = df.index.hour * 60 + df.index.minute
    wk = df.index.weekday < 5
    norm = pd.Series(np.nan, index=df.index)
    for s in np.unique(slot):
        m = (slot == s) & wk
        norm[m] = r[m].abs().shift(1).rolling(60 if step.seconds == 3600 else 40, min_periods=20).median().to_numpy()
    return lc, r, norm


def weekend_gaps(df):
    """Friday last close -> close of first bar after a >24h gap."""
    lc = np.log(df.Close.to_numpy())
    gaps = np.where(df.index.to_series().diff() > pd.Timedelta("24h"))[0]
    return pd.DataFrame({"i": gaps, "t": df.index[gaps], "ret": (lc[gaps] - lc[gaps - 1]) * 1e4})


def main():
    RUNS.mkdir(exist_ok=True)
    man = json.loads((DATA / "MANIFEST.json").read_text())
    meta = dict(code_hash=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:12],
                data_manifest_hash=man["data_manifest_hash"][:12],
                platform_version=(ROOT.parents[1] / "PLATFORM_VERSION").read_text().strip())
    rows, cache = [], {}
    for name, pair, ts, kind in EVENTS:
        df = load(pair)
        if pair not in cache:
            cache[pair] = weekday_norm(df, pd.Timedelta("1h"))
        lc, r, norm = cache[pair]
        t = pd.Timestamp(ts, tz="UTC")
        hb = {f"f{h}h": h for h in HZ}
        if kind == "open":
            i = df.index.searchsorted(t.floor("1h"))
            if i >= len(df) or df.index[i] != t.floor("1h"):
                rows.append(dict(event=name, pair=pair, kind=kind, t_utc=ts, note="no bar at event hour", **meta)); continue
            ev, nm = r.iloc[i] * 1e4, norm.iloc[i] * 1e4
        else:
            g = weekend_gaps(df)
            k = g.t.searchsorted(t)
            if k >= len(g) or (g.t.iloc[k] - t) > pd.Timedelta("3D"):
                rows.append(dict(event=name, pair=pair, kind=kind, t_utc=ts, note="no reopen bar", **meta)); continue
            i = int(g.i.iloc[k])
            ev = g.ret.iloc[k]
            evt_idx = [int(g.t.searchsorted(pd.Timestamp(e[2], tz="UTC"))) for e in EVENTS if e[1] == pair and e[3] == "weekend"]
            nm = g.ret.drop(index=[x for x in evt_idx if x < len(g)]).abs().median()
        s = np.sign(ev)
        f = {k: s * v for k, v in fwd(lc, i, hb).items()}
        path = s * (lc[i:i + 25] - lc[i]) * 1e4
        rows.append(dict(event=name, pair=pair, kind=kind, t_utc=ts, entry_utc=str(df.index[i]), ev_bp=ev, norm_bp=nm,
                         ratio=abs(ev) / nm, signal=int(abs(ev) > 3 * nm), **f,
                         stale=int((np.diff(lc[i:i + 25]) == 0).mean() > .3), mae24_bp=path.min(), mfe24_bp=path.max(), cost_rt_bp=2 * COST[pair], **meta))
    ev = pd.DataFrame(rows)
    ev.to_csv(RUNS / "q3_events_1h.tsv", sep="\t", index=False, float_format="%.2f")

    # 15-min version for events inside the 15m snapshot window
    r15 = []
    for name, pair, ts, kind in EV15:
        df = load(pair, "15m")
        lc, r, norm = weekday_norm(df, pd.Timedelta("15min"))
        t = pd.Timestamp(ts, tz="UTC")
        i = df.index.searchsorted(t)
        s = np.sign(r.iloc[i])
        f = {k: s * v for k, v in fwd(lc, i, {"f15m": 1, "f1h": 4, "f3h": 12, "f6h": 24, "f24h": 96}).items()}
        r15.append(dict(event=name, pair=pair, t_utc=ts, bar=str(df.index[i]), ev_bp=r.iloc[i] * 1e4,
                        norm_bp=norm.iloc[i] * 1e4, ratio=abs(r.iloc[i] / norm.iloc[i]), **f, **meta))
    pd.DataFrame(r15).to_csv(RUNS / "q3_events_15m.tsv", sep="\t", index=False, float_format="%.2f")

    # null band: rule fired on every weekday 1h bar of every pair
    nul = []
    for pair in COST:
        df = load(pair)
        lc, r, norm = weekday_norm(df, pd.Timedelta("1h"))
        fire = np.where((r.abs() > 3 * norm).to_numpy())[0]
        for i in fire:
            s = np.sign(r.iloc[i])
            nul.append(dict(pair=pair, **{k: s * v for k, v in fwd(lc, i, {f"f{h}h": h for h in HZ}).items()}))
    nul = pd.DataFrame(nul)
    summ = nul.groupby("pair").agg(n=("f1h", "size"), **{f"f{h}h_mean": (f"f{h}h", "mean") for h in HZ},
                                   **{f"f{h}h_win": (f"f{h}h", lambda x: (x > 0).mean()) for h in (1, 6, 24)})
    allrow = nul.agg({**{f"f{h}h": "mean" for h in HZ}}).rename(lambda k: k + "_mean")
    summ.loc["ALL"] = {"n": len(nul), **allrow.to_dict(), **{f"f{h}h_win": (nul[f"f{h}h"] > 0).mean() for h in (1, 6, 24)}}
    q = nul[[f"f{h}h" for h in HZ]].quantile([.05, .25, .5, .75, .95])
    summ.to_csv(RUNS / "q3_null_band.tsv", sep="\t", float_format="%.3f")
    q.to_csv(RUNS / "q3_null_quantiles.tsv", sep="\t", float_format="%.2f")
    print(meta)


if __name__ == "__main__":
    main()
