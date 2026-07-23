"""BTCUSDT L2 execution-adjudication pilot — aggTrades-first arm.

Pre-registered design: autoresearch/btcusdt_1min_l2_exec/design.md
(FROZEN 2026-07-23). Executes the R-XD01 L2 requirement spec's free
tier: Binance SPOT aggTrades (same venue as the kline series) converge
the OHLC worst-in-bar bracket to tape-measured points and test maker
fill realism + adverse selection directly.

Event sets (frozen literals, zero new selection):
  E1 = R-TH01 test clusters (npz test p stream at tau* [0.700, 0.480,
       0.620, 0.600]); HARD anchor: cluster mean net@mk2 under the
       Close accounting must reproduce the R-TH01 net_clu literals
       [+24.72, -1.45, -1.97, +3.04] (slf1 invariant).
  E2 = R-DC01 test clusters (tau_dir_cap literals read from
       results_supp_dc.tsv; included because C2 comb PASSed), capped
       at 50 events per sampled day (seeded).

Sampling (frozen): per fold, 15 days drawn (seed 20260726) from the
days containing >= 1 E1 event; all E1 events inside sampled days;
events whose [entry_ts, exit_ts + 300s] crosses a UTC day boundary
are dropped and counted (single-day tape files).

Metrics per event (aggTrades: ts_ms / price / qty / isBuyerMaker;
taker-buy prints are isBuyerMaker == False):
  M1 spread proxy   exit-minute taker-buy VWAP - taker-sell VWAP
                    (one-sided minutes -> NaN, counted)
  M2 pricing gap    taker exit tape price = VWAP of the exit minute's
                    last 5 s (fallback whole minute, flagged) -/+ half
                    spread by side; delta_exec = side*log(P/close)*1e4;
                    net_tape = gross(entry Close -> P_tape) - 6 bps
                    (named pinning: 1 bp maker entry + 5 bp taker exit)
  M3 maker fill     entry limit at entry-bar Close placed at minute
                    end: definite fill = a trade strictly through the
                    level within 60 s (300 s dual-reported); touch and
                    consumed-qty recorded. Exit-maker mirror at the
                    exit-bar Close over 300 s.
  M4 adverse drift  side * (mid of minutes 4-5 of the entry+300 s
                    window - entry-minute mid), log-bps.

Verdicts (design section 4) printed at the end of --stage metrics:
  P1 pricing gap: per-fold med delta_exec in [-2, 0] band-ish (abs <= 2)
     AND E1 net_tape med-over-folds > 0.
  P2 maker: entry definite-fill(60 s) med >= 80%; exit-maker
     definite-fill(300 s) med >= 80%.

Usage:
    uv run python tools/feature_diagnostics/l2_exec_pilot.py --stage plan
    uv run python tools/feature_diagnostics/l2_exec_pilot.py --stage fetch
    uv run python tools/feature_diagnostics/l2_exec_pilot.py --stage metrics
"""
from __future__ import annotations

import argparse
import datetime as dt
import io
import os
import sys
import time
import urllib.request
import warnings
import zipfile

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gbdt_3class_probe as g3
import gbdt_execdom_probe as x10

OUT_DIR = os.path.join("autoresearch", "btcusdt_1min_l2_exec")
DATA_DIR = os.path.join("Datas", "l2", "aggTrades")
URL = ("https://data.binance.vision/data/spot/daily/aggTrades/"
       "BTCUSDT/BTCUSDT-aggTrades-{d}.zip")

H = 60
MAKER_RT, MIXED_RT = 2.0, 6.0          # bps round-trip conventions
TAU_TH = {0: 0.700, 1: 0.480, 2: 0.620, 3: 0.600}
NET_CLU_TEST = {0: 24.72, 1: -1.45, 2: -1.97, 3: 3.04}   # R-TH01 literal
SEED = 20_260_726
N_DAYS = 15
E2_PER_DAY = 50
SUPP_DC = os.path.join("autoresearch", "btcusdt_1min_gbdt_extremum",
                       "results_supp_dc.tsv")

MANIFEST_COLS = ["fold", "date", "n_e1", "n_e2", "fname"]
EVENT_COLS = ["set", "fold", "date", "pos", "side", "entry_ts",
              "entry_close", "exit_ts", "exit_close"]
M_COLS = ["set", "fold", "date", "pos", "side", "spread_bps",
          "delta_exec", "net_tape", "last5_fallback",
          "ent_def60", "ent_def300", "ent_touch60", "ent_consumed",
          "exit_def300", "m4_drift"]
SUM_COLS = ["set", "fold", "n_ev", "n_spread_nan", "spread_med",
            "delta_med", "delta_q1", "net_tape_med", "net_tape_q1",
            "net_tape_mean", "ent_def60_rate", "ent_def300_rate",
            "exit_def300_rate", "m4_med", "n_drop_boundary"]


def utc_date(ts_s: float) -> str:
    return dt.datetime.fromtimestamp(ts_s, dt.timezone.utc)\
        .strftime("%Y-%m-%d")


def build_events():
    """E1/E2 cluster-head events on the four test folds + anchors."""
    arr = x10.v3_arr()
    close = np.asarray(arr[:g3.DEV_END, 4], dtype=np.float64)
    dates_col = arr[:, 0]
    dc = pd.read_csv(SUPP_DC, sep="\t")
    tau_dc = {int(r["fold"][1]): float(r["tau_cap"])
              for _, r in dc[dc["fold"] != "comb"].iterrows()}
    rows = []
    for k in g3.FOLDS:
        z = x10.load_npz(H, k)
        pos_a = z["pos"].astype(np.int64)
        sd = z["p"][:, -1] - z["p"][:, 0]
        sgn = np.sign(sd).astype(np.int64)
        ps = np.where(sd > 0, z["p"][:, -1], z["p"][:, 0])
        for name, tau in (("E1", TAU_TH[k]), ("E2", tau_dc[k])):
            m = (ps >= tau) & (sgn != 0)
            idx = np.flatnonzero(m)
            first = np.concatenate([[True], np.diff(pos_a[idx]) > 1]) \
                if len(idx) else np.zeros(0, bool)
            heads = idx[first]
            pos_e, side_e = pos_a[heads], sgn[heads]
            ok = pos_e + H < g3.DEV_END
            pos_e, side_e = pos_e[ok], side_e[ok]
            if name == "E1":                       # hard literal anchor
                net = side_e * (np.log(close[pos_e + H])
                                - np.log(close[pos_e])) * 1e4 - MAKER_RT
                assert abs(float(np.mean(net)) - NET_CLU_TEST[k]) \
                    < 0.005, (k, float(np.mean(net)))
            for p_, s_ in zip(pos_e, side_e):
                t0 = float(dates_col[p_])
                rows.append(dict(
                    set=name, fold=k, date=utc_date(t0), pos=int(p_),
                    side=int(s_), entry_ts=t0,
                    entry_close=float(close[p_]),
                    exit_ts=float(dates_col[p_ + H]),
                    exit_close=float(close[p_ + H])))
        print(f"[plan] f{k}: events built (E1 anchor OK)", flush=True)
    return pd.DataFrame(rows)


def stage_plan(args):
    os.makedirs(OUT_DIR, exist_ok=True)
    ev = build_events()
    rng = np.random.default_rng(SEED)
    keep_frames = []
    man = []
    for k in g3.FOLDS:
        e1_days = sorted(ev[(ev["fold"] == k)
                            & (ev["set"] == "E1")]["date"].unique())
        pick = sorted(rng.choice(e1_days, size=min(N_DAYS, len(e1_days)),
                                 replace=False).tolist())
        sub = ev[(ev["fold"] == k) & (ev["date"].isin(pick))].copy()
        # E2 per-day cap (seeded, deterministic order by pos)
        parts = []
        for d_, g in sub.groupby("date"):
            g1 = g[g["set"] == "E1"]
            g2 = g[g["set"] == "E2"].sort_values("pos")
            if len(g2) > E2_PER_DAY:
                sel = rng.choice(len(g2), size=E2_PER_DAY, replace=False)
                g2 = g2.iloc[np.sort(sel)]
            parts.append(pd.concat([g1, g2]))
            man.append([k, d_, len(g1), len(g2),
                        f"BTCUSDT-aggTrades-{d_}.zip"])
        keep_frames.append(pd.concat(parts))
    kept = pd.concat(keep_frames).sort_values(["fold", "pos"])
    # boundary drop: whole window must sit inside the entry's UTC day
    end_day = kept["exit_ts"].astype(float).add(300.0).map(utc_date)
    n_bound = int((end_day != kept["date"]).sum())
    kept = kept[end_day == kept["date"]]
    kept.to_csv(os.path.join(OUT_DIR, "results_events.tsv"), sep="\t",
                index=False)
    pd.DataFrame(man, columns=MANIFEST_COLS).to_csv(
        os.path.join(OUT_DIR, "results_manifest.tsv"), sep="\t",
        index=False)
    with open(os.path.join(OUT_DIR, "plan_notes.txt"), "w") as fh:
        fh.write(f"boundary_dropped\t{n_bound}\n")
    print(f"[plan] {len(kept)} events kept ({n_bound} boundary-dropped)"
          f", {len(man)} day files -> manifest", flush=True)


def stage_fetch(args):
    os.makedirs(DATA_DIR, exist_ok=True)
    man = pd.read_csv(os.path.join(OUT_DIR, "results_manifest.tsv"),
                      sep="\t")
    days = sorted(man["date"].unique())
    got, skip = 0, 0
    for d_ in days:
        f = os.path.join(DATA_DIR, f"BTCUSDT-aggTrades-{d_}.zip")
        if os.path.exists(f) and os.path.getsize(f) > 100_000:
            skip += 1
            continue
        url = URL.format(d=d_)
        for attempt in (1, 2):
            rc = os.system(f'curl -sS --fail --max-time 300 -o "{f}" '
                           f'"{url}"')
            if rc == 0 and os.path.getsize(f) > 100_000:
                break
            if attempt == 2:
                raise RuntimeError(f"fetch failed: {url}")
            time.sleep(3)
        got += 1
        if got % 10 == 0:
            print(f"[fetch] {got} downloaded...", flush=True)
    print(f"[fetch] done: {got} downloaded, {skip} cached "
          f"({len(days)} total)", flush=True)


def _load_day(date_str):
    f = os.path.join(DATA_DIR, f"BTCUSDT-aggTrades-{date_str}.zip")
    with zipfile.ZipFile(f) as zf:
        name = zf.namelist()[0]
        df = pd.read_csv(zf.open(name), header=None,
                         usecols=[1, 2, 5, 6],
                         names=["px", "qty", "ts", "mkr"],
                         low_memory=False)
    if df["px"].dtype == object:                # header-row vintage
        df = df[pd.to_numeric(df["px"], errors="coerce").notna()]
        df["px"] = df["px"].astype(np.float64)
        df["qty"] = df["qty"].astype(np.float64)
        df["ts"] = df["ts"].astype(np.int64)
    ts = df["ts"].to_numpy(np.int64)
    if ts[0] > 10 ** 14:                        # microsecond vintage
        ts = ts // 1000
    mkr = df["mkr"].astype(str).str.lower().isin(["true", "1"])\
        .to_numpy()
    return (ts, df["px"].to_numpy(np.float64),
            df["qty"].to_numpy(np.float64), mkr.astype(bool))


def _vwap(px, q):
    s = q.sum()
    return float((px * q).sum() / s) if s > 0 else float("nan")


def stage_metrics(args):
    ev = pd.read_csv(os.path.join(OUT_DIR, "results_events.tsv"),
                     sep="\t")
    p_m = os.path.join(OUT_DIR, "results_m1m4.tsv")
    p_s = os.path.join(OUT_DIR, "results_summary.tsv")
    for p, cols in ((p_m, M_COLS), (p_s, SUM_COLS)):
        if os.path.exists(p):
            os.remove(p)
        with open(p, "w") as fh:
            fh.write("\t".join(cols) + "\n")

    out_rows = []
    for d_, day_ev in ev.groupby("date"):
        ts, px, q, mkr = _load_day(d_)
        tb = ~mkr                                  # taker-buy prints
        for _, e in day_ev.iterrows():
            side = int(e["side"])
            et, xt = float(e["entry_ts"]) * 1000, float(e["exit_ts"]) * 1000
            sl = lambda a, b: slice(np.searchsorted(ts, a),
                                    np.searchsorted(ts, b))
            # M1 spread (exit minute)
            x_m = sl(xt, xt + 60_000)
            vb = _vwap(px[x_m][tb[x_m]], q[x_m][tb[x_m]])
            vs = _vwap(px[x_m][~tb[x_m]], q[x_m][~tb[x_m]])
            mid_x = (vb + vs) / 2.0
            spread = ((vb - vs) / mid_x * 1e4
                      if np.isfinite(vb) and np.isfinite(vs)
                      else float("nan"))
            # M2 taker-exit tape price
            l5 = sl(xt + 55_000, xt + 60_000)
            fb = 0
            base = _vwap(px[l5], q[l5])
            if not np.isfinite(base):
                base, fb = _vwap(px[x_m], q[x_m]), 1
            half = (spread / 2.0 if np.isfinite(spread) else 0.0)
            p_tape = base * (1.0 - side * half / 1e4) \
                if np.isfinite(base) else float("nan")
            delta = (side * (np.log(p_tape) - np.log(e["exit_close"]))
                     * 1e4 if np.isfinite(p_tape) else float("nan"))
            net_tape = (side * (np.log(p_tape)
                                - np.log(e["entry_close"])) * 1e4
                        - MIXED_RT if np.isfinite(p_tape)
                        else float("nan"))
            # M3 entry maker fill (limit = entry close, placed minute end)
            lim = float(e["entry_close"])
            w60 = sl(et + 60_000, et + 120_000)
            w300 = sl(et + 60_000, et + 360_000)
            if side > 0:
                thr60 = px[w60] < lim
                thr300 = px[w300] < lim
                tch60 = px[w60] <= lim
                cons = float(q[w60][px[w60] <= lim].sum())
            else:
                thr60 = px[w60] > lim
                thr300 = px[w300] > lim
                tch60 = px[w60] >= lim
                cons = float(q[w60][px[w60] >= lim].sum())
            # M3 exit maker (limit = exit close, reversed side)
            limx = float(e["exit_close"])
            wx = sl(xt + 60_000, xt + 360_000)
            xdef = bool((px[wx] > limx).any()) if side > 0 \
                else bool((px[wx] < limx).any())
            # M4 adverse drift (entry mid -> minutes 4-5 of +300s)
            e_m = sl(et, et + 60_000)
            evb = _vwap(px[e_m][tb[e_m]], q[e_m][tb[e_m]])
            evs = _vwap(px[e_m][~tb[e_m]], q[e_m][~tb[e_m]])
            w45 = sl(et + 300_000, et + 360_000)
            fvb = _vwap(px[w45][tb[w45]], q[w45][tb[w45]])
            fvs = _vwap(px[w45][~tb[w45]], q[w45][~tb[w45]])
            drift = float("nan")
            if all(np.isfinite(v) for v in (evb, evs, fvb, fvs)):
                drift = side * (np.log((fvb + fvs) / 2.0)
                                - np.log((evb + evs) / 2.0)) * 1e4
            out_rows.append([
                e["set"], int(e["fold"]), d_, int(e["pos"]), side,
                round(spread, 3) if np.isfinite(spread) else "nan",
                round(delta, 3) if np.isfinite(delta) else "nan",
                round(net_tape, 3) if np.isfinite(net_tape) else "nan",
                fb, int(bool(thr60.any())), int(bool(thr300.any())),
                int(bool(tch60.any())), round(cons, 4), int(xdef),
                round(drift, 3) if np.isfinite(drift) else "nan"])
        print(f"[metrics] {d_}: {len(day_ev)} events", flush=True)

    m = pd.DataFrame(out_rows, columns=M_COLS)
    m.to_csv(p_m, sep="\t", index=False)
    notes = open(os.path.join(OUT_DIR, "plan_notes.txt")).read()
    n_bound = int(notes.split("\t")[1])
    with open(p_s, "a") as fh:
        for (st_, k), g in m.groupby(["set", "fold"]):
            num = g.apply(pd.to_numeric, errors="coerce")
            fh.write("\t".join(map(str, [
                st_, k, len(g), int(num["spread_bps"].isna().sum()),
                round(num["spread_bps"].median(), 3),
                round(num["delta_exec"].median(), 3),
                round(num["delta_exec"].quantile(.25), 3),
                round(num["net_tape"].median(), 3),
                round(num["net_tape"].quantile(.25), 3),
                round(num["net_tape"].mean(), 3),
                round(num["ent_def60"].mean(), 4),
                round(num["ent_def300"].mean(), 4),
                round(num["exit_def300"].mean(), 4),
                round(num["m4_drift"].median(), 3), n_bound])) + "\n")

    # ---- pre-registered verdicts
    s = pd.read_csv(p_s, sep="\t")
    e1 = s[s["set"] == "E1"]
    p1a = bool((e1["delta_med"].abs() <= 2.0).all())
    p1b = float(e1["net_tape_med"].median()) > 0
    p2a = float(e1["ent_def60_rate"].median()) >= 0.80
    p2b = float(e1["exit_def300_rate"].median()) >= 0.80
    print("=" * 72)
    print(f"P1 pricing gap: |med delta_exec|<=2 all folds: {p1a}; "
          f"E1 net_tape med-over-folds "
          f"{float(e1['net_tape_med'].median()):+.2f} > 0: {p1b} "
          f"-> {'PASS' if p1a and p1b else 'FAIL/GREY (see report)'}")
    print(f"P2 maker: entry def-fill60 med "
          f"{float(e1['ent_def60_rate'].median()):.3f} >= 0.80: {p2a}; "
          f"exit def-fill300 med "
          f"{float(e1['exit_def300_rate'].median()):.3f} >= 0.80: {p2b}")
    print("=" * 72)


# ---------------------------------------------------------------- round 2
# design_r2.md (FROZEN): sampling widened to ALL E1 event days; new
# maker-chain deployment-accounting arm (P1r2 primary): maker entry
# 60 s definite-fill gate (no fill -> no trade, rate recorded); maker
# exit at exit Close 300 s definite -> 2 bps RT, else taker tape ->
# 6 bps RT. Round-1 outputs untouched.
SEED2 = 20_260_727
M2_COLS = M_COLS + ["net_chain"]
SUM2_COLS = SUM_COLS + ["chain_med", "chain_q1", "chain_mean",
                        "ent_excl_rate"]


def stage_plan2(args):
    os.makedirs(OUT_DIR, exist_ok=True)
    ev = build_events()
    rng = np.random.default_rng(SEED2)
    keep_frames, man = [], []
    for k in g3.FOLDS:
        days = sorted(ev[(ev["fold"] == k)
                         & (ev["set"] == "E1")]["date"].unique())
        sub = ev[(ev["fold"] == k) & (ev["date"].isin(days))].copy()
        parts = []
        for d_, g in sub.groupby("date"):
            g1 = g[g["set"] == "E1"]
            g2 = g[g["set"] == "E2"].sort_values("pos")
            if len(g2) > E2_PER_DAY:
                sel = rng.choice(len(g2), size=E2_PER_DAY, replace=False)
                g2 = g2.iloc[np.sort(sel)]
            parts.append(pd.concat([g1, g2]))
            man.append([k, d_, len(g1), len(g2),
                        f"BTCUSDT-aggTrades-{d_}.zip"])
        keep_frames.append(pd.concat(parts))
    kept = pd.concat(keep_frames).sort_values(["fold", "pos"])
    end_day = kept["exit_ts"].astype(float).add(300.0).map(utc_date)
    n_bound = int((end_day != kept["date"]).sum())
    kept = kept[end_day == kept["date"]]
    kept.to_csv(os.path.join(OUT_DIR, "results_events2.tsv"), sep="\t",
                index=False)
    pd.DataFrame(man, columns=MANIFEST_COLS).to_csv(
        os.path.join(OUT_DIR, "results_manifest2.tsv"), sep="\t",
        index=False)
    with open(os.path.join(OUT_DIR, "plan_notes2.txt"), "w") as fh:
        fh.write(f"boundary_dropped\t{n_bound}\n")
    print(f"[plan2] {len(kept)} events kept ({n_bound} boundary-"
          f"dropped), {len(man)} day files", flush=True)


def stage_fetch2(args):
    os.makedirs(DATA_DIR, exist_ok=True)
    man = pd.read_csv(os.path.join(OUT_DIR, "results_manifest2.tsv"),
                      sep="\t")
    days = sorted(man["date"].unique())
    got, skip = 0, 0
    for d_ in days:
        f = os.path.join(DATA_DIR, f"BTCUSDT-aggTrades-{d_}.zip")
        if os.path.exists(f) and os.path.getsize(f) > 100_000:
            skip += 1
            continue
        url = URL.format(d=d_)
        for attempt in (1, 2):
            rc = os.system(f'curl -sS --fail --max-time 300 -o "{f}" '
                           f'"{url}"')
            if rc == 0 and os.path.getsize(f) > 100_000:
                break
            if attempt == 2:
                raise RuntimeError(f"fetch failed: {url}")
            time.sleep(3)
        got += 1
        if got % 25 == 0:
            print(f"[fetch2] {got} downloaded...", flush=True)
    print(f"[fetch2] done: {got} downloaded, {skip} cached "
          f"({len(days)} total)", flush=True)


def stage_metrics2(args):
    ev = pd.read_csv(os.path.join(OUT_DIR, "results_events2.tsv"),
                     sep="\t")
    p_m = os.path.join(OUT_DIR, "results_m1m4_r2.tsv")
    p_s = os.path.join(OUT_DIR, "results_summary_r2.tsv")
    for p, cols in ((p_m, M2_COLS), (p_s, SUM2_COLS)):
        if os.path.exists(p):
            os.remove(p)
        with open(p, "w") as fh:
            fh.write("\t".join(cols) + "\n")

    out_rows = []
    for d_, day_ev in ev.groupby("date"):
        ts, px, q, mkr = _load_day(d_)
        tb = ~mkr
        for _, e in day_ev.iterrows():
            side = int(e["side"])
            et = float(e["entry_ts"]) * 1000
            xt = float(e["exit_ts"]) * 1000
            sl = lambda a, b: slice(np.searchsorted(ts, a),
                                    np.searchsorted(ts, b))
            x_m = sl(xt, xt + 60_000)
            vb = _vwap(px[x_m][tb[x_m]], q[x_m][tb[x_m]])
            vs = _vwap(px[x_m][~tb[x_m]], q[x_m][~tb[x_m]])
            mid_x = (vb + vs) / 2.0
            spread = ((vb - vs) / mid_x * 1e4
                      if np.isfinite(vb) and np.isfinite(vs)
                      else float("nan"))
            l5 = sl(xt + 55_000, xt + 60_000)
            fb = 0
            base = _vwap(px[l5], q[l5])
            if not np.isfinite(base):
                base, fb = _vwap(px[x_m], q[x_m]), 1
            half = (spread / 2.0 if np.isfinite(spread) else 0.0)
            p_tape = base * (1.0 - side * half / 1e4) \
                if np.isfinite(base) else float("nan")
            delta = (side * (np.log(p_tape) - np.log(e["exit_close"]))
                     * 1e4 if np.isfinite(p_tape) else float("nan"))
            net_tape = (side * (np.log(p_tape)
                                - np.log(e["entry_close"])) * 1e4
                        - MIXED_RT if np.isfinite(p_tape)
                        else float("nan"))
            lim = float(e["entry_close"])
            w60 = sl(et + 60_000, et + 120_000)
            w300 = sl(et + 60_000, et + 360_000)
            if side > 0:
                thr60 = px[w60] < lim
                thr300 = px[w300] < lim
                tch60 = px[w60] <= lim
                cons = float(q[w60][px[w60] <= lim].sum())
            else:
                thr60 = px[w60] > lim
                thr300 = px[w300] > lim
                tch60 = px[w60] >= lim
                cons = float(q[w60][px[w60] >= lim].sum())
            limx = float(e["exit_close"])
            wx = sl(xt + 60_000, xt + 360_000)
            xdef = bool((px[wx] > limx).any()) if side > 0 \
                else bool((px[wx] < limx).any())
            e_m = sl(et, et + 60_000)
            evb = _vwap(px[e_m][tb[e_m]], q[e_m][tb[e_m]])
            evs = _vwap(px[e_m][~tb[e_m]], q[e_m][~tb[e_m]])
            w45 = sl(et + 300_000, et + 360_000)
            fvb = _vwap(px[w45][tb[w45]], q[w45][tb[w45]])
            fvs = _vwap(px[w45][~tb[w45]], q[w45][~tb[w45]])
            drift = float("nan")
            if all(np.isfinite(v) for v in (evb, evs, fvb, fvs)):
                drift = side * (np.log((fvb + fvs) / 2.0)
                                - np.log((evb + evs) / 2.0)) * 1e4
            # ---- maker-chain arm (design_r2)
            ent_ok = bool(thr60.any())
            gross_close = side * (np.log(e["exit_close"])
                                  - np.log(e["entry_close"])) * 1e4
            if not ent_ok:
                chain = float("nan")
            elif xdef:
                chain = gross_close - MAKER_RT
            else:
                chain = net_tape          # taker fallback, 6 bps RT
            out_rows.append([
                e["set"], int(e["fold"]), d_, int(e["pos"]), side,
                round(spread, 3) if np.isfinite(spread) else "nan",
                round(delta, 3) if np.isfinite(delta) else "nan",
                round(net_tape, 3) if np.isfinite(net_tape) else "nan",
                fb, int(ent_ok), int(bool(thr300.any())),
                int(bool(tch60.any())), round(cons, 4), int(xdef),
                round(drift, 3) if np.isfinite(drift) else "nan",
                round(chain, 3) if np.isfinite(chain) else "nan"])
        print(f"[metrics2] {d_}: {len(day_ev)} events", flush=True)

    m = pd.DataFrame(out_rows, columns=M2_COLS)
    m.to_csv(p_m, sep="\t", index=False)
    notes = open(os.path.join(OUT_DIR, "plan_notes2.txt")).read()
    n_bound = int(notes.split("\t")[1])
    with open(p_s, "a") as fh:
        for (st_, k), g in m.groupby(["set", "fold"]):
            num = g.apply(pd.to_numeric, errors="coerce")
            fh.write("\t".join(map(str, [
                st_, k, len(g), int(num["spread_bps"].isna().sum()),
                round(num["spread_bps"].median(), 3),
                round(num["delta_exec"].median(), 3),
                round(num["delta_exec"].quantile(.25), 3),
                round(num["net_tape"].median(), 3),
                round(num["net_tape"].quantile(.25), 3),
                round(num["net_tape"].mean(), 3),
                round(num["ent_def60"].mean(), 4),
                round(num["ent_def300"].mean(), 4),
                round(num["exit_def300"].mean(), 4),
                round(num["m4_drift"].median(), 3), n_bound,
                round(num["net_chain"].median(), 3),
                round(num["net_chain"].quantile(.25), 3),
                round(num["net_chain"].mean(), 3),
                round(float(num["net_chain"].isna().mean()), 4)]))
                + "\n")

    s = pd.read_csv(p_s, sep="\t")
    e1 = s[s["set"] == "E1"]
    valid = e1[e1["n_ev"] >= 100]
    med_chain = float(valid["chain_med"].median())
    print("=" * 72)
    print(f"P1r2 maker-chain: valid folds {len(valid)}/4 "
          f"(n_ev >= 100); med-over-valid chain_med {med_chain:+.2f}"
          f" -> {'PASS' if len(valid) >= 3 and med_chain > 0 else 'FAIL'}")
    print(f"P2 (full sample): entry def60 med "
          f"{float(e1['ent_def60_rate'].median()):.3f}; exit def300 "
          f"med {float(e1['exit_def300_rate'].median()):.3f}")
    print("=" * 72)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True,
                    choices=["plan", "fetch", "metrics", "plan2",
                             "fetch2", "metrics2"])
    args = ap.parse_args()
    dict(plan=stage_plan, fetch=stage_fetch, metrics=stage_metrics,
         plan2=stage_plan2, fetch2=stage_fetch2,
         metrics2=stage_metrics2)[args.stage](args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
