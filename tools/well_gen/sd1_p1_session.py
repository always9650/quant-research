"""session_drift1 P1 — S1 session directional drift + S2 tradability (spec design.md, frozen 30fddf6).
Slot matrix: half-hour log returns M[day, slot] (48 slots/day, UTC), complete grid with ffill on gaps, dev 2020-01-01..2024-12-10.
  S1  per-session per-hour drift (bps/h), vol/h, drift/vol; null 1 = rotate the clock by k half-hour slots (200 draws);
      null 2 = vol-clock implied US drift (day return x US share of squared slot returns); 30-day block bootstrap CIs;
      NY-clock US session (09:30-16:00 America/New_York) as DST placebo; yearly; weekday/weekend
  S2  E1 long-only during US session (2 legs/day, maker 2 / taker 7 bps); E2 W1 direction held only in US hours vs W1 full
Writes reports/sd1_p1_session.md, sd1_p1_cells.tsv"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np, pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.well_gen.sd1_common import (load_1min, build_segments_full, UNIVERSE9, REP, DEV_END, MAIN_START, SESS_UTC, MAKER, TAKER, sharpe)   # noqa: E402

N_NULL = 200; N_BOOT = 1000; BLOCK = 30; SEED = 20260914
SLOTS = 48
SESS_SLOTS = {k: (int(a * 2), int(b * 2)) for k, (a, b) in SESS_UTC.items()}     # [start, end) in half-hour slots


def slot_matrix(sym: str, start=MAIN_START, end=DEV_END):
    p = load_1min(sym)
    ts = pd.to_datetime(p["m"] * 60, unit="s") + pd.Timedelta(minutes=1)          # close-time stamps
    s = pd.Series(np.log(p["c"]), index=ts)
    grid = pd.date_range(start, end, freq="30min", inclusive="left")
    lc = s.reindex(grid).ffill().bfill()
    r = lc.diff().fillna(0.0).to_numpy()                                             # return of slot j = lc[j] - lc[j-1]
    n_days = len(grid) // SLOTS
    return r[:n_days * SLOTS].reshape(n_days, SLOTS), pd.DatetimeIndex(grid[::SLOTS][:n_days])


def sess_sum(M: np.ndarray, a: int, b: int) -> np.ndarray:
    return M[:, a:b].sum(axis=1)


def rotate(M: np.ndarray, k: int) -> np.ndarray:
    flat = np.roll(M.reshape(-1), -k)
    return flat.reshape(M.shape)


def ny_us_mask(days: pd.DatetimeIndex) -> np.ndarray:
    """(n_days, 48) mask of UTC half-hour slots inside 09:30-16:00 America/New_York of that UTC day."""
    mask = np.zeros((len(days), SLOTS), bool)
    for i, d in enumerate(days):
        ny_day = pd.Timestamp(pd.Timestamp(d).date()).tz_localize("America/New_York")     # same calendar date, NY clock
        st = ny_day + pd.Timedelta(hours=9, minutes=30); en = ny_day + pd.Timedelta(hours=16)
        st_u = st.tz_convert("UTC").tz_localize(None); en_u = en.tz_convert("UTC").tz_localize(None)
        a = int(((st_u - d).total_seconds()) // 1800); b = int(((en_u - d).total_seconds()) // 1800)
        a = max(0, min(SLOTS, a)); b = max(0, min(SLOTS, b))
        mask[i, a:b] = True
    return mask


def block_boot(x: np.ndarray, rng, n_boot=N_BOOT, b=BLOCK):
    n = len(x); nblk = int(np.ceil(n / b))
    starts = rng.integers(0, n - b + 1, size=(n_boot, nblk))
    idx = (starts[:, :, None] + np.arange(b)[None, None, :]).reshape(n_boot, -1)[:, :n]
    m = x[idx].mean(axis=1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def main():
    REP.mkdir(parents=True, exist_ok=True); rng = np.random.default_rng(SEED)
    mats = {}; days = None
    for s in UNIVERSE9:
        M, d = slot_matrix(s); mats[s] = M; days = d if days is None else days
    # symbols listed after 2020-01-01 have flat (ffill/bfill) leading rows -> zero returns; pooled EW mean is unaffected in sign, exposure diluted; note in report
    pooled = np.mean([mats[s] for s in UNIVERSE9], axis=0)
    years = days.year.to_numpy(); wkday = days.weekday.to_numpy() < 5
    rows = []
    for name, M in (("U9", pooled), ("BTC", mats["BTCUSDT"])):
        # ── S1 sessions ──
        stats = {}
        for k, (a, b) in SESS_SLOTS.items():
            r = sess_sum(M, a, b); h = (b - a) / 2.0
            stats[k] = dict(drift_bph=r.mean() * 1e4 / h, vol_ph=r.std() * 1e4 / np.sqrt(h), n=len(r))
            stats[k]["dv"] = stats[k]["drift_bph"] / stats[k]["vol_ph"]
        a, b = SESS_SLOTS["US"]; h_us = (b - a) / 2.0
        r_us = sess_sum(M, a, b); us_bph = r_us.mean() * 1e4 / h_us
        lo, hi = block_boot(r_us * 1e4 / h_us, rng)
        # null 1: rotated clock (US window fixed length 13 slots at rotated position)
        null = np.array([sess_sum(rotate(M, int(k)), a, b).mean() * 1e4 / h_us for k in rng.integers(1, SLOTS, size=N_NULL)])
        # null 2: vol clock
        sq = M ** 2; share = sq[:, a:b].sum(axis=1) / np.maximum(sq.sum(axis=1), 1e-18)
        implied = M.sum(axis=1) * share
        d_vol = (r_us - implied) * 1e4 / h_us; vlo, vhi = block_boot(d_vol, rng)
        # NY clock
        mask = ny_us_mask(days); r_ny = (M * mask).sum(axis=1); h_ny = mask.sum(axis=1) / 2.0
        ny_bph = (r_ny / np.maximum(h_ny, 1e-9)).mean() * 1e4
        d_clock = (r_ny / np.maximum(h_ny, 1e-9) - r_us / h_us) * 1e4
        null_clock = np.array([((M * mask).sum(axis=1) / np.maximum(h_ny, 1e-9) - sess_sum(rotate(M, int(k)), a, b) / h_us).mean() * 1e4
                               for k in rng.integers(1, SLOTS, size=N_NULL)])
        yr = pd.Series(r_us * 1e4 / h_us, index=years).groupby(level=0).mean()
        wk = r_us[wkday].mean() * 1e4 / h_us; we = r_us[~wkday].mean() * 1e4 / h_us
        others = np.mean([stats[k]["drift_bph"] for k in ("ASIA", "EU", "LATE")])
        rows.append(dict(scope=name, arm="S1_US", us_bph=us_bph, ci_lo=lo, ci_hi=hi, others_bph=others, null_p50=float(np.median(null)), null_p95=float(np.percentile(null, 95)),
                         vol_excess_bph=float(d_vol.mean()), vol_ci_lo=vlo, vol_ci_hi=vhi, ny_bph=ny_bph, clock_diff=float(d_clock.mean()),
                         clock_null_p95=float(np.percentile(np.abs(null_clock), 95)), years_pos=int((yr > 0).sum()), n_years=len(yr),
                         weekday_bph=wk, weekend_bph=we, yearly=" ".join(f"{y}:{v:+.2f}" for y, v in yr.items()),
                         sessions=" ".join(f"{k}:{v['drift_bph']:+.2f}/{v['vol_ph']:.1f}" for k, v in stats.items())))
        rows[-1]["gate"] = bool(us_bph > rows[-1]["null_p95"] and vlo > 0 and rows[-1]["years_pos"] >= 4 and lo > 0)
        # ── S2 E1 ──
        for cost, tag in ((MAKER, "maker"), (TAKER, "taker")):
            net = r_us - 2 * cost
            ser = pd.Series(net, index=days)
            yrn = ser.groupby(ser.index.year).mean() * 365 * 100
            rows.append(dict(scope=name, arm=f"E1_{tag}", ann_pct=float(net.mean() * 365 * 100), sharpe=sharpe(ser), years_pos=int((yrn > 0).sum()), n_years=len(yrn),
                             yearly=" ".join(f"{y}:{v:+.1f}" for y, v in yrn.items()), gate=bool(tag == "maker" and net.mean() > 0 and sharpe(ser) > 0.5)))
        print(name, "US bph", round(us_bph, 3), "CI", round(lo, 3), round(hi, 3), "null95", round(float(np.percentile(null, 95)), 3),
              "vol-excess", round(float(d_vol.mean()), 3), "[", round(vlo, 3), round(vhi, 3), "]", "NY", round(ny_bph, 3), "yrs", int((yr > 0).sum()), flush=True)
    # ── S2 E2: W1 direction only in US hours ──
    seg = build_segments_full(); seg = seg[(seg.ts + pd.Timedelta(hours=24) <= DEV_END) & (seg.ts >= MAIN_START)].copy()
    a, b = SESS_SLOTS["US"]
    day_index = {d: i for i, d in enumerate(days)}
    seg["day0"] = (seg.ts + pd.Timedelta(hours=4)).dt.floor("D")
    seg = seg[seg.day0.isin(day_index)]
    r_us_sym = {s: sess_sum(mats[s], a, b) for s in UNIVERSE9}
    seg["r_us"] = [r_us_sym[s][day_index[d]] for s, d in zip(seg.sym, seg.day0)]
    prev = seg.groupby("sym").sig1.shift(1).fillna(0.0)
    for cost, tag in ((MAKER, "maker"), (TAKER, "taker")):
        full = seg.sig1 * seg.seg_fwd - (seg.sig1 - prev).abs() * cost
        e2 = seg.sig1 * seg.r_us - 2 * cost
        fb = pd.Series(full.to_numpy(), index=seg.ts).groupby(level=0).mean(); eb = pd.Series(e2.to_numpy(), index=seg.ts).groupby(level=0).mean()
        rows.append(dict(scope="U9", arm=f"E2_{tag}", ann_pct=float(eb.mean() * 365 * 100), sharpe=sharpe(eb), base_sharpe=sharpe(fb), dsharpe=sharpe(eb) - sharpe(fb),
                         gate=bool(tag == "maker" and sharpe(eb) - sharpe(fb) >= 0.05)))
        print(f"E2_{tag}: W1 full Sharpe {sharpe(fb):+.3f} -> US-only {sharpe(eb):+.3f}", flush=True)
    D = pd.DataFrame(rows); D.to_csv(REP / "sd1_p1_cells.tsv", sep="\t", index=False, float_format="%.4f")
    write(D, len(days))


def write(D, n_days):
    def md(df):
        cols = list(df.columns); out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
        for _, r in df.iterrows():
            out.append("| " + " | ".join(f"{v:.3f}" if isinstance(v, float) else str(v) for v in r.tolist()) + " |")
        return "\n".join(out)
    s1 = D[D.arm == "S1_US"]; e = D[D.arm.str.startswith("E")]
    L = ["# session_drift1 P1 — 時段方向漂移（S1）與可交易性（S2）", "",
         f"dev 2020-01-01→2024-12-10（{n_days} 日），半小時 slot 矩陣；U9 = 九幣等權（2020 後上市者前段以 0 報酬填充，稀釋不改符號）。單位 bps/h。",
         "null 1 = 旋轉時鐘 200 抽（US 視窗長度不變、位置隨機）；null 2 = vol 時鐘隱含漂移；CI = 30 日 block bootstrap 95%；NY = 09:30–16:00 America/New_York（DST 自動）。", "",
         f"- S1 gate：**{int(s1.gate.sum())}/2**；S2 gate：**{int(e.gate.sum())}/{len(e)}**", "",
         "## S1", "", md(s1[["scope", "us_bph", "ci_lo", "ci_hi", "others_bph", "null_p50", "null_p95", "vol_excess_bph", "vol_ci_lo", "vol_ci_hi", "ny_bph", "clock_diff", "clock_null_p95", "years_pos", "n_years", "weekday_bph", "weekend_bph", "gate"]]), "",
         "各時段 漂移 bps/h / vol bps/√h：", "", md(s1[["scope", "sessions"]]), "", "US 逐年（bps/h）：", "", md(s1[["scope", "yearly"]]), "",
         "## S2", "", md(e[["scope", "arm", "ann_pct", "sharpe", "base_sharpe", "dsharpe", "years_pos", "n_years", "gate", "yearly"]].fillna("-")), ""]
    (REP / "sd1_p1_session.md").write_text("\n".join(L))


if __name__ == "__main__":
    main()
