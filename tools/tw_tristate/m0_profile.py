"""M0 -- intraday time-of-day profile on the 30-minute checkpoint cache (design §4.1).

A MEASUREMENT (null reference for A2 / handbook 8.1 & 7.7), not a strategy. All
faces are spent (DEV 2019-01..2024-12 and 2025-01..2026-08-06), so every number
is exploratory (L-TWX09 / L-FT01). Days after 2026-08-06 are never touched.

Sub-windows (checkpoint VWAP -> next checkpoint VWAP, gross, simple return):

    c01>c02  09:01-09:15 -> 09:15-09:30      c06>c07  11:00-11:30 -> 11:30-12:00
    c02>c03  09:15-09:30 -> 09:30-10:00      c07>c08  11:30-12:00 -> 12:00-12:30
    c03>c04  09:30-10:00 -> 10:00-10:30      c08>c09  12:00-12:30 -> 12:30-13:00
    c04>c05  10:00-10:30 -> 10:30-11:00      c09>c10  12:30-13:00 -> 13:00-13:25
    c05>c06  10:30-11:00 -> 11:00-11:30
  aggregates  c01>c10 (= tw_xsec W leg vw15 -> vwpc), vw30>c10 (= census leg,
              -24.3 bps), c01>c02 (early), c06>c09 (11:30 -> 13:00), c09>c10 (close)

Strata (each a (date x sym) mask from `handbook_pool`): all names with prints,
hygiene, day-trade candidates (09:30), overnight candidates & S (13:00), plus the
two measurement-only null strata (dt_share(t-1) terciles, dFin(t-1)/v20 terciles
inside hygiene) and the P-A / P-B 09:30 pools as context.

Per stratum x sub-window: DEV mean (bps), %days > 0, block bootstrap 5-95% CI
(block = 5), four-fold TEST-face day means -> median / Q1 (2nd lowest), per-year
sign table (2019-2024 DEV, 2025 / 2026<=08-06 spent face). Subset strata carry a
same-size random-name null drawn from hygiene (200 draws, fold-median p5/p95).

Also: the 0050 sanity check against tw_xsec A' §1.3 (24h +11.31 bps/day, same
window overnight +8.61), and the coarse A2 pre-gate (§4.3): checkpoint versions
of signals (i)-(iii) vs a time-aligned random-name null.

    uv run --no-sync python -m tools.tw_tristate.m0_profile \
        --out autoresearch/tw_stock_tristate/reports/m000_profile_tables.md
"""
from __future__ import annotations

import argparse
import os
import time

import numpy as np
import pandas as pd

from tools.tw_strong_move.common import load_panels
from tools.tw_tristate.common import (POOLS_PKL, REPORTS, SPENT_END, SPENT_START, WINDOWS,
                                      block_boot_ci, load_cp_panels, load_margin_panels, md, sign_str)
from tools.tw_xsec.common import get_engine
from tools.tw_xsec.folds import dev_index, folds
from tools.tw_xsec.g2_5_gate import legs

ANN = 245
MIN_NAMES = 3
DRAWS = 200
BOOT = 1000
TAGS = list(WINDOWS)
A_PRIME = {"0050_24h_bps": 11.31, "0050_on_bps": 8.61,
           "0050_on_fold_ann": (11.7, -34.4, 17.8, 25.5), "0050_24h_fold_ann": (10.5, -48.1, 33.8, 25.7)}
GATE_K = ("c03", "c04", "c05", "c06")           # signal completes <= 11:30 (8.1 mid-session)


# ── legs ──────────────────────────────────────────────────────────────────
def segment_returns(cp: dict) -> dict[str, pd.DataFrame]:
    vw = {t: cp[f"vwap_{t}"] for t in TAGS}
    out = {}
    for a, b in zip(TAGS[:-1], TAGS[1:]):
        out[f"{a}>{b}"] = vw[b] / vw[a] - 1.0
    v1, v2 = cp["v_c01"].fillna(0), cp["v_c02"].fillna(0)
    vw30 = (vw["c01"].fillna(0) * v1 + vw["c02"].fillna(0) * v2) / (v1 + v2).replace(0, np.nan)
    out["c01>c10"] = vw["c10"] / vw["c01"] - 1.0
    out["vw30>c10"] = vw["c10"] / vw30 - 1.0
    out["vw30>c03"] = vw["c03"] / vw30 - 1.0
    out["c02>c10"] = vw["c10"] / vw["c02"] - 1.0
    out["c03>c06"] = vw["c06"] / vw["c03"] - 1.0
    out["c06>c09"] = vw["c09"] / vw["c06"] - 1.0
    return out


SEG_ORDER = [f"{a}>{b}" for a, b in zip(TAGS[:-1], TAGS[1:])] + \
    ["c01>c10", "vw30>c10", "vw30>c03", "c02>c10", "c03>c06", "c06>c09"]


# ── stats ─────────────────────────────────────────────────────────────────
def daily_mean(x: pd.DataFrame, mask: pd.DataFrame, min_names: int = MIN_NAMES) -> pd.Series:
    m = mask.reindex_like(x).fillna(False).astype(bool)
    y = x.where(m)
    n = y.notna().sum(axis=1)
    return y.mean(axis=1).where(n.ge(min_names))


def series_stats(s: pd.Series, dev: pd.DatetimeIndex, fold_days: list, spent: pd.DatetimeIndex,
                 rng) -> dict:
    d = s.reindex(dev)
    x = d.to_numpy(dtype=float)
    fm = np.array([np.nanmean(s.reindex(f).to_numpy(dtype=float)) * 1e4 for f in fold_days])
    lo, hi = block_boot_ci(x, 5, BOOT, rng)
    yr = d.groupby(d.index.year).mean() * 1e4
    sp = s.reindex(spent)
    spy = sp.groupby(sp.index.year).mean() * 1e4
    return {"mean": float(np.nanmean(x) * 1e4), "pos": float(np.nanmean(x > 0)),
            "days": int(np.isfinite(x).sum()), "ci5": lo * 1e4, "ci95": hi * 1e4,
            "fold_med": float(np.median(fm)), "fold_q1": float(np.sort(fm)[1]), "folds": fm,
            "years": yr, "signs": sign_str(yr.to_numpy()), "spent_mean": float(np.nanmean(sp) * 1e4),
            "spent_years": spy, "spent_signs": sign_str(spy.to_numpy())}


def random_null(seg: pd.DataFrame, pool: pd.DataFrame, k_per_day: pd.Series, dev: pd.DatetimeIndex,
                fold_days: list, draws: int, rng) -> tuple[float, float, float]:
    """fold-median of daily means for `draws` random same-size baskets from `pool`;
    returns (p5, p50, p95) in bps."""
    ok = pool.reindex(index=dev, columns=seg.columns).fillna(False).to_numpy(dtype=bool) & \
        seg.reindex(dev).notna().to_numpy()
    R = seg.reindex(dev).to_numpy(dtype=float)
    k = k_per_day.reindex(dev).fillna(0).to_numpy(dtype=int)
    n_ok = ok.sum(axis=1)
    k = np.minimum(k, n_ok)
    fpos = [dev.get_indexer(f) for f in fold_days]
    fpos = [f[f >= 0] for f in fpos]
    out = np.empty(draws)
    rows = np.where(k >= MIN_NAMES)[0]
    for i in range(draws):
        u = rng.random(ok.shape)
        u[~ok] = -1.0
        srt = -np.sort(-u, axis=1)
        thr = np.full(len(k), 2.0)
        thr[rows] = srt[rows, k[rows] - 1]
        pick = u >= thr[:, None]
        dm = np.where(pick, R, np.nan)
        with np.errstate(all="ignore"):
            dm = np.nanmean(dm, axis=1)
        dm[k < MIN_NAMES] = np.nan
        out[i] = np.median([np.nanmean(dm[f]) for f in fpos]) * 1e4
    return float(np.percentile(out, 5)), float(np.percentile(out, 50)), float(np.percentile(out, 95))


# ── coarse A2 pre-gate (§4.3) ─────────────────────────────────────────────
def coarse_signals(cp: dict) -> dict[str, dict[str, pd.DataFrame]]:
    """Checkpoint versions of handbook signals (i)-(iii); trigger at the END of
    window k (k in GATE_K), first trigger per (day, name) only."""
    vw = {t: cp[f"vwap_{t}"] for t in TAGS}
    v = {t: cp[f"v_{t}"].fillna(0) for t in TAGS}
    px = {t: cp[f"px_{t}"] for t in TAGS}
    hi = {t: cp[f"hi_{t}"] for t in TAGS}
    # session VWAP at the end of each window
    cum_cv, cum_v, sv = 0.0, 0.0, {}
    for t in TAGS:
        cum_cv = cum_cv + (vw[t] * v[t]).fillna(0)
        cum_v = cum_v + v[t]
        sv[t] = cum_cv / cum_v.replace(0, np.nan)
    sig = {"i_vwap_reclaim": {}, "ii_maxvol_break": {}, "iii_newhigh_vol": {}}
    prev_hi_max, prev_v_max, hi_of_maxvol, v_of_newhigh = None, None, None, None
    for j, t in enumerate(TAGS):
        if j == 0:
            prev_hi_max, prev_v_max = hi[t].copy(), v[t].copy()
            hi_of_maxvol, v_of_newhigh = hi[t].copy(), v[t].copy()
            continue
        if t in GATE_K:
            tp = TAGS[j - 1]
            sig["i_vwap_reclaim"][t] = px[tp].lt(sv[tp]) & px[t].ge(sv[t])
            sig["ii_maxvol_break"][t] = px[t].gt(hi_of_maxvol) & v[t].gt(prev_v_max)
            sig["iii_newhigh_vol"][t] = hi[t].gt(prev_hi_max) & v[t].gt(v_of_newhigh)
        newhigh = hi[t].gt(prev_hi_max)
        v_of_newhigh = v[t].where(newhigh, v_of_newhigh)
        prev_hi_max = np.fmax(prev_hi_max, hi[t])
        newmax = v[t].gt(prev_v_max)
        hi_of_maxvol = hi[t].where(newmax, hi_of_maxvol)
        prev_v_max = np.fmax(prev_v_max, v[t])
    # first trigger only
    for name, d in sig.items():
        fired = None
        for t in GATE_K:
            m = d[t].fillna(False).astype(bool)
            if fired is not None:
                m = m & ~fired
            d[t] = m
            fired = m if fired is None else (fired | m)
    return sig


def gate_table(cp: dict, sig: dict, pool: pd.DataFrame, dev: pd.DatetimeIndex, fold_days: list,
               draws: int, rng) -> pd.DataFrame:
    vw = {t: cp[f"vwap_{t}"] for t in TAGS}
    legs_k = {t: vw["c10"] / vw[TAGS[TAGS.index(t) + 1]] - 1.0 for t in GATE_K}
    pool_b = pool.reindex(dev).fillna(False).astype(bool)
    rows = []
    fpos = [dev.get_indexer(f) for f in fold_days]
    fpos = [f[f >= 0] for f in fpos]
    for name, d in sig.items():
        num = pd.Series(0.0, index=dev)
        den = pd.Series(0.0, index=dev)
        n_by_k = {}
        for t in GATE_K:
            m = (d[t].reindex(dev).fillna(False).astype(bool) & pool_b & legs_k[t].reindex(dev).notna())
            n_by_k[t] = m.sum(axis=1)
            num += legs_k[t].reindex(dev).where(m).sum(axis=1)
            den += m.sum(axis=1)
        dm = (num / den.replace(0, np.nan)).where(den.ge(MIN_NAMES))
        fm = np.array([np.nanmean(dm.iloc[f]) * 1e4 for f in fpos])
        # time-aligned random null: same count per (day, k), random pool names
        R = {t: legs_k[t].reindex(dev).to_numpy(dtype=float) for t in GATE_K}
        ok = {t: pool_b.to_numpy() & np.isfinite(R[t]) for t in GATE_K}
        kk = {t: np.minimum(n_by_k[t].to_numpy(dtype=int), ok[t].sum(axis=1)) for t in GATE_K}
        nulls = np.empty(draws)
        for i in range(draws):
            nsum = np.zeros(len(dev))
            dsum = np.zeros(len(dev))
            for t in GATE_K:
                k = kk[t]
                u = rng.random(ok[t].shape)
                u[~ok[t]] = -1.0
                srt = -np.sort(-u, axis=1)
                thr = np.full(len(k), 2.0)
                r = np.where(k > 0)[0]
                thr[r] = srt[r, k[r] - 1]
                pick = u >= thr[:, None]
                nsum += np.where(pick, R[t], 0.0).sum(axis=1)
                dsum += pick.sum(axis=1)
            with np.errstate(all="ignore"):
                dmn = nsum / dsum
            dmn[dsum < MIN_NAMES] = np.nan
            nulls[i] = np.median([np.nanmean(dmn[f]) for f in fpos]) * 1e4
        trig = sum(n_by_k.values())
        per_name_month = float(trig.sum() / max(pool_b.sum(axis=1).mean(), 1) / (len(dev) / 21.0))
        rows.append(dict(signal=name, triggers_per_day=float(trig.mean()),
                         trig_per_name_month=per_name_month,
                         k_share=" / ".join(f"{t}:{n_by_k[t].sum() / max(trig.sum(), 1):.2f}" for t in GATE_K),
                         gross_fold_med=float(np.median(fm)), gross_fold_q1=float(np.sort(fm)[1]),
                         folds=" / ".join(f"{x:+.1f}" for x in fm),
                         null_p5=float(np.percentile(nulls, 5)), null_p50=float(np.percentile(nulls, 50)),
                         null_p95=float(np.percentile(nulls, 95)),
                         vs_p95=float(np.median(fm) - np.percentile(nulls, 95)),
                         gate_pass=bool(np.median(fm) - np.percentile(nulls, 95) >= 10.0)))
    return pd.DataFrame(rows)


# ── 0050 sanity ───────────────────────────────────────────────────────────
def sanity_0050(p, ex, dev: pd.DatetimeIndex, F, base_dev: pd.DatetimeIndex,
                full: pd.DatetimeIndex | None = None) -> list[str]:
    """A′ §1.3's +11.31 / +8.61 are FULL-span means (2019-01-29..2026-09-02, the
    frozen face seen in aggregate); the per-fold A′ numbers are inner-val."""
    b24 = (p.adj_close["0050"] / p.adj_close["0050"].shift(1) - 1.0)
    bon = (ex["vw15"]["0050"].shift(-1) / ex["vwpc"]["0050"] - 1.0)
    out = ["| series | DEV mean bps/day | full-span mean bps/day | A′ §1.3 (full span) | per-fold TEST %/yr | per-fold inner-val %/yr | A′ per-fold (inner-val) |",
           "|---|---|---|---|---|---|---|"]
    for lab, s, ref, reff in (("0050 24h close-close", b24, A_PRIME["0050_24h_bps"], A_PRIME["0050_24h_fold_ann"]),
                              ("0050 same window o/n", bon, A_PRIME["0050_on_bps"], A_PRIME["0050_on_fold_ann"])):
        x = s.reindex(dev)
        te = [np.nanmean(s.reindex(base_dev[f.test])) * ANN * 100 for f in F]
        iv = [np.nanmean(s.reindex(base_dev[f.inner_val])) * ANN * 100 for f in F]
        xf = s.reindex(full) if full is not None else x
        out.append(f"| {lab} | {np.nanmean(x)*1e4:+.2f} (n={x.notna().sum()}) | "
                   f"{np.nanmean(xf)*1e4:+.2f} (n={xf.notna().sum()}) | {ref:+.2f} | "
                   + " / ".join(f"{v:+.1f}" for v in te) + " | " + " / ".join(f"{v:+.1f}" for v in iv)
                   + " | " + " / ".join(f"{v:+.1f}" for v in reff) + " |")
    return out


# ── main ──────────────────────────────────────────────────────────────────
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=os.path.join(REPORTS, "m000_profile_tables.md"))
    ap.add_argument("--tsv", default=os.path.join(REPORTS, "m000_profile.tsv"))
    ap.add_argument("--pools", default=POOLS_PKL)
    ap.add_argument("--draws", type=int, default=DRAWS)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    t0 = time.time()
    rng = np.random.default_rng(a.seed)

    p, ex = load_panels()
    P = pd.read_pickle(a.pools)
    idx, cols = P["idx"], P["cols"]
    cp = load_cp_panels()
    cp = {k: v.reindex(index=idx, columns=cols) for k, v in cp.items()}
    # fold geometry exactly as tw_xsec A′ (index = days where the aprime top-100 board has >= 20 names)
    V, _, _ = legs(p, ex, 100, "aprime")
    base_dev = dev_index(V.index)
    F = folds(len(base_dev))
    dev = base_dev
    fold_days = [base_dev[f.test] for f in F]
    spent = idx[(idx >= SPENT_START) & (idx <= SPENT_END)]
    print(f"loaded {time.time()-t0:.0f}s | DEV {len(dev)} d {dev[0].date()}..{dev[-1].date()} | "
          f"spent face {len(spent)} d {spent[0].date()}..{spent[-1].date()} | "
          f"folds TEST " + ", ".join(f"{d[0].date()}..{d[-1].date()}" for d in fold_days), flush=True)

    lines = [f"# M000 profile tables (auto-generated {pd.Timestamp.now():%Y-%m-%d %H:%M})", "",
             f"DEV {len(dev)} days {dev[0].date()}..{dev[-1].date()} (fold TEST faces: "
             + "; ".join(f"{d[0].date()}..{d[-1].date()}" for d in fold_days)
             + f"); spent face {spent[0].date()}..{spent[-1].date()} ({len(spent)} d). "
             "All bps are gross; `mean` = mean of equal-weight daily means (days with >= 3 names), `cell_mean` = pooled (t, sym) mean; CI = moving-block bootstrap (block 5, "
             f"{BOOT} reps, 5-95%); fold = TEST-face day mean; Q1 = 2nd lowest of 4.", ""]

    # 0. 0050 sanity
    full = V.index[V.index <= "2026-09-02"]
    lines += ["## 0. 0050 sanity vs tw_xsec A′ §1.3", ""] + sanity_0050(p, ex, dev, F, base_dev, full) + [""]
    print("\n".join(lines[-4:]), flush=True)

    # 1. strata
    segs = segment_returns(cp)
    has = cp["vwap_c01"].notna() & cp["vwap_c10"].notna()
    hyg = P["hygiene"]
    strata = {"all": has, "hygiene": hyg, "daytrade": P["daytrade"], "overnight_S": P["overnight_S"],
              "overnight": P["overnight"], "amp(hyg)": hyg & P["amp"],
              "hsA_0930": P["hsA_0930"], "hsB_0930": P["hsB_0930"]}
    null_for = {"daytrade": hyg, "overnight_S": hyg, "overnight": hyg, "amp(hyg)": hyg,
                "hsA_0930": hyg, "hsB_0930": hyg}
    # null strata: terciles inside hygiene (t-1 information only)
    dts = P["dt_share_t1"].where(hyg)
    q = dts.rank(axis=1, pct=True)
    for i, lab in enumerate(("T1_low", "T2", "T3_high")):
        strata[f"dt_share_t1 {lab}"] = q.gt(i / 3) & q.le((i + 1) / 3)
    mg = load_margin_panels(idx, cols, get_engine())
    v20 = cp["v_day"].rolling(20, min_periods=10).mean() * 1000.0          # shares
    dfin = (mg["fin_balance"].diff() / v20).shift(1).where(hyg)
    q2 = dfin.rank(axis=1, pct=True)
    for i, lab in enumerate(("T1_low", "T2", "T3_high")):
        strata[f"dFin_t1/v20 {lab}"] = q2.gt(i / 3) & q2.le((i + 1) / 3)
    # attention clause 13 (day-trade ratio) names: hygiene EXCLUDES attention(t-1), so
    # measure on hygiene-without-that-condition (the pool the flag would be applied to)
    strata["attention13_t1 (hyg ex-att)"] = P["hygiene_ex_att"] & P["attention13_t1"]
    strata["attention_any_t1 (hyg ex-att)"] = P["hygiene_ex_att"] & ~hyg

    rows = []
    for sname, mask in strata.items():
        mask = mask.reindex(index=idx, columns=cols).fillna(False).astype(bool)
        n_day = mask.sum(axis=1)
        for seg in SEG_ORDER:
            s = daily_mean(segs[seg], mask)
            st = series_stats(s, dev, fold_days, spent, rng)
            cells = segs[seg].where(mask).reindex(dev).to_numpy(dtype=float)
            r = dict(stratum=sname, seg=seg, names_per_day=float(n_day.reindex(dev).mean()),
                     cells=int(np.isfinite(cells).sum()), cell_mean=float(np.nanmean(cells) * 1e4),
                     cell_pos=float(np.nanmean(cells > 0)), **st)
            if sname in null_for and seg in ("c01>c10", "vw30>c10", "c01>c02", "c02>c03", "c06>c09", "c09>c10"):
                r["null_p5"], r["null_p50"], r["null_p95"] = random_null(
                    segs[seg], null_for[sname], n_day, dev, fold_days, a.draws, rng)
            rows.append(r)
        print(f"  stratum {sname:24s} names/day {n_day.reindex(dev).mean():7.1f} | c01>c10 "
              f"{rows[-1 - SEG_ORDER[::-1].index('c01>c10')]['mean']:+7.1f} bps  {time.time()-t0:.0f}s", flush=True)
    df = pd.DataFrame(rows)

    def tbl(sub: pd.DataFrame, with_null: bool = False) -> str:
        t = pd.DataFrame({
            "seg": sub.seg, "n/day": sub.names_per_day.round(1), "cells": sub.cells,
            "cell_mean": sub.cell_mean.round(1), "mean": sub["mean"].round(1),
            "CI5": sub.ci5.round(1), "CI95": sub.ci95.round(1), "%d>0": sub.pos.round(3),
            "fold_med": sub.fold_med.round(1), "fold_Q1": sub.fold_q1.round(1),
            "folds": sub.folds.map(lambda v: " / ".join(f"{x:+.0f}" for x in v)),
            "yrs 19-24": sub.years.map(lambda v: " / ".join(f"{x:+.0f}" for x in v.to_numpy())),
            "sign": sub.signs, "spent 25/26": sub.spent_years.map(
                lambda v: " / ".join(f"{x:+.0f}" for x in v.to_numpy())), "sign_sp": sub.spent_signs})
        if with_null:
            t["null p5/p50/p95"] = [("" if not np.isfinite(r.get("null_p50", np.nan)) else
                                     f"{r['null_p5']:+.0f} / {r['null_p50']:+.0f} / {r['null_p95']:+.0f}")
                                    for _, r in sub.iterrows()]
        return md(t)

    lines += ["## 1. Strata × sub-window (gross bps, equal weight)", ""]
    for sname in strata:
        sub = df[df.stratum == sname]
        lines += [f"### {sname}", "", tbl(sub, sname in null_for), ""]
    # P-TS-01 readings
    lines += ["## 2. P-TS-01 readings", ""]
    for sname in ("all", "hygiene", "daytrade"):
        sub = df[df.stratum == sname].set_index("seg")
        tot = sub.loc["c01>c10", "mean"]
        early = sub.loc["c01>c02", "mean"]
        late = sub.loc["c06>c09", "mean"]
        nine = sub.loc[[f"{x}>{y}" for x, y in zip(TAGS[:-1], TAGS[1:])], "mean"]
        best = nine.idxmax()
        lines.append(f"- **{sname}**: c01>c10 total {tot:+.1f} bps (fold-med {sub.loc['c01>c10','fold_med']:+.1f}); "
                     f"census vw30>c10 {sub.loc['vw30>c10','mean']:+.1f} (fold-med {sub.loc['vw30>c10','fold_med']:+.1f}); "
                     f"early c01>c02 {early:+.1f} = {early / tot if tot else np.nan:.2f} of total "
                     f"(vw30>c03 {sub.loc['vw30>c03','mean']:+.1f}); 11:30→13:00 c06>c09 {late:+.1f}; "
                     f"13:00→13:25 c09>c10 {sub.loc['c09>c10','mean']:+.1f}; best 30-min window {best} "
                     f"{nine.max():+.1f} (fold-med {sub.loc[best,'fold_med']:+.1f}); "
                     f"sum of 9 segments {nine.sum():+.1f}")
    lines.append("")

    # 3. coarse A2 gate
    print("  coarse A2 gate ...", flush=True)
    sig = coarse_signals(cp)
    gt = gate_table(cp, sig, P["daytrade"], dev, fold_days, a.draws, rng)
    lines += ["## 3. Coarse A2 pre-gate (§4.3): checkpoint signals on the day-trade pool, "
              "enter next-window VWAP, exit c10; null = same count per (day, k) random pool names", "",
              md(gt.round(1)), "",
              f"gate rule: any signal with gross fold-median ≥ null p95 + 10 bps → PASS. "
              f"Result: **{'PASS' if gt.gate_pass.any() else 'FAIL'}**", ""]
    print(md(gt.round(1)), flush=True)

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w") as f:
        f.write("\n".join(lines))
    flat = df.drop(columns=["folds", "years", "spent_years"]).copy()
    flat["folds"] = df.folds.map(lambda v: "/".join(f"{x:+.1f}" for x in v))
    flat["years"] = df.years.map(lambda v: "/".join(f"{x:+.1f}" for x in v.to_numpy()))
    flat["spent_years"] = df.spent_years.map(lambda v: "/".join(f"{x:+.1f}" for x in v.to_numpy()))
    flat.to_csv(a.tsv, sep="\t", index=False, float_format="%.3f")
    gt.to_csv(a.tsv.replace(".tsv", "_gate.tsv"), sep="\t", index=False, float_format="%.3f")
    print(f"wrote {a.out}, {a.tsv}  wall {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
