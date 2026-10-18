"""Gap look-ahead fix (HH-1213, design §8): re-read census leg A (gap, am leg) short side under v3.

v1 (frozen, 4a803e1): gap = adj_open(t) / adj_close(t-1) - 1 on the `back_adjust_ohlcv` track. On a
heuristic event day (|close[t]/close[t-1] - 1| > 10.5%) adj_close(t-1) = raw_close(t) * fac(t), so the
signal collapses to raw_open(t) / raw_close(t) - 1 -- close[t] is not known at 09:00.

v3 (design §8.2): gap = raw_open(t) / raw_close(t-1) - 1, both raw; |gap| > 10.5% is dropped BEFORE the
top-k ("opening detection, no trade"). Since round 2 (HH-1219, design §8.5) both prices are on the 1min
track, which is raw: raw_open = the open of the day's first 1min bar in 09:01-09:30 (`raw_open.py`), raw_close(t-1) =
px_last(t-1) (`same_track_prev_close`, tw_min_close_panel.pkl). tw_daily Close is NOT raw (yfinance-style
auto-adjust, repo CLAUDE.md; report §9).

v3_daily = the round-1 reading (HH-1217): same formula on tw_daily's Close with only the 10.5% heuristic
undone (raw_open = adj_open * raw_close / adj_close). Kept as a decomposition, not judged.

Everything else is `short_census.py` verbatim: same cache, same pools, folds, costs, slippage, fold-median.
v1 must reproduce reports/short_census_pool_census.tsv (gap rows) to 0.01 bps and v3_daily must reproduce
reports/gap_v3/r1/gap_v3_results.tsv (its `v3` rows), or the run stops.

    uv run python -m autoresearch.tw_stock_daytrading_operator.tools.gap_v3 \
        --raw-open ~/jobs/hh1219-raw-open/tw_min_open_first.pkl \
        --out-dir autoresearch/tw_stock_daytrading_operator/reports/gap_v3
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import time

import numpy as np
import pandas as pd

from modules.input_pin import verify_file
from tools.tw_strong_move.g3_intraday_census import (CACHE, LIMIT_UP, MIN_NAMES, PURGE, am_move, am_pool,
                                                     legs, load, slip)
from tools.tw_xsec.common import LEGACY_POOL, PROJECT_ROOT, attach_px_last, same_track_prev_close
from tools.tw_xsec.folds import dev_index, folds

ANN = 245
OPEN_DETECT = 0.105                      # = back_adjust_ohlcv threshold; TW price limit is +-10%
CACHE_SHA = "8b8693776295410705556e00006467ba584bf38a09f014d953c72e04a1be914f"
COSTS = (43.5, 58.5)
KS = (10, 50)
CAMPAIGN = os.path.join(PROJECT_ROOT, "autoresearch", "tw_stock_daytrading_operator")
FROZEN = os.path.join(CAMPAIGN, "reports", "short_census_pool_census.tsv")
FROZEN_DS = os.path.join(CAMPAIGN, "reports", "short_census_pool_double_sided.tsv")
R1 = os.path.join(CAMPAIGN, "reports", "gap_v3", "r1", "gap_v3_results.tsv")
PX_LAST = os.path.join(PROJECT_ROOT, "Datas", "tw_min_close_panel.pkl")      # pinned: FROZEN_E_GROUP_SHA256
TRACK_SHIFT = 0.005                      # daily/raw track ratio moves > 0.5% t-1 -> t (HH-1218 finding 1)
NULL_DRAWS = 200


def gap_v1(p) -> pd.DataFrame:
    return p.adj_open / p.adj_close.shift(1) - 1.0


def gap_tracks(p, raw_open: pd.DataFrame, prev_close: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """v1 (frozen), v3 (1min raw track, opening detection), v3_noexcl (same, no exclusion),
    v3_daily (round-1 reading on tw_daily Close) and v3_daily_noexcl. Only v1 / v3 are judged."""
    v1 = gap_v1(p)
    raw = raw_open / prev_close - 1.0
    d_open = p.adj_open * p.raw_close / p.adj_close
    daily = d_open / p.raw_close.shift(1) - 1.0
    return {"v1": v1, "v3": raw.where(raw.abs().le(OPEN_DETECT)), "v3_noexcl": raw,
            "v3_daily": daily.where(daily.abs().le(OPEN_DETECT)), "v3_daily_noexcl": daily}


def event_mask(p) -> pd.DataFrame:
    """(sym, t) where the heuristic fired at t: the back-adjust factor changes between t-1 and t."""
    fac = p.adj_close / p.raw_close
    prev = fac.shift(1)
    return fac.notna() & prev.notna() & (fac / prev - 1.0).abs().gt(1e-9)


def track_shift_mask(p, px_last: pd.DataFrame) -> pd.DataFrame:
    """(sym, t) where tw_daily's Close and the 1min track drift apart between t-1 and t (ex-dividend,
    rights, splits yfinance already absorbed): |r(t)/r(t-1) - 1| > TRACK_SHIFT, r = adj_close / px_last."""
    r = p.adj_close / px_last
    prev = r.shift(1)
    return r.notna() & prev.notna() & (r / prev - 1.0).abs().gt(TRACK_SHIFT)


def topk_mask(sig, ok, k):
    return sig.where(ok).rank(axis=1, ascending=False, method="first").le(k)


def short_daily(m, leg, slp, days, cost_bps, use_slip):
    g = -leg.where(m).loc[days]
    c = cost_bps / 1e4 + (slp.where(m).loc[days] if use_slip else 0.0)
    return (g - c).mean(axis=1)


def fold_stats(s, fold_days):
    f = np.array([s.reindex(d).mean() * 1e4 for d in fold_days])
    return f, float(np.median(f))


def random_null(leg, ok, days, k, cost_bps, rng, draws=NULL_DRAWS):
    """Same pool, k names drawn at random per day, short, zero slip. Returns (draws x days) bps."""
    r = -leg.where(ok).loc[days].to_numpy()
    okn = ok.loc[days].to_numpy()
    out = np.empty((draws, len(days)))
    for i in range(draws):
        u = rng.random(okn.shape)
        u[~okn] = -1.0
        kth = -np.sort(-u, axis=1)[:, k - 1:k]
        out[i] = (np.nanmean(np.where(u >= kth, r, np.nan), axis=1) - cost_bps / 1e4) * 1e4
    return out


def git_head() -> str:
    return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=PROJECT_ROOT,
                          capture_output=True, text=True, check=True).stdout.strip()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", default=os.path.join(CAMPAIGN, "reports", "gap_v3"))
    ap.add_argument("--raw-open", required=True, help="raw_open.py output (first-bar open panel)")
    ap.add_argument("--raw-open-sha256", default=None, help="pin the raw-open panel")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    t0 = time.time()
    sha = verify_file(CACHE, CACHE_SHA)
    p, ex = load(os.path.join(PROJECT_ROOT, "Datas", "tw_xsec_exec.pkl"), CACHE)
    px_sha = verify_file(PX_LAST, "frozen")
    ex = attach_px_last(ex, p, source=PX_LAST, sha256="frozen")
    ro_sha = verify_file(a.raw_open, a.raw_open_sha256)
    ro_raw = pd.read_pickle(a.raw_open)
    ro_span = [str(ro_raw["open"].index.min().date()), str(ro_raw["open"].index.max().date())]
    ro = {k: v.reindex(index=p.raw_close.index, columns=p.raw_close.columns) for k, v in ro_raw.items()}
    raw_open, first_min = ro["open"], ro["first_min"]
    px_last = ex["px_last"]
    # the frozen 4a803e1 readings predate HH-947's corrected-pool default: pin the legacy pool explicitly
    pools = {"census": am_pool(p, ex, fixes=LEGACY_POOL)}
    pools["double_sided"] = pools["census"] & am_move(ex).gt(-LIMIT_UP)
    leg = legs(p, ex)["am"]
    slp = slip(ex, "am")
    dev = dev_index(p.adj_close.index)
    fold_days = [dev[f.test] for f in folds(len(dev), PURGE)]
    G = gap_tracks(p, raw_open, same_track_prev_close(p, ex))
    ev = event_mask(p)
    ts = track_shift_mask(p, px_last)
    print(f"loaded {time.time()-t0:.0f}s | cache sha {sha[:12]} | px_last sha {px_sha[:12]} | "
          f"raw_open sha {ro_sha[:12]} | {len(fold_days)} folds")

    # sanity: v3_daily == v1 off event days (same track, the factor cancels)
    off = (~ev) & G["v1"].notna() & G["v3_daily_noexcl"].notna()
    max_off = float((G["v1"] - G["v3_daily_noexcl"]).abs().where(off).max().max())
    print(f"max |v1 - v3_daily_noexcl| off event days: {max_off:.2e}")
    assert max_off < 1e-9, "v3_daily differs from v1 on a non-event day -- track mismatch"
    # descriptive (not a gate): how far the raw track sits from v1 on days neither track adjusts
    calm = (~ev) & (~ts) & G["v1"].notna() & G["v3_noexcl"].notna()
    d_calm = (G["v1"] - G["v3_noexcl"]).abs().where(calm).stack()
    raw_track = dict(calm_median_abs_diff_bps=float(d_calm.median() * 1e4),
                     calm_p99_abs_diff_bps=float(d_calm.quantile(0.99) * 1e4))
    print(f"|v1 - v3_noexcl| on calm days: median {raw_track['calm_median_abs_diff_bps']:.2f} bps, "
          f"p99 {raw_track['calm_p99_abs_diff_bps']:.2f} bps")

    rows, diag, daily = [], [], {}
    frozen = {"census": pd.read_csv(FROZEN, sep="\t"), "double_sided": pd.read_csv(FROZEN_DS, sep="\t")}
    r1 = pd.read_csv(R1, sep="\t").query("gap == 'v3'")
    for pn, ok in pools.items():
        day_ok = ok.sum(axis=1).ge(MIN_NAMES)
        days = dev[day_ok.reindex(dev).fillna(False).to_numpy()]
        for k in KS:
            M = {g: topk_mask(s, ok, k) for g, s in G.items()}
            for g, m in M.items():
                gross = short_daily(m, leg, slp, days, 0.0, False)
                _, gmed = fold_stats(gross, fold_days)
                for cost in COSTS:
                    z = short_daily(m, leg, slp, days, cost, False)
                    s = short_daily(m, leg, slp, days, cost, True)
                    zf, zmed = fold_stats(z, fold_days)
                    sf, smed = fold_stats(s, fold_days)
                    rows.append(dict(gap=g, pool=pn, k=k, cost_bps=cost, short_gross_bps=gmed,
                                     short_gross_ann_pct=gmed / 1e4 * ANN * 100,
                                     short_zero_slip_bps=zmed, short_zero_slip_min_fold_bps=float(zf.min()),
                                     short_zero_slip_ann_pct=zmed / 1e4 * ANN * 100,
                                     short_with_slip_bps=smed, short_with_slip_ann_pct=smed / 1e4 * ANN * 100,
                                     pos_days_zero_slip=float((z.reindex(days) > 0).mean()),
                                     folds_zero_slip_bps=",".join(f"{x:.2f}" for x in zf),
                                     folds_with_slip_bps=",".join(f"{x:.2f}" for x in sf),
                                     gate_pass=bool(zmed > 0)))
                    daily[(g, pn, k, cost)] = z
                if g == "v1":                                   # reproduction gate vs frozen TSV
                    fz = frozen[pn].query("rule == 'gap' and k == @k")
                    for cost in COSTS:
                        want = float(fz[fz.cost_bps == cost].short_zero_slip_bps.iloc[0])
                        got = rows[-len(COSTS) + COSTS.index(cost)]["short_zero_slip_bps"]
                        print(f"  repro {pn:12s} k={k:2d} @{cost}: frozen {want:+.4f} got {got:+.4f}")
                        assert abs(got - want) < 0.01, "v1 does not reproduce the frozen reading -- stop"
                if g == "v3_daily":                             # round-1 reading reproduces (HH-1217)
                    for cost in COSTS:
                        want = float(r1.query("pool == @pn and k == @k and cost_bps == @cost").short_zero_slip_bps.iloc[0])
                        got = rows[-len(COSTS) + COSTS.index(cost)]["short_zero_slip_bps"]
                        print(f"  r1    {pn:12s} k={k:2d} @{cost}: r1 v3 {want:+.4f} v3_daily {got:+.4f}")
                        assert abs(got - want) < 0.01, "v3_daily does not reproduce round 1 -- stop"
            # what moved: top-k days that differ, opening-detection exclusions, event-day holdings
            mv1, mv3, mvd = M["v1"].loc[days], M["v3"].loc[days], M["v3_daily"].loc[days]
            n_diff = int((mv1 != mv3).any(axis=1).sum())
            n_diff_daily = int((mvd != mv3).any(axis=1).sum())
            tsd = ts.loc[days]
            cover = ok.loc[days]
            no_open = int((cover & raw_open.loc[days].isna()).sum().sum())
            late = first_min.loc[days].gt(1)
            det = G["v3_noexcl"].abs().gt(OPEN_DETECT) & ok
            det_d = det.loc[days]
            det_top = (det & M["v3_noexcl"]).loc[days]
            evh = (mv1 & ev.loc[days])
            r = (-leg).loc[days]
            h_ev = r.where(evh).stack()
            h_non = r.where(mv1 & ~ev.loc[days]).stack()
            contrib = float(r.where(evh).sum(axis=1).div(k).mean() * 1e4)  # bps/session
            diag.append(dict(pool=pn, k=k, days=len(days), topk_days_differ=n_diff,
                             topk_days_differ_vs_v3_daily=n_diff_daily,
                             pool_name_days=int(cover.sum().sum()), pool_no_open=no_open,
                             v3_late_open_holdings=int((mv3 & late).sum().sum()),
                             v3_daily_late_open_holdings=int((mvd & late).sum().sum()),
                             v3_daily_track_shift_holdings=int((mvd & tsd).sum().sum()),
                             v3_track_shift_holdings=int((mv3 & tsd).sum().sum()),
                             detect_name_days=int(det_d.sum().sum()), detect_days=int(det_d.any(axis=1).sum()),
                             detect_in_raw_topk=int(det_top.sum().sum()),
                             v1_holdings=int(mv1.sum().sum()), v1_event_holdings=int(evh.sum().sum()),
                             v1_event_mean_short_gross_bps=float(h_ev.mean() * 1e4),
                             v1_event_median_short_gross_bps=float(h_ev.median() * 1e4),
                             v1_event_pos=float((h_ev > 0).mean()),
                             v1_nonevent_mean_short_gross_bps=float(h_non.mean() * 1e4),
                             v1_event_contrib_bps_per_session=contrib,
                             v1_event_detected_in_v3=int((evh & det.loc[days]).sum().sum())))
            print(f"  {pn:12s} k={k:2d}: top-k differs {n_diff}/{len(days)} d (vs v3_daily {n_diff_daily}) | "
                  f"late open in v3 top-k {int((mv3 & late).sum().sum())} | no open {no_open}/{int(cover.sum().sum())} | detect {diag[-1]['detect_name_days']} "
                  f"name-days on {diag[-1]['detect_days']} d | v1 event holdings {diag[-1]['v1_event_holdings']} "
                  f"mean {diag[-1]['v1_event_mean_short_gross_bps']:+.0f} vs {diag[-1]['v1_nonevent_mean_short_gross_bps']:+.0f} bps, "
                  f"contrib {contrib:+.2f} bps/session")
        if pn == "census":
            rng = np.random.default_rng(a.seed)
            nul = random_null(leg, ok, days, 10, 58.5, rng)
            np.save(os.path.join(a.out_dir, "null_census_k10_58.5.npy"), nul)
            pd.Series(days).to_csv(os.path.join(a.out_dir, "null_days.tsv"), sep="\t", index=False)

    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(a.out_dir, "gap_v3_results.tsv"), sep="\t", index=False, float_format="%.4f")
    pd.DataFrame(diag).to_csv(os.path.join(a.out_dir, "gap_v3_diag.tsv"), sep="\t", index=False, float_format="%.4f")
    pd.DataFrame({f"{g}|{pn}|{k}|{c}": s for (g, pn, k, c), s in daily.items()}).to_pickle(
        os.path.join(a.out_dir, "daily_zero_slip.pkl"))
    with open(os.path.join(PROJECT_ROOT, "PLATFORM_VERSION")) as f:
        platform_version = f.read().strip()
    t0rec = dict(issue="HH-1213", impl_issue="HH-1219", round=2, campaign="TWI-EXE-001", trial="gap_v3",
                 code_hash=git_head(), data_manifest_hash=sha, data_file="Datas/tw_strong_move_intraday.pkl",
                 inputs={"Datas/tw_strong_move_intraday.pkl": sha, "Datas/tw_min_close_panel.pkl": px_sha,
                         "raw_open (tw_min.klines first bar 09:01-09:30, raw_open.py)": ro_sha},
                 raw_open_span=ro_span,
                 **raw_track,
                 platform_version=platform_version,
                 seed=a.seed, null_draws=NULL_DRAWS, v1_vs_v3_daily_off_event_max_abs_diff=max_off,
                 elapsed_s=round(time.time() - t0, 1))
    with open(os.path.join(a.out_dir, "t0.json"), "w") as f:
        json.dump(t0rec, f, indent=2)
    print(res.query("k == 10").to_string(index=False))
    print(f"wrote {a.out_dir} in {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
