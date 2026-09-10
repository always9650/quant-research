"""audit1 C0 -- reconcile the three published clock-attribution readings, and record their N.

Three DST natural-experiment claims are in circulation, all produced by the same circular
cross-correlation test on a 24-bin hour-of-day profile:

  bookDepth  ws1_p1_dst.tsv   ("the depth clock follows the US clock")   ~151 k hourly rows
  extremum   ws1_p3_supp.tsv  ("the extremum clock is pinned to UTC")     64,040 windows
  labels     lh1_p3_dst.tsv   (no resolving power; placebo lags scattered) 4,276 segments

Their sample sizes differ by 35x and nobody has ever asked how large N has to be before the
test can resolve a one-hour shift.  C0 reproduces all three from the frozen inputs (never
overwriting them) and records the N that goes with each, so C1 can put them on a power curve.

Run:  uv run --active python tools/mcts_oracle/au1_c0_recon.py
Out:  autoresearch/audit1/reports/au1_c0_recon.md (+ au1_c0_*.tsv)
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools" / "well_gen"))

from tools.mcts_oracle.au1_common import REP, md, write_md, write_tsv                 # noqa: E402

WS1_REP = ROOT / "autoresearch" / "well_session1" / "reports"
LH1_REP = ROOT / "autoresearch" / "label_hygiene1" / "reports"


def lagtest_24(a, c):
    """The frozen test, verbatim: z-score both 24-bin profiles, circular xcorr, argmax lag."""
    a = (np.asarray(a, float) - np.nanmean(a)) / np.nanstd(a)
    c = (np.asarray(c, float) - np.nanmean(c)) / np.nanstd(c)
    xc = [float(np.nanmean(a * np.roll(c, k))) for k in range(24)]
    k = int(np.argmax(xc))
    return round(xc[0], 4), (k - 24 if k > 12 else k), round(max(xc), 4)


def recon_bookdepth():
    from tools.well_gen.ws1_common import load_bookdepth
    from tools.well_gen.ws1_p1_cost import depth_panel, profile
    b = load_bookdepth()
    p = depth_panel(b)
    rows = []
    for tag, hcol in (("utc", "hour_utc"), ("ny", "hour_ny")):
        c0, k, cb = lagtest_24(profile(p[p.dst], hcol).median(axis=0).to_numpy(),
                               profile(p[~p.dst], hcol).median(axis=0).to_numpy())
        rows.append(dict(clock=tag, corr_lag0=c0, best_lag_h=k, corr_best=cb))
    wk = p.hour.dt.isocalendar().week.to_numpy() % 2 == 0
    for tag, hcol in (("utc", "hour_utc"), ("ny", "hour_ny")):
        for state, m in (("dst", p.dst.to_numpy()), ("std", ~p.dst.to_numpy())):
            c0, k, cb = lagtest_24(profile(p[m & wk], hcol).median(axis=0).to_numpy(),
                                   profile(p[m & ~wk], hcol).median(axis=0).to_numpy())
            rows.append(dict(clock=f"{tag}_placebo_{state}", corr_lag0=c0,
                             best_lag_h=k, corr_best=cb))
    n = dict(claim="bookDepth", unit="hourly panel rows", N=int(len(p)),
             N_per_bin=int(len(p) / 24), n_symbols=int(p.sym.nunique()),
             note="profile 先對 (sym x hour) 取中位再跨 sym 取中位 ⇒ 有效樣本遠小於列數")
    return pd.DataFrame(rows), n


def recon_extremum():
    from tools.well_gen.ws1_p3_extremum import build_windows, hist_hours, amplitude
    d, _ = build_windows()
    wk = pd.DatetimeIndex(d.t0).isocalendar().week.to_numpy() % 2 == 0
    rows = []
    for tag in ("mfe", "mae"):
        off = d[f"off_{tag}"].to_numpy()
        for clock, col in (("utc", "hour_utc0"), ("ny", "hour_ny0")):
            sh = d[col].to_numpy()
            H = lambda m: (lambda h: h / h.sum())(hist_hours(sh[m], off[m]))
            dst = d.dst.to_numpy()
            c0, k, cb = lagtest_24(H(dst), H(~dst))
            rows.append(dict(target=tag, clock=clock, split="DST vs STD", corr_lag0=c0,
                             best_lag_h=k, corr_best=cb,
                             amp_dst=round(amplitude(H(dst))[1], 4),
                             amp_std=round(amplitude(H(~dst))[1], 4)))
            for state, m in (("dst", dst), ("std", ~dst)):
                c0, k, cb = lagtest_24(H(m & wk), H(m & ~wk))
                rows.append(dict(target=tag, clock=clock, split=f"placebo_{state}",
                                 corr_lag0=c0, best_lag_h=k, corr_best=cb,
                                 amp_dst=np.nan, amp_std=np.nan))
    n = dict(claim="extremum", unit="24h windows", N=int(len(d)), N_per_bin=int(len(d) / 24),
             n_symbols=1, note="每個窗貢獻 1 個計數到 1 個 bin ⇒ 二項噪音 sqrt(N/24)")
    return pd.DataFrame(rows), n


def recon_labels():
    """The lh1 P3 DST block, rebuilt from the frozen geometry parquet with lh1's own machinery."""
    from tools.mcts_oracle.lh1_common import barrier, hour_index, is_dst
    from tools.mcts_oracle.s6b_labels import classify
    from tools.mcts_oracle.lh1_p3_session import ARMS as LH1_ARMS, GEO, NY, lagtest, rate_profile
    geo = pd.read_parquet(GEO)
    geo = geo[(geo.src == "demo") & (geo.split == "valid") & (geo.kappa == 40)].copy()
    rows, ns = [], {}
    for n_mult, ktag, ref in LH1_ARMS:
        kappa = ktag / 100.0
        d = geo[geo.n == n_mult].copy()
        Bar = barrier(n_mult)
        good = np.asarray([classify(R, e, s_, m, Bar, kappa, ref) == 0
                           for R, e, s_, m in zip(d.R, d.e, d.s, d.mae)], float)
        h_utc = hour_index(d.ts_start)
        h_ny = hour_index(d.ts_start, NY)
        dd = is_dst(d.ts_start)
        wk = pd.DatetimeIndex(d.ts_start).isocalendar().week.to_numpy() % 2 == 0
        arm = f"demo_he_n{n_mult}_{'c' + str(int(ktag)) if ref == 'R' else 'B' + f'{kappa:.3f}'}"
        ns[arm] = int(len(d))
        for clock, h in (("utc", h_utc), ("ny", h_ny)):
            def P(m):
                return rate_profile(h[m], good[m])[0]
            c0, k, cb = lagtest(P(dd), P(~dd))
            rows.append(dict(arm=arm, clock=clock, split="DST vs STD",
                             corr_lag0=c0, best_lag_h=k, corr_best=cb))
            for state, m in (("dst", dd), ("std", ~dd)):
                c0, k, cb = lagtest(P(m & wk), P(m & ~wk))
                rows.append(dict(arm=arm, clock=clock, split=f"placebo_{state}",
                                 corr_lag0=c0, best_lag_h=k, corr_best=cb))
    n = dict(claim="labels", unit="teaching segments", N=int(max(ns.values())),
             N_per_bin=int(max(ns.values()) / 24), n_symbols=1,
             note=f"per-arm segment counts {ns}; profile = per-bin good rate (a RATIO readout)")
    return pd.DataFrame(rows), n


def cmp(got: pd.DataFrame, frozen_path: Path, keys, tol=1e-4):
    fz = pd.read_csv(frozen_path, sep="\t", keep_default_na=False)
    for c in ("corr_lag0", "best_lag_h", "corr_best"):
        fz[c] = pd.to_numeric(fz[c], errors="coerce")
    m = got.merge(fz, on=list(keys), suffixes=("_new", "_frozen"))
    rows = []
    for _, r in m.iterrows():
        for c in ("corr_lag0", "best_lag_h", "corr_best"):
            d = float(r[f"{c}_new"]) - float(r[f"{c}_frozen"])
            rows.append(dict(source=frozen_path.name,
                             key=" / ".join(str(r[k]) for k in keys), field=c,
                             frozen=float(r[f"{c}_frozen"]), recomputed=float(r[f"{c}_new"]),
                             delta=round(d, 6), ok=abs(d) <= tol))
    return pd.DataFrame(rows), len(m), len(fz)


def main():
    parts, ns, recon = [], [], []
    for fn, frozen, keys in ((recon_bookdepth, WS1_REP / "ws1_p1_dst.tsv", ("clock",)),
                             (recon_extremum, WS1_REP / "ws1_p3_supp.tsv",
                              ("target", "clock", "split")),
                             (recon_labels, LH1_REP / "lh1_p3_dst.tsv",
                              ("arm", "clock", "split"))):
        print(f"== {frozen.name} ==", flush=True)
        got, n = fn()
        parts.append(got.assign(claim=n["claim"]))
        c, nm, nf = cmp(got, frozen, keys)
        n["rows_matched"] = f"{nm}/{nf}"
        ns.append(n)
        recon.append(c)
    R = pd.concat(recon, ignore_index=True)
    N = pd.DataFrame(ns)
    write_tsv(R, REP / "au1_c0_recon.tsv")
    write_tsv(N, REP / "au1_c0_samplesize.tsv")
    ok = R.ok.all()
    out = ["# au1 C0 — 三個時鐘宣稱的對帳 + 樣本量登記\n",
           "> 用同一套 24-bin 環狀互相關檢定，從凍結輸入重算三份已發表的 DST 讀數。"
           "不覆蓋任何既有檔案。\n",
           f"\n**對帳判定：{'PASS' if ok else 'FAIL'}"
           f"（{int(R.ok.sum())}/{len(R)} 個欄位值相符，tol 1e-4）**\n",
           "\n## 1. 樣本量登記（C1 功效曲線的輸入）\n", md(N, 0), "\n",
           "\n## 2. 逐值對帳\n", md(R[~R.ok] if not ok else R, 4), "\n"]
    write_md(out, REP / "au1_c0_recon.md")
    print(f"\nC0 {'PASS' if ok else 'FAIL'}  {int(R.ok.sum())}/{len(R)}")
    if not ok:
        print(R[~R.ok].to_string(index=False))


if __name__ == "__main__":
    main()
