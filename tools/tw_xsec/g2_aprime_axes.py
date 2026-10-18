"""G2 arm-3, Study A′ ablation axes -- design.md §5.10.3 (three axes) + §5.10.9 (mixed pool).

Everything here is **inner-val only**: fold.test and FROZEN are never touched
(folds()/dev_index() exactly as g2_probe.py). Every cell is the Phase-0 selector
pipeline (HGB max_depth=3 / 200 iters / lr 0.05 / leaf 100 / l2 1.0, seed 0)
reported per fold with median and Q1, next to a junk arm (i.i.d. normal features,
same pipeline, same folds) and -- where the design asks for one -- a same-k
random-selection null (k random *buyable* pool names per day, `--draws` draws,
mean and p95 of econ ann%). AUC is reported per cell but is only comparable
WITHIN one label definition (design §5.10.3 row 1) and is labelled "mechanical"
for the mixed pool (§5.10.9).

Sections (--sections, any subset of "LCPM"):

  L  label-definition axis, N=100, conv=V, pool=turnover:
       window    top-K_label of the V-window return inside the pool (g2_probe ylab="window")
       board     top-K_label of raw close-to-close inside the pool     (ylab="board")
       xboard100 NEW: y=1 iff on t+1 the name is in the EXCHANGE gainer board
                 top-100 (raw close-to-close t->t+1, ranked descending over every
                 name passing Panels.hygiene_mask() on t+1 in the FULL tw_daily
                 panel, not just the pool) AND it was buyable at 13:00 on t
                 (not locked_at_1300 and not unbuyable in the 13:00-13:25 window).
                 Its random baseline is the pool positive rate, not K_label/N.
  C  execution-convention axis, N=100, label=window, pool=turnover:
       V  buy 13:00-13:25 t, sell 09:01-09:15 t+1; decision 13:00 t  (= Phase 0)
       U  buy 09:01-09:30 t (vw30), sell 09:01-09:15 t+1 (vw15.shift(-1));
          decision at close(t-1), slot "am".  The design matrix DROPS the seven
          intraday columns (gap_open, morn_drift, mid_drift, rs30, nb30, v30_z,
          vmid_z) and, because it is derived from gap_open, mkt_gap as well.
          unbuyable(U) = "locked at the ceiling during 09:01-09:30":
              raw_return(t) >= 0.095  &  ex["p30"] >= raw_high(t) * 0.999
          (g1_baselines.flags()["unbuyable"] with p30 in place of ppc).
          Pool for U: the 13:00 snapshot is not known at close(t-1), so U uses
          pool_def="legacy" + 20-day 1min completeness (common.bar_complete_mask)
          only -- never the aprime limit-up exclusion.  bar_complete_mask counts
          day t, but legacy already requires day t's three windows to exist, so
          the pool is identical to "t-20..t-1 complete AND t printed".
  P  pool-definition axis, N=60, label=window, conv=V:
       turnover  board_turnover_prev          (current)
       vol20     NEW: rr.shift(1).rolling(20).std() (known at close t-1)
       gainer    board_change_prev
       each with the same-k random-selection null and the pool's limit-lock rate
       (share of pool slot-days with unb=True).
  M  §5.10.9 mixed pool, N=60: gainer(t-1) top-m ∪ turnover top-(60-m), m in
       {10,20,30}.  The turnover half is taken among names NOT already in the
       gainer half, so the pool is exactly 60 wide.  Headline = hit@k multiples
       (hit@k / (K_label/N)) and buyable-filtered econ; AUC is printed but
       "mechanical"; plus the share of true top-K_label labels that sit in the
       gainer half (baseline = the gainer half's share of the pool, m/60).

Feature set is g2_probe.build()'s 27 columns in every cell. The turnover-history
columns (to_rank, to_days20, entries20, ...) are always computed on the
turnover top-N membership so that only the POOL changes across the P/M axes.

    .venv/bin/python tools/tw_xsec/g2_aprime_axes.py --exec Datas/tw_xsec_exec.pkl \\
        --pool-def aprime --sections LCPM
    # smoke test: fold 1 only, 20 draws
    .venv/bin/python tools/tw_xsec/g2_aprime_axes.py --sections P --quick
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np
import pandas as pd

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from tools.tw_xsec.common import (LEGACY_POOL, LIMIT_UP_PCT, Panels, assert_no_lookahead,  # noqa: E402
                                  bar_complete_mask, board_change_prev,
                                  board_turnover_prev, get_engine, load_daily_panels,
                                  locked_at_1300, pool_mask)
from tools.tw_xsec.folds import dev_index, folds  # noqa: E402
from tools.tw_xsec.g0_census import align  # noqa: E402
from tools.tw_xsec.g2_probe import ANN, C, US_SYMS, econ, hit_at, stack  # noqa: E402
from tools.tw_xsec.us_probe import fetch_us_daily, us_aligned  # noqa: E402

KS = (1, 3, 5)
INTRADAY_COLS = ("gap_open", "morn_drift", "mid_drift", "rs30", "nb30", "v30_z",
                 "vmid_z", "mkt_gap")            # known only at 13:00 (mkt_gap <- gap_open)
ROLL_OFFSETS = [x for x in range(-50, 51, 5) if x]
# build_exec.to_panels() plus the RAW 09:01-09:30 mean price (U unbuyable flag);
# columns absent from an older cache are skipped, so the 2026-09-04 Study-A cache
# (no p1300/hi1300/lo1300) still loads for --pool-def legacy smoke tests.
EXEC_KEYS = ("vw30", "vw15", "vwpc", "p30_a", "p15_a", "ppc_a", "rs30", "rs15", "rspc",
             "v_day", "v30", "nb30", "ppc", "p15", "vpc", "v15", "fac", "pmid", "pmid_a",
             "vmid", "p1300", "hi1300", "lo1300", "p30")


def load_exec(path: str) -> dict:
    df = pd.read_pickle(path)
    pw = lambda c: df.pivot_table(index="d", columns="sym", values=c)  # noqa: E731
    return {k: pw(k) for k in EXEC_KEYS if k in df.columns}


# ── flags / labels / boards ─────────────────────────────────────────────────
def unbuyable_flag(p: Panels, ex: dict, conv: str) -> pd.DataFrame:
    """Locked at the ceiling while the buy window of `conv` was open (RAW track).

    V: 13:00-13:25 mean print at the day high (= g1_baselines.flags()["unbuyable"]).
    U: 09:01-09:30 mean print at the day high (same rule, p30 for ppc).
    """
    px = ex["ppc"] if conv == "V" else ex["p30"]
    return (p.raw_return.ge(LIMIT_UP_PCT) & px.ge(p.raw_high * 0.999)).fillna(False)


def return_frame(ex: dict, conv: str) -> tuple[pd.DataFrame, str]:
    """(gross return frame, earliest legal buy slot) -- g1_baselines.labels()."""
    if conv == "V":
        return ex["vw15"].shift(-1) / ex["vwpc"] - 1.0, "pm"
    if conv == "U":
        return ex["vw15"].shift(-1) / ex["vw30"] - 1.0, "am"
    raise ValueError(conv)


def board_vol20(p: Panels, p_hist: Panels | None = None) -> pd.DataFrame:
    """20-day realised volatility of RAW returns up to close(t-1).

    Computed on `p_hist` (the FULL pre-align daily panel, from --start) when
    given, then reindexed onto `p`: the aligned panel starts with the exec cache
    (2019-01-02), so a rolling(20) there is NaN on the first two DEV days and
    would silently shorten DEV below the fold geometry.
    """
    src = p_hist if p_hist is not None else p
    s = src.raw_return.shift(1).rolling(20).std()
    s = s.reindex(index=p.raw_close.index, columns=p.raw_close.columns)
    s.attrs["known_at"] = "close_t_minus_1"
    return s


def xboard100_label(p_full: Panels, p: Panels, ex: dict, unb: pd.DataFrame,
                    n_board: int = 100) -> pd.DataFrame:
    """§5.10.3 row 1 `xboard100`: tomorrow's exchange gainer board top-100 AND
    buyable at 13:00 today.

    The board is built on the FULL daily panel (every tw_daily name passing the
    hygiene floor on t+1), then reindexed onto the aligned universe; the pool
    restriction happens later in stack(). Buyable at 13:00 = not at the ceiling
    on the 13:00 snapshot (when the cache has it) and not locked in 13:00-13:25.
    """
    rr_next = p_full.raw_return.shift(-1)
    hyg_next = p_full.hygiene_mask(fixes=LEGACY_POOL).shift(-1).fillna(False).astype(bool)
    rk = rr_next.where(hyg_next).rank(axis=1, ascending=False, method="first")
    on_board = rk.le(n_board).reindex(index=p.raw_close.index,
                                      columns=p.raw_close.columns).fillna(False)
    buyable = ~unb.astype(bool)
    if "p1300" in ex:
        buyable = buyable & ~locked_at_1300(p, ex, same_track=False)
    return (on_board & buyable).astype(bool)


# ── design matrix (mirrors g2_probe.build with the three axes parameterised) ─
def build_axes(p: Panels, ex: dict, n_top: int, conv: str = "V",
               pool_kind: str = "turnover", pool_def: str = "aprime",
               m_mix: int = 0, us=None, p_hist: Panels | None = None) -> dict:
    """Return frame R, board G, pool membership M, features f, unbuyable flag,
    plus `extra` frames (gainer-half indicator for the mixed pool).

    `conv`      V / U            (return frame, slot, column set, unb flag, pool rule)
    `pool_kind` turnover / vol20 / gainer / mixed
    `m_mix`     gainer-half width for pool_kind="mixed"
    `p_hist`    full pre-align daily panel (vol20 board history, see board_vol20)
    """
    R, slot = return_frame(ex, conv)
    if conv == "U":
        ok = pool_mask(p, ex, "legacy", fixes=LEGACY_POOL) & bar_complete_mask(ex)   # no 13:00 snapshot at close(t-1)
    else:
        ok = pool_mask(p, ex, pool_def, fixes=LEGACY_POOL)
    tb, cb, vb = board_turnover_prev(p), board_change_prev(p), board_vol20(p, p_hist)
    for b in (tb, cb, vb):
        assert_no_lookahead(b, slot)
    R = R.where(ok)
    G = (p.raw_close.shift(-1) / p.raw_close - 1.0).where(ok)      # tomorrow's board
    live = ok & R.notna()
    rk = lambda s, msk: s.where(msk).rank(axis=1, ascending=False, method="first")  # noqa: E731
    trk, crk = rk(tb, live), rk(cb, live)
    Mt = trk.le(n_top)                                             # turnover top-N (features)

    extra = {}
    if pool_kind == "turnover":
        M = Mt
    elif pool_kind == "gainer":
        M = crk.le(n_top)
    elif pool_kind == "vol20":
        M = rk(vb, live).le(n_top)
    elif pool_kind == "mixed":
        gh = crk.le(m_mix)
        M = gh | rk(tb, live & ~gh).le(n_top - m_mix)
        extra["gh"] = gh.astype(float)
    else:
        raise ValueError(pool_kind)

    f = {}
    f["to_rank"] = trk / n_top
    f["to_days20"] = Mt.rolling(20).sum()
    f["to_rank_m5"] = trk.rolling(5).mean() / n_top
    f["to_rank_m20"] = trk.rolling(20).mean() / n_top
    f["to_rank_slope"] = (trk - trk.shift(5)) / n_top
    f["cg_rank"] = crk / n_top
    f["cg_days20"] = crk.le(n_top).rolling(20).sum()
    f["cg_days20_t10"] = crk.le(10).rolling(20).sum()
    f["cg_rank_m5"] = crk.rolling(5).mean() / n_top
    f["cg_rank_m20"] = crk.rolling(20).mean() / n_top
    f["entries20"] = (Mt & ~Mt.shift(1).fillna(False)).rolling(20).sum()

    rr = p.raw_return
    f["r1"] = rr.shift(1)
    f["r5"] = rr.shift(1).rolling(5).sum()
    f["r20"] = rr.shift(1).rolling(20).sum()
    f["dist_hi20"] = p.raw_close.shift(1) / p.raw_close.shift(1).rolling(20).max() - 1.0
    f["vol20"] = rr.shift(1).rolling(20).std()
    tv = p.turnover.shift(1)
    f["tv_z"] = (tv - tv.rolling(20).mean()) / tv.rolling(20).std()

    if conv == "V":       # day t up to 13:00 -- illegal for an am buy
        f["gap_open"] = ex["p15_a"] / p.adj_close.shift(1) - 1.0
        f["morn_drift"] = ex["p30_a"] / ex["p15_a"] - 1.0
        f["mid_drift"] = ex["pmid_a"] / ex["p30_a"] - 1.0
        f["rs30"] = ex["rs30"]
        f["nb30"] = ex["nb30"] / 30.0
        f["v30_z"] = ex["v30"] / ex["v30"].rolling(20).mean().shift(1)
        f["vmid_z"] = ex["vmid"] / ex["vmid"].rolling(20).mean().shift(1)
        mkt = f["gap_open"].where(M).mean(axis=1)
        f["mkt_gap"] = pd.DataFrame({c: mkt for c in R.columns})

    if us is None:
        us = np.log(fetch_us_daily(US_SYMS)).diff()
    prior = us_aligned(us, R.index, 1)          # prior US session: closed before 09:00 t
    for s in ("SOXX", "SPY"):
        f[f"us_{s}"] = pd.DataFrame({c: prior[s] for c in R.columns})
    assert not (conv == "U" and set(INTRADAY_COLS) & set(f)), "U leaked intraday columns"

    return {"R": R, "G": G, "M": M, "f": f, "unb": unbuyable_flag(p, ex, conv),
            "extra": extra, "ok": ok, "conv": conv, "pool_kind": pool_kind,
            "n_top": n_top, "m_mix": m_mix}


def stack_axes(cell: dict, dev, k_label: int, ylab: str, Y: pd.DataFrame | None = None):
    """g2_probe.stack() plus (a) a precomputed boolean label frame for
    `ylab="xboard100"` and (b) any `extra` frames joined as columns."""
    d = stack(cell["R"], cell["G"], cell["M"], cell["f"], dev, cell["n_top"], k_label,
              "window" if ylab == "xboard100" else ylab, cell["unb"])
    m = cell["M"].loc[dev]

    def st(fr):
        z = fr.loc[dev].where(m).stack(future_stack=True)
        z.index.names = ["date", "sym"]
        return z

    if ylab == "xboard100":
        assert Y is not None
        d["y"] = st(Y.astype(float)).reindex(d.index).fillna(0).astype(bool)
    for k, fr in cell["extra"].items():
        d[k] = st(fr).reindex(d.index).fillna(0).astype(bool)
    return d


# ── nulls ───────────────────────────────────────────────────────────────────
def roll_null_auc(y: np.ndarray, s: np.ndarray) -> list[float]:
    from sklearn.metrics import roc_auc_score
    return [roc_auc_score(y, np.roll(s, o)) for o in ROLL_OFFSETS]


def rand_null(d: pd.DataFrame, draws: int, rng) -> dict:
    """Same-k random selection among BUYABLE pool names, `draws` draws -> ann%."""
    unb = d.unb.astype(bool).to_numpy()
    out = {k: [] for k in KS}
    for _ in range(draws):
        s = pd.Series(rng.random(len(d)), index=d.index).where(~unb)
        r = s.groupby(level=0).rank(ascending=False, method="first")
        for k in KS:
            daily = d.v[r.le(k)].groupby(level=0).mean().dropna()
            out[k].append(float((daily - C).mean() * ANN * 100))
    return {k: np.asarray(v) for k, v in out.items()}


# ── one cell ────────────────────────────────────────────────────────────────
def run_cell(cell: dict, dev, F, k_label: int, ylab: str, rng, draws: int,
             Y: pd.DataFrame | None = None, with_rand_null: bool = True) -> dict:
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import roc_auc_score
    fit = lambda X, y: HistGradientBoostingClassifier(   # noqa: E731
        max_depth=3, max_iter=200, learning_rate=0.05, min_samples_leaf=100,
        l2_regularization=1.0, random_state=0).fit(X, y)
    cols = list(cell["f"])
    r = {"auc": [], "junk_auc": [], "roll": [], "pos_rate": [], "lock_rate": [],
         "gh_share": [], "rows": [], "npool": []}
    for k in KS:
        r[f"hit{k}"], r[f"junk_hit{k}"] = [], []
        r[f"ann{k}"], r[f"junk_ann{k}"] = [], []
        r[f"null_mean{k}"], r[f"null_p95{k}"] = [], []
    for fd in F:
        tr = stack_axes(cell, dev[fd.inner_train], k_label, ylab, Y)
        iv = stack_axes(cell, dev[fd.inner_val], k_label, ylab, Y)
        ytr, yiv = tr.y.astype(int), iv.y.astype(int)
        s = pd.Series(fit(tr[cols], ytr).predict_proba(iv[cols])[:, 1], index=iv.index)
        Xtr = pd.DataFrame(rng.standard_normal((len(tr), len(cols))), index=tr.index)
        Xiv = pd.DataFrame(rng.standard_normal((len(iv), len(cols))), index=iv.index)
        sj = pd.Series(fit(Xtr, ytr).predict_proba(Xiv)[:, 1], index=iv.index)
        r["auc"].append(roc_auc_score(yiv, s))
        r["junk_auc"].append(roc_auc_score(yiv, sj))
        r["roll"].extend(roll_null_auc(yiv.to_numpy(), s.to_numpy()))
        for k in KS:
            r[f"hit{k}"].append(hit_at(iv, s, k, k_label, buyable=True))
            r[f"junk_hit{k}"].append(hit_at(iv, sj, k, k_label, buyable=True))
            r[f"ann{k}"].append(econ(iv, s, k, True)["ann"])
            r[f"junk_ann{k}"].append(econ(iv, sj, k, True)["ann"])
        if with_rand_null:
            nn = rand_null(iv, draws, rng)
            for k in KS:
                r[f"null_mean{k}"].append(float(nn[k].mean()))
                r[f"null_p95{k}"].append(float(np.percentile(nn[k], 95)))
        r["pos_rate"].append(float(iv.y.astype(bool).groupby(level=0).mean().mean()))
        r["lock_rate"].append(float(iv.unb.astype(bool).mean()))
        r["rows"].append(len(iv))
        r["npool"].append(float(iv.groupby(level=0).size().mean()))
        if "gh" in iv:
            yy = iv.y.astype(bool)
            r["gh_share"].append(float((yy & iv.gh).sum() / max(yy.sum(), 1)))
    return r


# ── printing ────────────────────────────────────────────────────────────────
def _row(name, vals, junk=None, tail="", fmt="{:8.4f}", nf=4):
    v = list(vals) + [np.nan] * (nf - len(vals))
    line = f"   {name:9s} " + " ".join(fmt.format(x) for x in v)
    line += f" | {fmt.format(np.median(vals))} {fmt.format(np.percentile(vals, 25))}"
    if junk is not None:
        line += f" | {fmt.format(np.median(junk))} {fmt.format(np.percentile(junk, 25))}"
    else:
        line += " | " + " " * 17
    return line + ("  | " + tail if tail else "")


def print_cell(title: str, r: dict, k_label: int, n_top: int, rand_base: float | None,
               auc_note: str = "", show_mult: bool = True) -> None:
    nf = len(r["auc"])
    print(f"\n-- {title} --")
    print(f"   rows/fold ~{np.mean(r['rows']):.0f}  pool width ~{np.mean(r['npool']):.1f}  "
          f"limit-lock rate (unb in pool) {100*np.mean(r['lock_rate']):.2f}%  "
          f"pool positive rate {np.mean(r['pos_rate']):.4f}")
    print(f"   {'metric':9s} " + " ".join(f"{'f'+str(i+1):>8s}" for i in range(nf)) +
          f" | {'med':>8s} {'Q1':>8s} | {'junk med':>8s} {'junk Q1':>8s}  | null / baseline")
    print(_row("AUC" + auc_note, r["auc"], r["junk_auc"],
               f"roll p95 {np.percentile(r['roll'], 95):.4f}"))
    base = rand_base if rand_base is not None else float(np.mean(r["pos_rate"]))
    for k in KS:
        h = r[f"hit{k}"]
        mult = f"  x{np.median(h)/base:.2f}" if (show_mult and base > 0) else ""
        print(_row(f"hit@{k}", h, r[f"junk_hit{k}"], f"rand {base:.4f}{mult}",
                   fmt="{:8.3f}"))
    for k in KS:
        tail = ""
        if r[f"null_mean{k}"]:
            tail = (f"rand-sel mean {np.median(r[f'null_mean{k}']):+7.1f}  "
                    f"p95 {np.median(r[f'null_p95{k}']):+7.1f}  (fold-median)")
        print(_row(f"ann k={k}", r[f"ann{k}"], r[f"junk_ann{k}"], tail, fmt="{:+8.1f}"))
    if r["gh_share"]:
        print(f"   label-from-gainer-half share: " +
              " ".join(f"{x:.3f}" for x in r["gh_share"]) +
              f" | med {np.median(r['gh_share']):.3f}")


def common_dev(cells: list[dict]) -> tuple[pd.DatetimeIndex, list]:
    """One DEV index shared by every cell of a section (folds are positional)."""
    keep = None
    for c in cells:
        k = c["M"].sum(axis=1).ge(min(20, c["n_top"])) & c["R"].notna().any(axis=1)
        keep = k if keep is None else (keep & k)
    dev = dev_index(keep.index[keep])
    try:
        return dev, folds(len(dev))
    except ValueError as e:
        raise SystemExit(f"{e} -- a cell's pool is empty on some DEV day; "
                         f"DEV {dev[0].date()}..{dev[-1].date()}") from e


def describe(dev, F, quick: bool) -> None:
    print(f"   DEV {len(dev)} days {dev[0].date()}..{dev[-1].date()}  folds="
          f"{len(F)}{' (QUICK: fold 1 only)' if quick else ''}  "
          f"inner-val {[str(dev[fd.inner_val][0].date()) for fd in F]}")


# ── main ────────────────────────────────────────────────────────────────────
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exec", dest="exec_pkl", default="Datas/tw_xsec_exec.pkl")
    ap.add_argument("--start", default="2015-01-01")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--draws", type=int, default=200)
    ap.add_argument("--pool-def", default="aprime", choices=("legacy", "aprime"))
    ap.add_argument("--sections", default="LCPM",
                    help="L=label axis, C=convention axis, P=pool axis, M=mixed pool")
    ap.add_argument("--k-label", type=int, default=10)
    ap.add_argument("--n-lc", type=int, default=100, help="N for the L and C axes")
    ap.add_argument("--n-pm", type=int, default=60, help="N for the P and M axes")
    ap.add_argument("--quick", action="store_true",
                    help="smoke test: fold 1 only and 20 random draws")
    a = ap.parse_args()
    if a.quick:
        a.draws = min(a.draws, 20)
    secs = set(a.sections.upper())
    t0 = time.time()

    p_full = load_daily_panels(a.start, engine=get_engine())
    exd = load_exec(a.exec_pkl)
    if a.pool_def == "aprime" and "p1300" not in exd:
        raise SystemExit(f"{a.exec_pkl} has no p1300 column; use --pool-def legacy")
    p, ex = align(p_full, exd)
    us = np.log(fetch_us_daily(US_SYMS)).diff()
    rng = np.random.default_rng(a.seed)
    KL = a.k_label
    print(f"exec={a.exec_pkl}  pool_def={a.pool_def}  K_label={KL}  draws={a.draws}  "
          f"universe={p.raw_close.shape[1]} names  load {time.time()-t0:.0f}s"
          f"{'  p1300 present' if 'p1300' in ex else '  (no p1300: xboard100 buyable = ~unb only)'}")
    fsel = lambda F: F[:1] if a.quick else F  # noqa: E731

    if "L" in secs:
        ts = time.time()
        N = a.n_lc
        print(f"\n=== L. label-definition axis (§5.10.3 row 1)  N={N} K={KL} conv=V "
              f"pool=turnover/{a.pool_def}  [AUC comparable only within a label] ===")
        cell = build_axes(p, ex, N, "V", "turnover", a.pool_def, us=us, p_hist=p_full)
        dev, F = common_dev([cell]); F = fsel(F); describe(dev, F, a.quick)
        Yx = xboard100_label(p_full, p, ex, cell["unb"])
        for ylab in ("window", "board", "xboard100"):
            r = run_cell(cell, dev, F, KL, ylab, rng, a.draws,
                         Y=Yx if ylab == "xboard100" else None)
            base = None if ylab == "xboard100" else KL / N
            print_cell(f"label={ylab}", r, KL, N, base)
        print(f"   [L done in {time.time()-ts:.0f}s]")

    if "C" in secs:
        ts = time.time()
        N = a.n_lc
        print(f"\n=== C. execution-convention axis (§5.10.3 row 2)  N={N} K={KL} "
              f"label=window pool=turnover  [V: {a.pool_def}; U: legacy+20d-complete, "
              f"no intraday cols, unb=09:01-09:30 lock] ===")
        cells = {c: build_axes(p, ex, N, c, "turnover", a.pool_def, us=us, p_hist=p_full) for c in ("V", "U")}
        dev, F = common_dev(list(cells.values())); F = fsel(F); describe(dev, F, a.quick)
        for c, cell in cells.items():
            r = run_cell(cell, dev, F, KL, "window", rng, a.draws)
            print_cell(f"conv={c}  features={len(cell['f'])}", r, KL, N, KL / N)
        print(f"   [C done in {time.time()-ts:.0f}s]")

    if "P" in secs:
        ts = time.time()
        N = a.n_pm
        print(f"\n=== P. pool-definition axis (§5.10.3 row 3)  N={N} K={KL} conv=V "
              f"label=window pool_def={a.pool_def}  [same-k random-selection null + lock rate] ===")
        cells = {k: build_axes(p, ex, N, "V", k, a.pool_def, us=us, p_hist=p_full)
                 for k in ("turnover", "vol20", "gainer")}
        dev, F = common_dev(list(cells.values())); F = fsel(F); describe(dev, F, a.quick)
        for k, cell in cells.items():
            r = run_cell(cell, dev, F, KL, "window", rng, a.draws)
            print_cell(f"pool={k}", r, KL, N, KL / N)
        print(f"   [P done in {time.time()-ts:.0f}s]")

    if "M" in secs:
        ts = time.time()
        N = a.n_pm
        print(f"\n=== M. mixed pool (§5.10.9)  gainer(t-1) top-m ∪ turnover top-({N}-m)  "
              f"K={KL} conv=V label=window pool_def={a.pool_def}\n"
              f"    [headline = hit@k multiples + buyable econ; AUC is MECHANICAL "
              f"(separates the two halves), not skill] ===")
        cells = {m: build_axes(p, ex, N, "V", "mixed", a.pool_def, m_mix=m, us=us, p_hist=p_full)
                 for m in (10, 20, 30)}
        dev, F = common_dev(list(cells.values())); F = fsel(F); describe(dev, F, a.quick)
        for m, cell in cells.items():
            r = run_cell(cell, dev, F, KL, "window", rng, a.draws)
            print_cell(f"mixed m={m} (gainer half = {m/N:.3f} of pool)", r, KL, N, KL / N,
                       auc_note="*")
            print(f"   (* mechanical)  hit@k multiples: " +
                  "  ".join(f"k={k} x{np.median(r[f'hit{k}'])/(KL/N):.2f}" for k in KS) +
                  f"   label-from-gainer share med {np.median(r['gh_share']):.3f} "
                  f"vs pool share {m/N:.3f}")
        print(f"   [M done in {time.time()-ts:.0f}s]")

    print(f"\n   total {time.time()-t0:.0f}s")
    print("   FROZEN + 4 TEST faces untouched.")


if __name__ == "__main__":
    main()
