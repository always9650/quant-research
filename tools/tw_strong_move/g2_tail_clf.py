"""G2 -- LightGBM tail classifier for the H=20 relative-return tail (design §5 G2).

Label (design §4.1): y = 1 iff the H=20 pm-to-pm return relative to the pool
equal-weight mean sits at or above the day's 98th pool percentile. Ablation arms
at 1% and 5% (P-TSM-04).

Features (design §5.1, frozen first version): mom5/20/60/120, mom120s20, hi250,
volsurge, vol20, turnover rank, industry relative strength (tw_industry, mom20
minus the industry median) -- all ranked cross-sectionally inside the pool each
day -- plus market breadth (share of the pool with mom20 > 0), which is a
day-level scalar and is therefore passed through un-ranked (ranking a constant
row destroys it). Every frame is tagged `.attrs['known_at']` and run through
`assert_no_lookahead(..., 'pm')`; nothing here is later than close(t-1), so the
13:00(t) decision point is respected with a day to spare (red line 1).

Protocol. Folds are `folds(n_dev, purge=41)` (red line 7: the label spans 20
trading days). **Every gate reading is on inner-val**: the model trains on
inner-train, early-stops on inner-val, and the four DEV test faces are never
touched by this file (design §5.3, L-TWX09). The rule carrier is re-scored on
the same inner-val days so the ML-vs-rule comparison is like-for-like; G1's
published +34.4 / +30.4 came off the test faces and is carried as a second bar.

Arms, all with identical accounting (sticky, slippage, 58.5 bps):
  main            real features, q = 2%
  q1% / q5%       label ablation (P-TSM-04)
  junk            equidimensional random features, N draws -> per-fold p95
  positive ctrl   synthetic label built from two columns of X (pipeline sanity)
  label-shuffle   y permuted within each training day (leakage tripwire)
  fixed-tree      no early stopping, 200 trees (prices the inner-val ES optimism)
Plus: random-k null, circular-roll null of the score inside each fold, 0050
unmasked, block bootstrap (block = H), and the four checks (per-year /
median-per-symbol / %pos / drop f4).

    uv run python -m tools.tw_strong_move.g2_tail_clf \
        --cache Datas/tw_strong_move_panels.pkl \
        --out autoresearch/tw_stock_strong_move/reports/g2_tail_clf.tsv
"""
from __future__ import annotations

import argparse
import time
import warnings

import numpy as np
import pandas as pd

from tools.tw_strong_move.common import (ANN, MIN_NAMES, fwd_ret, load_panels,
                                         random_topk_null, signals, top_k)
from tools.tw_strong_move.g1_rules import ann, block_boot, cohort_frames, day_net
from tools.tw_xsec.common import (LEGACY_POOL, COST_TIERS, PRIMARY_COST_BPS,
                                  assert_no_lookahead, pool_mask)
from tools.tw_xsec.folds import dev_index, folds
from tools.tw_xsec.g1_baselines import flags

warnings.filterwarnings("ignore", category=FutureWarning)

CARRIER = "mom20"                    # G1's best rule carrier = the bar to clear
MAIN_K, MAIN_H = 10, 20
PURGE = 41
Q_MAIN = 0.02
Q_ARMS = (0.01, 0.02, 0.05)
BOOT = 1000
ROLL_OFFSETS = tuple(range(25, 525, 25))      # 20 circular offsets over DEV, all > 2H
G1_TEST_MED, G1_TEST_Q1 = 34.4, 30.4          # G1 test-face numbers (second bar)

XS_FEATS = ("mom5", "mom20", "mom60", "mom120", "mom120s20", "hi250",
            "volsurge", "vol20", "turnover", "ind_rs")
DAY_FEATS = ("breadth",)
FEATS = XS_FEATS + DAY_FEATS

LGB_PARAMS = dict(objective="binary", n_estimators=600, learning_rate=0.05,
                  num_leaves=31, max_depth=5, min_child_samples=200,
                  subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                  reg_lambda=1.0, n_jobs=-1, verbose=-1)


# ── features ──────────────────────────────────────────────────────────────
def industry_rs(mom: pd.DataFrame, ok: pd.DataFrame, min_names: int = 3) -> pd.DataFrame:
    """mom20 minus the same-day median mom20 of the name's TWSE/TPEx industry."""
    from tools.tw_xsec.tw_industry import load
    ind = load()
    code = pd.Series({s: str(ind.ind.get(s, "--")) for s in mom.columns})
    m = mom.where(ok)
    out = pd.DataFrame(np.nan, index=mom.index, columns=mom.columns)
    for c, cols in code.groupby(code).groups.items():
        cols = list(cols)
        if c == "--":
            continue
        sub = m[cols]
        med = sub.median(axis=1).where(sub.notna().sum(axis=1).ge(min_names))
        out[cols] = sub.sub(med, axis=0)
    return out


def build_features(p, ex, ok: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Raw (un-ranked) feature panels, each tagged with its information time."""
    ac = p.adj_close
    sg = signals(p, ex, same_track=False)
    f = {k: sg[k] for k in ("mom5", "mom20", "mom60", "mom120", "mom120s20",
                            "hi250", "volsurge")}
    f["vol20"] = ac.pct_change().rolling(20).std().shift(1)
    f["turnover"] = p.turnover.shift(1)
    f["ind_rs"] = industry_rs(sg["mom20"], ok)
    br = (sg["mom20"].where(ok) > 0).sum(axis=1) / ok.sum(axis=1).replace(0, np.nan)
    f["breadth"] = pd.DataFrame(np.repeat(br.to_numpy()[:, None], ok.shape[1], axis=1),
                                index=ok.index, columns=ok.columns)
    for v in f.values():                       # every input is close(t-1) or older
        v.attrs["known_at"] = "close_t_minus_1"
        assert_no_lookahead(v, "pm")
    return f


def rank_frames(f: dict[str, pd.DataFrame], ok: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Cross-sectional rank inside the pool; day-level columns pass through."""
    out = {}
    for k, v in f.items():
        out[k] = v.where(ok) if k in DAY_FEATS else v.where(ok).rank(axis=1, pct=True)
    return out


def labels(R: pd.DataFrame, ok: pd.DataFrame, qs=Q_ARMS) -> tuple[dict, pd.DataFrame]:
    """y_q = 1 iff pool-relative H-return is in the top q of the day's pool."""
    Rp = R.where(ok)
    rel = Rp.sub(Rp.mean(axis=1), axis=0)
    pct = rel.rank(axis=1, pct=True)
    return {q: pct.ge(1.0 - q).where(pct.notna()) for q in qs}, rel


def stack_all(F: dict, Y: dict, dev: pd.DatetimeIndex) -> pd.DataFrame:
    def st(fr):
        z = fr.loc[dev].stack(future_stack=True)
        z.index.names = ["date", "sym"]
        return z
    X = pd.concat({k: st(F[k]) for k in FEATS}, axis=1)
    for q in Y:
        X[f"y{q}"] = st(Y[q])
    X = X.dropna(subset=list(FEATS) + [f"y{Q_MAIN}"])
    for q in Y:
        X[f"y{q}"] = X[f"y{q}"].astype(float)
    return X


# ── model ─────────────────────────────────────────────────────────────────
def fit(Xtr, ytr, Xva=None, yva=None, seed: int = 0, n_fixed: int | None = None):
    import lightgbm as lgb
    prm = dict(LGB_PARAMS, random_state=seed)
    if n_fixed is not None:
        prm["n_estimators"] = n_fixed
    m = lgb.LGBMClassifier(**prm)
    if n_fixed is None:
        m.fit(Xtr, ytr, eval_set=[(Xva, yva)], eval_metric="average_precision",
              callbacks=[lgb.early_stopping(50, verbose=False)])
    else:
        m.fit(Xtr, ytr)
    return m


def score_panel(m, rows: pd.DataFrame, index, columns) -> pd.DataFrame:
    s = pd.Series(m.predict_proba(rows[list(FEATS)])[:, 1], index=rows.index)
    return s.unstack("sym").reindex(index=index, columns=columns)


# ── evaluation ────────────────────────────────────────────────────────────
class Slice:
    """Everything the accounting needs, cut to one fold's evaluation window."""

    def __init__(self, p, ex, ok, unbuy, R, day_ok, days, H):
        sl = days.union(ok.index[(ok.index > days[-1])][:H])      # +H for the exit leg
        self.days, self.sl = days, sl
        self.ok = ok.loc[sl]
        self.R = R.loc[sl]
        self.rspc = ex["rspc"].loc[sl]
        self.unbuy = unbuy.loc[sl]
        self.ac = p.adj_close.loc[sl]
        self.day_ok = day_ok.loc[sl]
        self.cols = ok.columns


def econ(sc: pd.DataFrame, S: Slice, k: int, H: int, rng, boot: bool = False,
         cost: float = PRIMARY_COST_BPS, sticky: bool = True, slip: bool = True):
    M = top_k(sc.reindex(index=S.sl, columns=S.cols), S.ok, k) & S.day_ok.to_numpy()[:, None]
    cf = cohort_frames(S.R, M, H, S.rspc, S.unbuy)
    s = day_net(cf, cost, sticky, slip)
    x = s.reindex(S.days).to_numpy(dtype=float)
    ci = tuple(ann(v, H) for v in block_boot(x, H, BOOT, rng)) if boot else (np.nan, np.nan)
    return ann(np.nanmean(x), H), ci, s.reindex(S.days), M, cf


def prec_at_k(sc: pd.DataFrame, S: Slice, y: pd.DataFrame, k: int) -> tuple[float, float]:
    M = (top_k(sc.reindex(index=S.sl, columns=S.cols), S.ok, k)
         & S.day_ok.to_numpy()[:, None]).loc[S.days]
    yb = y.reindex(index=S.days, columns=S.cols).fillna(False).astype(bool)
    n = M.sum(axis=1).replace(0, np.nan)
    prec = float(((M & yb).sum(axis=1) / n).mean())
    base = float(yb.where(S.ok.loc[S.days]).sum(axis=1).div(
        S.ok.loc[S.days].sum(axis=1).replace(0, np.nan)).mean())
    return prec, base


def book_path(M: pd.DataFrame, cf: dict, S: Slice, k: int, H: int) -> pd.Series:
    """Overlapping-cohort day book (weight 1/(k*H), adj-close daily returns)."""
    W = sum(M.shift(j).fillna(False).astype(float) for j in range(H)) / (k * H)
    r1 = S.ac.pct_change()
    b = (W.shift(1) * r1).sum(axis=1)
    ec = ((PRIMARY_COST_BPS / 1e4 + cf["slip"]) * (1.0 - cf["roll"].astype(float))
          ).sum(axis=1).fillna(0) / (k * H)
    return (b - ec).reindex(S.days)


def dd_stats(book: pd.Series) -> tuple[float, int, float]:
    eq = (1 + book.fillna(0)).cumprod()
    dd = eq / eq.cummax() - 1
    runs, cur = [], 0
    for v in (dd < 0).astype(int).to_numpy():
        cur = cur + 1 if v else 0
        runs.append(cur)
    ann_ = float(eq.iloc[-1] ** (ANN / max(len(eq), 1)) - 1) * 100
    return float(dd.min()) * 100, int(max(runs) if runs else 0), ann_


def summarize(vals: np.ndarray) -> dict:
    v = np.asarray(vals, dtype=float)
    return {"med": float(np.median(v)), "q1": float(np.sort(v)[1]),
            "min": float(v.min()), "med_ex4": float(np.median(v[:3]))}


# ── main ──────────────────────────────────────────────────────────────────
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exec", default=None)
    ap.add_argument("--cache", default=None)
    ap.add_argument("--out", default="autoresearch/tw_stock_strong_move/reports/g2_tail_clf.tsv")
    ap.add_argument("--junk", type=int, default=20, help="junk-arm draws")
    ap.add_argument("--draws", type=int, default=200, help="random-k null draws")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    t0 = time.time()
    H, k = MAIN_H, MAIN_K

    kw = {kk: v for kk, v in (("exec_pkl", a.exec), ("cache", a.cache)) if v}
    p, ex = load_panels(**kw)
    ok = pool_mask(p, ex, "aprime", fixes=LEGACY_POOL)
    unbuy = flags(p, ex)["unbuyable"]
    idx = p.adj_close.index
    dev = dev_index(idx)
    F = folds(len(dev), PURGE)
    R = fwd_ret(ex["vwpc"], p.adj_close, H)
    day_ok = ok.sum(axis=1).ge(MIN_NAMES)
    raw = build_features(p, ex, ok)
    feat = rank_frames(raw, ok)
    Y, rel = labels(R, ok)
    D = stack_all(feat, Y, dev)
    carrier_sig = signals(p, ex, same_track=False)[CARRIER]
    b0050 = R["0050"]                                    # UNMASKED (L-TWX08)

    iv_days = [dev[f.inner_val] for f in F]
    SL = [Slice(p, ex, ok, unbuy, R, day_ok, d[day_ok.reindex(d).fillna(False).to_numpy()], H)
          for d in iv_days]
    print(f"loaded {time.time()-t0:.0f}s | DEV {len(dev)} d | PURGE {PURGE} | rows {len(D):,} "
          f"| pos rate q=2% {D[f'y{Q_MAIN}'].mean():.4f}")
    for i, f in enumerate(F):
        it, iv = dev[f.inner_train], SL[i].days
        print(f"  f{f.k}: inner-train {it[0].date()}..{it[-1].date()} ({len(it)}d) | "
              f"inner-val {iv[0].date()}..{iv[-1].date()} ({len(iv)}d)")

    rows, per_fold = [], {}

    def record(arm, kf, val, ci, prec, base, extra=None):
        per_fold.setdefault(arm, {}).setdefault("net", []).append(val)
        per_fold[arm].setdefault("prec", []).append(prec)
        per_fold[arm].setdefault("ci", []).append(ci)
        per_fold[arm].setdefault("base", []).append(base)
        r = dict(arm=arm, fold=kf, net=val, ci_lo=ci[0], ci_hi=ci[1],
                 prec_at_10=prec, base_rate=base)
        r.update(extra or {})
        rows.append(r)

    # ── per-fold work ─────────────────────────────────────────────────────
    y_main = Y[Q_MAIN]
    junk_net = np.full((a.junk, len(F)), np.nan)
    junk_prec = np.full((a.junk, len(F)), np.nan)
    imp = {}
    main_books, main_daily, main_trades = [], [], []
    ROLL95, sel_vol, car_trades, car_sel_vol = [], [], [], []
    for i, f in enumerate(F):
        S = SL[i]
        tr = D.loc[dev[f.inner_train][0]:dev[f.inner_train][-1]]
        va = D.loc[S.days[0]:S.days[-1]]
        Xtr, Xva = tr[list(FEATS)], va[list(FEATS)]

        # carrier baseline on the SAME inner-val days (like-for-like bar)
        cv, cci, cs, cM, ccf = econ(carrier_sig, S, k, H, rng, boot=True)
        cp, cbase = prec_at_k(carrier_sig, S, y_main, k)
        record(f"carrier_{CARRIER}", f.k, cv, cci, cp, cbase)
        car_trades.append((ccf["gross"] - (PRIMARY_COST_BPS / 1e4 + ccf["slip"])
                           * (1.0 - ccf["roll"].astype(float))).loc[S.days])
        car_sel_vol.append(float(feat["vol20"].reindex(index=S.days, columns=S.cols)
                                 .where(cM.loc[S.days]).stack().mean()))

        # label arms (q = 1% / 2% / 5%); q = 2% is the main arm
        for q in Q_ARMS:
            m = fit(Xtr, tr[f"y{q}"].astype(int), Xva, va[f"y{q}"].astype(int), a.seed)
            sc = score_panel(m, va, S.sl, S.cols)
            v, ci, s, M, cf = econ(sc, S, k, H, rng, boot=(q == Q_MAIN))
            pr, base = prec_at_k(sc, S, y_main, k)          # scored against the 2% tail
            prq, baseq = prec_at_k(sc, S, Y[q], k)          # and against its own label
            arm = "main" if q == Q_MAIN else f"label_q{q:g}"
            record(arm, f.k, v, ci, pr, base,
                   {"prec_own_label": prq, "base_own_label": baseq,
                    "best_iter": int(m.best_iteration_ or LGB_PARAMS["n_estimators"])})
            if q == Q_MAIN:
                for nm, g in zip(FEATS, m.booster_.feature_importance("gain")):
                    imp[nm] = imp.get(nm, 0.0) + float(g)
                main_daily.append(s)
                main_books.append(book_path(M, cf, S, k, H))
                main_trades.append((cf["gross"] - (PRIMARY_COST_BPS / 1e4 + cf["slip"])
                                    * (1.0 - cf["roll"].astype(float))).loc[S.days])
                sc_dev = score_panel(m, D, dev, S.cols)
                rv = []
                for off in ROLL_OFFSETS:
                    sr = pd.DataFrame(np.roll(sc_dev.to_numpy(), off, axis=0),
                                      index=dev, columns=S.cols)
                    rv.append(econ(sr, S, k, H, rng)[0])
                ROLL95.append(float(np.percentile(rv, 95)))
                sel_vol.append(float(feat["vol20"].reindex(index=S.days, columns=S.cols)
                                     .where(M.loc[S.days]).stack().mean()))
                # cost tiers / accounting ladder on the main arm
                for lab, cost, st, sp in (("gross", 0.0, False, False),
                                          ("full58", COST_TIERS["no_discount"], False, False),
                                          ("sticky58", COST_TIERS["no_discount"], True, False),
                                          ("ss47", COST_TIERS["disc_60pct"], True, True),
                                          ("ss38", COST_TIERS["disc_28pct"], True, True)):
                    vv, _, _, _, _ = econ(sc, S, k, H, rng, cost=cost, sticky=st, slip=sp)
                    rows.append(dict(arm=f"main_{lab}", fold=f.k, net=vv))
                # fixed-tree arm (no early stopping -> prices the inner-val ES optimism)
                mf = fit(Xtr, tr[f"y{q}"].astype(int), seed=a.seed, n_fixed=200)
                scf = score_panel(mf, va, S.sl, S.cols)
                vf, _, _, _, _ = econ(scf, S, k, H, rng)
                pf, _ = prec_at_k(scf, S, y_main, k)
                record("fixed_tree", f.k, vf, (np.nan, np.nan), pf, base)
                # label-shuffle tripwire: permute y inside each training day
                perm = lambda z: pd.Series(rng.permutation(z.to_numpy()), index=z.index)  # noqa: E731
                ysh = tr[f"y{q}"].groupby(level=0, group_keys=False).apply(perm)
                yshv = va[f"y{q}"].groupby(level=0, group_keys=False).apply(perm)
                for nm, yv in (("label_shuffle", yshv), ("label_shuffle_es_peek", va[f"y{q}"])):
                    msh = fit(Xtr, ysh.astype(int), Xva, yv.astype(int), a.seed)
                    ssh = score_panel(msh, va, S.sl, S.cols)
                    vsh, _, _, _, _ = econ(ssh, S, k, H, rng)
                    psh, _ = prec_at_k(ssh, S, y_main, k)
                    record(nm, f.k, vsh, (np.nan, np.nan), psh, base)

        # positive control: synthetic tail built from two columns of X
        z = (0.6 * tr.mom20 + 0.4 * tr.volsurge
             + 0.10 * pd.Series(rng.normal(size=len(tr)), index=tr.index))
        zv = (0.6 * va.mom20 + 0.4 * va.volsurge
              + 0.10 * pd.Series(rng.normal(size=len(va)), index=va.index))
        ypc = z.groupby(level=0).rank(pct=True).ge(1 - Q_MAIN)
        ypc_v = zv.groupby(level=0).rank(pct=True).ge(1 - Q_MAIN)
        mpc = fit(Xtr, ypc.astype(int), Xva, ypc_v.astype(int), a.seed)
        spc = score_panel(mpc, va, S.sl, S.cols)
        ypc_panel = ypc_v.unstack("sym").reindex(index=S.days, columns=S.cols)
        vpc, _, _, _, _ = econ(spc, S, k, H, rng)
        ppc, bpc = prec_at_k(spc, S, ypc_panel, k)
        record("positive_control", f.k, vpc, (np.nan, np.nan), ppc, bpc)

        # junk arm: equidimensional random features, same fit/ES/accounting
        for j in range(a.junk):
            Xj = pd.DataFrame(rng.random((len(tr), len(FEATS))), index=tr.index, columns=FEATS)
            Xjv = pd.DataFrame(rng.random((len(va), len(FEATS))), index=va.index, columns=FEATS)
            for c in DAY_FEATS:                       # keep the day-level structure symmetric
                dayvals = pd.Series(rng.random(tr.index.get_level_values(0).nunique()),
                                    index=tr.index.get_level_values(0).unique())
                Xj[c] = dayvals.reindex(tr.index.get_level_values(0)).to_numpy()
                dayv = pd.Series(rng.random(va.index.get_level_values(0).nunique()),
                                 index=va.index.get_level_values(0).unique())
                Xjv[c] = dayv.reindex(va.index.get_level_values(0)).to_numpy()
            mj = fit(Xj, tr[f"y{Q_MAIN}"].astype(int), Xjv, va[f"y{Q_MAIN}"].astype(int), a.seed + j)
            sj = pd.Series(mj.predict_proba(Xjv)[:, 1], index=va.index).unstack("sym") \
                .reindex(index=S.sl, columns=S.cols)
            junk_net[j, i], _, _, _, _ = econ(sj, S, k, H, rng)
            junk_prec[j, i], _ = prec_at_k(sj, S, y_main, k)
        print(f"  f{f.k} done {time.time()-t0:.0f}s | main net {per_fold['main']['net'][-1]:+.1f} "
              f"prec@10 {per_fold['main']['prec'][-1]:.3f} | carrier {cv:+.1f} / {cp:.3f} "
              f"| junk p95 net {np.percentile(junk_net[:, i], 95):+.1f} prec "
              f"{np.percentile(junk_prec[:, i], 95):.3f}", flush=True)

    # ── nulls on the main arm ─────────────────────────────────────────────
    dev_days_all = dev[day_ok.reindex(dev).fillna(False).to_numpy()]
    Rp = R.where(ok)
    nul = random_topk_null(Rp.loc[dev_days_all].to_numpy(), ok.loc[dev_days_all].to_numpy(),
                           k, a.draws, rng)
    slip_med = float(ex["rspc"].stack().median())
    nul_net = nul - PRIMARY_COST_BPS / 1e4 - slip_med
    null95 = np.array([ann(np.percentile(np.nanmean(nul_net[:, dev_days_all.isin(S.days)], axis=1), 95), H)
                       for S in SL])
    b_folds = np.array([ann(b0050.reindex(S.days).mean(), H) for S in SL])

    roll95 = np.array(ROLL95)      # built inside the fold loop from the DEV-wide score

    # ── aggregation ───────────────────────────────────────────────────────
    def arr(arm, key="net"):
        return np.array(per_fold[arm][key], dtype=float)

    main_n, main_p = arr("main"), arr("main", "prec")
    car_n, car_p = arr(f"carrier_{CARRIER}"), arr(f"carrier_{CARRIER}", "prec")
    jn95, jp95 = np.percentile(junk_net, 95, axis=0), np.percentile(junk_prec, 95, axis=0)
    sm, sc_ = summarize(main_n), summarize(car_n)
    base_med = float(np.median(arr("main", "base")))

    daily = pd.concat(main_daily).sort_index()
    book = pd.concat(main_books).sort_index()
    trades = pd.concat(main_trades).sort_index()
    per_sym = trades.mean(axis=0).dropna()
    maxdd, uw, book_ann = dd_stats(book)
    per_year = {y: ann(daily[daily.index.year == y].mean(), H)
                for y in sorted({d.year for d in daily.index})}

    print("\n=== G2 gate (inner-val, k=10, H=20, sticky + slippage, 58.5 bps) ===")
    print(f"  main      net folds {np.array2string(main_n, precision=1, floatmode='fixed')} "
          f"med {sm['med']:+.1f} Q1 {sm['q1']:+.1f} min {sm['min']:+.1f} ex-f4 {sm['med_ex4']:+.1f}")
    print("            CI90 " + " ".join(f"[{lo:+.0f},{hi:+.0f}]" for lo, hi in per_fold["main"]["ci"]))
    print(f"  carrier   net folds {np.array2string(car_n, precision=1, floatmode='fixed')} "
          f"med {sc_['med']:+.1f} Q1 {sc_['q1']:+.1f}")
    print(f"  junk p95  net {np.array2string(jn95, precision=1, floatmode='fixed')} "
          f"med {float(np.median(jn95)):+.1f}")
    rel = main_n - b_folds
    car_rel = car_n - b_folds
    print(f"  null95    {np.array2string(null95, precision=1, floatmode='fixed')} "
          f"(main >null {int((main_n > null95).sum())}/4, carrier {int((car_n > null95).sum())}/4)")
    print(f"  roll95    {np.array2string(roll95, precision=1, floatmode='fixed')} "
          f"(main >roll {int((main_n > roll95).sum())}/4)")
    print(f"  0050      {np.array2string(b_folds, precision=1, floatmode='fixed')} | main rel "
          f"{np.array2string(rel, precision=1, floatmode='fixed')} ({int((rel > 0).sum())}/4) "
          f"| carrier rel {np.array2string(car_rel, precision=1, floatmode='fixed')} "
          f"({int((car_rel > 0).sum())}/4)")
    print(f"  prec@10   main {np.array2string(main_p, precision=3, floatmode='fixed')} "
          f"med {np.median(main_p):.3f} | carrier {np.array2string(car_p, precision=3, floatmode='fixed')} "
          f"med {np.median(car_p):.3f} | junk p95 med {np.median(jp95):.3f} | base {base_med:.4f} "
          f"| lift {np.median(main_p)/base_med:.2f}x (carrier {np.median(car_p)/base_med:.2f}x)")
    g_prec = (np.median(main_p) > np.median(car_p)) and (np.median(main_p) > np.median(jp95))
    g_econ = (sm["med"] > sc_["med"]) and (sm["q1"] > 0) and (sm["med"] > float(np.median(jn95)))
    g_g1 = (sm["med"] > G1_TEST_MED) and (sm["q1"] > G1_TEST_Q1)
    print(f"  GATE precision {'PASS' if g_prec else 'FAIL'} | econ vs carrier(inner-val) "
          f"{'PASS' if g_econ else 'FAIL'} | econ vs G1 test-face bar ({G1_TEST_MED:+.1f}/"
          f"{G1_TEST_Q1:+.1f}) {'PASS' if g_g1 else 'FAIL'}")
    print(f"  -> G2 {'PASS' if (g_prec and g_econ and g_g1) else 'FAIL'}")

    print("\n=== control arms ===")
    for arm in ("positive_control", "label_shuffle", "fixed_tree"):
        print(f"  {arm:17s} net {np.array2string(arr(arm), precision=1, floatmode='fixed')} "
              f"med {np.median(arr(arm)):+7.1f} | prec@10 med {np.median(arr(arm,'prec')):.3f}")
    print("\n=== P-TSM-03 (ML lift over the rule carrier; > +50% triggers a leakage audit) ===")
    lift_p = np.median(main_p) / np.median(car_p) - 1
    lift_e = sm["med"] / sc_["med"] - 1 if sc_["med"] > 0 else np.nan
    print(f"  precision@10 {np.median(car_p):.3f} -> {np.median(main_p):.3f} ({lift_p:+.0%})  "
          f"econ {sc_['med']:+.1f} -> {sm['med']:+.1f} ({lift_e:+.0%})  "
          f"{'AUDIT' if lift_p > 0.5 or (lift_e or 0) > 0.5 else 'within P-TSM-03 band' if lift_p <= 0.3 else 'above +30%, below +50%'}")
    print("\n=== P-TSM-04 (label ablation) ===")
    for q in Q_ARMS:
        arm = "main" if q == Q_MAIN else f"label_q{q:g}"
        s = summarize(arr(arm))
        own = np.median(np.array([r["prec_own_label"] for r in rows
                                  if r["arm"] == arm and "prec_own_label" in r]))
        print(f"  q={q:>5.0%}: net med {s['med']:+6.1f} Q1 {s['q1']:+6.1f} | prec@10 vs 2% tail "
              f"{np.median(arr(arm,'prec')):.3f} | vs own label {own:.3f}")
    print("\n=== four checks ===")
    print("  per-year " + " ".join(f"{y}:{v:+.0f}" for y, v in per_year.items()))
    print(f"  median-per-symbol {per_sym.median()*1e4:+.0f} bps (n={len(per_sym)}) | "
          f"%days>0 {float((daily>0).mean()):.2f} | %trades>0 {float((trades.stack()>0).mean()):.2f}")
    print(f"  drop f4: med {sm['med_ex4']:+.1f} (carrier {sc_['med_ex4']:+.1f})")
    print(f"  book ann {book_ann:+.1f}% maxDD {maxdd:.1f}% longest underwater {uw}d")
    ct = pd.concat(car_trades).sort_index()
    print("\n=== what the model actually picks (failure attribution, L-XT01) ===")
    ts, cs = trades.stack(), ct.stack()
    print(f"  mean vol20 pool-rank of picks: model {np.mean(sel_vol):.3f} vs carrier "
          f"{np.mean(car_sel_vol):.3f} (pool mean 0.500)")
    for nm, z in (("model", ts), ("carrier", cs)):
        print(f"  {nm:8s} per-trade bps: mean {z.mean()*1e4:+7.0f} med {z.median()*1e4:+7.0f} "
              f"q1 {z.quantile(.25)*1e4:+7.0f} q3 {z.quantile(.75)*1e4:+7.0f} "
              f"p05 {z.quantile(.05)*1e4:+7.0f} p95 {z.quantile(.95)*1e4:+7.0f} "
              f"%>0 {float((z > 0).mean()):.2f} n {len(z):,}")
    print("\n=== feature gain (L-XT01 attribution, summed over folds) ===")
    tot = sum(imp.values()) or 1.0
    for nm, g in sorted(imp.items(), key=lambda z: -z[1]):
        print(f"  {nm:12s} {g/tot:6.1%}")

    extra = dict(mean_vol20_rank_model=float(np.mean(sel_vol)),
                 mean_vol20_rank_carrier=float(np.mean(car_sel_vol)))
    df = pd.DataFrame(rows)
    for kk, vv in extra.items():
        df[kk] = vv
    for i, S in enumerate(SL):
        df.loc[len(df)] = {"arm": "junk_p95", "fold": i + 1, "net": jn95[i], "prec_at_10": jp95[i]}
        df.loc[len(df)] = {"arm": "null_random_k_p95", "fold": i + 1, "net": null95[i]}
        df.loc[len(df)] = {"arm": "null_roll_p95", "fold": i + 1, "net": roll95[i]}
        df.loc[len(df)] = {"arm": "bench_0050", "fold": i + 1, "net": b_folds[i]}
    df.to_csv(a.out, sep="\t", index=False, float_format="%.4f")
    print(f"\nwrote {a.out} ({len(df)} rows) in {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
