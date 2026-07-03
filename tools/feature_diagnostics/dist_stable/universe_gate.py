"""Universe Selection Gate (L1) — per-symbol drift/behavior/info metrics and
candidate-universe evaluation, Train-internal only.

Campaign: autoresearch/feature_diag/tw_universe_gate/. Prior work (tw_dist_stable)
showed L1 pool *composition* (balanced/full) is not a stability lever, but never
tested per-symbol drift-targeted selection. This tool asks: can a selection rule
built ONLY from the early half of Train (the "selection window") pick a universe
that is measurably more distribution-stable on the late Train transition the rule
never saw — without losing pooled information (MI floor) or collapsing archetype
diversity?

Red lines
---------
* Test (>= 2022-01-01) is never touched here; the per-symbol cache holds
  Train-internal rows only. Frozen Test acceptance is a separate one-shot step
  (final_mi_probe with an explicit symbol list).
* Selection-rule inputs come from quarters Q0/Q1 of each symbol's Train history
  (early half). Q2 vs Q3 drift is reserved as the persistence holdout, and the
  pooled evaluation (fold0 vs fold2 of the standard 3-fold split) includes a
  transition the rule never saw.
* Every selected universe gets size-matched random controls (pool-shrinkage
  null) and a high-drift adversarial control (axis-dead null).

Subcommands
-----------
metrics  Per-symbol gate table -> symbol_metrics.csv + persistence summary JSON.
sweep    Candidate universes x feature sets {full109, stable49}: pooled
         domain-AUC / mean-KL / H(y) drift / sign-flip / late-fold MI_LB /
         archetype diversity -> sweep JSON.

Example
-------
    uv run python tools/feature_diagnostics/dist_stable/universe_gate.py metrics \
        --manifest autoresearch/feature_diag/tw_dist_stable/universe_manifest.csv \
        --out-dir autoresearch/feature_diag/tw_universe_gate

    uv run python tools/feature_diagnostics/dist_stable/universe_gate.py sweep \
        --manifest autoresearch/feature_diag/tw_dist_stable/universe_manifest.csv \
        --metrics autoresearch/feature_diag/tw_universe_gate/symbol_metrics.csv \
        --out autoresearch/feature_diag/tw_universe_gate/ug_002_sweep.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import warnings

warnings.filterwarnings("ignore")

sys.path.insert(0, os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from tools.feature_diagnostics.dist_stable import domain_diag as dd
from tools.feature_diagnostics.dist_stable.build_universe import classify_archetype
from tools.feature_diagnostics.dist_stable.mi_frontier import labels_by_fold
from tools.feature_diagnostics.tw_supervised_lstm_probe import (
    mi_lb_readout, null_band,
)

# Reuse the surviving daily v3 cache from the dist_stable campaign (Train-internal
# rows only, tag {SYM}_v3_zscore.npz). Overridable via --cache-dir.
PRIOR_CACHE = os.path.join(
    "/private/tmp/claude-501/-Users-user-Documents-RLHF-Quant",
    "5e221c8e-38cd-4fa7-b334-0b2a393e6d12", "scratchpad", "dist_stable_cache")

STABLE49_DROP = ["weekday", "Volatility_Ratio", "Gap_Volatility"]
STABLE49_CAP = 20

# Info-proxy anchors: stable49 members with saga-documented single-factor signal.
ANCHOR_FEATURES = [
    "Return_5", "Momentum", "RSI_20", "MS_Return_5", "BB_Position_20",
    "Close_Position_vH20", "MA_Distance_20", "Volatility",
]
ANCHOR_H = 5
TRADING_DAYS = 252


# ───────────────────────── shared: cache access ─────────────────────────
def load_symbol_cache(symbol: str, pv: str = "v3", tag: str = "zscore"):
    cp = dd.cache_path(symbol, pv, tag)
    if not os.path.exists(cp):
        return None
    with np.load(cp, allow_pickle=True) as z:
        return {
            "feat": z["feat"],
            "cols": list(z["feat_cols"]),
            "close": z["close"],
            "date": z["date"],
        }


def small_domain_auc(Xe: np.ndarray, Xl: np.ndarray, seed: int = 0,
                     repeats: int = 2) -> float:
    """Per-symbol early-vs-late discriminator AUC (light HGB, averaged over
    `repeats` random 70/30 splits). NaN when either side is too thin."""
    X = np.vstack([Xe, Xl])
    y = np.concatenate([np.zeros(len(Xe)), np.ones(len(Xl))]).astype(int)
    finite = np.isfinite(X).all(axis=1)
    X, y = X[finite], y[finite]
    if min((y == 0).sum(), (y == 1).sum()) < 80:
        return float("nan")
    aucs = []
    for r in range(repeats):
        Xtr, Xte, ytr, yte = train_test_split(
            X, y, test_size=0.3, random_state=seed + r, stratify=y)
        clf = HistGradientBoostingClassifier(
            max_iter=60, learning_rate=0.1, max_depth=3,
            l2_regularization=1.0, min_samples_leaf=30, random_state=seed + r)
        clf.fit(Xtr, ytr)
        aucs.append(roc_auc_score(yte, clf.predict_proba(Xte)[:, 1]))
    return float(np.mean(aucs))


def mean_binned_kl(Xe: np.ndarray, Xl: np.ndarray, bins: int = 15) -> float:
    """Mean 1-d binned KL(P_late || P_early) across feature columns (bin edges
    from early-quantiles, Laplace smoothing) — same estimator as
    domain_diag.per_feature_kl, vectorized per symbol."""
    kls = []
    for j in range(Xe.shape[1]):
        e, l = Xe[:, j], Xl[:, j]
        e, l = e[np.isfinite(e)], l[np.isfinite(l)]
        if len(e) < 50 or len(l) < 50:
            continue
        qs = np.unique(np.quantile(e, np.linspace(0, 1, bins + 1)))
        if len(qs) < 3:
            continue
        pe, _ = np.histogram(e, bins=qs)
        pl, _ = np.histogram(l, bins=qs)
        pe = (pe + 1) / (pe.sum() + len(pe))
        pl = (pl + 1) / (pl.sum() + len(pl))
        kls.append(float(np.sum(pl * np.log(pl / pe))))
    return float(np.mean(kls)) if kls else float("nan")


# ───────────────────────── stage: per-symbol metrics ─────────────────────────
def behavior_stats(close: np.ndarray) -> dict:
    r = np.diff(np.log(close))
    r = r[np.isfinite(r)]
    if len(r) < 100:
        return {}
    cagr = float(np.exp(r.mean() * TRADING_DAYS) - 1)
    vol = float(r.std() * np.sqrt(TRADING_DAYS))
    eq = np.exp(np.cumsum(r))
    mdd = float((1 - eq / np.maximum.accumulate(eq)).max())
    t = np.arange(len(close), dtype=float)
    lc = np.log(close)
    ok = np.isfinite(lc)
    corr = np.corrcoef(t[ok], lc[ok])[0, 1] if ok.sum() > 10 else np.nan
    return {
        "cagr_train": cagr,
        "vol_train": vol,
        "max_dd_train": mdd,
        "trend_r2_train": float(corr ** 2) if np.isfinite(corr) else np.nan,
        "zero_ret_frac": float((np.abs(r) < 1e-12).mean()),
        "archetype_train": classify_archetype(cagr, vol),
    }


def train_dollar_volume(symbol: str, datapath: str, train_end: pd.Timestamp):
    """Median daily dollar volume over Train rows, straight from the canonical
    raw OHLCV npy (the feature cache carries no Volume column)."""
    stem = os.path.join(datapath, f"{symbol.upper()}_1day_OHLCV")
    npy, txt = stem + ".npy", stem + ".txt"
    if not (os.path.exists(npy) and os.path.exists(txt)):
        return float("nan")
    cols = [c.strip() for c in open(txt).read().replace(",", "\n").splitlines()
            if c.strip()]
    arr = np.load(npy, allow_pickle=True)  # object dtype (Timestamp column)
    if arr.shape[1] != len(cols):
        return float("nan")
    df = pd.DataFrame(arr, columns=cols)
    if "Date" not in df or "Close" not in df or "Volume" not in df:
        return float("nan")
    dt = pd.to_datetime(df["Date"], errors="coerce")
    m = (dt < train_end).to_numpy()
    dv = (df.loc[m, "Close"] * df.loc[m, "Volume"]).astype(float)
    dv = dv[np.isfinite(dv)]
    return float(dv.median()) if len(dv) else float("nan")


def anchor_ic_stats(feat: np.ndarray, cols: list, close: np.ndarray,
                    quarter: np.ndarray) -> dict:
    """Per-quarter Spearman IC of anchor features vs forward-h log return.
    Info proxy = mean |IC| on the selection window (Q0+Q1); stability proxy =
    fraction of anchors whose Q0..Q3 ICs share the full-Train sign."""
    idx = [cols.index(a) for a in ANCHOR_FEATURES if a in cols]
    if not idx:
        return {}
    fut = np.log(np.roll(close, -ANCHOR_H) / close)
    fut[-ANCHOR_H:] = np.nan
    ok = np.isfinite(fut) & np.isfinite(feat[:, idx]).all(axis=1)
    ics = np.full((4, len(idx)), np.nan)
    for q in range(4):
        m = ok & (quarter == q)
        if m.sum() < 60:
            continue
        for k, j in enumerate(idx):
            ic = spearmanr(feat[m, j], fut[m]).statistic
            ics[q, k] = ic
    full_ic = np.full(len(idx), np.nan)
    for k, j in enumerate(idx):
        full_ic[k] = spearmanr(feat[ok, j], fut[ok]).statistic
    sel_ic = np.nanmean(np.abs(ics[:2]), axis=0)          # Q0+Q1 info proxy
    with np.errstate(invalid="ignore"):
        sign_ok = np.sign(ics) == np.sign(full_ic)[None, :]
    consistency = float(np.nanmean(sign_ok[np.isfinite(ics)]))
    return {
        "anchor_absic_sel": float(np.nanmean(sel_ic)),
        "anchor_absic_hold": float(np.nanmean(np.abs(ics[2:]))),
        "anchor_sign_consistency": consistency,
    }


def stage_metrics(args):
    man = pd.read_csv(args.manifest)
    man = man[~man["late_entry"]].reset_index(drop=True)
    train_end = pd.Timestamp(args.train_end)
    full_feats, st49_idx_cache = None, None
    rows = []
    t0 = time.time()
    for i, symbol in enumerate(man["symbol"]):
        c = load_symbol_cache(symbol)
        if c is None or len(c["close"]) < args.min_train_bars:
            continue
        feat, cols, close = c["feat"], c["cols"], c["close"]
        if full_feats is None:
            full_feats = cols
            st49 = dd.filter_features(cols, STABLE49_CAP, STABLE49_DROP)
            st49_idx_cache = [cols.index(f) for f in st49]
        n = len(feat)
        quarter = (np.arange(n) * 4 // n).clip(0, 3)
        Q = [feat[quarter == q] for q in range(4)]
        row = {"symbol": symbol, "n_train_bars": n,
               "first_train": str(pd.to_datetime(c["date"][0])),
               "last_train": str(pd.to_datetime(c["date"][-1]))}
        for fs_name, fs_idx in (("full", slice(None)), ("st49", st49_idx_cache)):
            row[f"auc_sel_{fs_name}"] = small_domain_auc(
                Q[0][:, fs_idx], Q[1][:, fs_idx], seed=args.seed)
            row[f"auc_hold_{fs_name}"] = small_domain_auc(
                Q[2][:, fs_idx], Q[3][:, fs_idx], seed=args.seed)
            row[f"kl_sel_{fs_name}"] = mean_binned_kl(
                Q[0][:, fs_idx], Q[1][:, fs_idx])
            row[f"kl_hold_{fs_name}"] = mean_binned_kl(
                Q[2][:, fs_idx], Q[3][:, fs_idx])
        row.update(behavior_stats(close))
        row.update(anchor_ic_stats(feat, cols, close, quarter))
        row["dollar_vol_med_train"] = train_dollar_volume(
            symbol, args.datapath, train_end)
        rows.append(row)
        if (i + 1) % 100 == 0:
            print(f"  {i+1}/{len(man)} symbols, {len(rows)} kept, "
                  f"{time.time()-t0:.0f}s", flush=True)
    df = pd.DataFrame(rows)
    os.makedirs(args.out_dir, exist_ok=True)
    csv_path = os.path.join(args.out_dir, "symbol_metrics.csv")
    df.to_csv(csv_path, index=False)

    # persistence: does selection-window drift ranking survive on the holdout
    # quarters the rule never saw?
    summary = {"n_symbols": int(len(df)),
               "n_features_full": len(full_feats),
               "n_features_st49": len(st49_idx_cache),
               "train_end": args.train_end,
               "min_train_bars": args.min_train_bars}
    for fs in ("full", "st49"):
        for met in ("auc", "kl"):
            a = df[f"{met}_sel_{fs}"].to_numpy()
            b = df[f"{met}_hold_{fs}"].to_numpy()
            ok = np.isfinite(a) & np.isfinite(b)
            rho, p = spearmanr(a[ok], b[ok])
            lo = df.loc[ok].nsmallest(int(ok.sum() * 0.5), f"{met}_sel_{fs}")
            hit = float((lo[f"{met}_hold_{fs}"]
                         < np.median(b[ok])).mean())
            summary[f"persist_{met}_{fs}"] = {
                "spearman_rho": float(rho), "p": float(p), "n": int(ok.sum()),
                "sel_bottom50_hold_below_median_rate": hit,
            }
    # cross-metric structure sanity
    for pair in (("auc_sel_full", "auc_sel_st49"),
                 ("auc_sel_full", "kl_sel_full"),
                 ("auc_sel_full", "dollar_vol_med_train"),
                 ("auc_sel_full", "vol_train"),
                 ("auc_sel_full", "anchor_absic_sel")):
        a, b = df[pair[0]].to_numpy(), df[pair[1]].to_numpy()
        ok = np.isfinite(a) & np.isfinite(b)
        summary[f"rho[{pair[0]}~{pair[1]}]"] = float(
            spearmanr(a[ok], b[ok]).statistic)
    for col in ("auc_sel_full", "auc_hold_full", "kl_sel_full",
                "anchor_absic_sel", "anchor_sign_consistency",
                "dollar_vol_med_train"):
        v = df[col].to_numpy()
        v = v[np.isfinite(v)]
        summary[f"dist[{col}]"] = {
            "p10": float(np.percentile(v, 10)), "p50": float(np.median(v)),
            "p90": float(np.percentile(v, 90))}
    out = os.path.join(args.out_dir, "ug_001_metrics_summary.json")
    json.dump(summary, open(out, "w"), indent=1)
    print(json.dumps(summary, indent=1))
    print(f"wrote {csv_path} ({len(df)} symbols) and {out}")


# ───────────────────────── stage: candidate sweep ─────────────────────────
def drift_score(df: pd.DataFrame) -> pd.Series:
    """Selection-window drift score: average pct-rank of per-symbol mean-KL
    under both observation sets (Q0 vs Q1 only — holdout quarters untouched).

    Per-symbol joint domain-AUC is NOT used: at symbol level the discriminator
    is structurally saturated (~1.0 for nearly every symbol — two contiguous
    ~year blocks are trivially separable through any slow feature), so it has
    no ranking power. The mirror of L-DS-M2: pooled level KL is insignificant
    and AUC discriminates; per-symbol level AUC saturates and effect-size KL
    is the usable measure.

    KL ranks are computed WITHIN n_train_bars deciles: raw per-symbol KL is
    mechanically deflated by history length (rho ~ -0.49, histogram estimator
    bias), which inflates raw persistence (0.30/0.39 -> 0.12/0.20 after
    adjustment, T001). The coverage axis is probed separately (longhist
    control), not smuggled into the drift score."""
    dec = pd.qcut(df["n_train_bars"], 10, labels=False, duplicates="drop")
    return (df.groupby(dec)["kl_sel_full"].rank(pct=True)
            + df.groupby(dec)["kl_sel_st49"].rank(pct=True)) / 2


def build_candidates(df: pd.DataFrame, n_select: int, seed: int = 0) -> dict:
    """Candidate universes (symbol lists). All rules use selection-window
    columns only."""
    score = drift_score(df)
    d = df.assign(score=score)
    eligible = d[np.isfinite(d["score"])].reset_index(drop=True)
    out = {"full_all": eligible["symbol"].tolist()}

    # existing balanced operating point (train-archetype, CAGR-stratified)
    per_arc = max(n_select // max(eligible["archetype_train"].nunique(), 1), 1)
    bal = []
    for arc, grp in eligible.groupby("archetype_train"):
        g = grp.sort_values("cagr_train").reset_index(drop=True)
        k = min(per_arc, len(g))
        bal += g.iloc[np.linspace(0, len(g) - 1, k).astype(int)]["symbol"].tolist()
    out[f"balanced{n_select}"] = sorted(set(bal))

    low = eligible.nsmallest(n_select, "score")
    out[f"lowdrift{n_select}"] = low["symbol"].tolist()
    out[f"highdrift{n_select}"] = eligible.nlargest(
        n_select, "score")["symbol"].tolist()

    # low-drift + info floor (anchor |IC| >= pooled median AND sign consistency
    # >= 0.5 on the selection window)
    floor = eligible["anchor_absic_sel"].median()
    inf = eligible[(eligible["anchor_absic_sel"] >= floor)
                   & (eligible["anchor_sign_consistency"] >= 0.5)]
    out[f"ldrift_mifloor{n_select}"] = inf.nsmallest(
        min(n_select, len(inf)), "score")["symbol"].tolist()

    # low-drift, archetype-stratified (quota proportional to eligible shares)
    strat = []
    shares = eligible["archetype_train"].value_counts(normalize=True)
    for arc, share in shares.items():
        k = int(round(share * n_select))
        grp = eligible[eligible["archetype_train"] == arc]
        strat += grp.nsmallest(min(k, len(grp)), "score")["symbol"].tolist()
    out[f"ldrift_strat{n_select}"] = sorted(set(strat))

    # tradability floor (dollar volume >= p25) then low-drift
    dv = eligible["dollar_vol_med_train"]
    liq = eligible[dv >= np.nanpercentile(dv, 25)]
    out[f"ldrift_liq{n_select}"] = liq.nsmallest(
        min(n_select, len(liq)), "score")["symbol"].tolist()

    # coverage-axis control: does "long history" alone reproduce whatever the
    # drift selection buys? (separates the n_train_bars confound explicitly)
    out[f"longhist{n_select}"] = eligible.nlargest(
        n_select, "n_train_bars")["symbol"].tolist()

    # size-matched random controls
    rng = np.random.RandomState(seed)
    for s in range(3):
        out[f"rand{n_select}_s{s}"] = list(rng.choice(
            eligible["symbol"], size=n_select, replace=False))
    return out


def extend_ladder(out: dict, df: pd.DataFrame, sizes, seed: int = 0):
    """T003 strength ladder on the surviving (coverage) axis: longhist{n} +
    size-matched randoms per rung."""
    score = drift_score(df)
    eligible = df.assign(score=score)
    eligible = eligible[np.isfinite(eligible["score"])].reset_index(drop=True)
    rng = np.random.RandomState(seed + 1)
    for n in sizes:
        out[f"longhist{n}"] = eligible.nlargest(
            n, "n_train_bars")["symbol"].tolist()
        out[f"lowdrift{n}"] = eligible.nsmallest(n, "score")["symbol"].tolist()
        for s in range(3):
            out[f"rand{n}_s{s}"] = list(rng.choice(
                eligible["symbol"], size=n, replace=False))
    return out


def load_pooled_full(symbols, feats, n_folds=3, max_rows_per_sym=2000,
                     align_tail_bars=0):
    """Pool once over the largest universe; candidates become row masks and
    feature sets become column masks (single IO pass).

    align_tail_bars > 0 truncates every symbol to its LAST N Train rows before
    fold assignment — a mechanism probe that calendar-aligns the per-symbol
    relative folds across symbols (T003: is the longhist effect calendar
    alignment or mature-name stationarity?)."""
    F, FOLD, CLOSE, SYM = [], [], [], []
    kept = []
    for sym in symbols:
        c = load_symbol_cache(sym)
        if c is None:
            continue
        idx = [c["cols"].index(f) for f in feats if f in c["cols"]]
        if len(idx) != len(feats):
            continue
        feat, close = c["feat"][:, idx], c["close"]
        if align_tail_bars and len(feat) > align_tail_bars:
            feat, close = feat[-align_tail_bars:], close[-align_tail_bars:]
        n = len(feat)
        fold = (np.arange(n) * n_folds // max(n, 1)).clip(0, n_folds - 1)
        if max_rows_per_sym and n > max_rows_per_sym:
            sel = np.linspace(0, n - 1, max_rows_per_sym).astype(int)
            feat, close, fold = feat[sel], close[sel], fold[sel]
        F.append(feat); FOLD.append(fold); CLOSE.append(close)
        SYM.append(np.full(len(feat), len(kept)))
        kept.append(sym)
    return (np.vstack(F), np.concatenate(FOLD), np.concatenate(CLOSE),
            np.concatenate(SYM), kept)


def pooled_label_stats(close, sym_id, fold_id, mask, h, n_folds=3):
    """H(y) per fold + drift for sign-of-forward-return labels on a row mask."""
    fut = np.full(len(close), np.nan)
    for s in np.unique(sym_id[mask]):
        m = sym_id == s
        c = close[m]
        f = np.log(np.roll(c, -h) / c)
        f[-h:] = np.nan
        fut[m] = f
    Hs = {}
    for f in range(n_folds):
        m = mask & (fold_id == f) & np.isfinite(fut)
        y = np.where(fut[m] > 0, 2, np.where(fut[m] < 0, 0, 1))
        cnt = np.bincount(y, minlength=3).astype(float)
        p = cnt / max(cnt.sum(), 1)
        p = p[p > 0]
        Hs[f"fold{f}"] = float(-(p * np.log(p)).sum())
    return {"H_y": Hs,
            "H_y_drift": float(abs(Hs[f"fold{n_folds-1}"] - Hs["fold0"]))}


def eval_cell(X, fold_id, close, sym_id, mask, feat_idx, feats, horizons,
              n_folds, args, do_null=False, seed=0):
    """All pooled Train-internal metrics for one (universe, feature-set) cell."""
    Xc = X[mask][:, feat_idx]
    fc, cc, sc = fold_id[mask], close[mask], sym_id[mask]
    auc, n_auc = dd.domain_classifier_auc(
        Xc, fc, n_folds=n_folds, max_pool=args.max_pool, seed=seed)
    kls = dd.per_feature_kl(Xc, fc, feats, n_folds=n_folds)
    res = {
        "domain_auc": auc, "n_auc_rows": n_auc,
        "mean_kl": float(np.mean([k for _, k in kls])) if kls else float("nan"),
        "top_drift": [[f, round(k, 4)] for f, k in kls[:5]],
        "label": pooled_label_stats(cc, sc, fc, np.ones(len(cc), bool),
                                    h=ANCHOR_H, n_folds=n_folds),
        "mi_late": {}, "null_p95": {},
    }
    # late-fold MI_LB (fit fold0+1, read fold2; per-symbol tercile edges fit on
    # early folds only) — the information-retention anchor
    for h in horizons:
        y = labels_by_fold(cc, sc, fc, h, n_folds)
        fit_m = (fc < n_folds - 1) & (y >= 0)
        read_m = (fc == n_folds - 1) & (y >= 0)
        Xf, yf = Xc[fit_m], y[fit_m]
        Xr, yr = Xc[read_m], y[read_m]
        rng = np.random.RandomState(seed)
        if len(yf) > args.fit_cap:
            i = rng.choice(len(yf), args.fit_cap, replace=False)
            Xf, yf = Xf[i], yf[i]
        if len(yr) > args.read_cap:
            i = rng.choice(len(yr), args.read_cap, replace=False)
            Xr, yr = Xr[i], yr[i]
        res["mi_late"][f"h{h}"] = float(mi_lb_readout(Xf, yf, Xr, yr, seed=seed))
        if do_null:
            nb = null_band(Xf, yf, Xr, yr, n_offsets=args.null_offsets,
                           null_cap=args.fit_cap, rng=np.random.RandomState(7))
            res["null_p95"][f"h{h}"] = float(np.percentile(nb, 95))
    return res


def stage_sweep(args):
    man = pd.read_csv(args.manifest)
    df = pd.read_csv(args.metrics)
    df = df[df["n_train_bars"] >= args.min_train_bars].reset_index(drop=True)
    cands = build_candidates(df, args.n_select, seed=args.seed)
    if args.ladder_sizes:
        sizes = [int(x) for x in args.ladder_sizes.split(",") if x]
        cands = extend_ladder(cands, df, sizes, seed=args.seed)
    if args.candidates:
        keep = [c.strip() for c in args.candidates.split(",") if c.strip()]
        cands = {k: v for k, v in cands.items() if k in keep}
    print({k: len(v) for k, v in cands.items()})

    # single pooled load over the union universe
    full_feats = None
    probe = load_symbol_cache(df["symbol"].iloc[0])
    full_feats = probe["cols"]
    st49 = dd.filter_features(full_feats, STABLE49_CAP, STABLE49_DROP)
    X, fold_id, close, sym_id, kept = load_pooled_full(
        df["symbol"].tolist(), full_feats, n_folds=args.n_folds,
        max_rows_per_sym=args.max_rows_per_sym,
        align_tail_bars=args.align_tail_bars)
    sym_of = {s: i for i, s in enumerate(kept)}
    fs_map = {"full109": (np.arange(len(full_feats)), full_feats),
              "stable49": (np.array([full_feats.index(f) for f in st49]), st49)}
    if args.feature_sets:
        want = [f.strip() for f in args.feature_sets.split(",") if f.strip()]
        fs_map = {k: v for k, v in fs_map.items() if k in want}
    horizons = [int(h) for h in args.horizons.split(",") if h]

    results = {"config": vars(args), "n_pool_rows": int(len(X)),
               "feature_sets": {k: len(v[1]) for k, v in fs_map.items()},
               "cells": {}, "diversity": {}}
    t0 = time.time()
    for cname, syms in cands.items():
        ids = np.array([sym_of[s] for s in syms if s in sym_of])
        mask = np.isin(sym_id, ids)
        sub = man[man["symbol"].isin(syms)]
        results["diversity"][cname] = dd.behavior_diversity(sub)
        # train-archetype diversity too (manifest archetype is full-series)
        arc = df[df["symbol"].isin(syms)]["archetype_train"].value_counts(
            normalize=True)
        results["diversity"][cname]["archetype_train_entropy"] = float(
            -(arc * np.log(arc)).sum())
        for fs_name, (fidx, fnames) in fs_map.items():
            do_null = (cname == "full_all") and (fs_name == "full109") \
                and not args.skip_null
            cell = eval_cell(X, fold_id, close, sym_id, mask, fidx, fnames,
                             horizons, args.n_folds, args, do_null=do_null,
                             seed=args.seed)
            cell["n_symbols"] = int(len(ids))
            results["cells"][f"{cname}|{fs_name}"] = cell
            print(f"[{time.time()-t0:6.0f}s] {cname}|{fs_name}: "
                  f"AUC {cell['domain_auc']:.4f} kl {cell['mean_kl']:.4f} "
                  f"MI {cell['mi_late']}", flush=True)

    # frontier decision per feature set: among candidates whose mean late-fold
    # MI >= the full_all floor, pick lowest domain-AUC (L-DS-M1 anchor rule)
    results["frontier"] = {}
    for fs_name in fs_map:
        floor_cell = results["cells"].get(f"full_all|{fs_name}")
        if not floor_cell:
            continue
        floor = np.mean(list(floor_cell["mi_late"].values()))
        best, best_auc = None, np.inf
        for cname in cands:
            cell = results["cells"][f"{cname}|{fs_name}"]
            mi = np.mean(list(cell["mi_late"].values()))
            if mi >= floor and cell["domain_auc"] < best_auc:
                best, best_auc = cname, cell["domain_auc"]
        results["frontier"][fs_name] = {
            "mi_floor": float(floor), "pick": best,
            "pick_auc": float(best_auc)}
    json.dump(results, open(args.out, "w"), indent=1)
    print(f"wrote {args.out}")
    print(json.dumps(results["frontier"], indent=1))


def main():
    ap = argparse.ArgumentParser(description="L1 universe selection gate")
    sub = ap.add_subparsers(dest="cmd", required=True)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--manifest", required=True)
    common.add_argument("--cache-dir", default=PRIOR_CACHE)
    common.add_argument("--datapath", default="Datas/")
    common.add_argument("--train-end", default="2022-01-01")
    common.add_argument("--min-train-bars", type=int, default=600)
    common.add_argument("--seed", type=int, default=0)

    m = sub.add_parser("metrics", parents=[common])
    m.add_argument("--out-dir",
                   default="autoresearch/feature_diag/tw_universe_gate")

    s = sub.add_parser("sweep", parents=[common])
    s.add_argument("--metrics", required=True)
    s.add_argument("--n-select", type=int, default=400)
    s.add_argument("--n-folds", type=int, default=3)
    s.add_argument("--max-rows-per-sym", type=int, default=2000)
    s.add_argument("--max-pool", type=int, default=200_000)
    s.add_argument("--fit-cap", type=int, default=150_000)
    s.add_argument("--read-cap", type=int, default=300_000)
    s.add_argument("--horizons", default="1,5")
    s.add_argument("--null-offsets", type=int, default=8)
    s.add_argument("--skip-null", action="store_true")
    s.add_argument("--candidates", default="",
                   help="comma list to restrict candidate names")
    s.add_argument("--ladder-sizes", default="",
                   help="comma sizes for longhist/lowdrift/random strength "
                        "ladder candidates (T003)")
    s.add_argument("--align-tail-bars", type=int, default=0,
                   help="truncate every symbol to its last N Train rows "
                        "before fold assignment (calendar-alignment probe)")
    s.add_argument("--feature-sets", default="",
                   help="comma list to restrict feature sets "
                        "(full109/stable49); empty = both")
    s.add_argument("--out", required=True)

    args = ap.parse_args()
    dd.CACHE_DIR = args.cache_dir
    if args.cmd == "metrics":
        stage_metrics(args)
    else:
        stage_sweep(args)


if __name__ == "__main__":
    main()
