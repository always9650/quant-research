"""L2 principled feature selector — calibrated upgrade of the eyeballed cliff.

The campaign's stable 49-set was produced by window-cap + eyeballing the
top-drift KL cliff + manually dropping 3 features (weekday / Volatility_Ratio /
Gap_Volatility). This tool replaces that with two Train-internal, calibrated
selectors (Test is never touched — the Final MI_LB probe owns Test):

  (a) roll-null per-feature drift gate
      Real per-feature 1-d binned KL(P_late ‖ P_early) across Train-internal
      time sub-folds, versus a null built by CIRCULARLY ROLLING each symbol's
      fold assignment by a random offset (isomorphic to final_mi_probe's
      label-roll null: preserves fold sizes, contiguity and feature
      autocorrelation; breaks the fold↔calendar alignment). A feature is
      flagged "drifting" when real KL > null 95th pct × --null-margin.
      Pooled n is ~10^6 so raw p-values are meaningless (everything real is
      significant) — the roll-null is the effect-size reference: for a
      strongly autocorrelated but stationary feature the rolled KL is as
      large as the real one, so only calendar-locked drift clears the gate.

  (b) domain-classifier RFE (joint metric)
      Greedy backward elimination on the pooled early-vs-late GBDT domain
      classifier: each round removes the feature with the highest permutation
      importance, re-fits, records AUC. Selection uses a 1-SE-style rule:
      the LARGEST remaining set whose AUC is within --rfe-delta of the
      trajectory minimum (drop as few features as stability allows). Acting
      on the JOINT AUC sidesteps the marginal/joint metric contradiction
      (PAPER §6.3).

Red lines honoured: Train-internal sub-folds only; weekday (pure calendar
artifact) is force-excluded from every selected set regardless of gate
outcome (it is still measured, as a positive control for the selectors).

Example
-------
    uv run python tools/feature_diagnostics/dist_stable/l2_selector.py \
        --manifest autoresearch/feature_diag/tw_dist_stable/universe_manifest.csv \
        --variant full_incl --selector both \
        --out autoresearch/feature_diag/tw_dist_stable/l2_selector_baseline.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import warnings

warnings.filterwarnings("ignore")

sys.path.insert(0, os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from tools.feature_diagnostics.dist_stable.domain_diag import (
    DEFAULT_SKIP_PREFIXES, domain_classifier_auc, ensure_cache, filter_features,
    freq_prefix, load_pooled, norm_tag, per_feature_kl, select_variant,
)

CALENDAR_FEATURES = ("weekday", "hour", "minute")  # never selectable (red line)


# ───────────────────────── (a) roll-null drift gate ─────────────────────────
def rolled_folds(fold_id: np.ndarray, sym_id: np.ndarray,
                 rng: np.random.Generator) -> np.ndarray:
    """Per-symbol circular roll of the fold assignment. Offsets are drawn in
    [n/8, 7n/8] so every symbol's early/late blocks land on genuinely
    different calendar stretches."""
    out = fold_id.copy()
    for s in np.unique(sym_id):
        m = sym_id == s
        n = int(m.sum())
        if n < 8:
            continue
        off = int(rng.integers(n // 8, n - n // 8))
        out[m] = np.roll(fold_id[m], off)
    return out


def null_gate(X, fold_id, sym_id, feats, n_null, n_folds, seed, margin):
    """Per-feature real KL vs roll-null band. Returns per-feature stats and
    the surviving (stable) feature list."""
    rng = np.random.default_rng(seed)
    real = dict(per_feature_kl(X, fold_id, feats, n_folds=n_folds))
    null_kl = {f: [] for f in feats}
    for i in range(n_null):
        fr = rolled_folds(fold_id, sym_id, rng)
        for f, k in per_feature_kl(X, fr, feats, n_folds=n_folds):
            null_kl[f].append(k)
        print(f"  null-gate replicate {i + 1}/{n_null}", flush=True)
    stats = []
    for f in feats:
        nk = np.array(null_kl[f], dtype=float)
        if f not in real or len(nk) == 0:
            continue
        p95 = float(np.quantile(nk, 0.95))
        stats.append({
            "feature": f,
            "kl_real": float(real[f]),
            "null_mean": float(nk.mean()),
            "null_p95": p95,
            "ratio_real_over_p95": float(real[f] / p95) if p95 > 0 else float("inf"),
            "drifting": bool(real[f] > p95 * margin),
        })
    stats.sort(key=lambda d: -d["kl_real"])
    survivors = [d["feature"] for d in stats if not d["drifting"]]
    return stats, survivors


# ───────────────────────── (b) domain-classifier RFE ─────────────────────────
def fit_domain_auc(X, y, seed, max_iter=150):
    Xtr, Xte, ytr, yte = train_test_split(
        X, y, test_size=0.3, random_state=seed, stratify=y)
    clf = HistGradientBoostingClassifier(
        max_iter=max_iter, learning_rate=0.1, max_depth=4,
        l2_regularization=1.0, min_samples_leaf=200, random_state=seed)
    clf.fit(Xtr, ytr)
    auc = float(roc_auc_score(yte, clf.predict_proba(Xte)[:, 1]))
    return clf, Xte, yte, auc


def rfe(X, fold_id, feats, n_folds, seed, max_pool, perm_rows, max_removals,
        stop_auc, delta):
    """Greedy backward elimination on the early-vs-late domain classifier.
    Returns the trajectory and the 1-SE-style selected feature list."""
    early, late = 0, n_folds - 1
    mask = (fold_id == early) | (fold_id == late)
    Xa = X[mask]
    ya = (fold_id[mask] == late).astype(int)
    finite = np.isfinite(Xa).all(axis=1)
    Xa, ya = Xa[finite], ya[finite]

    remaining = list(feats)
    idx_of = {f: i for i, f in enumerate(feats)}
    trajectory = []
    rng = np.random.default_rng(seed)
    for rnd in range(max_removals + 1):
        sub = (rng.choice(len(ya), max_pool, replace=False)
               if len(ya) > max_pool else np.arange(len(ya)))
        cols = [idx_of[f] for f in remaining]
        Xr, yr = Xa[np.ix_(sub, cols)], ya[sub]
        clf, Xte, yte, auc = fit_domain_auc(Xr, yr, seed)
        trajectory.append({"round": rnd, "n_features": len(remaining),
                           "auc": auc, "features": list(remaining)})
        print(f"  RFE round {rnd}: {len(remaining)} feats, AUC={auc:.4f}",
              flush=True)
        if auc <= stop_auc or rnd == max_removals or len(remaining) <= 5:
            break
        pe = (np.arange(len(yte)) if len(yte) <= perm_rows
              else np.random.default_rng(seed + rnd).choice(
                  len(yte), perm_rows, replace=False))
        imp = permutation_importance(
            clf, Xte[pe], yte[pe], scoring="roc_auc", n_repeats=3,
            random_state=seed)
        worst = remaining[int(np.argmax(imp.importances_mean))]
        trajectory[-1]["removed_next"] = worst
        remaining.remove(worst)

    aucs = np.array([t["auc"] for t in trajectory])
    best = float(aucs.min())
    # 1-SE-style: largest remaining set within delta of the trajectory minimum
    pick = next(t for t in trajectory if t["auc"] <= best + delta)
    slim = [{k: v for k, v in t.items() if k != "features"} for t in trajectory]
    return slim, pick["features"], pick["auc"], pick["round"]


# ───────────────────────── comparison helpers ─────────────────────────
def strip_calendar(feats):
    return [f for f in feats if f not in CALENDAR_FEATURES]


def compare_sets(selected, reference):
    s, r = set(selected), set(reference)
    return {
        "n_selected": len(s), "n_reference": len(r),
        "jaccard": float(len(s & r) / len(s | r)) if s | r else 1.0,
        "selected_minus_reference": sorted(s - r),
        "reference_minus_selected": sorted(r - s),
    }


def main():
    ap = argparse.ArgumentParser(description="L2 principled feature selector")
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--variant", default="full_incl",
                    choices=["full_incl", "full_excl", "balanced_incl",
                             "balanced_excl"])
    ap.add_argument("--processor-version", default="v3")
    ap.add_argument("--normalize", default="zscore")
    ap.add_argument("--rank-window", type=int, default=5000)
    ap.add_argument("--clip-strategy", default="hard")
    ap.add_argument("--normalize-skip-prefixes", default=None,
                    help="v3 flag: None = processor default, '' = unified "
                         "normalization (see domain_diag.py)")
    ap.add_argument("--kline-freq", default="1DAY")
    ap.add_argument("--datapath", default="Datas/")
    ap.add_argument("--train-end", default="2022-01-01")
    ap.add_argument("--n-folds", type=int, default=3)
    ap.add_argument("--n-per-archetype", type=int, default=100)
    ap.add_argument("--max-rows-per-sym", type=int, default=2000)
    ap.add_argument("--selector", default="both",
                    choices=["null_gate", "rfe", "both"])
    # (a) null gate
    ap.add_argument("--n-null", type=int, default=20)
    ap.add_argument("--null-margin", type=float, default=1.0,
                    help="drift threshold = null p95 × margin")
    # (b) RFE
    ap.add_argument("--rfe-max-pool", type=int, default=80_000)
    ap.add_argument("--rfe-perm-rows", type=int, default=20_000)
    ap.add_argument("--rfe-max-removals", type=int, default=80)
    ap.add_argument("--rfe-stop-auc", type=float, default=0.55)
    ap.add_argument("--rfe-delta", type=float, default=0.005,
                    help="1-SE-style band: pick the largest set within delta "
                         "of the AUC trajectory minimum")
    ap.add_argument("--audit-max-pool", type=int, default=200_000,
                    help="pool cap for the final full-strength AUC audit of "
                         "each selected set (matches domain_diag)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=os.path.join(
        "autoresearch", "feature_diag", "tw_dist_stable", "l2_selector.json"))
    args = ap.parse_args()

    man = pd.read_csv(args.manifest)
    sub = select_variant(man, args.variant, args.n_per_archetype)
    syms = sub["symbol"].tolist()
    tag = freq_prefix(args.kline_freq) + norm_tag(
        args.normalize, args.rank_window, args.clip_strategy,
        args.normalize_skip_prefixes)
    print(f"=== L2 selector | variant={args.variant} | tag={tag} "
          f"| {len(syms)} symbols ===", flush=True)

    train_end = pd.to_datetime(args.train_end)
    feats = ensure_cache(syms, args.processor_version, args.normalize, True,
                         train_end, args.datapath, tag, args.rank_window,
                         args.clip_strategy, None, args.kline_freq,
                         args.normalize_skip_prefixes)
    if not feats:
        raise SystemExit("no features cached")
    pooled = load_pooled(syms, args.processor_version, tag, feats,
                         args.n_folds, args.max_rows_per_sym)
    if pooled is None:
        raise SystemExit("empty pool")
    X, fold_id, close, sym_id = pooled
    print(f"pooled: {len(X)} rows × {len(feats)} features", flush=True)

    # the campaign's eyeballed reference set (window-cap 20 − 3 manual drops)
    reference_49 = filter_features(
        feats, 20, ["weekday", "Volatility_Ratio", "Gap_Volatility"])

    out = {
        "config": {k: v for k, v in vars(args).items()},
        "n_rows_pooled": int(len(X)),
        "n_features_total": len(feats),
        "norm_tag": tag,
        "reference_49set": reference_49,
    }

    def audit_auc(selected, label):
        cols = [feats.index(f) for f in selected]
        auc, n_used = domain_classifier_auc(
            X[:, cols], fold_id, n_folds=args.n_folds,
            max_pool=args.audit_max_pool, seed=args.seed)
        print(f"  {label}: {len(selected)} feats → full-strength "
              f"domain-AUC {auc:.4f}", flush=True)
        return auc

    if args.selector in ("null_gate", "both"):
        print("\n[a] roll-null per-feature drift gate", flush=True)
        stats, survivors = null_gate(
            X, fold_id, sym_id, feats, args.n_null, args.n_folds,
            args.seed, args.null_margin)
        selected_a = strip_calendar(survivors)
        out["null_gate"] = {
            "n_null": args.n_null, "null_margin": args.null_margin,
            "per_feature": stats,
            "n_drifting": sum(d["drifting"] for d in stats),
            "selected_features": selected_a,
            "calendar_forced_out": sorted(
                set(survivors) - set(selected_a)),
            "vs_reference": compare_sets(selected_a, reference_49),
            "selected_domain_auc": audit_auc(selected_a, "null-gate set")
            if selected_a else None,
        }

    if args.selector in ("rfe", "both"):
        print("\n[b] domain-classifier RFE", flush=True)
        trajectory, picked, pick_auc, pick_round = rfe(
            X, fold_id, feats, args.n_folds, args.seed, args.rfe_max_pool,
            args.rfe_perm_rows, args.rfe_max_removals, args.rfe_stop_auc,
            args.rfe_delta)
        selected_b = strip_calendar(picked)
        out["rfe"] = {
            "trajectory": trajectory,
            "picked_round": pick_round, "picked_auc_at_selection": pick_auc,
            "selected_features": selected_b,
            "calendar_forced_out": sorted(set(picked) - set(selected_b)),
            "vs_reference": compare_sets(selected_b, reference_49),
            "selected_domain_auc": audit_auc(selected_b, "RFE set"),
        }

    if args.selector == "both":
        a = set(out["null_gate"]["selected_features"])
        b = set(out["rfe"]["selected_features"])
        inter = sorted(a & b)
        out["intersection"] = {
            "selected_features": inter,
            "n": len(inter),
            "vs_reference": compare_sets(inter, reference_49),
            "selected_domain_auc": audit_auc(inter, "intersection set")
            if inter else None,
        }

    # reference set audit for direct comparability with the published 0.807
    out["reference_domain_auc"] = audit_auc(reference_49, "reference 49-set")

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f"\n-> {args.out}", flush=True)


if __name__ == "__main__":
    main()
