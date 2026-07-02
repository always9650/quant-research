"""(c) Stability×information frontier — the anchor that makes L2 selection
non-degenerate.

l2_selector.py's two literal selectors expose that distribution stability
ALONE is a degenerate objective: the per-feature roll-null gate kills every
measurable feature at pooled n≈1.5M (the empty set is perfectly stable), and
the RFE trajectory decreases monotonically to its round cap for the same
reason. A principled selector therefore needs an information-retention
constraint (the eyeballed 49-set encoded one implicitly).

This tool evaluates every candidate set on TWO Train-internal axes
(Test is never touched):

  * stability — full-strength pooled domain-classifier AUC (early vs late
    Train sub-fold), identical to domain_diag.py.
  * information — Barber–Agakov MI_LB of a HistGradientBoosting readout
    FIT on the early sub-folds (fold0+fold1) and READ OUT on the LATE
    sub-fold (fold2), with per-symbol tercile labels of forward-h log
    return (edges fit on fold0+1 only). This is the Train-internal analog
    of the campaign's Final Test MI_LB.

Candidates: the RFE trajectory sets (reconstructed from the recorded
`removed_next` chain), the eyeballed reference 49-set, window-cap-20 (52),
and full-109.

Decision rule (calibrated, no eyeballing): among candidates whose
mean late-fold MI_LB over --horizons is ≥ that of the full feature set
(selection must not lose Train-internal information — the operational form
of PAPER §6.2 "stable selection is a free improvement"), pick the one with
the LOWEST domain-AUC. Ties → fewer features.

Example
-------
    uv run python tools/feature_diagnostics/dist_stable/mi_frontier.py \
        --selector-json autoresearch/feature_diag/tw_dist_stable/l2_selector_baseline.json \
        --manifest autoresearch/feature_diag/tw_dist_stable/universe_manifest.csv \
        --out autoresearch/feature_diag/tw_dist_stable/l2_mi_frontier_baseline.json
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

from tools.feature_diagnostics.dist_stable.domain_diag import (
    domain_classifier_auc, filter_features, freq_prefix, load_pooled, norm_tag,
    select_variant,
)
from tools.feature_diagnostics.tw_supervised_lstm_probe import (
    mi_lb_readout, tercile_edges, discretize,
)


def labels_by_fold(close, sym_id, fold_id, h, n_folds):
    """Per-symbol tercile labels of forward-h log return. Edges are fit on
    the EARLY sub-folds (fold < n_folds-1) only — the late fold is the
    Train-internal readout split and must not inform the edges."""
    y = np.full(len(close), -1, dtype=np.int64)
    for s in np.unique(sym_id):
        m = sym_id == s
        c = close[m]
        fut = np.log(np.roll(c, -h) / c)
        fut[-h:] = np.nan
        fit_mask = fold_id[m] < (n_folds - 1)
        edges = tercile_edges(fut[fit_mask])
        if not np.isfinite(edges[0]):
            continue
        ys = discretize(fut, edges)          # -1 where fut is NaN
        y[m] = ys
    return y


def main():
    ap = argparse.ArgumentParser(description="L2 stability×MI frontier (c)")
    ap.add_argument("--selector-json", required=True,
                    help="output of l2_selector.py (provides the RFE chain "
                         "and config: variant/norm/tag are read from it)")
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--every", type=int, default=5,
                    help="evaluate every Nth RFE trajectory round")
    ap.add_argument("--horizons", default="1,5")
    ap.add_argument("--fit-cap", type=int, default=150_000)
    ap.add_argument("--read-cap", type=int, default=300_000)
    ap.add_argument("--audit-max-pool", type=int, default=200_000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=os.path.join(
        "autoresearch", "feature_diag", "tw_dist_stable",
        "l2_mi_frontier.json"))
    args = ap.parse_args()

    sel = json.load(open(args.selector_json))
    cfg = sel["config"]
    man = pd.read_csv(args.manifest)
    sub = select_variant(man, cfg["variant"], cfg["n_per_archetype"])
    syms = sub["symbol"].tolist()
    tag = sel["norm_tag"]
    n_folds = cfg["n_folds"]
    horizons = [int(x) for x in args.horizons.split(",") if x]

    # pooled Train-internal panel (identical pipeline to l2_selector)
    # feats list = canonical order from the cache
    from tools.feature_diagnostics.dist_stable.domain_diag import cache_path
    feats = None
    for s in syms:
        cp = cache_path(s, cfg["processor_version"], tag)
        if os.path.exists(cp):
            with np.load(cp, allow_pickle=True) as z:
                feats = list(z["feat_cols"])
            break
    if feats is None:
        raise SystemExit("no cache found — run l2_selector.py first")
    pooled = load_pooled(syms, cfg["processor_version"], tag, feats,
                         n_folds, cfg["max_rows_per_sym"])
    X, fold_id, close, sym_id = pooled
    print(f"pooled: {len(X)} rows × {len(feats)} features (tag={tag})",
          flush=True)

    # candidate sets
    chain = [t.get("removed_next") for t in sel["rfe"]["trajectory"]
             if t.get("removed_next")]
    candidates = {}
    removed = []
    candidates["full_109"] = list(feats)
    for i, f in enumerate(chain, 1):
        removed.append(f)
        if i % args.every == 0:
            candidates[f"rfe_r{i}"] = [c for c in feats if c not in removed]
    candidates["rfe_selected"] = sel["rfe"]["selected_features"]
    candidates["reference_49"] = sel["reference_49set"]
    candidates["cap20_52"] = filter_features(feats, 20, ["weekday"])
    print(f"{len(candidates)} candidate sets", flush=True)

    # labels once per horizon
    labels = {h: labels_by_fold(close, sym_id, fold_id, h, n_folds)
              for h in horizons}

    rng = np.random.default_rng(args.seed)
    early_mask = fold_id < (n_folds - 1)
    late_mask = fold_id == (n_folds - 1)

    results = []
    for name, fs in candidates.items():
        fs = [f for f in fs if f in feats]
        cols = [feats.index(f) for f in fs]
        Xc = X[:, cols]
        finite = np.isfinite(Xc).all(axis=1)
        auc, _ = domain_classifier_auc(
            Xc, fold_id, n_folds=n_folds, max_pool=args.audit_max_pool,
            seed=args.seed)
        mis = {}
        for h in horizons:
            y = labels[h]
            fit_m = early_mask & finite & (y >= 0)
            rd_m = late_mask & finite & (y >= 0)
            Xf, yf = Xc[fit_m], y[fit_m]
            Xr, yr = Xc[rd_m], y[rd_m]
            if len(yf) > args.fit_cap:
                s = rng.choice(len(yf), args.fit_cap, replace=False)
                Xf, yf = Xf[s], yf[s]
            if len(yr) > args.read_cap:
                s = rng.choice(len(yr), args.read_cap, replace=False)
                Xr, yr = Xr[s], yr[s]
            mis[str(h)] = float(mi_lb_readout(Xf, yf, Xr, yr, seed=args.seed))
        mi_mean = float(np.mean(list(mis.values())))
        results.append({"name": name, "n_features": len(fs),
                        "domain_auc": auc, "mi_late_by_h": mis,
                        "mi_late_mean": mi_mean, "features": fs})
        print(f"  {name:14s} n={len(fs):3d}  AUC={auc:.4f}  "
              f"MI_late={mi_mean:+.5f} {mis}", flush=True)

    # decision rule: MI floor = full set's late-fold MI; among candidates
    # at/above the floor pick min AUC (ties → fewer features)
    floor = next(r for r in results if r["name"] == "full_109")["mi_late_mean"]
    eligible = [r for r in results if r["mi_late_mean"] >= floor]
    pick = sorted(eligible, key=lambda r: (r["domain_auc"], r["n_features"]))[0] \
        if eligible else None
    out = {
        "selector_json": args.selector_json, "norm_tag": tag,
        "horizons": horizons, "mi_floor_full": floor,
        "candidates": [{k: v for k, v in r.items() if k != "features"}
                       for r in results],
        "picked": pick,
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    if pick:
        print(f"\nPICK: {pick['name']} n={pick['n_features']} "
              f"AUC={pick['domain_auc']:.4f} MI={pick['mi_late_mean']:+.5f} "
              f"(floor {floor:+.5f})", flush=True)
    else:
        print("\nPICK: none eligible (no candidate ≥ full-set MI floor)",
              flush=True)
    print(f"-> {args.out}", flush=True)


if __name__ == "__main__":
    main()
