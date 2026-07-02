"""Final — honest direction Go/NoGo (MI_LB) on the distribution-stable dataset.

Closes the distribution-stable dataset campaign. Takes the *best* dataset from
the Stage 1 axis sweep — full universe + zscore + the short-window stable feature
subset (window ≤ cap, minus weekday / Volatility_Ratio / Gap_Volatility, the
calendar + absolute-vol-level features that carried the residual Train-internal
drift) — and asks the only question that matters for trading: does it carry OOS
directional predictive power on the held-out **Test** period (post-2022)?

Method (reuses the saga MI_LB harness, tabular arm):
  * label  = tercile of forward-h log return (3-class, Train-fit edges) — balanced
    H(y) for a clean Barber–Agakov MI lower bound (``mi_lower_bound``).
  * predictor = HistGradientBoosting on pooled Train (pre-2022), MI_LB read out on
    pooled Test (post-2022).
  * null  = roll the Train label vs frozen features, refit, ``--null-offsets`` (≥20)
    times → null band (breaks feature↔label alignment, keeps label marginal +
    autocorrelation). real edge must clear null 95th pct AND be > 0.
  * positive control = synthetic label = discretized current-row feature (a known
    in-sample signal) → MI_LB ≫ null proves the probe is powered at this n
    (guards against a NoGo that is merely underpowered).

This is intentionally tabular (no LSTM): the saga established RNN ≈ tabular on TW
V3 observations ([[project_tw_supervised_lstm_probe]]), so tabular is the honest
baseline. Test is touched ONLY here (Stage 1 used Train-internal folds only).

Example
-------
    uv run python tools/feature_diagnostics/dist_stable/final_mi_probe.py \
        --manifest autoresearch/feature_diag/tw_dist_stable/universe_manifest.csv \
        --variant full_incl --feature-window-cap 20 \
        --drop-feature-substr weekday,Volatility_Ratio,Gap_Volatility \
        --horizons 1,5,20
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

from modules.params import Hyperparameters
from tools.feature_diagnostics._lib import (
    load_and_process_symbol, feature_columns_of,
)
# reuse the established MI_LB harness (no re-impl)
from tools.feature_diagnostics.tw_supervised_lstm_probe import (
    raw_target, tercile_edges, discretize,
    mi_lb_readout, null_band, mi_lower_bound,
)
from tools.feature_diagnostics.dist_stable.domain_diag import (
    filter_features, select_variant,
)


def build_hp(processor_version: str, normalize_method: str, enable_volume: bool,
             datapath: str, train_end: str, test_start: str,
             kline_freq: str = "1DAY", clip_strategy: str = "hard",
             skip_prefixes: str = None) -> Hyperparameters:
    hp = Hyperparameters()
    hp.datapath = datapath
    hp.data.kline_freq = kline_freq  # L4: 1DAY | 1MIN | 5MIN | 15MIN | 60MIN
    hp.data.processor_version = processor_version
    hp.data.enable_data_process = False
    hp.data.enable_data_volume = enable_volume
    hp.data.normalize_method = normalize_method
    hp.data.clip_strategy = clip_strategy
    hp.data.train_end_date = train_end
    hp.data.test_start_date = test_start
    if skip_prefixes is not None:
        # unified-normalization / ablation hook: "" = normalize ALL features
        hp.data.normalize_skip_prefixes = skip_prefixes
    return hp


def available_npy_symbols(syms, datapath, kline_freq, enable_volume=True):
    """Restrict to symbols with a pre-built raw npy (non-daily) so the loader
    never falls back to SQL (intraday freqs have no SQL path)."""
    if kline_freq.upper() == "1DAY":
        return list(syms)
    suffix = "_OHLCV" if enable_volume else "_raw"
    ft = kline_freq.lower()
    return [s for s in syms
            if os.path.exists(os.path.join(datapath, f"{s.upper()}_{ft}{suffix}.npy"))]


def build_panel(hp, symbols, feats_ref=None):
    """Per-symbol processed Train(+Valid)=fit / Test=eval feature frames + close.
    Returns {sym: {'fit_X','fit_close','te_X','te_close'}}, canonical feat list."""
    panel = {}
    feats = feats_ref
    skipped = 0
    for i, sym in enumerate(symbols, 1):
        sp = load_and_process_symbol(hp, sym)
        if sp is None or sp.train.empty or sp.test.empty:
            skipped += 1
            continue
        fcols = feature_columns_of(sp.train)
        if feats is None:
            feats = fcols
        if not all(c in sp.train.columns for c in feats):
            skipped += 1
            continue
        fit = pd.concat([sp.train, sp.validation], ignore_index=True)
        panel[sym] = {
            "fit_X": fit[feats].to_numpy(np.float32),
            "fit_close": fit["Close"].to_numpy(np.float64),
            "te_X": sp.test[feats].to_numpy(np.float32),
            "te_close": sp.test["Close"].to_numpy(np.float64),
        }
        if i % 100 == 0:
            print(f"  panel: {len(panel)} built, {skipped} skipped (of {i})", flush=True)
    print(f"  panel done: {len(panel)} symbols, {skipped} skipped, "
          f"{len(feats) if feats else 0} features", flush=True)
    return panel, feats


def pool_split(panel, feats_idx, h):
    """Pool (X, y) across symbols for fit & test at horizon h. Labels = tercile of
    forward-h log return with PER-SYMBOL Train-fit edges (no leakage)."""
    Xf, Yf, Xt, Yt = [], [], [], []
    for sd in panel.values():
        edges = tercile_edges(raw_target(sd["fit_close"], h, "direction"))
        if not np.isfinite(edges[0]):
            continue
        yf = discretize(raw_target(sd["fit_close"], h, "direction"), edges)
        yt = discretize(raw_target(sd["te_close"], h, "direction"), edges)
        Xf_s = sd["fit_X"][:, feats_idx]; Xt_s = sd["te_X"][:, feats_idx]
        mf = (yf >= 0) & np.isfinite(Xf_s).all(axis=1)
        mt = (yt >= 0) & np.isfinite(Xt_s).all(axis=1)
        Xf.append(Xf_s[mf]); Yf.append(yf[mf])
        Xt.append(Xt_s[mt]); Yt.append(yt[mt])
    if not Xf:
        return None
    return (np.vstack(Xf), np.concatenate(Yf),
            np.vstack(Xt), np.concatenate(Yt))


def posctrl_labels(Xf, Xt, seed=0):
    """Synthetic 3-class label = tercile of a fixed feature column (in-sample
    signal present in BOTH splits) → proves probe power."""
    rng = np.random.RandomState(seed)
    j = rng.randint(Xf.shape[1])
    edges = tercile_edges(Xf[:, j])
    if not np.isfinite(edges[0]):
        j = 0; edges = tercile_edges(Xf[:, j])
    return discretize(Xf[:, j], edges), discretize(Xt[:, j], edges)


def main():
    ap = argparse.ArgumentParser(description="Final MI_LB direction Go/NoGo")
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--variant", default="full_incl",
                    choices=["full_incl", "full_excl", "balanced_incl", "balanced_excl"])
    ap.add_argument("--processor-version", default="v3")
    ap.add_argument("--normalize", default="zscore")
    ap.add_argument("--kline-freq", default="1DAY",
                    help="L4 frequency axis: 1DAY | 1MIN | 5MIN | 15MIN | 60MIN")
    ap.add_argument("--datapath", default="Datas/")
    ap.add_argument("--train-end", default="2022-01-01")
    ap.add_argument("--test-start", default="2022-01-01")
    ap.add_argument("--feature-window-cap", type=int, default=20)
    ap.add_argument("--drop-feature-substr",
                    default="weekday,Volatility_Ratio,Gap_Volatility")
    ap.add_argument("--feature-list-json", default=None,
                    help="path to a JSON file with an explicit feature-name "
                         "list (e.g. an l2_selector.py selected set); "
                         "overrides --feature-window-cap/--drop-feature-substr")
    ap.add_argument("--clip-strategy", default="hard",
                    help="hard | soft | winsorize | none")
    ap.add_argument("--normalize-skip-prefixes", default=None,
                    help="comma-list of prefixes exempt from normalization "
                         "(v3 flag; None = processor default, '' = unified)")
    ap.add_argument("--horizons", default="1,5,20")
    ap.add_argument("--n-per-archetype", type=int, default=100)
    ap.add_argument("--null-offsets", type=int, default=20)
    ap.add_argument("--null-cap", type=int, default=120_000)
    ap.add_argument("--pool-cap", type=int, default=300_000)
    ap.add_argument("--max-symbols", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=os.path.join(
        "autoresearch", "feature_diag", "tw_dist_stable", "final_mi_goNoGo.json"))
    args = ap.parse_args()

    man = pd.read_csv(args.manifest)
    sub = select_variant(man, args.variant, args.n_per_archetype)
    syms = sub["symbol"].tolist()
    syms = available_npy_symbols(syms, args.datapath, args.kline_freq)
    if args.max_symbols:
        syms = syms[: args.max_symbols]
    horizons = [int(x) for x in args.horizons.split(",") if x]
    drop_substrs = [s for s in args.drop_feature_substr.split(",") if s]
    rng = np.random.default_rng(args.seed)

    hp = build_hp(args.processor_version, args.normalize, True, args.datapath,
                  args.train_end, args.test_start, args.kline_freq,
                  args.clip_strategy, args.normalize_skip_prefixes)
    print(f"=== Final MI_LB | variant={args.variant} | freq={args.kline_freq} "
          f"| {len(syms)} symbols ===", flush=True)
    panel, feats = build_panel(hp, syms)
    if not panel or not feats:
        raise SystemExit("empty panel")
    if args.feature_list_json:
        with open(args.feature_list_json) as fh:
            wanted = json.load(fh)
        if isinstance(wanted, dict):  # accept l2_selector output JSON directly
            wanted = wanted.get("selected_features", wanted.get("features"))
        missing = [c for c in wanted if c not in feats]
        if missing:
            print(f"  WARNING: {len(missing)} listed features absent from "
                  f"panel and skipped: {missing}", flush=True)
        feats_used = [c for c in wanted if c in feats]
    else:
        feats_used = filter_features(feats, args.feature_window_cap, drop_substrs)
    feats_idx = [feats.index(c) for c in feats_used]
    print(f"features: {len(feats)} → {len(feats_used)} stable subset", flush=True)

    def cap(X, y, n):
        if len(X) > n:
            s = rng.choice(len(X), n, replace=False); s.sort()
            return X[s], y[s]
        return X, y

    results = {}
    for h in horizons:
        pooled = pool_split(panel, feats_idx, h)
        if pooled is None:
            continue
        Xf, yf, Xt, yt = pooled
        Xf, yf = cap(Xf, yf, args.pool_cap)
        Xt, yt = cap(Xt, yt, args.pool_cap)
        real = mi_lb_readout(Xf, yf, Xt, yt, seed=args.seed)
        null = null_band(Xf, yf, Xt, yt, args.null_offsets, args.null_cap, rng)
        null95 = float(np.quantile(null, 0.95)) if null else float("nan")
        null_mean = float(np.mean(null)) if null else float("nan")
        # positive control
        pf, pt = posctrl_labels(Xf, Xt, seed=args.seed)
        mp = (pf >= 0); mq = (pt >= 0)
        pc = mi_lb_readout(Xf[mp], pf[mp], Xt[mq], pt[mq], seed=args.seed)
        go = bool(np.isfinite(real) and np.isfinite(null95)
                  and real > null95 and real > 0)
        results[str(h)] = {
            "n_fit": int(len(yf)), "n_test": int(len(yt)),
            "real_mi_lb": float(real),
            "null_mean": null_mean, "null_p95": null95,
            "n_null": len(null),
            "posctrl_mi_lb": float(pc),
            "go": go,
        }
        print(f"  h={h}: real={real:+.5f}  null95={null95:+.5f} "
              f"(mean {null_mean:+.5f})  posctrl={pc:+.4f}  → "
              f"{'GO' if go else 'NoGo'}", flush=True)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump({"variant": args.variant, "kline_freq": args.kline_freq,
                   "n_symbols": len(panel),
                   "n_features": len(feats_used), "by_h": results}, f,
                  indent=2, ensure_ascii=False)
    print(f"\n-> {args.out}")
    anygo = any(r["go"] for r in results.values())
    print(f"VERDICT: {'GO (some h)' if anygo else 'NoGo (all h)'}", flush=True)


if __name__ == "__main__":
    main()
