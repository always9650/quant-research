"""Joint test: combine all broadcast features, measure classifier accuracy
lift vs majority-class baseline. Stronger evidence than single-feature MI.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import cross_val_score
from sklearn.feature_selection import mutual_info_classif

from modules.params import Hyperparameters
from modules.processors.realtime_dataprocessor_v3 import RealTimeDataProcessorV3

REPO_ROOT = Path(__file__).resolve().parents[2]
RAW_NPY = REPO_ROOT / "Datas" / "BTCUSDT_1min_raw.npy"
SIGNALS_DIR = REPO_ROOT / "autoresearch" / "btcusdt_1min_mcts_oracle" / "oracle_signals"
OUT_DIR = REPO_ROOT / "autoresearch" / "btcusdt_1min_mcts_oracle" / "reports"

BROADCAST_SPECS = [
    ("1D", "Open_Position_vH100"),
    ("1D", "BB_Width_HLC3_20"),
    ("1D", "Skew_State_20"),
    ("1D", "MS_Range_1440"),
    ("12h", "MS_Range_240"),
    ("12h", "BB_Width_50"),
    ("6h", "Hurst_100"),
    ("6h", "Skew_HLC3_State_100"),
]

V2_BASELINE = ["RSI_100", "Regime_Quadrant_100", "Regime_Trend_100", "BB_Position_100"]


def load_raw() -> pd.DataFrame:
    arr = np.load(RAW_NPY, allow_pickle=True)
    return pd.DataFrame({
        "ts": pd.to_datetime(arr[:, 0]),
        "Open": arr[:, 1].astype(np.float64),
        "High": arr[:, 2].astype(np.float64),
        "Low":  arr[:, 3].astype(np.float64),
        "Close": arr[:, 4].astype(np.float64),
    }).set_index("ts")


def compute_at_tf(df_1min, tf_pandas):
    rs = df_1min.resample(tf_pandas).agg({
        "Open": "first", "High": "max", "Low": "min", "Close": "last"
    }).dropna()
    hp = Hyperparameters()
    hp.data.processor_version = "v3"
    hp.data.enable_data_volume = False
    hp.data.enable_data_augmentation = False
    hp.data.enable_hour_minute_features = False
    proc = RealTimeDataProcessorV3(hp=hp)
    out = proc.process(rs.reset_index().rename(columns={"ts": "Date"}))
    out["Date"] = pd.to_datetime(out["Date"])
    return out.set_index("Date")


def broadcast(series, ts_target):
    return series.shift(1).reindex(ts_target, method="ffill")


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df_1min = load_raw()
    oracle = pd.read_parquet(SIGNALS_DIR / "BTCUSDT_1min_D60_valid.parquet")
    mask_valid = oracle["best_target_flat"] >= 0
    oracle_v = oracle.loc[mask_valid].copy()
    oracle_ts = pd.to_datetime(oracle_v["ts"])
    y = oracle_v["best_target_flat"].to_numpy().astype(int)
    print(f"oracle valid: {len(y):,}; class dist {np.bincount(y) / len(y)}")

    # build broadcast features
    cache = {}
    bx_list, bx_names = [], []
    for tf, fname in BROADCAST_SPECS:
        if tf not in cache:
            print(f"computing V3 at {tf} ...")
            cache[tf] = compute_at_tf(df_1min, tf)
        if fname not in cache[tf].columns:
            continue
        bcast = broadcast(cache[tf][fname], df_1min.index).reindex(oracle_ts).to_numpy()
        bx_list.append(bcast.astype(np.float64))
        bx_names.append(f"{fname}_{tf}")

    # build V2 baseline features (computed at 1MIN)
    v2_cols = (REPO_ROOT / "Datas" / "BTCUSDT_1min_v2.txt").read_text().strip().splitlines()
    v2_arr = np.load(REPO_ROOT / "Datas" / "BTCUSDT_1min_v2.npy", allow_pickle=True)
    bar_idx = oracle_v["bar_idx"].to_numpy()
    v2_list, v2_names = [], []
    for fname in V2_BASELINE:
        if fname not in v2_cols:
            continue
        ci = v2_cols.index(fname)
        v2_list.append(v2_arr[bar_idx, ci].astype(np.float64))
        v2_names.append(fname)

    X_bc = np.stack(bx_list, axis=1)
    X_v2 = np.stack(v2_list, axis=1)
    X_both = np.concatenate([X_v2, X_bc], axis=1)

    # mask any-NaN rows
    def filter_nan(X, y):
        ok = np.isfinite(X).all(axis=1)
        return X[ok], y[ok]

    Xbc, ybc = filter_nan(X_bc, y)
    Xv2, yv2 = filter_nan(X_v2, y)
    Xboth, yboth = filter_nan(X_both, y)
    print(f"\nrows after NaN filter — broadcast-only: {len(ybc):,}; V2-only: {len(yv2):,}; both: {len(yboth):,}")

    # subsample for tractable training
    rng = np.random.default_rng(0)
    def subsample(X, y, n):
        if len(y) <= n: return X, y
        sel = rng.choice(len(y), n, replace=False)
        return X[sel], y[sel]

    N = 100_000
    Xv2s, yv2s = subsample(Xv2, yv2, N)
    Xbcs, ybcs = subsample(Xbc, ybc, N)
    Xboths, yboths = subsample(Xboth, yboth, N)

    print(f"\nbenchmarks via 3-fold cross_val on {N:,} subsample, GBM 50 estimators max_depth 4")
    print("(majority class baseline accuracy = max(class_freq))")
    print(f"  majority baseline (oracle): {(np.bincount(y) / len(y)).max():.4f}")

    clf_kw = dict(n_estimators=50, max_depth=4, random_state=0)
    s_v2 = cross_val_score(GradientBoostingClassifier(**clf_kw), Xv2s, yv2s, cv=3, scoring="accuracy")
    s_bc = cross_val_score(GradientBoostingClassifier(**clf_kw), Xbcs, ybcs, cv=3, scoring="accuracy")
    s_both = cross_val_score(GradientBoostingClassifier(**clf_kw), Xboths, yboths, cv=3, scoring="accuracy")
    print(f"  V2 baseline ({len(v2_names)} feats):       acc = {s_v2.mean():.4f} ± {s_v2.std():.4f}")
    print(f"  broadcast-only ({len(bx_names)} feats):    acc = {s_bc.mean():.4f} ± {s_bc.std():.4f}")
    print(f"  V2 + broadcast ({len(v2_names) + len(bx_names)} feats):   acc = {s_both.mean():.4f} ± {s_both.std():.4f}")

    # joint MI approximation via MI of GBM-predicted probabilities
    # alternative: just report individual + sum as upper bound
    print("\nindividual MI for each broadcast (subsample 50k):")
    sub = rng.choice(len(yboth), min(50_000, len(yboth)), replace=False)
    Xj, yj = Xboth[sub], yboth[sub]
    all_names = v2_names + bx_names
    mi_all = mutual_info_classif(Xj, yj, random_state=0)
    for n, m in sorted(zip(all_names, mi_all), key=lambda kv: -kv[1]):
        print(f"  {n:35s}  MI = {m:.4f}")
    print(f"  SUM (upper bound for joint MI) = {mi_all.sum():.4f}")

    out = pd.DataFrame({
        "method": ["majority", "V2_only", "broadcast_only", "V2+broadcast"],
        "acc_mean": [(np.bincount(y) / len(y)).max(), s_v2.mean(), s_bc.mean(), s_both.mean()],
        "acc_std":  [0, s_v2.std(), s_bc.std(), s_both.std()],
        "n_features": [0, len(v2_names), len(bx_names), len(v2_names) + len(bx_names)],
    })
    out.to_csv(OUT_DIR / "broadcast_joint_classifier.tsv", sep="\t", index=False, float_format="%.5f")
    print(f"\nwrote {OUT_DIR / 'broadcast_joint_classifier.tsv'}")

    lift_bc = s_bc.mean() - (np.bincount(y) / len(y)).max()
    lift_v2 = s_v2.mean() - (np.bincount(y) / len(y)).max()
    lift_both = s_both.mean() - (np.bincount(y) / len(y)).max()
    print(f"\nlift over majority baseline:")
    print(f"  V2-only          : {lift_v2 * 100:+.2f} pp")
    print(f"  broadcast-only   : {lift_bc * 100:+.2f} pp")
    print(f"  V2 + broadcast   : {lift_both * 100:+.2f} pp")


if __name__ == "__main__":
    main()
