"""Combined Phase 2'(b) + 2'(c) joint verification.

Compares V3 baseline vs V3+MTF vs V3+MTF+Funding rate using both:
  - per-feature MI vs Phase 1 oracle best_target_flat
  - joint classifier 3-fold CV accuracy

This is the FINAL gate combining all three signal layers:
  1. V3 1MIN OHLC features (4 top: RSI_HLC3_100, RSI_100, Regime_Quadrant_100, BB_Position_100)
  2. V3_MTF broadcast features (9 cols starting with MTF_)
  3. Funding rate features (5 cols: rate, pct_rank, z, cumsum, time_to_next)
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.feature_selection import mutual_info_classif
from sklearn.model_selection import cross_val_score

REPO_ROOT = Path(__file__).resolve().parents[2]
SIGNALS_DIR = REPO_ROOT / "autoresearch" / "btcusdt_1min_mcts_oracle" / "oracle_signals"
OUT_DIR = REPO_ROOT / "autoresearch" / "btcusdt_1min_mcts_oracle" / "reports"
V3MTF_NPY = REPO_ROOT / "Datas" / "BTCUSDT_1min_v3_mtf.npy"
V3MTF_TXT = REPO_ROOT / "Datas" / "BTCUSDT_1min_v3_mtf.txt"
FUNDING_PARQ = REPO_ROOT / "Datas" / "external" / "BTCUSDT_funding_rate.parquet"
RAW_NPY = REPO_ROOT / "Datas" / "BTCUSDT_1min_raw.npy"

V3_TOP = ["RSI_HLC3_100", "RSI_100", "Regime_Quadrant_100", "BB_Position_100"]


def load_v3mtf():
    cols = V3MTF_TXT.read_text().strip().splitlines()
    arr = np.load(V3MTF_NPY, allow_pickle=True)
    return cols, arr


def build_funding_features(fr: pd.DataFrame, ts_1min: pd.DatetimeIndex) -> pd.DataFrame:
    fr = fr.copy().sort_values("funding_time")
    fr.index = pd.DatetimeIndex(fr["funding_time"])
    feats = pd.DataFrame(index=fr.index)
    feats["funding_rate"] = fr["funding_rate"]
    feats["funding_rate_z_30d"] = (
        fr["funding_rate"] - fr["funding_rate"].rolling(90, min_periods=30).mean()
    ) / (fr["funding_rate"].rolling(90, min_periods=30).std() + 1e-12)
    feats["funding_rate_cumsum_24h"] = fr["funding_rate"].rolling(3, min_periods=1).sum()
    feats.index = feats.index.tz_localize(None)
    shifted = feats.shift(1).reindex(ts_1min, method="ffill")

    hours = ts_1min.hour.to_numpy()
    minutes = ts_1min.minute.to_numpy()
    cur_min = hours * 60 + minutes
    settle = np.array([0, 480, 960, 1440], dtype=np.int64)
    next_idx = np.searchsorted(settle, cur_min, side="right")
    shifted["time_to_next_funding_min"] = settle[next_idx] - cur_min
    return shifted


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    oracle = pd.read_parquet(SIGNALS_DIR / "BTCUSDT_1min_D60_valid.parquet")
    mask_v = oracle["best_target_flat"] >= 0
    oracle_v = oracle.loc[mask_v]
    bar_idx = oracle_v["bar_idx"].to_numpy()
    oracle_ts = pd.DatetimeIndex(pd.to_datetime(oracle_v["ts"]))
    y = oracle_v["best_target_flat"].to_numpy().astype(int)
    print(f"oracle valid bars: {len(y):,}; class dist {np.bincount(y) / len(y)}")
    majority = (np.bincount(y) / len(y)).max()

    print("loading v3_mtf cache ...")
    mtf_cols, mtf_arr = load_v3mtf()
    mtf_only = [c for c in mtf_cols if c.startswith("MTF_")]
    v3_avail = [c for c in V3_TOP if c in mtf_cols]
    print(f"  v3_mtf shape: {mtf_arr.shape}; MTF cols: {len(mtf_only)}; V3 top avail: {len(v3_avail)}")

    print("loading funding rate parquet ...")
    fr_df = pd.read_parquet(FUNDING_PARQ)
    raw_arr = np.load(RAW_NPY, allow_pickle=True)
    ts_1min = pd.DatetimeIndex(pd.to_datetime(raw_arr[:, 0]))
    funding_aligned = build_funding_features(fr_df, ts_1min)
    print(f"  funding broadcast shape: {funding_aligned.shape}")

    # Slice features at oracle bar_idx
    def at_bars(cols_to_pick, arr, all_cols):
        cis = [all_cols.index(c) for c in cols_to_pick]
        return arr[np.ix_(bar_idx, cis)].astype(np.float64)

    X_v3 = at_bars(v3_avail, mtf_arr, mtf_cols)
    X_mtf = at_bars(mtf_only, mtf_arr, mtf_cols)
    funding_cols = list(funding_aligned.columns)
    X_funding = funding_aligned.iloc[bar_idx].to_numpy().astype(np.float64)

    print("\n--- per-feature MI ---")
    rng = np.random.default_rng(0)
    rows = []
    for label, X, names in [("V3", X_v3, v3_avail),
                             ("MTF", X_mtf, mtf_only),
                             ("Funding", X_funding, funding_cols)]:
        for i, name in enumerate(names):
            x = X[:, i]
            mask = np.isfinite(x)
            if mask.sum() < 1000:
                rows.append({"group": label, "feature": name, "n": int(mask.sum()), "mi": np.nan})
                continue
            xu = x[mask].reshape(-1, 1)
            yu = y[mask]
            n_sub = min(50_000, len(xu))
            sel = rng.choice(len(xu), n_sub, replace=False)
            mi = float(mutual_info_classif(xu[sel], yu[sel], random_state=0)[0])
            rows.append({"group": label, "feature": name, "n": int(mask.sum()), "mi": mi})
    df_mi = pd.DataFrame(rows).sort_values("mi", ascending=False)
    print(df_mi.to_string(index=False))

    df_mi.to_csv(OUT_DIR / "joint_v3_mtf_funding_mi.tsv", sep="\t", index=False, float_format="%.5f")

    print("\n--- joint classifier 3-fold CV accuracy ---")
    print(f"majority baseline: {majority:.4f}")

    def joint(X, label, n_feats):
        ok = np.isfinite(X).all(axis=1)
        Xv, yv = X[ok], y[ok]
        if len(yv) < 5000:
            return None
        rng2 = np.random.default_rng(0)
        n = min(80_000, len(yv))
        sel = rng2.choice(len(yv), n, replace=False)
        clf = GradientBoostingClassifier(n_estimators=50, max_depth=4, random_state=0)
        scores = cross_val_score(clf, Xv[sel], yv[sel], cv=3, scoring="accuracy")
        print(f"  {label:25s} ({n_feats:>2d} feats):  acc = {scores.mean():.4f} ± {scores.std():.4f}  "
              f"lift = {100*(scores.mean() - majority):+.2f} pp")
        return scores

    results = {
        "V3_only":              joint(X_v3, "V3 only", X_v3.shape[1]),
        "MTF_only":             joint(X_mtf, "MTF only", X_mtf.shape[1]),
        "Funding_only":         joint(X_funding, "Funding only", X_funding.shape[1]),
        "V3_MTF":               joint(np.concatenate([X_v3, X_mtf], axis=1), "V3 + MTF", X_v3.shape[1] + X_mtf.shape[1]),
        "V3_Funding":           joint(np.concatenate([X_v3, X_funding], axis=1), "V3 + Funding", X_v3.shape[1] + X_funding.shape[1]),
        "MTF_Funding":          joint(np.concatenate([X_mtf, X_funding], axis=1), "MTF + Funding", X_mtf.shape[1] + X_funding.shape[1]),
        "V3_MTF_Funding":       joint(np.concatenate([X_v3, X_mtf, X_funding], axis=1), "V3 + MTF + Funding", X_v3.shape[1] + X_mtf.shape[1] + X_funding.shape[1]),
    }

    rows_out = []
    for k, s in results.items():
        if s is None:
            continue
        rows_out.append({"combo": k, "acc_mean": float(s.mean()), "acc_std": float(s.std()),
                         "lift_pp": 100 * (float(s.mean()) - majority)})
    pd.DataFrame(rows_out).to_csv(OUT_DIR / "joint_v3_mtf_funding_classifier.tsv", sep="\t", index=False, float_format="%.5f")

    # Verdict
    best_single_mtf = df_mi[df_mi["group"] == "MTF"]["mi"].max(skipna=True)
    best_single_funding = df_mi[df_mi["group"] == "Funding"]["mi"].max(skipna=True)
    all_lift = results.get("V3_MTF_Funding")
    if all_lift is not None:
        full_lift_pp = 100 * (all_lift.mean() - majority)
        print(f"\n--- Verdict ---")
        print(f"best single MI: MTF={best_single_mtf:.4f}  Funding={best_single_funding:.4f}")
        print(f"V3+MTF+Funding joint lift: +{full_lift_pp:.2f} pp")
        if full_lift_pp >= 2.0 or max(best_single_mtf, best_single_funding) >= 0.05:
            print("VERDICT: STRICT GO — sufficient lift to wire Phase 2 aux head")
        elif full_lift_pp >= 1.0:
            print("VERDICT: CONDITIONAL GO — proceed with aux head + parallel (2c) extension")
        else:
            print("VERDICT: borderline — consider Binance Vision OI/LS history extension")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
