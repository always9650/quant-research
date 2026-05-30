"""Phase 1 analyzer: §3 features-MI / §4 RSI hit / §5 regime / §6 cost / §7 decision-class.

Default focus: D=60 on valid split (cross-section). §6 uses last 100k of train.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_classif, mutual_info_regression

from tools.mcts_oracle.dp_solver import solve_dp

REPO_ROOT = Path(__file__).resolve().parents[2]
SIGNALS_DIR = REPO_ROOT / "autoresearch" / "btcusdt_1min_mcts_oracle" / "oracle_signals"
OUT_DIR = REPO_ROOT / "autoresearch" / "btcusdt_1min_mcts_oracle" / "reports"
V2_NPY = REPO_ROOT / "Datas" / "BTCUSDT_1min_v2.npy"
V2_COLS_TXT = REPO_ROOT / "Datas" / "BTCUSDT_1min_v2.txt"
RAW_NPY = REPO_ROOT / "Datas" / "BTCUSDT_1min_raw.npy"

STRONG_FEATURES = [
    "RSI_100", "RSI_50", "RSI_20",
    "Regime_Trend_100", "Regime_Trend_50", "Regime_Trend_20",
    "Regime_Quadrant_100", "Regime_Quadrant_50", "Regime_Quadrant_20",
    "MS_Return_1440", "MS_Return_240", "MS_Return_30",
    "BB_Position_100", "BB_Position_50",
]

POS_NAME = {0: "SHORT", 1: "FLAT", 2: "LONG"}


def load_v2_with_cols():
    cols = V2_COLS_TXT.read_text().strip().splitlines()
    arr = np.load(V2_NPY, allow_pickle=True)
    return cols, arr


def section_3_features_mi(parquet_path: Path) -> pd.DataFrame:
    df = pd.read_parquet(parquet_path)
    cols, v2 = load_v2_with_cols()
    valid_idx = df["bar_idx"].to_numpy()
    valid_mask = df["best_target_flat"] >= 0
    sub_bar_idx = valid_idx[valid_mask.to_numpy()]
    feat_rows = v2[sub_bar_idx]
    targets_flat = df.loc[valid_mask, "best_target_flat"].to_numpy().astype(int)

    rows = []
    for fname in STRONG_FEATURES:
        if fname not in cols:
            continue
        ci = cols.index(fname)
        feat_vals = feat_rows[:, ci].astype(np.float64)
        finite = np.isfinite(feat_vals)
        x = feat_vals[finite].reshape(-1, 1)
        y_clf = targets_flat[finite]
        if len(x) < 1000:
            continue
        # subsample for speed
        n_sub = min(50_000, len(x))
        sel = np.random.default_rng(0).choice(len(x), n_sub, replace=False)
        mi_clf = float(mutual_info_classif(x[sel], y_clf[sel], random_state=0)[0])
        rows.append({"feature": fname, "n": len(x), "mi_with_best_target_flat": mi_clf})
    out = pd.DataFrame(rows).sort_values("mi_with_best_target_flat", ascending=False)
    return out


def compute_rsi(close: np.ndarray, window: int = 20) -> np.ndarray:
    delta = np.diff(close, prepend=close[0])
    gain = np.where(delta > 0, delta, 0.0)
    loss = np.where(delta < 0, -delta, 0.0)
    avg_gain = pd.Series(gain).ewm(alpha=1 / window, adjust=False).mean().to_numpy()
    avg_loss = pd.Series(loss).ewm(alpha=1 / window, adjust=False).mean().to_numpy()
    rs = avg_gain / (avg_loss + 1e-10)
    rsi = 100 - 100 / (1 + rs)
    return rsi / 100.0  # normalize to [0,1]


def section_4_rsi_hit(parquet_path: Path) -> dict:
    df = pd.read_parquet(parquet_path)
    close = df["close"].to_numpy()
    rsi = compute_rsi(close, 20)
    bt = df["best_target_flat"].to_numpy()
    valid = bt >= 0

    # RSI rule: <0.3 → LONG(2), >0.7 → SHORT(0), else → FLAT(1)
    rsi_decision = np.full(len(bt), 1, dtype=int)
    rsi_decision[rsi < 0.3] = 2
    rsi_decision[rsi > 0.7] = 0

    agree = (rsi_decision[valid] == bt[valid])
    # subset where RSI is non-FLAT
    rsi_active = (rsi_decision[valid] != 1)
    return {
        "n_total": int(valid.sum()),
        "n_rsi_active": int(rsi_active.sum()),
        "agreement_overall": float(agree.mean()),
        "agreement_when_rsi_active": float(agree[rsi_active].mean()) if rsi_active.any() else np.nan,
        "rsi_buy_n": int((rsi_decision[valid] == 2).sum()),
        "rsi_sell_n": int((rsi_decision[valid] == 0).sum()),
        "oracle_buy_n": int((bt[valid] == 2).sum()),
        "oracle_sell_n": int((bt[valid] == 0).sum()),
        "oracle_flat_n": int((bt[valid] == 1).sum()),
    }


def section_5_regime_breakdown(parquet_path: Path) -> pd.DataFrame:
    df = pd.read_parquet(parquet_path)
    cols, v2 = load_v2_with_cols()
    rq_idx = cols.index("Regime_Quadrant_100")
    bar_idx = df["bar_idx"].to_numpy()
    rq = v2[bar_idx, rq_idx].astype(np.float64)
    bt = df["best_target_flat"].to_numpy()
    valid = (bt >= 0) & np.isfinite(rq)

    rows = []
    for q in sorted(np.unique(rq[valid])):
        mask = valid & (rq == q)
        if mask.sum() < 100:
            continue
        decisions = bt[mask]
        rows.append({
            "regime_quadrant": int(q),
            "n": int(mask.sum()),
            "pct_short": float((decisions == 0).mean()),
            "pct_flat":  float((decisions == 1).mean()),
            "pct_long":  float((decisions == 2).mean()),
        })
    return pd.DataFrame(rows)


def section_6_cost_sensitivity() -> pd.DataFrame:
    raw = np.load(RAW_NPY, allow_pickle=True)
    train_full_end = int(np.searchsorted(raw[:, 0], pd.Timestamp("2022-01-01")))
    train_end = int(train_full_end * 0.7)
    close = raw[train_end - 100_000:train_end, 4].astype(np.float64)

    rows = []
    for cost in [0.0, 0.0007, 0.0014]:
        out = solve_dp(close, lookahead_D=60, cost_per_side=cost)
        bt = out["best_target"][:, 1]  # current=FLAT
        valid = bt >= 0
        # quick equity sim
        r = np.diff(close) / close[:-1]
        r = np.append(r, 0.0)
        EXP = 50.0 * 0.85
        legs_tbl = np.array([[0, 1, 2], [1, 0, 1], [2, 1, 0]], dtype=int)
        pos = 1
        log_eq = 0.0
        for t in np.flatnonzero(valid):
            tg = int(bt[t])
            if tg < 0:
                tg = pos
            sr = (tg - 1) * EXP * r[t] - legs_tbl[pos, tg] * cost * EXP
            if sr <= -1.0:
                log_eq = -np.inf
                break
            log_eq += np.log1p(sr)
            pos = tg
        rows.append({"cost_per_side": cost, "n_valid": int(valid.sum()),
                     "final_log10_equity": float(log_eq / np.log(10)) if np.isfinite(log_eq) else float("-inf"),
                     "long_pct": float((bt[valid] == 2).mean()),
                     "short_pct": float((bt[valid] == 0).mean()),
                     "flat_pct": float((bt[valid] == 1).mean())})
    return pd.DataFrame(rows)


def section_7_decision_class(parquet_path: Path) -> pd.DataFrame:
    df = pd.read_parquet(parquet_path)
    cols, v2 = load_v2_with_cols()
    bar_idx = df["bar_idx"].to_numpy()

    rows = []
    for curr_pos, name in POS_NAME.items():
        bt_col = f"best_target_{name.lower()}"
        bt = df[bt_col].to_numpy()
        valid = bt >= 0
        n = int(valid.sum())
        if n < 1000:
            rows.append({"class": name, "n": n, "pct_short": np.nan,
                         "pct_flat": np.nan, "pct_long": np.nan,
                         "mean_mi_features": np.nan})
            continue
        # decision dist
        d = bt[valid]
        dist = {f"pct_{POS_NAME[i].lower()}": float((d == i).mean()) for i in range(3)}

        # avg MI over top 5 strong features (subsample)
        sub_bar = bar_idx[valid]
        feat = v2[sub_bar]
        mi_vals = []
        n_sub = min(30_000, n)
        sel = np.random.default_rng(0).choice(n, n_sub, replace=False)
        for fname in STRONG_FEATURES[:5]:
            if fname not in cols:
                continue
            ci = cols.index(fname)
            x = feat[sel, ci].astype(np.float64)
            mask = np.isfinite(x)
            if mask.sum() < 1000:
                continue
            mi = mutual_info_classif(x[mask].reshape(-1, 1), d[sel][mask], random_state=0)[0]
            mi_vals.append(float(mi))
        rows.append({"class": name, "n": n, **dist,
                     "mean_mi_features": float(np.mean(mi_vals)) if mi_vals else np.nan})
    return pd.DataFrame(rows)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    valid_d60 = SIGNALS_DIR / "BTCUSDT_1min_D60_valid.parquet"

    print("§3 features-MI (D=60, valid)")
    df3 = section_3_features_mi(valid_d60)
    df3.to_csv(OUT_DIR / "features_mi_D60_valid.tsv", sep="\t", index=False)
    print(df3.to_string(index=False))

    print("\n§4 RSI hit-rate (D=60, valid)")
    r4 = section_4_rsi_hit(valid_d60)
    pd.DataFrame([r4]).to_csv(OUT_DIR / "rsi_vs_oracle_D60_valid.tsv", sep="\t", index=False)
    for k, v in r4.items():
        print(f"  {k}: {v}")

    print("\n§5 regime breakdown (D=60, valid)")
    df5 = section_5_regime_breakdown(valid_d60)
    df5.to_csv(OUT_DIR / "regime_breakdown_D60_valid.tsv", sep="\t", index=False)
    print(df5.to_string(index=False))

    print("\n§6 cost sensitivity (D=60, last 100k of train)")
    df6 = section_6_cost_sensitivity()
    df6.to_csv(OUT_DIR / "cost_sensitivity.tsv", sep="\t", index=False)
    print(df6.to_string(index=False))

    print("\n§7 decision-class breakdown (D=60, valid)")
    df7 = section_7_decision_class(valid_d60)
    df7.to_csv(OUT_DIR / "decision_class_breakdown.tsv", sep="\t", index=False)
    print(df7.to_string(index=False))


if __name__ == "__main__":
    main()
