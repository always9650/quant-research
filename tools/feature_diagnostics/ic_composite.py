"""IC composite — push a COMBINED OHLCV signal above the best single-factor IC.

Research question (B-class follow-up): individual v2 features already cross
|IC|>0.03 at h=30 Test (best ~0.058, RSI_100). Can we build a *combined* signal
whose OUT-OF-SAMPLE (Test) rank-IC materially beats the best single factor?

Two methods, both fit on Train and measured on Test (no look-ahead):

  METHOD 1 — hand-crafted composite factors
    Curated nonlinear transforms + sign-aligned equal-weight blends of the
    strongest base factors. Signs taken from TRAIN IC only (leakage-safe).

  METHOD 2 — ML nonlinear combiner (XGBoost + Ridge baseline)
    Fit a gradient-boosted regressor on Train features -> forward return,
    predict on Test, measure Spearman IC of the prediction. Ridge on
    rank-standardized features as a linear comparator. Reports Train->Test
    overfit gap and feature importance, plus a parsimonious top-k refit.

CLI:
  uv run python tools/feature_diagnostics/ic_composite.py \\
    --config configs/btcusdt_1min.yaml --data.processor_version v2

Writes a markdown report + a CSV of every candidate's IC to
autoresearch/feature_diag/{config}/bclass/ (override with AUTORESEARCH_OUTDIR).
"""
from __future__ import annotations

import os
import sys
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from modules.arg_parser import parse_args  # noqa: E402
from modules.params import Hyperparameters  # noqa: E402

from tools.feature_diagnostics._lib import (  # noqa: E402
    compute_log_returns,
    feature_columns_of,
    load_and_process_symbol,
    spearman_ic,
)
from tools.feature_diagnostics.ic_analyzer import _config_name_from_argv  # noqa: E402

PRIMARY_H = 30
REPORT_HORIZONS = [30, 60, 240]


# ----------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------
def _zscore(s: pd.Series) -> pd.Series:
    std = s.std()
    if not np.isfinite(std) or std == 0:
        return s * 0.0
    return (s - s.mean()) / std


def _clean_xy(x: pd.Series, y: pd.Series) -> Tuple[np.ndarray, np.ndarray]:
    s = pd.concat([x, y], axis=1).replace([np.inf, -np.inf], np.nan).dropna()
    return s.iloc[:, 0].to_numpy(), s.iloc[:, 1].to_numpy()


def target_for(df: pd.DataFrame, h: int) -> pd.Series:
    return compute_log_returns(df["Close"], h)


# ----------------------------------------------------------------------------
# METHOD 1 — hand-crafted composites
# ----------------------------------------------------------------------------
def build_composites(
    train: pd.DataFrame, test: pd.DataFrame, h: int
) -> Dict[str, Tuple[pd.Series, pd.Series]]:
    """Return {name: (train_signal, test_signal)} for hand-crafted composites.

    Signs/weights are derived from TRAIN only. Each signal is a single column we
    can rank-IC against the forward return.
    """
    feats = feature_columns_of(train)
    y_tr = target_for(train, h)

    # per-feature train IC (for sign alignment + ranking)
    tr_ic = {}
    for c in feats:
        tr_ic[c] = spearman_ic(train[c], y_tr)

    out: Dict[str, Tuple[pd.Series, pd.Series]] = {}

    def add(name: str, tr_sig: pd.Series, te_sig: pd.Series):
        out[name] = (tr_sig, te_sig)

    def present(cols: List[str]) -> List[str]:
        return [c for c in cols if c in train.columns and c in test.columns]

    # --- 1a. Sign-aligned equal-weight blends of top-K base factors ----------
    ranked = sorted(feats, key=lambda c: abs(tr_ic[c]), reverse=True)
    for k in (3, 5, 8, 12, 20):
        cols = ranked[:k]
        signs = {c: (1.0 if tr_ic[c] >= 0 else -1.0) for c in cols}
        tr_blend = sum(signs[c] * _zscore(train[c]) for c in cols) / len(cols)
        te_blend = sum(signs[c] * _zscore(test[c]) for c in cols) / len(cols)
        add(f"blend_aligned_top{k}", tr_blend, te_blend)

    # --- 1b. Family-specific composites --------------------------------------
    rsi = present(["RSI_20", "RSI_50", "RSI_100"])
    if rsi:
        s = {c: (1.0 if tr_ic[c] >= 0 else -1.0) for c in rsi}
        add(
            "rsi_ensemble",
            sum(s[c] * _zscore(train[c]) for c in rsi) / len(rsi),
            sum(s[c] * _zscore(test[c]) for c in rsi) / len(rsi),
        )

    msr = present(["MS_Return_5", "MS_Return_30", "MS_Return_240", "MS_Return_1440"])
    if msr:
        s = {c: (1.0 if tr_ic[c] >= 0 else -1.0) for c in msr}
        add(
            "msreturn_ensemble",
            sum(s[c] * _zscore(train[c]) for c in msr) / len(msr),
            sum(s[c] * _zscore(test[c]) for c in msr) / len(msr),
        )

    reg = present(["Regime_Trend_20", "Regime_Trend_50", "Regime_Trend_100"])
    if reg:
        s = {c: (1.0 if tr_ic[c] >= 0 else -1.0) for c in reg}
        add(
            "regime_trend_ensemble",
            sum(s[c] * _zscore(train[c]) for c in reg) / len(reg),
            sum(s[c] * _zscore(test[c]) for c in reg) / len(reg),
        )

    rev = present(["Return_5", "Return_10", "Return_20"])
    if rev:
        s = {c: (1.0 if tr_ic[c] >= 0 else -1.0) for c in rev}
        add(
            "meanrev_ensemble",
            sum(s[c] * _zscore(train[c]) for c in rev) / len(rev),
            sum(s[c] * _zscore(test[c]) for c in rev) / len(rev),
        )

    # --- 1c. Cross-family interactions (the two strongest families) ----------
    if "RSI_100" in train.columns and "Regime_Trend_100" in train.columns:
        # both negative IC -> product is positive*... use sign-aligned z then multiply
        a_tr = -_zscore(train["RSI_100"]) if tr_ic["RSI_100"] < 0 else _zscore(train["RSI_100"])
        b_tr = (
            -_zscore(train["Regime_Trend_100"])
            if tr_ic["Regime_Trend_100"] < 0
            else _zscore(train["Regime_Trend_100"])
        )
        a_te = -_zscore(test["RSI_100"]) if tr_ic["RSI_100"] < 0 else _zscore(test["RSI_100"])
        b_te = (
            -_zscore(test["Regime_Trend_100"])
            if tr_ic["Regime_Trend_100"] < 0
            else _zscore(test["Regime_Trend_100"])
        )
        add("rsi100_x_regimetrend100", a_tr * b_tr, a_te * b_te)
        add("rsi100_plus_regimetrend100", a_tr + b_tr, a_te + b_te)

    # --- 1d. Nonlinear transforms of the single best factor ------------------
    best = ranked[0]
    sgn = 1.0 if tr_ic[best] >= 0 else -1.0
    bt_tr, bt_te = sgn * train[best], sgn * test[best]
    add(f"best[{best}]_signed", bt_tr, bt_te)
    add(f"best[{best}]_tanh", np.tanh(bt_tr / 2.0), np.tanh(bt_te / 2.0))
    add(
        f"best[{best}]_sqrt",
        np.sign(bt_tr) * np.sqrt(np.abs(bt_tr)),
        np.sign(bt_te) * np.sqrt(np.abs(bt_te)),
    )

    return out


# ----------------------------------------------------------------------------
# METHOD 2 — ML combiners
# ----------------------------------------------------------------------------
def run_ml_combiners(
    train: pd.DataFrame, test: pd.DataFrame, valid: pd.DataFrame, h: int
) -> Tuple[List[dict], pd.DataFrame]:
    """Fit XGBoost + Ridge on Train, measure prediction IC on Test.

    Returns (rows, importance_df).
    """
    from sklearn.linear_model import Ridge

    # XGBoost on macOS needs libomp; fall back to sklearn HistGradientBoosting
    # (same gradient-boosting family) if the native lib can't load.
    gbm_backend = "xgboost"
    try:
        import xgboost as xgb  # noqa: F401

        def make_gbm(n_estimators, max_depth, colsample):
            return xgb.XGBRegressor(
                n_estimators=n_estimators, max_depth=max_depth, learning_rate=0.03,
                subsample=0.7, colsample_bytree=colsample, reg_lambda=5.0,
                min_child_weight=50, tree_method="hist", n_jobs=-1, random_state=0,
            )

        def importances(model, cols):
            return list(model.feature_importances_)
    except Exception as e:  # noqa: BLE001
        gbm_backend = "hist_gbm(sklearn)"
        print(f"[ic_composite] xgboost unavailable ({type(e).__name__}); "
              f"falling back to sklearn HistGradientBoostingRegressor")
        from sklearn.ensemble import HistGradientBoostingRegressor
        from sklearn.inspection import permutation_importance  # noqa: F401

        def make_gbm(n_estimators, max_depth, colsample):  # colsample unused
            return HistGradientBoostingRegressor(
                max_iter=n_estimators, max_depth=max_depth, learning_rate=0.03,
                l2_regularization=5.0, min_samples_leaf=200,
                max_features=colsample, random_state=0,
            )

        def importances(model, cols):
            # gain-based not exposed; use a cheap split-count proxy via
            # absolute correlation of each feature with the model residual fit.
            return None

    feats = feature_columns_of(train)

    def matrix(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
        y = target_for(df, h)
        X = df[feats].replace([np.inf, -np.inf], np.nan)
        m = pd.concat([X, y.rename("__y__")], axis=1).dropna()
        return m[feats], m["__y__"]

    Xtr, ytr = matrix(train)
    Xte, yte = matrix(test)
    Xva, yva = matrix(valid)

    rows: List[dict] = []

    # --- GBM (full feature set) ----------------------------------------------
    model = make_gbm(400, 4, 0.7)
    model.fit(Xtr, ytr)
    ic_tr = spearman_ic(pd.Series(model.predict(Xtr)), ytr.reset_index(drop=True))
    ic_va = spearman_ic(pd.Series(model.predict(Xva)), yva.reset_index(drop=True))
    ic_te = spearman_ic(pd.Series(model.predict(Xte)), yte.reset_index(drop=True))
    rows.append(
        {"model": f"{gbm_backend}_full", "n_feat": len(feats), "ic_train": ic_tr,
         "ic_valid": ic_va, "ic_test": ic_te}
    )

    imp_vals = importances(model, feats)
    if imp_vals is not None:
        imp = pd.DataFrame({"feature": feats, "importance": imp_vals})
    else:
        # fallback: rank by |Train IC| (leakage-safe, Train only)
        imp = pd.DataFrame({
            "feature": feats,
            "importance": [abs(spearman_ic(train[c], target_for(train, h))) for c in feats],
        })
    imp = imp.sort_values("importance", ascending=False).reset_index(drop=True)

    # --- GBM parsimonious (top-k by importance) ------------------------------
    for k in (5, 10, 15):
        top = imp["feature"].head(k).tolist()
        m2 = make_gbm(400, 3, 0.8)
        m2.fit(Xtr[top], ytr)
        rows.append({
            "model": f"{gbm_backend}_top{k}", "n_feat": k,
            "ic_train": spearman_ic(pd.Series(m2.predict(Xtr[top])), ytr.reset_index(drop=True)),
            "ic_valid": spearman_ic(pd.Series(m2.predict(Xva[top])), yva.reset_index(drop=True)),
            "ic_test": spearman_ic(pd.Series(m2.predict(Xte[top])), yte.reset_index(drop=True)),
        })

    # --- Ridge on rank-standardized features (linear combiner baseline) ------
    def rank_std(df: pd.DataFrame) -> pd.DataFrame:
        r = df.rank() / (len(df) + 1.0)
        return (r - 0.5) / r.std().replace(0, np.nan)

    Rtr, Rte, Rva = rank_std(Xtr), rank_std(Xte), rank_std(Xva)
    Rtr, Rte, Rva = Rtr.fillna(0.0), Rte.fillna(0.0), Rva.fillna(0.0)
    ridge = Ridge(alpha=100.0)
    ridge.fit(Rtr, ytr)
    rows.append({
        "model": "ridge_rank_full", "n_feat": len(feats),
        "ic_train": spearman_ic(pd.Series(ridge.predict(Rtr)), ytr.reset_index(drop=True)),
        "ic_valid": spearman_ic(pd.Series(ridge.predict(Rva)), yva.reset_index(drop=True)),
        "ic_test": spearman_ic(pd.Series(ridge.predict(Rte)), yte.reset_index(drop=True)),
    })

    return rows, imp


# ----------------------------------------------------------------------------
# main
# ----------------------------------------------------------------------------
def main() -> None:
    hp = Hyperparameters.from_args(parse_args())
    config_name = _config_name_from_argv(hp)
    pv = getattr(hp.data, "processor_version", "v1")

    outdir = os.environ.get("AUTORESEARCH_OUTDIR") or os.path.join(
        PROJECT_ROOT, "autoresearch", "feature_diag", config_name, "bclass"
    )
    os.makedirs(outdir, exist_ok=True)

    if not hp.symbols:
        raise SystemExit("hp.symbols is empty")
    symbol = hp.symbols[0]
    print(f"[ic_composite] processor={pv} symbol={symbol} config={config_name}")

    splits = load_and_process_symbol(hp, symbol)
    if splits is None:
        raise SystemExit(f"No data for {symbol}")
    train, valid, test = splits.train, splits.validation, splits.test
    print(f"[ic_composite] rows train={len(train)} valid={len(valid)} test={len(test)} "
          f"feats={len(feature_columns_of(train))}")

    all_rows: List[dict] = []
    md: List[str] = [f"# B-class composite IC — push combined OHLCV signal > best single\n"]
    md.append(f"> Config `{config_name}` | processor `{pv}` | symbol `{symbol}`\n")
    md.append(f"> rows: train={len(train)} valid={len(valid)} test={len(test)}\n\n")

    for h in REPORT_HORIZONS:
        print(f"[ic_composite] --- horizon {h} ---")
        # baseline: best single feature Test IC
        feats = feature_columns_of(train)
        yte_h = target_for(test, h)
        single = sorted(
            ((c, abs(spearman_ic(test[c], yte_h))) for c in feats),
            key=lambda t: t[1], reverse=True,
        )
        best_single_name, best_single_ic = single[0]

        # METHOD 1
        comps = build_composites(train, test, h)
        m1_rows = []
        for name, (tr_sig, te_sig) in comps.items():
            ic = spearman_ic(te_sig, yte_h)
            m1_rows.append({"horizon": h, "kind": "composite", "name": name,
                            "ic_test": ic})
        m1_rows.sort(key=lambda r: abs(r["ic_test"]), reverse=True)

        # METHOD 2
        m2_rows, imp = run_ml_combiners(train, test, valid, h)
        for r in m2_rows:
            r2 = {"horizon": h, "kind": "ml", "name": r["model"],
                  "ic_test": r["ic_test"], "ic_train": r.get("ic_train"),
                  "ic_valid": r.get("ic_valid"), "n_feat": r.get("n_feat")}
            all_rows.append(r2)
        for r in m1_rows:
            all_rows.append(r)

        # markdown section
        md.append(f"## Horizon h={h}\n\n")
        md.append(f"**Best single feature (Test):** `{best_single_name}` "
                  f"|IC|={best_single_ic:.4f}\n\n")
        md.append("### Method 2 — ML combiners (Train-fit, Test-measure)\n\n")
        md.append("| model | n_feat | Train IC | Valid IC | Test IC | vs best single |\n")
        md.append("|---|---:|---:|---:|---:|---:|\n")
        for r in m2_rows:
            delta = abs(r["ic_test"]) - best_single_ic
            md.append(f"| {r['model']} | {r['n_feat']} | {r['ic_train']:+.4f} | "
                      f"{r['ic_valid']:+.4f} | {r['ic_test']:+.4f} | {delta:+.4f} |\n")
        md.append("\n### Method 1 — hand-crafted composites (Test IC, top 12)\n\n")
        md.append("| composite | Test IC | vs best single |\n|---|---:|---:|\n")
        for r in m1_rows[:12]:
            delta = abs(r["ic_test"]) - best_single_ic
            md.append(f"| {r['name']} | {r['ic_test']:+.4f} | {delta:+.4f} |\n")
        if h == PRIMARY_H:
            md.append("\n### XGBoost feature importance (top 15, h=30)\n\n")
            md.append("| feature | importance |\n|---|---:|\n")
            for _, row in imp.head(15).iterrows():
                md.append(f"| {row['feature']} | {row['importance']:.4f} |\n")
        md.append("\n")

        print(f"[ic_composite] h={h} best_single={best_single_name} {best_single_ic:.4f}")
        for r in m2_rows:
            print(f"    ML {r['model']:<16} test_ic={r['ic_test']:+.4f} "
                  f"(train {r['ic_train']:+.4f} / valid {r['ic_valid']:+.4f})")
        print(f"    M1 best composite {m1_rows[0]['name']} test_ic={m1_rows[0]['ic_test']:+.4f}")

    csv_path = os.path.join(outdir, "ic_composite.csv")
    pd.DataFrame(all_rows).to_csv(csv_path, index=False)
    md_path = os.path.join(outdir, "ic_composite.md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("".join(md))
    print(f"[ic_composite] wrote {csv_path}")
    print(f"[ic_composite] wrote {md_path}")


if __name__ == "__main__":
    main()
