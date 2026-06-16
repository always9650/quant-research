"""cross_asset_equity Phase 2 (G2) — 跨資產類別 zero-shot ML 普適。

問題（用戶主軸）：ML（GBDT/XGBoost）能否學到一條**跨資產類別**的方向訊號、
且打贏零參數規則（vsr 慢速 sign）？saga 至今 GBDT 從未勝過規則，但這是首度有跨資產類別資料。

設計 = leave-one-asset-CLASS-out（非 leave-one-symbol）：
  - 臂 X→E：crypto9 全部訓練 → 測每個美股標的（zero-shot 跨類別轉移）。
  - 臂 E→X：美股20 全部訓練 → 測每個 crypto 標的。
  - in-class control（posCtrl, L-KEMB-02）：同類別 leave-one-symbol-out 模型（含同類別他標的）。
  - rule posCtrl：vsr_{slow} sign，同一 eval grid。
  - HGB / XGBoost 並列 → 比 transfer_ratio / null percentile 是否一致（避單模型 artifact）。

口徑（日線；對齊 G1 慢速載體）：
  - 特徵 unitless 跨資產可比：vol-scaled returns（窗 [5,10,20,60,120,250] 日）+ vol_ratio + rangepos + madist。
  - 標籤：未來 hold=20 日（月）報酬方向。eval stride=hold，turnover cost maker 2bps。
  - walk-forward：valid 窗 2020→2026 切 4 fold；train = 訓練類別資料 < (valid_start − purge)。
  - null：held eval 標的 fwd return circular shift ≥20 offsets → pooled null（主裁決）。
  - Gate：cross-class held-out net@maker>0 多數 + transfer_ratio ≥0.7 + 脫 pooled null + ≥rule。

執行：uv run python tools/universal_probe/equity_g2.py
輸出：autoresearch/cross_asset_equity/cae_002_g2_xclass.tsv + console
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: E402
from xgboost import XGBClassifier  # noqa: E402

from tools.mcts_oracle.sequence_joint_probe import mi_lower_bound  # noqa: E402
from tools.universal_probe.tsmom_scan import UNIVERSE9  # noqa: E402
from tools.universal_probe.equity_g3 import EQUITY_POS  # noqa: E402

DATA_DIR = REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "Datas" / "universal"
OUT = REPO_ROOT / "autoresearch" / "cross_asset_equity"

RET_WINDOWS = [5, 10, 20, 60, 120, 250]
HOLD = 20
PURGE = max(RET_WINDOWS) + HOLD
MAKER_BPS = 2.0
VALID_START = pd.Timestamp("2020-01-01")
VALID_END = pd.Timestamp("2026-06-11")
N_FOLDS = 4
NULL_OFFSETS = tuple(range(13, 13 * 25, 13))  # 24 offsets，互質步距避開 hold 週期


def load_ohlc(symbol: str) -> pd.DataFrame:
    arr = np.load(DATA_DIR / f"{symbol}_1day.npy")
    idx = pd.to_datetime(arr[:, 0], unit="s")
    return pd.DataFrame(arr[:, 1:5], index=idx, columns=["Open", "High", "Low", "Close"])


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    c = df["Close"]
    r1 = np.log(c).diff()
    sigma = r1.ewm(span=60, min_periods=20).std()
    out = pd.DataFrame(index=df.index)
    for w in RET_WINDOWS:
        out[f"vsr_{w}"] = np.log(c / c.shift(w)) / (sigma * np.sqrt(w))
    out["vol_ratio"] = r1.rolling(10).std() / r1.rolling(60).std()
    for w in (20, 120):
        hi, lo = df["High"].rolling(w).max(), df["Low"].rolling(w).min()
        out[f"rangepos_{w}"] = ((c - lo) / (hi - lo).replace(0, np.nan) - 0.5) * 2
        out[f"madist_{w}"] = (c / c.rolling(w).mean() - 1) / (sigma * np.sqrt(w))
    fwd = np.log(c.shift(-HOLD) / c)
    out["fwd_ret"] = fwd
    out["y"] = (fwd > 0).astype(int)
    return out


FEAT_COLS = [f"vsr_{w}" for w in RET_WINDOWS] + ["vol_ratio",
             "rangepos_20", "madist_20", "rangepos_120", "madist_120"]


def fit_predict(model: str, Xtr, ytr, Xva) -> np.ndarray:
    if model == "hgb":
        clf = HistGradientBoostingClassifier(
            max_iter=250, learning_rate=0.1, max_leaf_nodes=63,
            l2_regularization=1.0, early_stopping=True, validation_fraction=0.1, random_state=0)
    else:
        clf = XGBClassifier(
            n_estimators=250, max_depth=5, learning_rate=0.1, reg_lambda=1.0,
            subsample=0.8, colsample_bytree=0.8, eval_metric="logloss",
            tree_method="hist", random_state=0, n_jobs=4)
    clf.fit(Xtr, ytr)
    proba = clf.predict_proba(Xva)
    up = list(clf.classes_).index(1)
    return proba[:, up]


def eval_positions(va: pd.DataFrame, proba_up: np.ndarray) -> dict:
    sub = np.arange(0, len(va), HOLD)
    pos = np.sign(proba_up[sub] - 0.5)
    fr = va["fwd_ret"].to_numpy()[sub]
    ok = ~np.isnan(fr)
    pos, fr = pos[ok], fr[ok]
    turn = np.abs(np.diff(np.concatenate([[0.0], pos])))
    return {"gross": float((pos * fr).sum()), "turn": float(turn.sum()),
            "n": int(ok.sum()), "pos": pos, "fr": fr}


def null_grosses(pos, fr) -> list[float]:
    out = []
    for off in NULL_OFFSETS:
        out.append(float((pos * np.roll(fr, off % len(fr))).sum()) if len(fr) else 0.0)
    return out


def main() -> None:
    feats = {s: build_features(load_ohlc(s)) for s in UNIVERSE9 + EQUITY_POS}
    edges = pd.date_range(VALID_START, VALID_END, periods=N_FOLDS + 1)
    windows = [(edges[i], edges[i + 1]) for i in range(N_FOLDS)]

    arms = [("X2E", UNIVERSE9, EQUITY_POS), ("E2X", EQUITY_POS, UNIVERSE9)]
    records = []
    for model in ("hgb", "xgb"):
        for arm, train_class, test_class in arms:
            for held in test_class:
                for k, (v0, v1) in enumerate(windows):
                    tr_end = v0 - pd.Timedelta(days=PURGE)
                    va = feats[held]
                    va = va[(va.index >= v0) & (va.index < v1)].dropna(subset=FEAT_COLS + ["fwd_ret"])
                    if len(va) < HOLD * 4:
                        continue
                    Xva = va[FEAT_COLS].to_numpy(np.float32)

                    def stack(symbols):
                        parts = [feats[s][feats[s].index < tr_end].dropna(subset=FEAT_COLS + ["y"])
                                 for s in symbols]
                        return pd.concat(parts)

                    # cross-class（train = 另一類別全部）
                    trc = stack(train_class)
                    p_cross = fit_predict(model, trc[FEAT_COLS].to_numpy(np.float32),
                                          trc["y"].to_numpy(int), Xva)
                    ec = eval_positions(va, p_cross)
                    # in-class control（同類別 leave-one-symbol-out）
                    tri = stack([s for s in test_class if s != held])
                    p_in = fit_predict(model, tri[FEAT_COLS].to_numpy(np.float32),
                                       tri["y"].to_numpy(int), Xva)
                    ei = eval_positions(va, p_in)
                    # rule posCtrl
                    rule = eval_positions(va, (va["vsr_120"].to_numpy() > 0).astype(float))

                    y_va = (va["fwd_ret"] > 0).astype(int).to_numpy()
                    p2 = np.column_stack([1 - p_cross, p_cross, np.zeros_like(p_cross)])
                    records.append({
                        "model": model, "arm": arm, "held": held, "fold": k,
                        "n_bets": ec["n"],
                        "cross_gross": ec["gross"], "cross_turn": ec["turn"],
                        "in_gross": ei["gross"], "in_turn": ei["turn"],
                        "rule_gross": rule["gross"], "rule_turn": rule["turn"],
                        "cross_mi_lb": mi_lower_bound(y_va, p2),
                        "null_g": null_grosses(ec["pos"], ec["fr"]),
                    })

    df = pd.DataFrame(records)

    def pooled_be(g, t):
        return 1e4 * g.sum() / t.sum() if t.sum() > 0 else np.nan

    print("=== G2 cross-asset-class zero-shot（daily, hold=20）===")
    summary = []
    for model in ("hgb", "xgb"):
        for arm in ("X2E", "E2X"):
            sub = df[(df.model == model) & (df.arm == arm)]
            cross_be = pooled_be(sub["cross_gross"], sub["cross_turn"])
            in_be = pooled_be(sub["in_gross"], sub["in_turn"])
            rule_be = pooled_be(sub["rule_gross"], sub["rule_turn"])
            ratio = cross_be / in_be if in_be > 0 else np.nan
            # per-symbol median net@maker>0 count
            persym = sub.groupby("held").apply(
                lambda x: 1e4 * x["cross_gross"].sum() / x["cross_turn"].sum() - MAKER_BPS
                if x["cross_turn"].sum() > 0 else np.nan)
            n_pos = int((persym > 0).sum())
            n_tot = int(persym.notna().sum())
            # pooled null
            turn_tot = sub["cross_turn"].sum()
            pooled_null = np.array([1e4 * sum(r[j] for r in sub["null_g"]) / turn_tot
                                    for j in range(len(NULL_OFFSETS))])
            pct = float((pooled_null < cross_be).mean())
            mi = float(sub["cross_mi_lb"].mean())
            summary.append({"model": model, "arm": arm,
                            "cross_be": round(cross_be, 2), "in_be": round(in_be, 2),
                            "rule_be": round(rule_be, 2), "transfer_ratio": round(ratio, 3),
                            "n_pos_sym": f"{n_pos}/{n_tot}", "null_pct": round(pct, 2),
                            "cross_mi_lb": round(mi, 4),
                            "null_med": round(float(np.median(pooled_null)), 2)})
            print(f"[{model}|{arm}] cross_be={cross_be:+7.2f} in_be={in_be:+7.2f} "
                  f"rule_be={rule_be:+7.2f} | transfer={ratio:+.3f} | "
                  f"net>0 {n_pos}/{n_tot} | null_pct={pct:.2f} med={np.median(pooled_null):+.2f} | "
                  f"MI_LB={mi:+.4f}")

    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(summary).to_csv(OUT / "cae_002_g2_xclass.tsv", sep="\t", index=False)
    print("\n判讀：cross_be>rule_be 且 transfer≥0.7 且 null_pct≥0.95 → ML 有跨類別增量；"
          "否則複現『規則≥GBDT』。HGB/XGB 須一致。")


if __name__ == "__main__":
    main()
