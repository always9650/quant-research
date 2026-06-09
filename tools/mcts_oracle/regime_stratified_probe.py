"""Regime-stratified gross-edge probe（gate 005）— 測「不同 regime 需不同提取器」假設。

使用者假設：模型太小 / 單一提取器，盤整-牛-熊各需不同特徵提取器；單一小模型在
pooled 上看似無 edge，可能是 regime-specific edge 被互相抵消。

決定性測試：train GBDT（regime-agnostic, 高容量 partitioner）→ 在 valid **按 regime 分層**
算 **gross 方向 edge**（directional accuracy + gross Sharpe，無成本）。
  - 若某 regime gross edge 顯著高、pooled 被抵消 → 假設成立，該上 regime-gated / MoE。
  - 若各 regime 內 gross 也都 faint → 假設否證（單一模型無 regime-conditioning 已足夠）。

regime tag 直接取自 v5 特徵矩陣（RegimeFeatures 已在 v5；Regime_ 在 normalize-skip 故保原值）：
  Regime_Trend_{w} ∈ {-1,+1}（牛/熊）、Regime_Quad_{w}_{label}（4 象限 trend×vol one-hot）。

gross edge（leverage-invariant、無成本）：per-bar = sign(pred)·return；分層算 Sharpe/acc。

執行（ablation 跑完後）：
  uv run --active python tools/mcts_oracle/regime_stratified_probe.py --tfs 1min 15min 1h --ds 240
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from tools.mcts_oracle.dp_solver import solve_dp, FLAT
import tools.mcts_oracle.sequence_joint_probe as sjp
from tools.mcts_oracle.sequence_joint_probe_wf import (
    load_dev_ohlcv, resample_tf, build_v5, walk_forward_blocks, BARS_PER_YEAR, OUT_DIR,
)

_POS_SIGN = np.array([-1.0, 0.0, 1.0])


def find_regime_cols(feat: list[str]) -> tuple[str | None, list[str], int]:
    """取最大 window 的 Regime_Trend 與 Regime_Quad one-hot 欄。"""
    trend = [c for c in feat if c.startswith("Regime_Trend_")]
    quad = [c for c in feat if c.startswith("Regime_Quad_")]
    if not trend:
        return None, [], -1
    w = max(int(c.split("_")[-1]) for c in trend)
    trend_col = f"Regime_Trend_{w}"
    quad_cols = [c for c in quad if f"_{w}_" in c]
    return trend_col, quad_cols, w


def gross_stats(pred: np.ndarray, ret: np.ndarray, ann: float) -> dict:
    """gross per-bar = sign(pred)·return（無成本）。回傳 Sharpe + 方向命中率 + n。"""
    pos = _POS_SIGN[pred]
    g = pos * ret
    nz = pred != FLAT          # 只在有方向預測的 bar 評方向命中
    s = g.std()
    sharpe = float(g.mean() / s * ann) if s > 1e-12 else 0.0
    if nz.sum() > 0:
        hit = float((np.sign(ret[nz]) == _POS_SIGN[pred[nz]]).mean())
    else:
        hit = float("nan")
    return {"gross_sharpe": sharpe, "dir_hit": hit, "n": int(len(pred)), "n_dir": int(nz.sum())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tfs", nargs="+", default=["1min", "15min", "1h"])
    ap.add_argument("--ds", type=int, nargs="+", default=[240])
    ap.add_argument("--folds", type=int, default=4)
    ap.add_argument("--cost", type=float, default=0.0007)
    ap.add_argument("--leverage", type=float, default=50.0)
    ap.add_argument("--pratio", type=float, default=0.85)
    ap.add_argument("--gbdt-iter", type=int, default=250)
    args = ap.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    base = load_dev_ohlcv()
    rows = []
    for tf in args.tfs:
        print(f"\n############### TF={tf} ###############")
        df_tf = resample_tf(base, tf)
        close, X, feat = build_v5(df_tf)
        ann = np.sqrt(BARS_PER_YEAR[tf])
        trend_col, quad_cols, w = find_regime_cols(feat)
        if trend_col is None:
            print("  no regime cols; skip"); continue
        ti = feat.index(trend_col)
        qi = {c: feat.index(c) for c in quad_cols}
        ret = np.zeros(len(close)); ret[:-1] = np.diff(close) / close[:-1]
        folds = walk_forward_blocks(len(close), args.folds)
        print(f"  TF={tf}: bars={len(close):,} regime_w={w} quads={[c.split('_')[-1] for c in quad_cols]}")

        for D in args.ds:
            # 收集各 stratum 的 fold-level gross stats
            strata = {"POOLED": [], "BULL": [], "BEAR": []}
            for c in quad_cols:
                strata[f"Q:{c.split('_')[-1]}"] = []
            for fi, (tr_idx, va_idx) in enumerate(folds):
                ytr = solve_dp(close[tr_idx], D, args.cost, args.leverage, args.pratio)["best_target"][:, FLAT].astype(np.int64)
                yva = solve_dp(close[va_idx], D, args.cost, args.leverage, args.pratio)["best_target"][:, FLAT].astype(np.int64)
                if (yva >= 0).sum() < 500 or (ytr >= 0).sum() < 5000:
                    continue
                vtr = ytr >= 0
                clf = HistGradientBoostingClassifier(
                    max_iter=args.gbdt_iter, learning_rate=0.1, max_leaf_nodes=63,
                    l2_regularization=1.0, early_stopping=True, validation_fraction=0.1,
                    random_state=0).fit(X[tr_idx][vtr], ytr[vtr])
                vmask = yva >= 0
                pj = clf.predict_proba(X[va_idx][vmask])
                full = np.zeros((pj.shape[0], 3))
                for j, c in enumerate(clf.classes_):
                    full[:, c] = pj[:, j]
                pred = np.full(len(yva), FLAT, dtype=np.int64)
                pred[np.where(vmask)[0]] = full.argmax(1)
                rv = ret[va_idx]
                trend = X[va_idx][:, ti]   # ±1
                # pooled
                strata["POOLED"].append(gross_stats(pred, rv, ann))
                # bull / bear
                for name, m in (("BULL", trend > 0), ("BEAR", trend < 0)):
                    if m.sum() > 50:
                        strata[name].append(gross_stats(pred[m], rv[m], ann))
                # quadrants
                for c in quad_cols:
                    m = X[va_idx][:, qi[c]] > 0.5
                    if m.sum() > 50:
                        strata[f"Q:{c.split('_')[-1]}"].append(gross_stats(pred[m], rv[m], ann))

            print(f"\n  --- D={D} regime-stratified GROSS edge (median across folds) ---")
            for name, lst in strata.items():
                if not lst:
                    continue
                gs = float(np.median([r["gross_sharpe"] for r in lst]))
                hit = float(np.median([r["dir_hit"] for r in lst]))
                npts = int(np.median([r["n"] for r in lst]))
                rows.append({"tf": tf, "D": D, "regime": name, "n_folds": len(lst),
                             "gross_sharpe_med": gs, "dir_hit_med": hit, "n_bars_med": npts})
                print(f"    {name:10s} gross_sharpe={gs:+.2f}  dir_hit={hit:.4f}  n_bars≈{npts}")

    df = pd.DataFrame(rows)
    out = OUT_DIR / "regime_stratified_results.tsv"
    df.to_csv(out, sep="\t", index=False, float_format="%.5f")
    print(f"\nwrote {out}")
    print("\n判定：若某 regime gross_sharpe / dir_hit 顯著 > POOLED 且 > 其他 regime，")
    print("     代表 edge 是 regime-specific、被 pooled 抵消 → regime-gated/MoE/更大模型有理。")
    print("     若各 regime dir_hit 皆 ≈ 0.5（隨機）→ 否證『模型太小』，是真的無 regime-specific edge。")


if __name__ == "__main__":
    main()
