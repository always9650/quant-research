"""Confidence-gated execution probe（gate 003）。

問題（gate 002 收斂）：v5 有 ~數 bps 真 edge（gross Sharpe 全正）但 < 7bps/side 成本
→ net Sharpe 全負且 leverage-invariant。本工具測唯一可能翻轉經濟線的廉價槓桿：
**只在 probe 高把握（max-proba > τ）時才交易，其餘 HOLD**——大減 legs/成本，
看高信心子集 net Sharpe 是否轉正。直接檢驗「只在高把握時交易」原則。

同時回應使用者 Q1：K=6（較 gate 002 的 4 更細），觀察 median 穩定性。

方法：dev 集 walk-forward；per fold 訓 GBDT、取 valid proba；對 τ sweep 做
gated 動作（max-proba>τ 用 argmax，否則 FLAT）→ economic_ceiling。
報 per (TF, D, τ) 跨 fold median：net/gross Sharpe、coverage（交易比例）、trades。

執行：
  uv run --active python tools/mcts_oracle/confidence_gate_probe.py \
      --tfs 1min 15min 1h --ds 240 --folds 6 --taus 0.45 0.5 0.6 0.7 0.8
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
from tools.mcts_oracle.sequence_joint_probe import economic_ceiling
from tools.mcts_oracle.sequence_joint_probe_wf import (
    load_dev_ohlcv, resample_tf, build_v5, walk_forward_blocks, BARS_PER_YEAR, OUT_DIR,
)


def fold_proba(Xtr, ytr, Xva, yva, gbdt_iter):
    """訓 GBDT，回傳 valid 上每 bar 的 (max_proba, pred)；非預測處填 nan/FLAT。"""
    vtr = ytr >= 0
    clf = HistGradientBoostingClassifier(
        max_iter=gbdt_iter, learning_rate=0.1, max_leaf_nodes=63,
        l2_regularization=1.0, early_stopping=True, validation_fraction=0.1,
        random_state=0)
    clf.fit(Xtr[vtr], ytr[vtr])
    vmask = yva >= 0
    proba = clf.predict_proba(Xva[vmask])
    full = np.zeros((proba.shape[0], 3))
    for j, c in enumerate(clf.classes_):
        full[:, c] = proba[:, j]
    maxp = np.full(len(yva), np.nan)
    pred = np.full(len(yva), FLAT, dtype=np.int64)
    idx = np.where(vmask)[0]
    maxp[idx] = full.max(1)
    pred[idx] = full.argmax(1)
    return maxp, pred


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tfs", nargs="+", default=["1min", "15min", "1h"])
    ap.add_argument("--ds", type=int, nargs="+", default=[240])
    ap.add_argument("--folds", type=int, default=6)
    ap.add_argument("--taus", type=float, nargs="+", default=[0.45, 0.5, 0.6, 0.7, 0.8])
    ap.add_argument("--cost", type=float, default=0.0007)
    ap.add_argument("--leverage", type=float, default=50.0)
    ap.add_argument("--pratio", type=float, default=0.85)
    ap.add_argument("--gbdt-iter", type=int, default=250)
    args = ap.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("loading dev OHLCV ...")
    base = load_dev_ohlcv()
    rows = []
    for tf in args.tfs:
        print(f"\n############### TF={tf} ###############")
        df_tf = resample_tf(base, tf)
        close, X, feat = build_v5(df_tf)
        sjp.BARS_PER_YEAR_1MIN = BARS_PER_YEAR[tf]   # economic_ceiling 年化因子
        folds = walk_forward_blocks(len(close), args.folds)
        print(f"  TF={tf}: bars={len(close):,} feat={len(feat)} folds={len(folds)}")

        for D in args.ds:
            # 收集每 fold 在各 τ 的經濟指標
            per_tau = {t: [] for t in args.taus}
            base_unfiltered = []  # τ=0（全交易）對照
            for fi, (tr_idx, va_idx) in enumerate(folds):
                ytr = solve_dp(close[tr_idx], D, args.cost, args.leverage, args.pratio)["best_target"][:, FLAT].astype(np.int64)
                yva = solve_dp(close[va_idx], D, args.cost, args.leverage, args.pratio)["best_target"][:, FLAT].astype(np.int64)
                if (yva >= 0).sum() < 500 or (ytr >= 0).sum() < 5000:
                    continue
                maxp, pred = fold_proba(X[tr_idx], ytr, X[va_idx], yva, args.gbdt_iter)
                # τ=0 全交易對照
                ec0 = economic_ceiling(pred, close, va_idx, args.cost, args.leverage, args.pratio)
                base_unfiltered.append(ec0)
                for t in args.taus:
                    gated = np.where(maxp > t, pred, FLAT).astype(np.int64)
                    ec = economic_ceiling(gated, close, va_idx, args.cost, args.leverage, args.pratio)
                    cov = float((maxp > t).mean())
                    per_tau[t].append({**ec, "coverage": cov})
            if not base_unfiltered:
                continue
            b = {k: float(np.median([r[k] for r in base_unfiltered]))
                 for k in ["sharpe_gross", "sharpe_net", "n_trades", "trade_rate"]}
            print(f"  [D={D}] τ=0 (all-trade): net={b['sharpe_net']:.1f} "
                  f"gross={b['sharpe_gross']:.2f} trade_rate={b['trade_rate']:.3f}")
            rows.append({"tf": tf, "D": D, "tau": 0.0, "coverage_med": b["trade_rate"],
                         "sharpe_net_med": b["sharpe_net"], "sharpe_gross_med": b["sharpe_gross"],
                         "n_trades_med": b["n_trades"]})
            for t in args.taus:
                lst = per_tau[t]
                if not lst:
                    continue
                med = {k: float(np.median([r[k] for r in lst]))
                       for k in ["sharpe_net", "sharpe_gross", "n_trades", "coverage"]}
                iqr_net = float(np.percentile([r["sharpe_net"] for r in lst], 75)
                                - np.percentile([r["sharpe_net"] for r in lst], 25))
                print(f"  [D={D}] τ={t}: coverage={med['coverage']:.3f} "
                      f"net={med['sharpe_net']:.2f} (IQR {iqr_net:.2f}) "
                      f"gross={med['sharpe_gross']:.2f} trades={med['n_trades']:.0f}")
                rows.append({"tf": tf, "D": D, "tau": t, "coverage_med": med["coverage"],
                             "sharpe_net_med": med["sharpe_net"], "sharpe_net_iqr": iqr_net,
                             "sharpe_gross_med": med["sharpe_gross"], "n_trades_med": med["n_trades"]})

    df = pd.DataFrame(rows)
    out_tsv = OUT_DIR / "confidence_gate_results.tsv"
    df.to_csv(out_tsv, sep="\t", index=False, float_format="%.5f")
    print(f"\nwrote {out_tsv}")
    print("\n===== CONFIDENCE-GATE SUMMARY (median across folds) =====")
    cols = ["tf", "D", "tau", "coverage_med", "sharpe_net_med", "sharpe_gross_med", "n_trades_med"]
    if not df.empty:
        print(df[cols].to_string(index=False))
    print("\n綠燈：某 τ 使 median sharpe_net > 0（高信心子集可扣掉成本）")


if __name__ == "__main__":
    main()
