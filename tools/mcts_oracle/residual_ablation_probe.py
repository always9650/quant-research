"""Residual-family ablation A/B（gate 004）— 加入殘差能量家族是否提升？

對照：同一 v5 母體，**with_residual（全 151 欄）vs without_residual（遮掉 17 個
Resid_*/Trailing_RV 欄）**，其餘完全相同。回答「殘差能量家族對 probe（預測 dp_solver
方向最優動作）有無增量」。

效率：殘差欄是加性的（只新增欄、不改其他欄值；v5 warmup 1440 主導不變）→ build 一次
（residual ON）即可，OFF 條件 post-hoc 遮欄＝等價不計算。

walk-forward × TF，GBDT（per-bar 聯合，偵測 vol 欄是否助方向/FLAT 決策）。
指標：MI_LB / gross-net Sharpe / sig_p，並列 with vs without + Δ。

預期（caveat）：殘差是 vol 訊號、方向死（IC≈0.01）→ 對「方向」probe 應 ~零增量；
但 FLAT 決策含 magnitude 成分，故仍實測不臆斷。

執行：
  uv run --active python tools/mcts_oracle/residual_ablation_probe.py \
      --tfs 1min 15min 1h --ds 240 --folds 4
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd

from tools.mcts_oracle.dp_solver import solve_dp, FLAT
import tools.mcts_oracle.sequence_joint_probe as sjp
from tools.mcts_oracle.sequence_joint_probe import run_gbdt
from tools.mcts_oracle.sequence_joint_probe_wf import (
    load_dev_ohlcv, resample_tf, build_v5, walk_forward_blocks, BARS_PER_YEAR, OUT_DIR,
)

RESID_PREFIXES = ("Resid_", "Trailing_RV")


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

    print("loading dev OHLCV ...")
    base = load_dev_ohlcv()
    rows = []
    for tf in args.tfs:
        print(f"\n############### TF={tf} ###############")
        df_tf = resample_tf(base, tf)
        close, X, feat = build_v5(df_tf)   # residual ON (default) → 全欄
        sjp.BARS_PER_YEAR_1MIN = BARS_PER_YEAR[tf]
        resid_idx = [i for i, c in enumerate(feat) if c.startswith(RESID_PREFIXES)]
        keep_idx = [i for i in range(len(feat)) if i not in set(resid_idx)]
        print(f"  TF={tf}: bars={len(close):,} feat={len(feat)} "
              f"(residual={len(resid_idx)}, base={len(keep_idx)})")
        folds = walk_forward_blocks(len(close), args.folds)

        for D in args.ds:
            acc = {"with_residual": [], "without_residual": []}
            for fi, (tr_idx, va_idx) in enumerate(folds):
                ytr = solve_dp(close[tr_idx], D, args.cost, args.leverage, args.pratio)["best_target"][:, FLAT].astype(np.int64)
                yva = solve_dp(close[va_idx], D, args.cost, args.leverage, args.pratio)["best_target"][:, FLAT].astype(np.int64)
                if (yva >= 0).sum() < 500 or (ytr >= 0).sum() < 5000:
                    continue
                for mode, cols in (("with_residual", None), ("without_residual", keep_idx)):
                    Xtr = X[tr_idx] if cols is None else X[tr_idx][:, cols]
                    Xva = X[va_idx] if cols is None else X[va_idx][:, cols]
                    m = run_gbdt(Xtr, ytr, Xva, yva, D, close, va_idx, args)
                    acc[mode].append(m)
            if not acc["with_residual"]:
                continue
            agg = {}
            for mode in ("with_residual", "without_residual"):
                lst = acc[mode]
                agg[mode] = {k: float(np.median([r[k] for r in lst]))
                             for k in ["mi_lb", "balanced_acc", "sharpe_gross",
                                       "sharpe_net", "sig_pvalue"]}
            r = {"tf": tf, "D": D, "n_folds": len(acc["with_residual"])}
            for k in ["mi_lb", "balanced_acc", "sharpe_gross", "sharpe_net", "sig_pvalue"]:
                r[f"{k}_with"] = agg["with_residual"][k]
                r[f"{k}_without"] = agg["without_residual"][k]
                r[f"{k}_delta"] = agg["with_residual"][k] - agg["without_residual"][k]
            rows.append(r)
            print(f"  [D={D}] MI_LB {r['mi_lb_without']:.4f}→{r['mi_lb_with']:.4f} (Δ{r['mi_lb_delta']:+.4f}) | "
                  f"net {r['sharpe_net_without']:.1f}→{r['sharpe_net_with']:.1f} (Δ{r['sharpe_net_delta']:+.1f}) | "
                  f"gross {r['sharpe_gross_without']:.2f}→{r['sharpe_gross_with']:.2f} (Δ{r['sharpe_gross_delta']:+.2f}) | "
                  f"sig_p {r['sig_pvalue_without']:.3g}→{r['sig_pvalue_with']:.3g}")

    df = pd.DataFrame(rows)
    out_tsv = OUT_DIR / "residual_ablation_results.tsv"
    df.to_csv(out_tsv, sep="\t", index=False, float_format="%.5f")
    print(f"\nwrote {out_tsv}")
    print("\n===== RESIDUAL ABLATION (median across folds; with vs without) =====")
    show = ["tf", "D", "n_folds", "mi_lb_without", "mi_lb_with", "mi_lb_delta",
            "sharpe_net_without", "sharpe_net_with", "sharpe_net_delta",
            "sharpe_gross_delta", "sig_pvalue_with"]
    if not df.empty:
        print(df[show].to_string(index=False))
    print("\n提升判定：Δ 顯著 > 0（MI_LB/net Sharpe）且超過 fold 間 noise 才算殘差家族有增量")


if __name__ == "__main__":
    main()
