"""Capacity sweep（gate 005-B）— 測「模型太小 → 提取器學不出來」假設。

使用者假設：NN 是多層特徵提取器；模型太小只學皮毛。直接測：把 tiny-Transformer
從 d64/2層 放大到 d256/4層（+更多 epoch），看 **gross 方向 edge / MI_LB / dir_hit
是否隨容量上升**。
  - 若隨容量單調上升、突破 ~54% dir_hit → 容量曾是瓶頸（使用者對了），該放大 RL network。
  - 若 plateau（train_ce 降但 valid gross/dir 不動）→ 提取器非瓶頸，54% 是資訊天花板。

對照 (A) regime 分層已示：高容量 GBDT 在每 regime 亦僅 ~54% dir_hit（均勻）。

執行（單一 TF/D，掃容量；WF folds）：
  uv run --active python tools/mcts_oracle/capacity_sweep_probe.py --tf 15min --ds 240 --folds 4
"""
from __future__ import annotations

import argparse
import sys
from copy import copy
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd

from tools.mcts_oracle.dp_solver import solve_dp, FLAT
import tools.mcts_oracle.sequence_joint_probe as sjp
from tools.mcts_oracle.sequence_joint_probe import run_transformer
from tools.mcts_oracle.sequence_joint_probe_wf import (
    load_dev_ohlcv, resample_tf, build_v5, walk_forward_blocks, BARS_PER_YEAR, OUT_DIR,
)

# (label, d_model, layers, epochs) — 容量梯度
CONFIGS = [
    ("d64_L2",  64, 2, 8),
    ("d128_L3", 128, 3, 12),
    ("d256_L4", 256, 4, 16),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tf", default="15min")
    ap.add_argument("--ds", type=int, nargs="+", default=[240])
    ap.add_argument("--folds", type=int, default=4)
    ap.add_argument("--window", type=int, default=60)
    ap.add_argument("--cost", type=float, default=0.0007)
    ap.add_argument("--leverage", type=float, default=50.0)
    ap.add_argument("--pratio", type=float, default=0.85)
    ap.add_argument("--tf-train-cap", type=int, default=150_000)
    ap.add_argument("--tf-valid-cap", type=int, default=80_000)
    ap.add_argument("--tf-patience", type=int, default=4)
    ap.add_argument("--tf-batch", type=int, default=512)
    ap.add_argument("--tf-lr", type=float, default=3e-4)
    args = ap.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    base = load_dev_ohlcv()
    tf = args.tf
    df_tf = resample_tf(base, tf)
    close, X, feat = build_v5(df_tf)
    sjp.BARS_PER_YEAR_1MIN = BARS_PER_YEAR[tf]
    folds = walk_forward_blocks(len(close), args.folds)
    print(f"TF={tf}: bars={len(close):,} feat={len(feat)} folds={len(folds)}")

    rows = []
    for D in args.ds:
        labels = []
        for tr_idx, va_idx in folds:
            ytr = solve_dp(close[tr_idx], D, args.cost, args.leverage, args.pratio)["best_target"][:, FLAT].astype(np.int64)
            yva = solve_dp(close[va_idx], D, args.cost, args.leverage, args.pratio)["best_target"][:, FLAT].astype(np.int64)
            labels.append((tr_idx, va_idx, ytr, yva))
        for label, dmodel, layers, epochs in CONFIGS:
            a = copy(args)
            a.tf_dmodel, a.tf_layers, a.tf_epochs = dmodel, layers, epochs
            res = []
            for tr_idx, va_idx, ytr, yva in labels:
                if (yva >= 0).sum() < 500 or (ytr >= 0).sum() < 5000:
                    continue
                res.append(run_transformer(close, X, tr_idx, va_idx, ytr, yva, D, a))
            if not res:
                continue
            agg = {k: float(np.median([r[k] for r in res]))
                   for k in ["mi_lb", "balanced_acc", "acc", "sharpe_gross", "sharpe_net"]}
            agg.update({"tf": tf, "D": D, "config": label, "params_dim": dmodel,
                        "layers": layers, "n_folds": len(res)})
            rows.append(agg)
            print(f"  [D={D} {label:8s}] MI_LB={agg['mi_lb']:+.4f}  bal_acc={agg['balanced_acc']:.4f}  "
                  f"acc={agg['acc']:.4f}  gross={agg['sharpe_gross']:+.2f}  net={agg['sharpe_net']:.1f}")

    df = pd.DataFrame(rows)
    out = OUT_DIR / f"capacity_sweep_{tf}_results.tsv"
    df.to_csv(out, sep="\t", index=False, float_format="%.5f")
    print(f"\nwrote {out}")
    print("\n判定：MI_LB / gross / bal_acc 隨 d64→d256 單調上升 → 容量曾是瓶頸（放大有理）；")
    print("     plateau / 不升 → 提取器非瓶頸，~54% 是資訊天花板（否證『模型太小』）。")


if __name__ == "__main__":
    main()
