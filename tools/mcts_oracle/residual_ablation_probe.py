"""Residual-family ablation A/B（gate 004）— 加入殘差能量家族是否提升？

對照：同一 v5 母體，**with_residual（全欄）vs without_residual（遮掉 17 個
Resid_*/Trailing_RV 欄）**，其餘完全相同。回答「殘差能量家族對 probe（預測 dp_solver
方向最優動作）有無增量」。

完整版（使用者指示）：**GBDT(per-bar) + tiny-Transformer(序列) 雙 probe × D-sweep ×
1min/15min/1h × walk-forward**。序列 probe 是關鍵——唯一可能受益於殘差**時序結構**
（Trailing_RV/Resid_Std 在 window 內的演化＝vol regime 時序）的情境，per-bar GBDT 看不到。

效率：殘差欄是加性的（只新增欄、不改其他欄值；v5 warmup 1440 主導不變）→ build 一次
（residual ON）即可；without 條件 = 預先遮欄的特徵矩陣（精確等價不計算）。labels 與 close
無關於特徵，故 per (TF,D,fold) 只算一次、兩 mode 共用。

指標：MI_LB / gross-net Sharpe / sig_p，並列 with vs without + Δ。
預期（caveat）：殘差是 vol 訊號、方向死（IC≈0.01）→ 對「方向」probe 應 ~零增量；實測不臆斷。

執行：
  uv run --active python tools/mcts_oracle/residual_ablation_probe.py \
      --tfs 1min 15min 1h --ds 30 60 120 180 240 300 --folds 3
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
from tools.mcts_oracle.sequence_joint_probe import run_gbdt, run_transformer
from tools.mcts_oracle.sequence_joint_probe_wf import (
    load_dev_ohlcv, resample_tf, build_v5, walk_forward_blocks, BARS_PER_YEAR, OUT_DIR,
)

RESID_PREFIXES = ("Resid_", "Trailing_RV")
AGG_KEYS = ["mi_lb", "balanced_acc", "sharpe_gross", "sharpe_net", "sig_pvalue"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tfs", nargs="+", default=["1min", "15min", "1h"])
    ap.add_argument("--ds", type=int, nargs="+", default=[30, 60, 120, 180, 240, 300])
    ap.add_argument("--folds", type=int, default=3)
    ap.add_argument("--cost", type=float, default=0.0007)
    ap.add_argument("--leverage", type=float, default=50.0)
    ap.add_argument("--pratio", type=float, default=0.85)
    ap.add_argument("--gbdt-iter", type=int, default=250)
    ap.add_argument("--skip-tf", action="store_true")
    ap.add_argument("--window", type=int, default=60)
    ap.add_argument("--tf-train-cap", type=int, default=100_000)
    ap.add_argument("--tf-valid-cap", type=int, default=60_000)
    ap.add_argument("--tf-dmodel", type=int, default=64)
    ap.add_argument("--tf-layers", type=int, default=2)
    ap.add_argument("--tf-epochs", type=int, default=8)
    ap.add_argument("--tf-patience", type=int, default=3)
    ap.add_argument("--tf-batch", type=int, default=512)
    ap.add_argument("--tf-lr", type=float, default=3e-4)
    args = ap.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("loading dev OHLCV ...")
    base = load_dev_ohlcv()
    rows = []
    for tf in args.tfs:
        print(f"\n############### TF={tf} ###############")
        df_tf = resample_tf(base, tf)
        close, X, feat = build_v5(df_tf)   # residual ON → 全欄
        sjp.BARS_PER_YEAR_1MIN = BARS_PER_YEAR[tf]
        resid_idx = {i for i, c in enumerate(feat) if c.startswith(RESID_PREFIXES)}
        keep_idx = [i for i in range(len(feat)) if i not in resid_idx]
        X_with = X
        X_without = np.ascontiguousarray(X[:, keep_idx])
        print(f"  TF={tf}: bars={len(close):,} feat={len(feat)} "
              f"(residual={len(resid_idx)}, base={len(keep_idx)})")
        folds = walk_forward_blocks(len(close), args.folds)
        MODES = (("with", X_with), ("without", X_without))

        for D in args.ds:
            acc = {(p, m): [] for p in ("gbdt", "tinyTF") for m in ("with", "without")}
            for fi, (tr_idx, va_idx) in enumerate(folds):
                ytr = solve_dp(close[tr_idx], D, args.cost, args.leverage, args.pratio)["best_target"][:, FLAT].astype(np.int64)
                yva = solve_dp(close[va_idx], D, args.cost, args.leverage, args.pratio)["best_target"][:, FLAT].astype(np.int64)
                if (yva >= 0).sum() < 500 or (ytr >= 0).sum() < 5000:
                    continue
                for mode, Xm in MODES:
                    gm = run_gbdt(Xm[tr_idx], ytr, Xm[va_idx], yva, D, close, va_idx, args)
                    acc[("gbdt", mode)].append(gm)
                    if not args.skip_tf:
                        tm = run_transformer(close, Xm, tr_idx, va_idx, ytr, yva, D, args)
                        acc[("tinyTF", mode)].append(tm)
            # 彙整 per probe：with vs without median + Δ
            for probe in ("gbdt", "tinyTF"):
                lw, lo = acc[(probe, "with")], acc[(probe, "without")]
                if not lw or (probe == "tinyTF" and args.skip_tf):
                    continue
                r = {"tf": tf, "D": D, "probe": probe, "n_folds": len(lw)}
                for k in AGG_KEYS:
                    w = float(np.median([x[k] for x in lw]))
                    o = float(np.median([x[k] for x in lo]))
                    r[f"{k}_with"], r[f"{k}_without"], r[f"{k}_delta"] = w, o, w - o
                rows.append(r)
                print(f"  [{probe} D={D}] MI_LB {r['mi_lb_without']:.4f}→{r['mi_lb_with']:.4f} "
                      f"(Δ{r['mi_lb_delta']:+.4f}) | net {r['sharpe_net_without']:.1f}→"
                      f"{r['sharpe_net_with']:.1f} (Δ{r['sharpe_net_delta']:+.1f}) | "
                      f"gross Δ{r['sharpe_gross_delta']:+.2f} | sig_p {r['sig_pvalue_with']:.3g}")

    df = pd.DataFrame(rows)
    out_tsv = OUT_DIR / "residual_ablation_full_results.tsv"
    df.to_csv(out_tsv, sep="\t", index=False, float_format="%.5f")
    print(f"\nwrote {out_tsv}")
    print("\n===== RESIDUAL ABLATION FULL (median; with vs without; Δ) =====")
    show = ["tf", "D", "probe", "mi_lb_delta", "sharpe_gross_delta",
            "sharpe_net_delta", "balanced_acc_delta", "sig_pvalue_with"]
    if not df.empty:
        print(df[show].to_string(index=False))
    print("\n提升判定：Δ(MI_LB/net) 一致 > 0 且超過 fold IQR 才算殘差家族有增量（尤其 tinyTF）")


if __name__ == "__main__":
    main()
