"""Confidence-gate × cross-sectional（gate 006-c）— augmented 高把握子集是否 net 轉正？

gate 006-b：加 CS 特徵使 net −88→−64（校準變好）。gate 003：信心門檻在 BTC-v5-only 上把 net
逼近 0 但未過。本工具合併兩者：**baseline(BTC v5) vs augmented(BTC v5+CS) 各做 τ-sweep 信心門檻**，
看 augmented 更好的校準能否讓高把握子集**首次 median net > 0**。

walk-forward；per fold per model 訓 GBDT、取 valid proba；τ sweep gated economic_ceiling。

執行：
  uv run --active python tools/mcts_oracle/confidence_gate_xsec.py --ds 240 --folds 4 \
      --taus 0.45 0.5 0.6 0.7 0.8 0.9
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
from tools.mcts_oracle.sequence_joint_probe import economic_ceiling
from tools.mcts_oracle.sequence_joint_probe_wf import walk_forward_blocks, OUT_DIR
from tools.mcts_oracle.confidence_gate_probe import fold_proba
from tools.mcts_oracle.cross_sectional_probe import build_btc_v5, build_cs_features, UNIVERSE


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ds", type=int, nargs="+", default=[240])
    ap.add_argument("--folds", type=int, default=4)
    ap.add_argument("--taus", type=float, nargs="+", default=[0.45, 0.5, 0.6, 0.7, 0.8, 0.9])
    ap.add_argument("--cost", type=float, default=0.0007)
    ap.add_argument("--leverage", type=float, default=50.0)
    ap.add_argument("--pratio", type=float, default=0.85)
    ap.add_argument("--gbdt-iter", type=int, default=250)
    ap.add_argument("--universe", type=str, nargs="+", default=UNIVERSE,
                    help="參與橫斷面的標的（須含 BTCUSDT）；預設 core5")
    ap.add_argument("--cs-live-mask", action="store_true",
                    help="上市前保留 NaN、CS 統計只跨在世標的（異質歷史長度建議開）")
    ap.add_argument("--cs-residualize", action="store_true",
                    help="A2：CS 特徵建在 rolling-beta 殘差（剔市場共因子）上，裁決 alpha vs beta")
    ap.add_argument("--beta-window", type=int, default=1440, help="rolling-beta 估計視窗（bars）")
    ap.add_argument("--cs-shuffle-offset", type=int, default=0,
                    help="null：CS 特徵沿時間 circular roll 此 offset，破壞與標籤對齊（保留邊際/自相關）")
    ap.add_argument("--cs-per-symbol-lag", action="store_true",
                    help="A3：加逐標的（排除 BTC）領先動能 CS_LeadRet_{s}_{k}，找領先 BTC 者")
    ap.add_argument("--lag-scan", type=int, nargs="+", default=[1, 3, 5, 10, 20, 30],
                    help="逐標的 lead-lag 掃描的滯後 k 列表")
    ap.add_argument("--lead-window", type=int, default=5, help="領先動能視窗（bars）")
    ap.add_argument("--out-dir", type=str, default=str(OUT_DIR),
                    help="結果 TSV 輸出目錄（預設舊 campaign reports/，可指向新 campaign）")
    ap.add_argument("--exec-cost", type=float, default=None,
                    help="解耦執行成本：dp 標籤用 --cost（現實 oracle 不變），net 評估改用此 exec_cost。"
                         "用於『固定高把握 alpha pocket、只降執行費率（maker）』的乾淨 cost 測試。"
                         "None → 與 --cost 相同（舊耦合行為）。")
    args = ap.parse_args()
    exec_cost = args.exec_cost if args.exec_cost is not None else args.cost
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    sjp.BARS_PER_YEAR_1MIN = 365.25 * 24 * 60

    print("building BTC v5 + CS ...")
    print(f"  universe={args.universe}  live_mask={args.cs_live_mask}  "
          f"residualize={args.cs_residualize}  shuffle_offset={args.cs_shuffle_offset}  "
          f"per_symbol_lag={args.cs_per_symbol_lag} lag_scan={args.lag_scan}  "
          f"label_cost={args.cost} exec_cost={exec_cost}")
    dates, close, Xb, featb = build_btc_v5()
    Xcs, featcs = build_cs_features(dates, args.universe, args.cs_live_mask,
                                    args.cs_residualize, args.beta_window, args.cs_shuffle_offset,
                                    args.cs_per_symbol_lag, args.lag_scan, args.lead_window)
    Xaug = np.ascontiguousarray(np.concatenate([Xb, Xcs], axis=1))
    print(f"  bars={len(close):,}  v5={len(featb)}  +CS={len(featcs)}")
    folds = walk_forward_blocks(len(close), args.folds)
    MODELS = (("baseline", Xb), ("augmented", Xaug))

    rows = []
    for D in args.ds:
        per = {(m, t): [] for m in ("baseline", "augmented") for t in args.taus}
        base0 = {m: [] for m, _ in MODELS}
        for tr_idx, va_idx in folds:
            ytr = solve_dp(close[tr_idx], D, args.cost, args.leverage, args.pratio)["best_target"][:, FLAT].astype(np.int64)
            yva = solve_dp(close[va_idx], D, args.cost, args.leverage, args.pratio)["best_target"][:, FLAT].astype(np.int64)
            if (yva >= 0).sum() < 500 or (ytr >= 0).sum() < 5000:
                continue
            for mname, Xm in MODELS:
                maxp, pred = fold_proba(Xm[tr_idx], ytr, Xm[va_idx], yva, args.gbdt_iter)
                base0[mname].append(economic_ceiling(pred, close, va_idx, exec_cost, args.leverage, args.pratio))
                for t in args.taus:
                    gated = np.where(maxp > t, pred, FLAT).astype(np.int64)
                    ec = economic_ceiling(gated, close, va_idx, exec_cost, args.leverage, args.pratio)
                    per[(mname, t)].append({**ec, "coverage": float((maxp > t).mean())})
        for mname, _ in MODELS:
            if base0[mname]:
                b = {k: float(np.median([r[k] for r in base0[mname]])) for k in ["sharpe_net", "sharpe_gross", "trade_rate"]}
                rows.append({"D": D, "model": mname, "tau": 0.0, "coverage": b["trade_rate"],
                             "net_med": b["sharpe_net"], "gross_med": b["sharpe_gross"]})
                print(f"  [D={D} {mname:9s} τ=0  ] cov={b['trade_rate']:.3f} net={b['sharpe_net']:.1f} gross={b['sharpe_gross']:.2f}")
            for t in args.taus:
                lst = per[(mname, t)]
                if not lst:
                    continue
                net_folds = [float(r["sharpe_net"]) for r in lst]
                net = float(np.median(net_folds))
                iqr = float(np.percentile(net_folds, 75) - np.percentile(net_folds, 25))
                n_pos = int(sum(1 for v in net_folds if v > 0))  # 多少 fold net>0
                cov = float(np.median([r["coverage"] for r in lst]))
                gross = float(np.median([r["sharpe_gross"] for r in lst]))
                rows.append({"D": D, "model": mname, "tau": t, "coverage": cov,
                             "net_med": net, "net_iqr": iqr, "gross_med": gross,
                             "net_folds": ";".join(f"{v:+.2f}" for v in net_folds),
                             "n_pos_folds": f"{n_pos}/{len(net_folds)}"})
                robust = "  [ROBUST net>0: all folds]" if n_pos == len(net_folds) else (
                         "  <== median net>0 (IQR spans 0)" if net > 0 else "")
                print(f"  [D={D} {mname:9s} τ={t}] cov={cov:.3f} net={net:+.2f} (IQR {iqr:.2f}) "
                      f"gross={gross:+.2f}  folds=[{';'.join(f'{v:+.2f}' for v in net_folds)}] "
                      f"pos={n_pos}/{len(net_folds)}{robust}")

    df = pd.DataFrame(rows)
    out = out_dir / "confidence_gate_xsec_results.tsv"
    df.to_csv(out, sep="\t", index=False, float_format="%.5f")
    print(f"\nwrote {out}")
    print("\n判定：augmented 某 τ median net>0（且 IQR 不過大、coverage 非 ~0）→ 高把握 cross-asset pocket 可交易；")
    print("     若仍全負或正格皆 coverage~0/IQR 巨大 → CS 校準增益不足以越成本牆，需加深 CS 或更外圈資料。")


if __name__ == "__main__":
    main()
