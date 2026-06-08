"""Sequence-joint pre-check — Rolling walk-forward + multi-TF（gate 002）。

對 gate 001（單一固定分割）的強化（使用者指示）：
  1. 不用固定 split：在 **dev 集（OHLCV 第一筆 ~ 2022-01-01，test 不動）** 上做
     **Rolling walk-forward K-fold**，彙整跨 fold 的 median + IQR（補單分割無 CI 弱點）。
  2. **resample 到 15min / 1hour** 重跑，與 native 1min 比較（呼應前次 cross-TF：
     oracle-MI 隨 TF 上升 1min 0.0135 → 1D 0.059，但全 < 0.3）。
  3. 納入 **volume 特徵**（enable_data_volume=True，OHLCV 來源）使聯集更完整。

probe / 指標 / 數學與 gate 001 相同（重用 sequence_joint_probe 的函式）：
  標籤 = dp_solver best_target（FLAT 起始）；輸入 = window 純過去 v5 序列（無洩漏）；
  ①MI_LB=H(y)-CE ②skill vs majority（stride=D 重疊校正）③經濟天花板 OOS Sharpe。

Walk-forward 幾何：dev 切 K+1 等長 block；fold k 訓練 block[0..k-1]（expanding）、
valid=block[k]；valid 視窗中心跳過前 W-1（純過去、不跨界）＝ purge。每 fold 各自跑
dp_solver（不跨界偷看）。

執行：
  uv run --active python tools/mcts_oracle/sequence_joint_probe_wf.py \
      --tfs 1min 15min 1h --ds 60 240 --folds 4 --window 60
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd

from modules.params import Hyperparameters
from modules.processors.realtime_dataprocessor_v5 import RealTimeDataProcessorV5
from tools.mcts_oracle.dp_solver import solve_dp, FLAT
from tools.mcts_oracle.sequence_joint_probe import (
    entropy_nats, run_gbdt, run_transformer, NON_FEAT,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
OHLCV_NPY = REPO_ROOT / "Datas" / "BTCUSDT_1min_OHLCV.npy"
OUT_DIR = REPO_ROOT / "autoresearch" / "btcusdt_1min_mcts_v5_bigwindow" / "reports"
DEV_END = pd.Timestamp("2022-01-01")

# 各 TF 年化因子（bars/year）— 經濟 Sharpe 用
BARS_PER_YEAR = {"1min": 365.25*24*60, "15min": 365.25*24*4, "1h": 365.25*24}


def load_dev_ohlcv() -> pd.DataFrame:
    cols = (OHLCV_NPY.with_suffix(".txt")).read_text().split()
    arr = np.load(OHLCV_NPY, allow_pickle=True)
    ci = {c: i for i, c in enumerate(cols)}
    df = pd.DataFrame({
        "Date": pd.to_datetime(arr[:, ci["Date"]]),
        "Open": arr[:, ci["Open"]].astype(float), "High": arr[:, ci["High"]].astype(float),
        "Low": arr[:, ci["Low"]].astype(float), "Close": arr[:, ci["Close"]].astype(float),
        "Volume": arr[:, ci["Volume"]].astype(float),
    })
    return df[df["Date"] < DEV_END].reset_index(drop=True)  # test 完全不動


def resample_tf(df: pd.DataFrame, tf: str) -> pd.DataFrame:
    if tf == "1min":
        return df
    rule = {"15min": "15min", "1h": "1h"}[tf]
    g = df.set_index("Date").resample(rule).agg(
        {"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"})
    return g.dropna().reset_index()


def build_v5(df_tf: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, list]:
    """v5 全特徵（含 volume），TF 通用同 bar-window 語義。回傳 (close, X, feat_names)。"""
    hp = Hyperparameters()
    hp.data.processor_version = "v5"
    hp.data.enable_data_volume = True
    hp.data.enable_data_augmentation = False
    hp.data.enable_hour_minute_features = False
    hp.data.enable_mtf_broadcast = False  # resampled base 上跨 TF broadcast 語義混亂，關閉
    proc = RealTimeDataProcessorV5(hp=hp)
    out = proc.process(df_tf.copy())
    feat = [c for c in out.columns if c not in NON_FEAT]
    close = out["Close"].to_numpy(float)
    X = out[feat].to_numpy(np.float32)
    return close, X, feat


def walk_forward_blocks(n: int, K: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """切 K+1 等長 block；fold k：train=block[0..k-1]（expanding），valid=block[k]。"""
    edges = np.linspace(0, n, K + 2, dtype=int)
    folds = []
    for k in range(1, K + 1):
        tr = np.arange(0, edges[k])          # expanding train
        va = np.arange(edges[k], edges[k + 1])
        if len(va) > 200:
            folds.append((tr, va))
    return folds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tfs", nargs="+", default=["1min", "15min", "1h"])
    ap.add_argument("--ds", type=int, nargs="+", default=[60, 240])
    ap.add_argument("--folds", type=int, default=4)
    ap.add_argument("--window", type=int, default=60)
    ap.add_argument("--cost", type=float, default=0.0007)
    ap.add_argument("--leverage", type=float, default=50.0)
    ap.add_argument("--pratio", type=float, default=0.85)
    ap.add_argument("--gbdt-iter", type=int, default=250)
    ap.add_argument("--skip-tf", action="store_true", help="只跑 GBDT")
    ap.add_argument("--tf-train-cap", type=int, default=200_000)
    ap.add_argument("--tf-valid-cap", type=int, default=80_000)
    ap.add_argument("--tf-dmodel", type=int, default=64)
    ap.add_argument("--tf-layers", type=int, default=2)
    ap.add_argument("--tf-epochs", type=int, default=10)
    ap.add_argument("--tf-patience", type=int, default=3)
    ap.add_argument("--tf-batch", type=int, default=512)
    ap.add_argument("--tf-lr", type=float, default=3e-4)
    args = ap.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("loading dev OHLCV ...")
    base = load_dev_ohlcv()
    print(f"dev 1min bars: {len(base):,}  {base['Date'].iloc[0]} .. {base['Date'].iloc[-1]}")

    rows = []
    for tf in args.tfs:
        print(f"\n############### TF={tf} ###############")
        df_tf = resample_tf(base, tf)
        close, X, feat = build_v5(df_tf)
        # economic Sharpe 年化因子依 TF 覆寫到 args（run_* 透過 module 常數，故就地覆寫）
        import tools.mcts_oracle.sequence_joint_probe as sjp
        sjp.BARS_PER_YEAR_1MIN = BARS_PER_YEAR[tf]
        print(f"  TF={tf}: bars={len(close):,}  features={len(feat)}")
        folds = walk_forward_blocks(len(close), args.folds)
        print(f"  walk-forward folds: {len(folds)} (sizes valid={[len(v) for _,v in folds]})")

        for D in args.ds:
            per_probe = {"gbdt": [], "tinyTF": []}
            for fi, (tr_idx, va_idx) in enumerate(folds):
                ytr = solve_dp(close[tr_idx], D, args.cost, args.leverage, args.pratio)["best_target"][:, FLAT].astype(np.int64)
                yva = solve_dp(close[va_idx], D, args.cost, args.leverage, args.pratio)["best_target"][:, FLAT].astype(np.int64)
                if (yva >= 0).sum() < 500 or (ytr >= 0).sum() < 5000:
                    continue
                gm = run_gbdt(X[tr_idx], ytr, X[va_idx], yva, D, close, va_idx, args)
                gm.update({"tf": tf, "fold": fi}); per_probe["gbdt"].append(gm)
                print(f"   [GBDT  tf={tf} D={D} fold={fi}] MI_LB={gm['mi_lb']:.4f} "
                      f"bal_acc={gm['balanced_acc']:.3f} sharpe_gross={gm['sharpe_gross']:.2f} "
                      f"sharpe_net={gm['sharpe_net']:.1f} sig_p={gm['sig_pvalue']:.3g}")
                if not args.skip_tf:
                    tm = run_transformer(close, X, tr_idx, va_idx, ytr, yva, D, args)
                    tm.update({"tf": tf, "fold": fi}); per_probe["tinyTF"].append(tm)
                    print(f"   [tinyTF tf={tf} D={D} fold={fi}] MI_LB={tm['mi_lb']:.4f} "
                          f"bal_acc={tm['balanced_acc']:.3f} sharpe_gross={tm['sharpe_gross']:.2f} "
                          f"sharpe_net={tm['sharpe_net']:.1f} sig_p={tm['sig_pvalue']:.3g}")
            # 跨 fold 彙整 median + IQR
            for probe, lst in per_probe.items():
                if not lst:
                    continue
                agg = {"tf": tf, "D": D, "probe": probe, "n_folds": len(lst)}
                for k in ["mi_lb", "balanced_acc", "majority_acc", "ovr_auc",
                          "sharpe_gross", "sharpe_net", "n_trades", "sig_pvalue"]:
                    v = np.array([r[k] for r in lst], float)
                    agg[f"{k}_med"] = float(np.median(v))
                    agg[f"{k}_iqr"] = float(np.percentile(v, 75) - np.percentile(v, 25))
                rows.append(agg)

    df = pd.DataFrame(rows)
    out_tsv = OUT_DIR / "seq_joint_probe_wf_results.tsv"
    df.to_csv(out_tsv, sep="\t", index=False, float_format="%.5f")
    print(f"\nwrote {out_tsv}")
    print("\n========= WALK-FORWARD × TF SUMMARY (median across folds) =========")
    show = ["tf", "D", "probe", "n_folds", "mi_lb_med", "balanced_acc_med",
            "majority_acc_med", "sharpe_gross_med", "sharpe_net_med", "sig_pvalue_med"]
    if not df.empty:
        print(df[show].to_string(index=False))
    print("\nGate 綠燈：median sharpe_gross>0 且 median sharpe_net>0 且 median sig_p<0.05")


if __name__ == "__main__":
    main()
