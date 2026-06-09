"""Pooled multi-symbol probe（gate 006-a）— 多標的池化訓練是否提升？

使用者假設：只用 BTCUSDT 訓練，市場太單一 → 模型解釋性/泛化低。
測試（乾淨 A/B）：
  baseline = GBDT 只用 BTC dev-train → eval BTC valid
  pooled   = GBDT 用 {BTC,ETH,BNB,SOL} dev-train 池化 → eval **同一 BTC valid**
比較 dir_hit / MI_LB / gross / net：池化更多 majors 是否改善 BTC 方向預測。
  - 若 pooled dir_hit / gross 顯著 > baseline → 單一市場曾限制（使用者對了），多標的有理。
  - 若持平 → 瓶頸是資訊量非市場多樣性（majors 同類型 OHLCV 無新訊號）。

注意：這是 **(a) pooled**（同類型資料、per-symbol 各自特徵），**非 (b) cross-sectional**
（跨標的同時刻橫斷面新資訊）。(a) 過了再上 (b)。

資料：alt 檔為 V1-processed npy，cols 0-5 = Date,O,H,L,C,Volume（raw 價格）→ 抽出建 v5。
分割：dev=<2022-01-01，內 70/30 time-split（A/B 下分割偏差對消，比較有效）。

執行（容量梯度跑完後）：
  uv run --active python tools/mcts_oracle/pooled_multisymbol_probe.py \
      --symbols BTCUSDT ETHUSDT BNBUSDT SOLUSDT --ds 60 240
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
import tools.mcts_oracle.sequence_joint_probe as sjp
from tools.mcts_oracle.sequence_joint_probe import run_gbdt, NON_FEAT

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = REPO_ROOT / "autoresearch" / "btcusdt_1min_mcts_v5_bigwindow" / "reports"
DEV_END = pd.Timestamp("2022-01-01")
SPLIT_RATE = 0.70


def load_symbol_v5(symbol: str) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """從 V1-processed npy 抽 Date+OHLCV（cols 0-5）→ 建 v5（no MTF）。回傳 dev 段 (close, X, feat)。"""
    arr = np.load(REPO_ROOT / "Datas" / f"{symbol}_1min.npy", mmap_mode="r")
    n = arr.shape[0]
    df = pd.DataFrame({
        "Date": pd.to_datetime(np.asarray(arr[:, 0]), unit="s"),
        "Open": np.asarray(arr[:, 1], float), "High": np.asarray(arr[:, 2], float),
        "Low": np.asarray(arr[:, 3], float), "Close": np.asarray(arr[:, 4], float),
        "Volume": np.asarray(arr[:, 5], float),
    })
    df = df[df["Date"] < DEV_END].reset_index(drop=True)
    hp = Hyperparameters()
    hp.data.processor_version = "v5"
    hp.data.enable_data_volume = True
    hp.data.enable_mtf_broadcast = False
    hp.data.enable_data_augmentation = False
    hp.data.enable_hour_minute_features = False
    proc = RealTimeDataProcessorV5(hp=hp)
    out = proc.process(df)
    feat = [c for c in out.columns if c not in NON_FEAT]
    return out["Close"].to_numpy(float), out[feat].to_numpy(np.float32), feat


def split_dev(n: int) -> tuple[np.ndarray, np.ndarray]:
    cut = int(n * SPLIT_RATE)
    return np.arange(cut), np.arange(cut, n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbols", nargs="+", default=["BTCUSDT", "ETHUSDT", "BNBUSDT", "SOLUSDT"])
    ap.add_argument("--eval-symbol", default="BTCUSDT")
    ap.add_argument("--ds", type=int, nargs="+", default=[60, 240])
    ap.add_argument("--cost", type=float, default=0.0007)
    ap.add_argument("--leverage", type=float, default=50.0)
    ap.add_argument("--pratio", type=float, default=0.85)
    ap.add_argument("--gbdt-iter", type=int, default=250)
    args = ap.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    sjp.BARS_PER_YEAR_1MIN = 365.25 * 24 * 60  # 1min

    print("building v5 per symbol (dev only) ...")
    data = {}
    feat_ref = None
    for s in args.symbols:
        close, X, feat = load_symbol_v5(s)
        if feat_ref is None:
            feat_ref = feat
        assert feat == feat_ref, f"{s} feature schema mismatch"
        tr, va = split_dev(len(close))
        data[s] = {"close": close, "X": X, "tr": tr, "va": va}
        print(f"  {s}: dev bars={len(close):,} (train={len(tr):,} valid={len(va):,})")

    es = args.eval_symbol
    rows = []
    for D in args.ds:
        # eval-symbol valid 標籤
        ec = data[es]
        yva_e = solve_dp(ec["close"][ec["va"]], D, args.cost, args.leverage, args.pratio)["best_target"][:, FLAT].astype(np.int64)
        Xva_e = ec["X"][ec["va"]]

        # baseline: 只用 eval-symbol train
        ytr_b = solve_dp(ec["close"][ec["tr"]], D, args.cost, args.leverage, args.pratio)["best_target"][:, FLAT].astype(np.int64)
        base = run_gbdt(ec["X"][ec["tr"]], ytr_b, Xva_e, yva_e, D, ec["close"], ec["va"], args)

        # pooled: 所有 symbols train 串接
        Xtr_list, ytr_list = [], []
        for s in args.symbols:
            d = data[s]
            ys = solve_dp(d["close"][d["tr"]], D, args.cost, args.leverage, args.pratio)["best_target"][:, FLAT].astype(np.int64)
            m = ys >= 0
            Xtr_list.append(d["X"][d["tr"]][m]); ytr_list.append(ys[m])
        Xtr_p = np.concatenate(Xtr_list); ytr_p = np.concatenate(ytr_list)
        pooled = run_gbdt(Xtr_p, ytr_p, Xva_e, yva_e, D, ec["close"], ec["va"], args)

        for mode, m in (("baseline_BTC", base), ("pooled_4sym", pooled)):
            rows.append({"D": D, "mode": mode, "train_n": (len(ytr_b) if mode.startswith("base") else len(ytr_p)),
                         "mi_lb": m["mi_lb"], "balanced_acc": m["balanced_acc"], "acc": m["acc"],
                         "sharpe_gross": m["sharpe_gross"], "sharpe_net": m["sharpe_net"],
                         "sig_pvalue": m["sig_pvalue"]})
        b, p = base, pooled
        print(f"\n  [D={D}] eval on {es} valid:")
        print(f"    baseline(BTC)  MI_LB={b['mi_lb']:+.4f} bal_acc={b['balanced_acc']:.4f} "
              f"gross={b['sharpe_gross']:+.2f} net={b['sharpe_net']:.1f}")
        print(f"    pooled(4sym)   MI_LB={p['mi_lb']:+.4f} bal_acc={p['balanced_acc']:.4f} "
              f"gross={p['sharpe_gross']:+.2f} net={p['sharpe_net']:.1f}")
        print(f"    Δ(pooled-base) MI_LB={p['mi_lb']-b['mi_lb']:+.4f} "
              f"bal_acc={p['balanced_acc']-b['balanced_acc']:+.4f} "
              f"gross={p['sharpe_gross']-b['sharpe_gross']:+.2f} net={p['sharpe_net']-b['sharpe_net']:+.1f}")

    df = pd.DataFrame(rows)
    out = OUT_DIR / "pooled_multisymbol_results.tsv"
    df.to_csv(out, sep="\t", index=False, float_format="%.5f")
    print(f"\nwrote {out}")
    print("\n判定：pooled MI_LB/gross 顯著 > baseline → 多標的有助（單一市場曾限制）；")
    print("     持平 → 瓶頸是資訊非市場多樣性，majors 同類型 OHLCV 無新訊號 → 直接上 (b) cross-sectional。")


if __name__ == "__main__":
    main()
