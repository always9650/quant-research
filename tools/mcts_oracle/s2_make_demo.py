#!/usr/bin/env python
"""Stage 2 §9-3/§9-5 — per-fold demo 軌跡 + σ̂ 幅度頭物化。

demo（§9-3）：
  Stage 1 `solve_dh`（51 單元測試含 brute-force 金標準）於 fold train 段 1min r
  解 (Δ15, h15) → block 目標展開至 1min grid → 以 15min cache bar 對齊：
  **demo_action[bar t] = oracle 在 bar t 收盤時點（bar_ts + 15min）在力的目標**
  （env 語義：step t 的 action 決定 (t, t+1] 的持倉 ↔ oracle 位於 bar t+1 的倉位）。
  train 段以外的 bar 記 sentinel -1（forcing 查無即 fallback）。

σ̂（§9-5）：
  HistGradientBoostingRegressor（B2 同 15min v5 特徵）擬合 |下一 15min bar return|，
  train-only（Date < valid_start 且跳過 v5 warmup 1440 bars）擬合、全 cache 預測；
  σ̄ = train 段 σ̂ median（常數欄 sigma_bar）。σ̂ 僅入 reward、不入 obs。

輸出：Datas/s2_demo_{fold}.parquet — 欄位 ts / demo_action / sigma_hat / sigma_bar。

內建 asserts：
  - demo 1min 展開重放 net ≡ DP value（1e-8；Stage 1 不變量）
  - demo_action 覆蓋率（train 段 bar 對齊率 > 99%）

執行（repo root）：
  uv run python tools/mcts_oracle/s2_make_demo.py --folds F3 F4
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from sklearn.ensemble import HistGradientBoostingRegressor  # noqa: E402

from tools.mcts_oracle.dh_constrained_dp import solve_dh, replay_1x  # noqa: E402
from tools.mcts_oracle.dh_grid_scan import SIGNALS_DIR, COST_PER_SIDE_TAKER  # noqa: E402
from tools.mcts_oracle.dh_ce_probe import load_universe_ts  # noqa: E402
from tools.mcts_oracle.sequence_joint_probe_wf import NON_FEAT  # noqa: E402

DELTA, H = 15, 15
CACHE_NPY = REPO_ROOT / "Datas" / "BTCUSDT_15min_v5.npy"
WARMUP_BARS = 1440          # v5 warmup（15min bars）；σ̂ train 擬合跳過
GBDT_KW = dict(max_iter=250, learning_rate=0.1, max_depth=None,
               max_leaf_nodes=63, l2_regularization=1.0,
               early_stopping=True, validation_fraction=0.1, random_state=0)
FOLD_SPECS = REPO_ROOT / "autoresearch" / "btcusdt_1min_mcts_oracle" / "wf_folds.json"


def load_cache() -> pd.DataFrame:
    cols = CACHE_NPY.with_suffix(".txt").read_text().split()
    arr = np.load(CACHE_NPY, allow_pickle=True)
    df = pd.DataFrame(arr, columns=cols)
    df["Date"] = pd.to_datetime(df["Date"].astype(np.int64), unit="s")
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", nargs="+", default=["F3", "F4"])
    args = ap.parse_args()

    import json
    specs = json.loads(FOLD_SPECS.read_text())["folds"]
    cache = load_cache()
    bar_ts = pd.to_datetime(cache["Date"]).to_numpy().astype("datetime64[ns]")
    bar_close = (bar_ts + np.timedelta64(15, "m")).astype(np.int64)
    feat_cols = [c for c in cache.columns if c not in NON_FEAT]
    X_all = cache[feat_cols].to_numpy(np.float32)
    close = cache["Close"].to_numpy(np.float64)
    y_mag = np.abs(np.concatenate([close[1:] / close[:-1] - 1.0, [np.nan]]))

    for fold in args.folds:
        t0 = time.time()
        sp = specs[fold]

        # ── demo：DP on fold train 段 1min ──────────────────────────────────
        ts_tr, r_tr = load_universe_ts(fold, SIGNALS_DIR, "train")
        res = solve_dh(r_tr, DELTA, H, cost_per_side=COST_PER_SIDE_TAKER, exposure=1.0)
        t_1min = np.asarray(res["targets"], dtype=int)          # per-bar -1/0/1
        rep = replay_1x(t_1min.astype(np.float64), r_tr, COST_PER_SIDE_TAKER)
        assert abs(rep["net"] - res["value"]) < 1e-8, \
            f"{fold} demo 重放 ≠ DP value（{rep['net']} vs {res['value']}）"

        ts_1min = pd.to_datetime(ts_tr).to_numpy().astype("datetime64[ns]").astype(np.int64)
        # bar t 的 demo = oracle 在 bar_close(t) 在力的目標（backward lookup）
        pos_idx = np.searchsorted(ts_1min, bar_close, side="right") - 1
        in_tr = pos_idx >= 0
        # bar_close 超出 train 段尾端 → 無 demo
        in_tr &= bar_close <= ts_1min[-1]
        demo = np.full(len(cache), -1, dtype=np.int8)
        demo[in_tr] = (t_1min[pos_idx[in_tr]] + 1).astype(np.int8)  # 0/1/2

        # 覆蓋率檢查（train 段 bar：cache Date < valid_start 且 close 未出界）
        tr_bars = (bar_ts < np.datetime64(sp["valid_start"])) \
            & (bar_ts >= pd.to_datetime(ts_tr).min().to_datetime64())
        cover = float((demo[tr_bars] >= 0).mean())
        assert cover > 0.99, f"{fold} demo 覆蓋率過低：{cover:.4f}"

        # ── σ̂：train-only 擬合、全 cache 預測 ───────────────────────────────
        fit_mask = (bar_ts < np.datetime64(sp["valid_start"])) & np.isfinite(y_mag)
        fit_mask[:WARMUP_BARS] = False
        reg = HistGradientBoostingRegressor(**GBDT_KW)
        reg.fit(X_all[fit_mask], y_mag[fit_mask])
        sigma = reg.predict(X_all).astype(np.float64)
        sigma = np.clip(sigma, 0.0, None)
        sigma_bar = float(np.median(sigma[fit_mask])) or 1.0

        out = pd.DataFrame({
            "ts": bar_ts,
            "demo_action": demo,
            "sigma_hat": sigma.astype(np.float32),
            "sigma_bar": np.float32(sigma_bar),
        })
        path = REPO_ROOT / "Datas" / f"s2_demo_{fold}.parquet"
        out.to_parquet(path, index=False)
        long_share = float((demo[tr_bars] == 2).mean())
        print(f"  {fold}: DP net {res['value']*1e4:+.1f} bps（train 段）"
              f" trades {int((np.abs(np.diff(t_1min)) > 0).sum())}"
              f" | demo cover {cover:.4f} long_share {long_share:.3f}"
              f" | σ̄ {sigma_bar:.6f} | → {path.name} ({time.time() - t0:.0f}s)",
              flush=True)


if __name__ == "__main__":
    main()
