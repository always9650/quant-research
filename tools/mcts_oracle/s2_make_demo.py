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

Stage 4（h-sweep）：`--h-list 60 120 240` 把 min-hold 參數化（Δ 固定 15），輸出
  Datas/s4_demo_{fold}_h{h}.parquet（同 schema；σ̂ per-fold 只擬合一次共用）。
h=15（預設）保持 Stage 2 檔名與行為完全不變。

Stage 4 p3（Δ=1 加測）：`--delta 1` 切至 1MIN cache（BTCUSDT_1min_v5.npy），
  demo 逐 1min bar 對齊（bar_close = ts+1min）、換倉間隔 assert 改 ≥ h/Δ bars，
  輸出 Datas/s4_demo_{fold}_d1_h{h}.parquet。--delta 15（預設）行為完全不變。

內建 asserts：
  - demo 1min 展開重放 net ≡ DP value（1e-8；Stage 1 不變量）
  - demo_action 覆蓋率（train 段 bar 對齊率 > 99%）
  - Stage 4 加：15min demo 換倉間隔中位 ≥ h/15 bars（慢頻帶自證）；
    fold valid 段同 cell DP net 與 premium_dh_grid.tsv 逐列吻合
    （L-S3-03 自洽義務；grid 無該 cell（h120）時跳過交叉列、僅 DP 自洽）

執行（repo root）：
  uv run python tools/mcts_oracle/s2_make_demo.py --folds F3 F4                # Stage 2 原樣
  uv run python tools/mcts_oracle/s2_make_demo.py --folds F3 --h-list 60 120 240  # Stage 4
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
GRID_TSV = REPO_ROOT / "autoresearch" / "btcusdt_1min_mcts_oracle" / "reports" / "premium_dh_grid.tsv"
CACHE_NPY = REPO_ROOT / "Datas" / "BTCUSDT_15min_v5.npy"
WARMUP_BARS = 1440          # v5 warmup（15min bars）；σ̂ train 擬合跳過
GBDT_KW = dict(max_iter=250, learning_rate=0.1, max_depth=None,
               max_leaf_nodes=63, l2_regularization=1.0,
               early_stopping=True, validation_fraction=0.1, random_state=0)
FOLD_SPECS = REPO_ROOT / "autoresearch" / "btcusdt_1min_mcts_oracle" / "wf_folds.json"


def load_cache(cache_npy: Path = CACHE_NPY) -> pd.DataFrame:
    cols = cache_npy.with_suffix(".txt").read_text().split()
    arr = np.load(cache_npy, allow_pickle=True)
    df = pd.DataFrame(arr, columns=cols)
    df["Date"] = pd.to_datetime(df["Date"].astype(np.int64), unit="s")
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", nargs="+", default=["F3", "F4"])
    ap.add_argument("--h-list", nargs="+", type=int, default=[H],
                    help="min-hold（分鐘）列表；預設 [15] = Stage 2 原行為。"
                         "非 15 → 輸出 s4_demo_{fold}_h{h}.parquet")
    ap.add_argument("--delta", type=int, default=DELTA, choices=[1, 15],
                    help="決策粒度 Δ（分鐘）；15=Stage 2/4 原行為（15min cache），"
                         "1=Stage 4 p3（1MIN cache，輸出 s4_demo_{fold}_d1_h{h}.parquet）")
    args = ap.parse_args()

    import json
    delta = args.delta
    cache_npy = (CACHE_NPY if delta == 15
                 else REPO_ROOT / "Datas" / "BTCUSDT_1min_v5.npy")
    specs = json.loads(FOLD_SPECS.read_text())["folds"]
    grid = pd.read_csv(GRID_TSV, sep="\t") if GRID_TSV.exists() else None
    cache = load_cache(cache_npy)
    bar_ts = pd.to_datetime(cache["Date"]).to_numpy().astype("datetime64[ns]")
    bar_close = (bar_ts + np.timedelta64(delta, "m")).astype(np.int64)
    feat_cols = [c for c in cache.columns if c not in NON_FEAT]
    X_all = cache[feat_cols].to_numpy(np.float32)
    close = cache["Close"].to_numpy(np.float64)
    y_mag = np.abs(np.concatenate([close[1:] / close[:-1] - 1.0, [np.nan]]))

    for fold in args.folds:
        t0 = time.time()
        sp = specs[fold]

        # ── σ̂：train-only 擬合、全 cache 預測（per fold 一次，跨 h 共用）─────
        fit_mask = (bar_ts < np.datetime64(sp["valid_start"])) & np.isfinite(y_mag)
        fit_mask[:WARMUP_BARS] = False
        reg = HistGradientBoostingRegressor(**GBDT_KW)
        reg.fit(X_all[fit_mask], y_mag[fit_mask])
        sigma = reg.predict(X_all).astype(np.float64)
        sigma = np.clip(sigma, 0.0, None)
        sigma_bar = float(np.median(sigma[fit_mask])) or 1.0

        ts_tr, r_tr = load_universe_ts(fold, SIGNALS_DIR, "train")
        ts_1min = pd.to_datetime(ts_tr).to_numpy().astype("datetime64[ns]").astype(np.int64)

        for h in args.h_list:
            # ── demo：DP on fold train 段 1min（min-hold = h 分鐘）──────────
            res = solve_dh(r_tr, delta, h, cost_per_side=COST_PER_SIDE_TAKER, exposure=1.0)
            t_1min = np.asarray(res["targets"], dtype=int)          # per-bar -1/0/1
            rep = replay_1x(t_1min.astype(np.float64), r_tr, COST_PER_SIDE_TAKER)
            assert abs(rep["net"] - res["value"]) < 1e-8, \
                f"{fold} h{h} demo 重放 ≠ DP value（{rep['net']} vs {res['value']}）"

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
            assert cover > 0.99, f"{fold} h{h} demo 覆蓋率過低：{cover:.4f}"

            # ── Stage 4 自洽①：15min demo 換倉間隔中位 ≥ h/15 bars ──────────
            d_tr = demo[tr_bars].astype(int)
            d_tr = d_tr[d_tr >= 0]          # sentinel 排除（cover>0.99，邊界少量）
            chg = np.flatnonzero(np.diff(d_tr) != 0)
            gaps = np.diff(chg)
            gap_med = float(np.median(gaps)) if len(gaps) else float("inf")
            assert gap_med >= h / delta, \
                f"{fold} h{h} 換倉間隔中位 {gap_med:.1f} bars < h/Δ={h / delta:.0f}"

            # ── Stage 4 自洽②：fold valid 段同 cell DP net vs premium_dh_grid ─
            grid_note = "grid_cell_absent"
            if grid is not None:
                row = grid[(grid["fold"] == fold) & (grid["delta"] == delta)
                           & (grid["h"] == h)]
                if len(row):
                    ts_va, r_va = load_universe_ts(fold, SIGNALS_DIR, "valid")
                    res_va = solve_dh(r_va, delta, h,
                                      cost_per_side=COST_PER_SIDE_TAKER, exposure=1.0)
                    ref = float(row["net_total_bps"].iloc[0])
                    got = res_va["value"] * 1e4
                    assert abs(got - ref) <= max(1.0, abs(ref) * 1e-4), \
                        f"{fold} h{h} valid DP net {got:.1f} ≠ grid {ref:.1f}"
                    grid_note = f"grid_match({got:.0f}bps)"

            out = pd.DataFrame({
                "ts": bar_ts,
                "demo_action": demo,
                "sigma_hat": sigma.astype(np.float32),
                "sigma_bar": np.float32(sigma_bar),
            })
            if delta != 15:
                name = f"s4_demo_{fold}_d{delta}_h{h}.parquet"
            else:
                name = (f"s2_demo_{fold}.parquet" if h == H
                        else f"s4_demo_{fold}_h{h}.parquet")
            path = REPO_ROOT / "Datas" / name
            out.to_parquet(path, index=False)
            long_share = float((demo[tr_bars] == 2).mean())
            print(f"  {fold} h{h}: DP net {res['value']*1e4:+.1f} bps（train 段）"
                  f" trades {int((np.abs(np.diff(t_1min)) > 0).sum())}"
                  f" | demo cover {cover:.4f} long_share {long_share:.3f}"
                  f" gap_med {gap_med:.0f} bars | {grid_note}"
                  f" | σ̄ {sigma_bar:.6f} | → {path.name} ({time.time() - t0:.0f}s)",
                  flush=True)


if __name__ == "__main__":
    main()
