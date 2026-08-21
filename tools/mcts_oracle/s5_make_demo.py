#!/usr/bin/env python
"""Stage 5 §8 — G3 demo 物化：s5 成本倍數標籤 → env-grid demo parquet（+ bc_weight）。

spec：PROMPT_stage5_costmult_demo.md §8（預註冊）。

映射逐字沿 s2_make_demo Δ=1 慣例：demo_action[cache bar t] = 標籤在
bar_close(t) = ts_t + Δmin 的 backward lookup（searchsorted right − 1）；
train 段以外 sentinel -1。

bc_weight（§8 公式）：方向 bar w=1；轉折鄰域 ±turn_window bar 內 0 類 w=1；
其餘 0 類 w0 = clip((zero_ratio×n_dir − n_near0)/n_far0, 0.01, 1.0)
——cap 1.0 = 只降權不升權（0 類為少數的臂自動退化為全 1 = Stage 4 配方）。

σ̂ 欄：schema 相容用（G3 config enable_pnl_shaping=false 不讀）；有既存同
(fold,Δ) s4 demo 時以 ts join 沿用，否則填 sigma_hat=0 / sigma_bar=1。

輸出：Datas/s5_demo_{fold}_{exit}_d{Δ}W{W}_n{n}.parquet
  欄 ts / demo_action / sigma_hat / sigma_bar / bc_weight

執行（repo root）：
  uv run python tools/mcts_oracle/s5_make_demo.py --arm he_W300_n3 --fold F3 --delta 1
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from tools.mcts_oracle.dh_grid_scan import SIGNALS_DIR  # noqa: E402
from tools.mcts_oracle.dh_ce_probe import load_universe_ts  # noqa: E402
from tools.mcts_oracle.s2_make_demo import load_cache  # noqa: E402
from tools.mcts_oracle.s5_costmult_labels import block_reduce  # noqa: E402

import json  # noqa: E402

FOLD_SPECS = REPO_ROOT / "autoresearch" / "btcusdt_1min_mcts_oracle" / "wf_folds.json"


def bc_weights(t: np.ndarray, zero_ratio: float, turn_window: int) -> np.ndarray:
    """§8 加權公式。t ∈ {-1,0,+1} 標籤路徑 → per-bar float32 權重。"""
    w = np.ones(len(t), dtype=np.float32)
    zero = t == 0
    n_dir = int((~zero).sum())
    if not zero.any() or n_dir == 0:
        return w
    chg = np.flatnonzero(np.diff(t) != 0) + 1          # 轉折點（含出入 0 類）
    if len(chg):
        pos = np.arange(len(t))
        i = np.searchsorted(chg, pos)
        d_next = np.where(i < len(chg), chg[np.minimum(i, len(chg) - 1)] - pos,
                          np.iinfo(np.int64).max)
        d_prev = np.where(i > 0, pos - chg[np.maximum(i - 1, 0)],
                          np.iinfo(np.int64).max)
        near = np.minimum(d_next, d_prev) <= turn_window
    else:
        near = np.zeros(len(t), dtype=bool)
    near0 = zero & near
    far0 = zero & ~near
    n_far0 = int(far0.sum())
    if n_far0:
        w0 = float(np.clip((zero_ratio * n_dir - near0.sum()) / n_far0, 0.01, 1.0))
        w[far0] = w0
    print(f"  [weights] n_dir {n_dir} n_near0 {int(near0.sum())} "
          f"n_far0 {n_far0} → w0 {w[far0][0] if n_far0 else 1.0:.4f}")
    return w


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, help="標籤欄名，如 he_W300_n3")
    ap.add_argument("--fold", required=True)
    ap.add_argument("--delta", type=int, choices=[1, 15], required=True)
    ap.add_argument("--zero-ratio", type=float, default=1.0)
    ap.add_argument("--turn-window", type=int, default=2)
    args = ap.parse_args()

    spec = json.loads(FOLD_SPECS.read_text())["folds"][args.fold]
    cache_npy = (REPO_ROOT / "Datas" / "BTCUSDT_1min_v5.npy" if args.delta == 1
                 else REPO_ROOT / "Datas" / "BTCUSDT_15min_v5.npy")
    cache = load_cache(cache_npy)
    bar_ts = pd.to_datetime(cache["Date"]).to_numpy().astype("datetime64[ns]")
    bar_close = (bar_ts + np.timedelta64(args.delta, "m")).astype(np.int64)

    # ── 標籤（train 段；grid = universe/block ts）──────────────────────────
    lab = pd.read_parquet(
        REPO_ROOT / "Datas" / f"s5_labels_{args.fold}_train_d{args.delta}.parquet")
    ts_u, r_u = load_universe_ts(args.fold, SIGNALS_DIR, "train")
    ts_g, _ = block_reduce(r_u, ts_u, args.delta)
    assert (pd.to_datetime(lab["ts"]).to_numpy() == ts_g).all(), "label grid 不對齊"
    t_lab = lab[args.arm].to_numpy(int)
    w_lab = bc_weights(t_lab, args.zero_ratio, args.turn_window)
    ts_int = ts_g.astype("datetime64[ns]").astype(np.int64)

    # ── backward lookup（s2_make_demo Δ=1 慣例逐字）────────────────────────
    pos_idx = np.searchsorted(ts_int, bar_close, side="right") - 1
    in_tr = (pos_idx >= 0) & (bar_close <= ts_int[-1])
    demo = np.full(len(cache), -1, dtype=np.int8)
    demo[in_tr] = (t_lab[pos_idx[in_tr]] + 1).astype(np.int8)
    weight = np.ones(len(cache), dtype=np.float32)
    weight[in_tr] = w_lab[pos_idx[in_tr]]

    # ── asserts：train 段覆蓋 + 類分佈一致 ────────────────────────────────
    tr_bars = (bar_ts < np.datetime64(spec["valid_start"])) & \
              (bar_ts >= pd.to_datetime(ts_g.min()).to_datetime64())
    cover = float((demo[tr_bars] >= 0).mean())
    assert cover > 0.99, f"覆蓋率過低 {cover:.4f}"
    d_sh = np.bincount(demo[tr_bars][demo[tr_bars] >= 0], minlength=3) / max(
        1, (demo[tr_bars] >= 0).sum())
    l_sh = np.bincount(t_lab + 1, minlength=3) / len(t_lab)
    assert np.abs(d_sh - l_sh).max() < 0.02, f"類分佈漂移 {d_sh} vs {l_sh}"

    # ── σ̂ 沿用（schema 相容；G3 shaping off 不讀）─────────────────────────
    sigma_hat = np.zeros(len(cache), dtype=np.float32)
    sigma_bar = np.float32(1.0)
    for h in (30, 60, 15, 120, 240):
        suffix = f"d{args.delta}_h{h}" if args.delta == 1 else f"h{h}"
        cand = REPO_ROOT / "Datas" / f"s4_demo_{args.fold}_{suffix}.parquet"
        if cand.exists():
            old = pd.read_parquet(cand, columns=["ts", "sigma_hat", "sigma_bar"])
            assert len(old) == len(cache)
            sigma_hat = old["sigma_hat"].to_numpy(np.float32)
            sigma_bar = np.float32(old["sigma_bar"].iloc[0])
            print(f"  [sigma] reuse {cand.name}")
            break

    exit_name, w_s, n_s = args.arm.split("_")
    name = f"s5_demo_{args.fold}_{exit_name}_d{args.delta}{w_s}_{n_s}.parquet"
    out = pd.DataFrame({
        "ts": bar_ts, "demo_action": demo,
        "sigma_hat": sigma_hat, "sigma_bar": sigma_bar,
        "bc_weight": weight,
    })
    path = REPO_ROOT / "Datas" / name
    out.to_parquet(path, index=False)
    print(f"  {args.fold} {args.arm}: cover {cover:.4f} "
          f"shares S/F/L {d_sh.round(3)} w_range "
          f"[{weight[in_tr].min():.3f},{weight[in_tr].max():.3f}] → {path.name}")


if __name__ == "__main__":
    main()
