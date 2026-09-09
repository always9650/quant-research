#!/usr/bin/env python
"""Stage 5 §2 — 成本倍數 demo 標籤生成器（36 臂）。

spec：autoresearch/btcusdt_1min_mcts_oracle/PROMPT_stage5_costmult_demo.md（預註冊）。

36 臂 = 3 出場定義（first_touch / mfe / horizon_end）× 4 (Δ,W)
（d1W60 / d1W300 / d15W4 / d15W20）× n ∈ {2,3,5}；障礙 B = n × 14bp RT。

座標：gap-zeroed 1× 報酬的 additive 前綴和 S（與 replay_1x 單利會計同座標）；
Close 判定。15min block = per-segment reduceat（段首對齊，沿 s2_make_demo 前例）。

路徑構造：貪婪順序掃描——bar t 觸發 → 填 [t, exit) → 跳至 exit；未觸發 → t+1。
出場 bar 可立即再評估（允許直接翻倉，legs=2 由 replay 記帳）。
構造保證：每段 gross ≥ B（G0 sanity assert 依據）。

輸出：Datas/s5_labels_{fold}_{split}_d{Δ}.parquet
  欄 ts + 18 標籤欄 {ft|mfe|he}_W{W}_n{n}（int8 ∈ {-1,0,+1}）。

**ext 模式（well_cap1 I0-b 預註冊，flag-gated）**：給 `--n-list` 即進 ext 模式，
輸出改寫 `Datas/s5_labels_ext_{fold}_{split}_d{Δ}.parquet`——預設值不動、
**既有 cache 永不覆蓋**。`--deltas` 可限定只算需要的決策格（預設仍 1 15）。

執行（repo root）：
  uv run python tools/mcts_oracle/s5_costmult_labels.py --folds F1 F2 F3 F4
  uv run python tools/mcts_oracle/s5_costmult_labels.py --n-list 2 3 5 8 --deltas 1
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from tools.mcts_oracle.dh_grid_scan import SIGNALS_DIR, COST_PER_SIDE_TAKER  # noqa: E402
from tools.mcts_oracle.dh_ce_probe import load_universe_ts  # noqa: E402

COST_RT = 2.0 * COST_PER_SIDE_TAKER          # 14 bps 來回
N_LIST = (2, 3, 5)
EXITS = ("ft", "mfe", "he")
# (delta, W)：Δ=1 → W in 1min bars；Δ=15 → W in 15min blocks（wall-clock 60/300min）
DW_GRID = {1: (60, 300), 15: (4, 20)}
CHUNK = 65536


def block_reduce(r: np.ndarray, ts: np.ndarray, delta: int):
    """per-segment 段首對齊 block 化（沿 s2_make_demo reduceat 前例）。"""
    if delta == 1:
        return ts, np.asarray(r, dtype=np.float64)
    R = np.add.reduceat(np.asarray(r, dtype=np.float64),
                        np.arange(0, len(r), delta))
    return ts[::delta], R


def _windows(A: np.ndarray, W: int) -> np.ndarray:
    """回傳 (n, W) 視窗視圖：row t = A[t .. t+W-1]，尾端以 A[-1] 填充。

    填充值 = 真實末元素 → 不產生新極值/新觸障，argmax 首現必落真實區。
    """
    Apad = np.concatenate([A, np.full(W - 1, A[-1], dtype=A.dtype)])
    return sliding_window_view(Apad, W)


def scan_exits(r: np.ndarray, W: int, B: float) -> dict:
    """對每個 entry bar t 計算三種出場定義的觸發方向與出場 bar（絕對索引）。

    座標：S[k] = Σ_{i<k} r[i]；窗 (t, t+W] 的值 = A[t..t+W-1] − S[t]，
    A[i] = S[i+1]。回傳 dict of (dir, exit) int arrays（dir=0 → 不進場）。
    """
    n = len(r)
    S = np.concatenate([[0.0], np.cumsum(np.asarray(r, dtype=np.float64))])
    A = S[1:]
    V = _windows(A, W)

    ft_dir = np.zeros(n, dtype=np.int8)
    ft_exit = np.zeros(n, dtype=np.int64)
    mfe_dir = np.zeros(n, dtype=np.int8)
    mfe_exit = np.zeros(n, dtype=np.int64)

    for t0 in range(0, n, CHUNK):
        t1 = min(t0 + CHUNK, n)
        v = V[t0:t1]                                  # (m, W) view
        d = v - S[t0:t1, None]                        # excursion D_u
        up = d >= B
        dn = d <= -B
        up_any = up.any(axis=1)
        dn_any = dn.any(axis=1)
        up_i = up.argmax(axis=1)                      # 首次 up-touch（窗內 offset）
        dn_i = dn.argmax(axis=1)

        # first_touch：先碰哪邊算哪邊
        both = up_any & dn_any
        pick_up = (up_any & ~dn_any) | (both & (up_i < dn_i))
        pick_dn = (dn_any & ~up_any) | (both & (dn_i < up_i))
        idx = np.arange(t0, t1)
        ft_dir[idx[pick_up]] = 1
        ft_dir[idx[pick_dn]] = -1
        ft_exit[idx[pick_up]] = idx[pick_up] + 1 + up_i[pick_up]
        ft_exit[idx[pick_dn]] = idx[pick_dn] + 1 + dn_i[pick_dn]

        # mfe：較大有利波動方向，出場於該向極值首現
        mx = d.max(axis=1)
        mn = d.min(axis=1)
        up_exc = mx
        dn_exc = -mn
        pick_up_m = (up_exc >= B) & (up_exc > dn_exc)
        pick_dn_m = (dn_exc >= B) & (dn_exc > up_exc)   # 平手 → 0
        mfe_dir[idx[pick_up_m]] = 1
        mfe_dir[idx[pick_dn_m]] = -1
        mfe_exit[idx[pick_up_m]] = idx[pick_up_m] + 1 + d.argmax(axis=1)[pick_up_m]
        mfe_exit[idx[pick_dn_m]] = idx[pick_dn_m] + 1 + d.argmin(axis=1)[pick_dn_m]

    # horizon_end：t+W ≤ n 才有效；|D| ≥ B → sign
    he_dir = np.zeros(n, dtype=np.int8)
    he_exit = np.zeros(n, dtype=np.int64)
    tmax = n - W + 1          # t + W ≤ n（段末 bar 收盤判定，含 t = n−W）
    if tmax > 0:
        t_arr = np.arange(tmax)
        D_end = A[t_arr + W - 1] - S[t_arr]
        he_dir[:tmax] = np.where(D_end >= B, 1, np.where(D_end <= -B, -1, 0))
        he_exit[:tmax] = t_arr + W

    return {"ft": (ft_dir, ft_exit), "mfe": (mfe_dir, mfe_exit),
            "he": (he_dir, he_exit)}


def greedy_path(trig_dir: np.ndarray, exit_idx: np.ndarray) -> np.ndarray:
    """貪婪掃描：觸發 → 填 [t, exit) → 跳至 exit；未觸發 → t+1。"""
    n = len(trig_dir)
    tgt = np.zeros(n, dtype=np.int8)
    dirs = trig_dir.tolist()
    exits = exit_idx.tolist()
    t = 0
    while t < n:
        d = dirs[t]
        if d != 0:
            e = exits[t]
            tgt[t:e] = d
            t = e
        else:
            t += 1
    return tgt


def build_labels(r: np.ndarray, delta: int,
                 n_list: tuple[int, ...] = N_LIST) -> dict[str, np.ndarray]:
    """回傳 {col_name: target array}（|W|×|n|×3 欄；grid 已 block 化的 r）。"""
    out = {}
    for W in DW_GRID[delta]:
        for n_mult in n_list:
            B = n_mult * COST_RT
            ex = scan_exits(r, W, B)
            for name in EXITS:
                out[f"{name}_W{W}_n{n_mult}"] = greedy_path(*ex[name])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", nargs="+", default=["F1", "F2", "F3", "F4"])
    ap.add_argument("--splits", nargs="+", default=["train", "valid"])
    ap.add_argument("--n-list", nargs="+", type=int, default=None,
                    help="覆寫 n 網格；一旦給定即進 ext 模式（輸出 s5_labels_ext_*，"
                         "既有 cache 不覆蓋）")
    ap.add_argument("--deltas", nargs="+", type=int, default=[1, 15],
                    choices=[1, 15])
    args = ap.parse_args()

    ext = args.n_list is not None
    n_list = tuple(args.n_list) if ext else N_LIST
    prefix = "s5_labels_ext" if ext else "s5_labels"

    for fold in args.folds:
        for split in args.splits:
            ts, r = load_universe_ts(fold, SIGNALS_DIR, split)
            for delta in args.deltas:
                t0 = time.time()
                ts_g, r_g = block_reduce(r, ts, delta)
                cols = build_labels(r_g, delta, n_list)
                df = pd.DataFrame({"ts": ts_g, **cols})
                path = (REPO_ROOT / "Datas"
                        / f"{prefix}_{fold}_{split}_d{delta}.parquet")
                df.to_parquet(path, index=False)
                cov = {k: float((v != 0).mean()) for k, v in cols.items()}
                cov_rng = (min(cov.values()), max(cov.values()))
                print(f"  {fold}/{split} d{delta}: {len(df)} bars, "
                      f"{len(cols)} cols, "
                      f"coverage {cov_rng[0]:.3f}~{cov_rng[1]:.3f} "
                      f"→ {path.name} ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
