#!/usr/bin/env python
"""Stage 6 §2-B — Track B 形狀約束延伸臂標籤生成器（36 臂）。

spec：autoresearch/btcusdt_1min_mcts_oracle/PROMPT_stage6_ta_demo.md（預註冊）。

基底 = 既有 Datas/s5_labels_{fold}_{split}_d{Δ}.parquet 之
{he, mfe} × {d1W300, d1W60, d15W20} × n ∈ {3, 5}。

形狀濾波（κ 單參數）：段內方向化路徑 vD 的 running drawdown ≤ κ·B → 保留；
否則遮罩（=2）。mfe 臂另加平坦區：出場極值 bar e 前後 m 格
|v·(D_u − D_e)| ≤ κ·B（κ 固定 0.15）→ 保留；否則遮罩。

格點：he κ ∈ {0.05, 0.15, 0.30}；mfe m ∈ {2, 5, 10}（κ=0.15）。
構造保證：n(1−2κ) > 1 全格點滿足。

輸出：Datas/s6_labels_{fold}_{split}_d{Δ}.parquet
  欄 ts + 臂欄 int8 ∈ {−1, 0, +1, 2=masked}；
  d1 24 欄（he_W{300,60}_n{3,5}_k{005,015,030} + mfe 同構 _m{2,5,10}）、
  d15 12 欄（W20）。重放時 masked→0；G3 教材 masked→bc_weight=0。

執行（repo root）：
  uv run python tools/mcts_oracle/s6_shape_labels.py --folds F1 F2 F3 F4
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

from tools.mcts_oracle.dh_grid_scan import SIGNALS_DIR  # noqa: E402
from tools.mcts_oracle.dh_ce_probe import load_universe_ts  # noqa: E402
from tools.mcts_oracle.dh_constrained_dp import segments  # noqa: E402
from tools.mcts_oracle.s5_costmult_labels import block_reduce, COST_RT  # noqa: E402

KAPPA_GRID = (0.05, 0.15, 0.30)
M_GRID = (2, 5, 10)
MFE_KAPPA = 0.15
N_LIST = (3, 5)
BASE_W = {1: (300, 60), 15: (20,)}
MASK = np.int8(2)


def kappa_tag(k: float) -> str:
    return f"k{int(round(k * 100)):03d}"


def shape_filter(t: np.ndarray, S: np.ndarray, B: float, kappa: float,
                 m: int | None) -> tuple[np.ndarray, dict]:
    """回傳 (濾後標籤 int8 ∈ {−1,0,+1,2}, 統計 dict)。

    t = base 標籤（{−1,0,+1}）；S = additive 前綴和（len n+1）。
    段 [s, e)、方向 v：vD_u = v·(S[u] − S[s])，u ∈ [s+1, e]。
    - 段內逆行：max(running_max(vD) − vD) ≤ κ·B → 保留。
    - m 平坦區（mfe 臂）：u ∈ [max(s+1, e−m), min(n, e+m)]
      max |v·(D_u − D_e)| ≤ κ·B → 保留。
    不滿足 → 全段標 2（masked）。
    """
    n = len(t)
    out = t.astype(np.int8).copy()
    n_seg = n_kept = n_mask_idd = n_mask_flat = 0
    kb = kappa * B
    for s, l, v in segments(t):
        if v == 0.0:
            continue
        n_seg += 1
        e = s + l
        vD = v * (S[s + 1:e + 1] - S[s])
        idd = float(np.max(np.maximum.accumulate(vD) - vD))
        keep = idd <= kb + 1e-12
        if keep and m is not None:
            u0 = max(s + 1, e - m)
            u1 = min(n, e + m)
            De = S[e] - S[s]
            win = v * (S[u0:u1 + 1] - S[s]) - v * De
            if float(np.max(np.abs(win))) > kb + 1e-12:
                keep = False
                n_mask_flat += 1
        elif not keep:
            n_mask_idd += 1
        if keep:
            n_kept += 1
        else:
            out[s:e] = MASK
    return out, dict(n_seg=n_seg, n_kept=n_kept,
                     n_mask_idd=n_mask_idd, n_mask_flat=n_mask_flat)


def build(fold: str, split: str, delta: int) -> pd.DataFrame:
    ts, r = load_universe_ts(fold, SIGNALS_DIR, split)
    ts_g, r_g = block_reduce(r, ts, delta)
    base = pd.read_parquet(
        REPO_ROOT / "Datas" / f"s5_labels_{fold}_{split}_d{delta}.parquet")
    assert len(base) == len(ts_g) and \
        (pd.to_datetime(base["ts"]).to_numpy() == ts_g).all(), \
        f"s5_labels d{delta} ts 與重算 grid 不對齊"
    S = np.concatenate([[0.0], np.cumsum(r_g)])
    cols = {"ts": ts_g}
    stats = []
    for W in BASE_W[delta]:
        for n_mult in N_LIST:
            B = n_mult * COST_RT
            for exit_name, grid, fixed_kappa in (
                    ("he", KAPPA_GRID, None), ("mfe", M_GRID, MFE_KAPPA)):
                t = base[f"{exit_name}_W{W}_n{n_mult}"].to_numpy(np.int8)
                for g in grid:
                    if exit_name == "he":
                        kappa, m, tag = g, None, kappa_tag(g)
                    else:
                        kappa, m, tag = fixed_kappa, int(g), f"m{g}"
                    col = f"{exit_name}_W{W}_n{n_mult}_{tag}"
                    out, st = shape_filter(t, S, B, kappa, m)
                    cols[col] = out
                    stats.append(dict(col=col, **st))
    df = pd.DataFrame(cols)
    for st in stats:
        print(f"    {fold}/{split} d{delta} {st['col']}: "
              f"seg {st['n_seg']} → kept {st['n_kept']} "
              f"(idd-mask {st['n_mask_idd']}, flat-mask {st['n_mask_flat']})",
              flush=True)
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", nargs="+", default=["F1", "F2", "F3", "F4"])
    ap.add_argument("--splits", nargs="+", default=["train", "valid"])
    args = ap.parse_args()
    for fold in args.folds:
        for split in args.splits:
            for delta in (1, 15):
                t0 = time.time()
                df = build(fold, split, delta)
                path = (REPO_ROOT / "Datas"
                        / f"s6_labels_{fold}_{split}_d{delta}.parquet")
                df.to_parquet(path, index=False)
                print(f"  {fold}/{split} d{delta}: {len(df)} bars × "
                      f"{len(df.columns) - 1} arms → {path.name} "
                      f"({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
