#!/usr/bin/env python
"""Stage 5 §3 — G0（sanity 重放）+ G1（jitter 真 gate）裁決儀。

spec：PROMPT_stage5_costmult_demo.md（預註冊；kill 判準 K1/K2 執行前寫死）。

只消費 s5_costmult_labels.py 物化的 parquet（重算 r 後 assert ts 對齊），
保證裁決對象 = 物化標籤。重放核心複用 dh_constrained_dp.replay_1x/jitter_replay。

G0：replay_1x（含段末平倉、含成本）；assert 每段（同號連續 run）gross ≥ B − 1e-9。
G1：(a) 整體平移 j∈{1,2,5,10}；(b) 逐段隨機 jitter（進出場各自
    d~DiscreteUniform{0..j}，j∈{2,5,10}，50 draws seed 0..49，段重疊後段進場
    優先覆寫、長度 ≤0 段剔除）；(c) 漏段 x%∈{10,25,50}，50 draws。
Kill：K1 = 任一 valid fold net(j=1) ≤ 0；K2 = pooled valid segjit j=2 mean ≤ 0。

輸出：
  autoresearch/btcusdt_1min_mcts_oracle/reports/stage5_g0g1.tsv       — 主表
  autoresearch/btcusdt_1min_mcts_oracle/reports/stage5_g1_jitter.tsv  — (b)(c) 曲線
  stdout — 36 臂存活名單（K1 ∩ K2）

執行（repo root）：
  uv run python tools/mcts_oracle/s5_g01_replay.py
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from tools.mcts_oracle.dh_constrained_dp import replay_1x, jitter_replay, segments  # noqa: E402
from tools.mcts_oracle.dh_grid_scan import SIGNALS_DIR, COST_PER_SIDE_TAKER  # noqa: E402
from tools.mcts_oracle.dh_ce_probe import load_universe_ts  # noqa: E402
from tools.mcts_oracle.s5_costmult_labels import block_reduce, COST_RT, DW_GRID  # noqa: E402

REPORTS = REPO_ROOT / "autoresearch" / "btcusdt_1min_mcts_oracle" / "reports"
FOLDS = ("F1", "F2", "F3", "F4")
SPLITS = ("train", "valid")
SHIFT_J = (1, 2, 5, 10)
SEGJIT_J = (2, 5, 10)
DROP_X = (0.10, 0.25, 0.50)
N_DRAWS = 50


def seg_runs(t: np.ndarray) -> list[tuple[int, int, float]]:
    """非零同號連續 run 列表 [(start, length, sign)]。"""
    return [(s, l, v) for s, l, v in segments(t) if v != 0.0]


def rebuild(runs, delays_in, delays_out, n, keep=None) -> np.ndarray:
    """依 run 順序重建 target：進出場各自延遲；後段進場優先覆寫；keep=漏段遮罩。"""
    t = np.zeros(n, dtype=np.float64)
    for i, (s, l, v) in enumerate(runs):
        if keep is not None and not keep[i]:
            continue
        s2 = s + int(delays_in[i])
        e2 = min(s + l + int(delays_out[i]), n)
        if s2 < e2:
            t[s2:e2] = v
    return t


def segjit_nets(t: np.ndarray, r: np.ndarray, j: int) -> np.ndarray:
    runs = seg_runs(t)
    n = len(t)
    nets = np.empty(N_DRAWS)
    for d in range(N_DRAWS):
        rng = np.random.default_rng([5, j, d])
        di = rng.integers(0, j + 1, size=len(runs))
        do = rng.integers(0, j + 1, size=len(runs))
        nets[d] = replay_1x(rebuild(runs, di, do, n), r, COST_PER_SIDE_TAKER)["net"]
    return nets


def drop_nets(t: np.ndarray, r: np.ndarray, x: float) -> np.ndarray:
    runs = seg_runs(t)
    n = len(t)
    zeros = np.zeros(len(runs))
    nets = np.empty(N_DRAWS)
    for d in range(N_DRAWS):
        rng = np.random.default_rng([9, int(x * 100), d])
        keep = rng.random(len(runs)) >= x
        nets[d] = replay_1x(rebuild(runs, zeros, zeros, n, keep), r,
                            COST_PER_SIDE_TAKER)["net"]
    return nets


def main():
    t_start = time.time()
    g0_rows, jit_rows = [], []

    for fold in FOLDS:
        for split in SPLITS:
            ts, r = load_universe_ts(fold, SIGNALS_DIR, split)
            for delta in (1, 15):
                ts_g, r_g = block_reduce(r, ts, delta)
                path = REPO_ROOT / "Datas" / f"s5_labels_{fold}_{split}_d{delta}.parquet"
                df = pd.read_parquet(path)
                assert len(df) == len(ts_g) and \
                    (pd.to_datetime(df["ts"]).to_numpy() == ts_g).all(), \
                    f"{path.name} ts 與重算 grid 不對齊"
                S = np.concatenate([[0.0], np.cumsum(r_g)])

                for col in [c for c in df.columns if c != "ts"]:
                    exit_name, w_s, n_s = col.split("_")
                    W, n_mult = int(w_s[1:]), int(n_s[1:])
                    B = n_mult * COST_RT
                    arm = f"{exit_name}_d{delta}W{W}_n{n_mult}"
                    t = df[col].to_numpy(np.float64)

                    # ── G0 ────────────────────────────────────────────────
                    rep = replay_1x(t, r_g, COST_PER_SIDE_TAKER)
                    runs = seg_runs(t)
                    if runs:
                        seg_gross = np.array(
                            [v * (S[s + l] - S[s]) for s, l, v in runs])
                        assert seg_gross.min() >= B - 1e-9, \
                            f"{arm} {fold}/{split} 段 gross {seg_gross.min():.6f} < B={B}"
                        seg_len_med = float(np.median([l for _, l, _ in runs]))
                        seg_gross_med = float(np.median(seg_gross))
                        long_share = float(np.mean([v > 0 for _, _, v in runs]))
                    else:
                        seg_len_med = seg_gross_med = long_share = float("nan")

                    # ── G1(a) 整體平移 ────────────────────────────────────
                    net_j = {j: jitter_replay(t, r_g, j, COST_PER_SIDE_TAKER)
                             for j in SHIFT_J}

                    g0_rows.append(dict(
                        arm=arm, exit=exit_name, delta=delta, W=W, n=n_mult,
                        fold=fold, split=split, n_bars=len(t),
                        n_seg=len(runs),
                        coverage=round(float((t != 0).mean()), 4),
                        seg_len_med=seg_len_med,
                        seg_gross_med_bp=round(seg_gross_med * 1e4, 2)
                        if runs else float("nan"),
                        long_share=round(long_share, 3) if runs else float("nan"),
                        gross_bps=round(rep["gross"] * 1e4, 1),
                        net0_bps=round(rep["net"] * 1e4, 1),
                        total_legs=int(rep["total_legs"]),
                        **{f"net_j{j}_bps": round(v * 1e4, 1)
                           for j, v in net_j.items()},
                    ))

                    # ── G1(b)(c) ─────────────────────────────────────────
                    row = dict(arm=arm, fold=fold, split=split)
                    for j in SEGJIT_J:
                        nets = segjit_nets(t, r_g, j)
                        row[f"segjit_j{j}_mean_bps"] = round(float(nets.mean()) * 1e4, 1)
                        row[f"segjit_j{j}_p10_bps"] = round(
                            float(np.percentile(nets, 10)) * 1e4, 1)
                    for x in DROP_X:
                        nets = drop_nets(t, r_g, x)
                        row[f"drop{int(x * 100)}_mean_bps"] = round(
                            float(nets.mean()) * 1e4, 1)
                    jit_rows.append(row)
            print(f"[{fold}/{split}] done ({time.time() - t_start:.0f}s)", flush=True)

    g0 = pd.DataFrame(g0_rows)
    jit = pd.DataFrame(jit_rows)
    REPORTS.mkdir(parents=True, exist_ok=True)
    g0.to_csv(REPORTS / "stage5_g0g1.tsv", sep="\t", index=False)
    jit.to_csv(REPORTS / "stage5_g1_jitter.tsv", sep="\t", index=False)

    # ── 存活裁決（K1 ∩ K2，預註冊）──────────────────────────────────────
    va = g0[g0["split"] == "valid"]
    jv = jit[jit["split"] == "valid"]
    print("\n=== G1 survival (K1: all valid folds net(j=1)>0; "
          "K2: pooled valid segjit j2 mean>0) ===")
    survivors = []
    for arm in sorted(g0["arm"].unique()):
        k1_nets = va[va["arm"] == arm]["net_j1_bps"]
        k1 = len(k1_nets) == 4 and (k1_nets > 0).all()
        k2_val = jv[jv["arm"] == arm]["segjit_j2_mean_bps"].sum()
        k2 = k2_val > 0
        status = "SURVIVE" if (k1 and k2) else "KILL"
        if k1 and k2:
            survivors.append(arm)
        print(f"  {arm:<22} K1={'P' if k1 else 'F'}"
              f"(min {k1_nets.min():+.1f}) K2={'P' if k2 else 'F'}"
              f"(pooled {k2_val:+.1f}) → {status}")
    print(f"\nsurvivors: {len(survivors)}/36 → {survivors}")
    print(f"total {time.time() - t_start:.0f}s")


if __name__ == "__main__":
    main()
