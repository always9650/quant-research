#!/usr/bin/env python
"""Stage 6b §9.3 — G3 demo 物化：s6b 4 值教材標籤 → env-grid demo parquet（+ bc_weight）。

spec：PROMPT_stage6b.md §9.3（預註冊 addendum；判準沿 S6 spec §4 凍結原文）。

標籤 {−1, 0, +1, 3}（3 = active-0，壞觸發積極教 0）：
- demo_action = collapse(3→0) 後 +1 → {0, 1, 2}（S/F/L；與 s5_demo 同編碼）。
- bc_weight：t ∈ {−1, +1, 3} → w=1（教材全額；active-0 積極教 0）；
  t = 0（背景）→ S5 §8 降權公式，教材質量計數 n_teach = |{±1, 3}|
  （取代 S5 之 n_dir）；轉折鄰域 ±turn_window bar w=1 沿用——轉折點於
  collapse 後路徑偵測（背景 0 ↔ active-0 邊界 collapse 後同值、非轉折，
  active-0 span 本身已全額，語義一致）。

映射逐字沿 s5_make_demo（bar_close backward lookup、cover>0.99、類分佈
assert——類分佈以 collapse 後三類比對）。σ̂ 欄 schema 相容（G3 config
enable_pnl_shaping=false 不讀）。

輸出：Datas/s6b_demo_{fold}_{armcol}_d{Δ}.parquet
  欄 ts / demo_action / sigma_hat / sigma_bar / bc_weight

**`--labels-path` override（well_cap1 I0-b 預註冊，flag-gated）**：預設沿用
`Datas/s6b_labels_{fold}_train_d{Δ}.parquet`；給定路徑即改讀該檔（ext 標籤），
映射/assert 全部逐字不變。

執行（worktree root）：
  uv run python tools/mcts_oracle/s6b_make_demo.py --arm donch_he_n3_c40 --fold F3 --delta 1
  uv run python tools/mcts_oracle/s6b_make_demo.py --arm demo_he_n8_c40 --fold F3 --delta 1 \
      --labels-path Datas/s6b_labels_ext_F3_train_d1.parquet
"""
from __future__ import annotations

import argparse
import json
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

FOLD_SPECS = REPO_ROOT / "autoresearch" / "btcusdt_1min_mcts_oracle" / "wf_folds.json"


def bc_weights_6b(t4: np.ndarray, zero_ratio: float, turn_window: int) -> np.ndarray:
    """§9.3 加權公式。t4 ∈ {-1,0,+1,3} → per-bar float32 權重。

    教材 bar（±1 與 3=active-0）恆 w=1；僅背景 0 依 S5 §8 公式降權，
    n_teach = 教材 bar 數。轉折於 collapse 後路徑偵測。
    """
    t3 = np.where(t4 == 3, 0, t4).astype(int)
    teach = t4 != 0                                     # ±1 與 3
    zero = ~teach                                       # 背景 0
    w = np.ones(len(t4), dtype=np.float32)
    n_teach = int(teach.sum())
    if not zero.any() or n_teach == 0:
        return w
    chg = np.flatnonzero(np.diff(t3) != 0) + 1          # 轉折點（collapse 後）
    if len(chg):
        pos = np.arange(len(t3))
        i = np.searchsorted(chg, pos)
        d_next = np.where(i < len(chg), chg[np.minimum(i, len(chg) - 1)] - pos,
                          np.iinfo(np.int64).max)
        d_prev = np.where(i > 0, pos - chg[np.maximum(i - 1, 0)],
                          np.iinfo(np.int64).max)
        near = np.minimum(d_next, d_prev) <= turn_window
    else:
        near = np.zeros(len(t3), dtype=bool)
    near0 = zero & near
    far0 = zero & ~near
    n_far0 = int(far0.sum())
    if n_far0:
        w0 = float(np.clip((zero_ratio * n_teach - near0.sum()) / n_far0,
                           0.01, 1.0))
        w[far0] = w0
    print(f"  [weights] n_teach {n_teach} (act0 {int((t4 == 3).sum())}) "
          f"n_near0 {int(near0.sum())} n_far0 {n_far0} → w0 "
          f"{w[far0][0] if n_far0 else 1.0:.4f}")
    return w


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True,
                    help="標籤欄名，如 donch_he_n3_c40")
    ap.add_argument("--fold", required=True)
    ap.add_argument("--delta", type=int, choices=[1, 15], required=True)
    ap.add_argument("--zero-ratio", type=float, default=1.0)
    ap.add_argument("--turn-window", type=int, default=2)
    ap.add_argument("--labels-path", default=None,
                    help="標籤 parquet 覆寫（預設 Datas/s6b_labels_{fold}_train_d{Δ}"
                         ".parquet）；ext 標籤由此接入，映射邏輯不變")
    args = ap.parse_args()

    spec = json.loads(FOLD_SPECS.read_text())["folds"][args.fold]
    cache_npy = (REPO_ROOT / "Datas" / "BTCUSDT_1min_v5.npy" if args.delta == 1
                 else REPO_ROOT / "Datas" / "BTCUSDT_15min_v5.npy")
    cache = load_cache(cache_npy)
    bar_ts = pd.to_datetime(cache["Date"]).to_numpy().astype("datetime64[ns]")
    bar_close = (bar_ts + np.timedelta64(args.delta, "m")).astype(np.int64)

    # ── 標籤（train 段；grid = universe/block ts）──────────────────────────
    lab_path = (Path(args.labels_path) if args.labels_path else
                REPO_ROOT / "Datas" /
                f"s6b_labels_{args.fold}_train_d{args.delta}.parquet")
    if not lab_path.is_absolute():
        lab_path = REPO_ROOT / lab_path
    print(f"  [labels] {lab_path.name}")
    lab = pd.read_parquet(lab_path)
    ts_u, r_u = load_universe_ts(args.fold, SIGNALS_DIR, "train")
    ts_g, _ = block_reduce(r_u, ts_u, args.delta)
    assert (pd.to_datetime(lab["ts"]).to_numpy() == ts_g).all(), "label grid 不對齊"
    t4 = lab[args.arm].to_numpy(int)
    bad = set(np.unique(t4)) - {-1, 0, 1, 3}
    assert not bad, f"標籤值域異常 {bad}"
    t3 = np.where(t4 == 3, 0, t4).astype(int)
    w_lab = bc_weights_6b(t4, args.zero_ratio, args.turn_window)
    ts_int = ts_g.astype("datetime64[ns]").astype(np.int64)

    # ── backward lookup（s5_make_demo 慣例逐字）───────────────────────────
    pos_idx = np.searchsorted(ts_int, bar_close, side="right") - 1
    in_tr = (pos_idx >= 0) & (bar_close <= ts_int[-1])
    demo = np.full(len(cache), -1, dtype=np.int8)
    demo[in_tr] = (t3[pos_idx[in_tr]] + 1).astype(np.int8)
    weight = np.ones(len(cache), dtype=np.float32)
    weight[in_tr] = w_lab[pos_idx[in_tr]]

    # ── asserts：train 段覆蓋 + 類分佈一致（collapse 後三類）─────────────
    tr_bars = (bar_ts < np.datetime64(spec["valid_start"])) & \
              (bar_ts >= pd.to_datetime(ts_g.min()).to_datetime64())
    cover = float((demo[tr_bars] >= 0).mean())
    assert cover > 0.99, f"覆蓋率過低 {cover:.4f}"
    d_sh = np.bincount(demo[tr_bars][demo[tr_bars] >= 0], minlength=3) / max(
        1, (demo[tr_bars] >= 0).sum())
    l_sh = np.bincount(t3 + 1, minlength=3) / len(t3)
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

    name = f"s6b_demo_{args.fold}_{args.arm}_d{args.delta}.parquet"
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
