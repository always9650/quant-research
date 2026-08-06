#!/usr/bin/env python
"""Reward 分佈 v3：walk-forward fold 統一重放引擎。

規格：autoresearch/btcusdt_1min_mcts_oracle/PROMPT_reward_dist_v3_wf_hysteresis.md。
會計沿 v1/v2（reward_dist_replay 統一 step_pnl 單利引擎 import 複用）；
universe 改為 per-fold：train+valid parquet 聯集切 fold valid 區間、
剔除 best_target=-1 列（F2 縫 60 bars / F4 尾端 60 bars——縫隙 gate 已驗證）。
r 於連續分鐘 run 內計算，run 邊界 r=0（避免把跨縫報酬記在單一 bar 上）。

臂（per fold）：
  b_oracle    oracle 貪婪（fold ceiling）
  always_long 常數多倉 beta 對照（L-RD-V2 紀律）
  a_argmax    臂 A best checkpoint argmax dump（dump_a_argmax.tsv）
  a_final     臂 A final checkpoint argmax dump（dump_a_final.tsv，若存在）
  a_hyst_nXX  臂 A 遲滯 rollout（thr_rollout_nX.XX.tsv）
  sup_final / sup_bestagree  臂 B argmax targets + margin 分位 sweep（FLAT-fallback）

任何 mean>0 且 trades≥50 的臂自動加 circular-shift null（200 shifts，保留組成+自相關）。

執行（worktree root）：
  uv run python tools/mcts_oracle/reward_dist_replay_wf.py --fold F1 --dump-dir <dir>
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

from tools.mcts_oracle.reward_dist_replay import (  # noqa: E402
    EXPOSURE, COST_PER_LEG, MIN_TRADES,
    replay_targets, arm_stats, oracle_hit, load_dump,
)

SIGNALS_DIR = REPO_ROOT / "autoresearch/btcusdt_1min_mcts_oracle/oracle_signals"
OUT_DIR = REPO_ROOT / "autoresearch/btcusdt_1min_mcts_oracle/reports"
FOLDS_JSON = REPO_ROOT / "autoresearch/btcusdt_1min_mcts_oracle/wf_folds.json"

MARGIN_QS = [0.0, 0.5, 0.75, 0.9, 0.95, 0.99]
N_SHIFT = 200
SHIFT_SEED = 20260805


def load_fold_universe(valid_start: str, valid_end_excl: str):
    """train+valid parquet 聯集 → fold valid 區間 universe（-1 列剔除）。"""
    frames = [pd.read_parquet(SIGNALS_DIR / f"BTCUSDT_1min_D60_{s}.parquet")
              for s in ("train", "valid")]
    df = pd.concat(frames, ignore_index=True)
    df["ts"] = pd.to_datetime(df["ts"])
    df = df.sort_values("ts").reset_index(drop=True)
    assert not df["ts"].duplicated().any()
    m = (df["ts"] >= valid_start) & (df["ts"] < valid_end_excl) & \
        (df["best_target_flat"].to_numpy() >= 0)
    u = df[m].reset_index(drop=True)
    close = u["close"].to_numpy(np.float64)
    r = np.empty(len(u))
    r[:-1] = close[1:] / close[:-1] - 1.0
    r[-1] = 0.0
    # 連續 run 邊界（縫隙 >1min）：r 設 0，避免跨縫報酬記在單 bar
    ts = pd.to_datetime(u["ts"])
    gap = ts.diff().dt.total_seconds().to_numpy()
    run_end = np.flatnonzero(gap[1:] > 60.0)          # bar i 與 i+1 之間有縫
    r[run_end] = 0.0
    n_gaps = len(run_end)
    bt_by_curr = np.stack([u["best_target_short"].to_numpy(),
                           u["best_target_flat"].to_numpy(),
                           u["best_target_long"].to_numpy()], axis=1).astype(np.int64)
    print(f"[universe] {len(u)} bars  {u['ts'].iloc[0]} .. {u['ts'].iloc[-1]}  "
          f"internal gaps={n_gaps}")
    dates = ts.dt.date.to_numpy()
    return u, ts.to_numpy(), dates, r, bt_by_curr


def oracle_greedy(u: pd.DataFrame) -> np.ndarray:
    by_curr = np.stack([u["best_target_short"].to_numpy(np.int64),
                        u["best_target_flat"].to_numpy(np.int64),
                        u["best_target_long"].to_numpy(np.int64)], axis=1)
    pos = 0
    out = np.empty(len(u), dtype=np.int64)
    for i in range(len(u)):
        tgt = by_curr[i, pos + 1]
        if tgt < 0:
            tgt = pos + 1
        pos = int(tgt) - 1
        out[i] = pos
    return out


def dir_hit(targets: np.ndarray, r: np.ndarray) -> float:
    """active bars 的方向命中率：sign(target)==sign(r)（r=0 bar 除外）。"""
    m = (targets != 0) & (r != 0)
    if not m.any():
        return np.nan
    return float((np.sign(targets[m]) == np.sign(r[m])).mean())


def shift_null(targets: np.ndarray, r: np.ndarray, n_shift: int = N_SHIFT,
               seed: int = SHIFT_SEED) -> dict:
    """circular-shift null：保留 target 組成與自相關，斷開與價格對位。"""
    rng = np.random.default_rng(seed)
    n = len(targets)
    means = np.empty(n_shift)
    for i in range(n_shift):
        k = int(rng.integers(1, n))
        tg = np.roll(targets, k)
        means[i] = replay_targets(tg, r)["step"].mean() * 1e4
    obs = float(replay_targets(targets, r)["step"].mean() * 1e4)
    return {"null_p50_bps": float(np.median(means)),
            "null_p95_bps": float(np.quantile(means, 0.95)),
            "null_pvalue": float((means >= obs).mean())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", required=True, choices=["F1", "F2", "F3", "F4"])
    ap.add_argument("--dump-dir", type=Path, required=True)
    args = ap.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    fold_cfg = json.loads(FOLDS_JSON.read_text())["folds"][args.fold]
    u, ts, dates, r, bt_by_curr = load_fold_universe(
        fold_cfg["valid_start"], fold_cfg["valid_end_excl"])
    n = len(u)

    summary, sweep_rows, step_by_arm = [], [], {}

    def add_arm(name, targets, note="", sweep=None):
        rep = replay_targets(targets, r)
        st = arm_stats(rep["step"], rep["legs"], dates,
                       hit=oracle_hit(targets, bt_by_curr))
        st.update(arm=name, fold=args.fold, note=note,
                  dir_hit=dir_hit(targets, r),
                  gross_bps=float((targets * EXPOSURE * r).mean() * 1e4))
        if st["mean_bps"] > 0 and st["n_trades"] >= MIN_TRADES:
            st.update(shift_null(targets, r))
        (sweep_rows if sweep else summary).append(st)
        if not sweep:
            step_by_arm[name] = rep["step"]
        print(f"[{args.fold} {name}] trades={st['n_trades']} "
              f"mean={st['mean_bps']:.4f}bps gross={st['gross_bps']:.4f} "
              f"cum={st['cum_return']:.2f} hit3={st.get('hit3', np.nan):.3f} "
              f"dir_hit={st['dir_hit'] if st['dir_hit']==st['dir_hit'] else float('nan'):.3f}"
              + (f"  null_p={st['null_pvalue']:.3f}" if "null_pvalue" in st else ""))
        return st

    # ── oracle ceiling + beta 對照 ────────────────────────────────────────────
    add_arm("b_oracle", oracle_greedy(u), "fold oracle 貪婪 ceiling")
    add_arm("always_long", np.ones(n, dtype=np.int64), "常數多倉 beta 對照")

    # ── 臂 A dumps ────────────────────────────────────────────────────────────
    for fn, tag, note in [("dump_a_argmax.tsv", "a_argmax", "best ckpt argmax"),
                          ("dump_a_final.tsv", "a_final", "final ckpt argmax（附註）")]:
        p = args.dump_dir / fn
        if p.exists():
            d = load_dump(p, ts)
            tg = np.zeros(n, dtype=np.int64)
            tg[d["u_idx"].to_numpy()] = np.sign(d["position"].to_numpy()).astype(np.int64)
            add_arm(tag, tg, f"{note}；dump {len(d)} bars ({len(d)/n:.1%})")
        else:
            print(f"[warn] missing {p}, skip")

    # ── 臂 A 遲滯 rollouts ────────────────────────────────────────────────────
    for nv in ("0.60", "0.65", "0.70"):
        p = args.dump_dir / f"thr_rollout_n{nv}.tsv"
        if p.exists():
            d = load_dump(p, ts)
            tg = np.zeros(n, dtype=np.int64)
            tg[d["u_idx"].to_numpy()] = np.sign(d["position"].to_numpy()).astype(np.int64)
            add_arm(f"a_hyst_n{nv}", tg,
                    f"遲滯 rollout n={nv}；dump {len(d)} bars ({len(d)/n:.1%})")
        else:
            print(f"[warn] missing {p}, skip")

    # ── 臂 B 監督 targets + margin sweep（FLAT-fallback）──────────────────────
    for tag in ("final", "bestagree"):
        p = args.dump_dir / f"vstar_supervised_valid_targets_{tag}.tsv"
        if not p.exists():
            print(f"[warn] missing {p}, skip")
            continue
        d = load_dump(p, ts)
        ui = d["u_idx"].to_numpy()
        tg = np.zeros(n, dtype=np.int64)
        tg[ui] = d["target"].to_numpy(np.int64)
        add_arm(f"sup_{tag}", tg, f"監督臂 {tag} argmax；dump {len(d)} bars ({len(d)/n:.1%})")
        vh = d[["vhat_short", "vhat_flat", "vhat_long"]].to_numpy(np.float64)
        srt = np.sort(vh, axis=1)
        margin = srt[:, 2] - srt[:, 1]
        for q in MARGIN_QS:
            thr = float(np.quantile(margin, q)) if q > 0 else -np.inf
            ok = np.zeros(n, dtype=bool)
            ok[ui] = margin >= thr
            tg_q = np.where(ok, tg, 0)
            st = add_arm(f"sup_{tag}_q{q:.2f}", tg_q,
                         f"margin≥q{q:.2f} 門檻（FLAT-fallback）", sweep=True)
            st.update(kind="margin_q", q=q, coverage=float(ok.mean()))

    # ── 輸出 ──────────────────────────────────────────────────────────────────
    pd.DataFrame(summary).to_csv(OUT_DIR / f"wf_{args.fold}_summary.tsv",
                                 sep="\t", index=False, float_format="%.6g")
    if sweep_rows:
        pd.DataFrame(sweep_rows).to_csv(OUT_DIR / f"wf_{args.fold}_sup_margin.tsv",
                                        sep="\t", index=False, float_format="%.6g")
    np.savez_compressed(OUT_DIR / f"wf_{args.fold}_step_series.npz",
                        dates=np.asarray(dates).astype(str), **step_by_arm)
    print(f"[out] wrote wf_{args.fold}_summary.tsv"
          + (f" + wf_{args.fold}_sup_margin.tsv" if sweep_rows else "")
          + f" + step npz -> {OUT_DIR}")


if __name__ == "__main__":
    main()
