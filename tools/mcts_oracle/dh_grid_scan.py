#!/usr/bin/env python
"""Stage 1 — premium(Δ, h) 面掃描（PROMPT_oracle_tolerance_explore.md §2）。

對每個 (Δ, h) cell × fold（WF F1–F4 valid + 全 dev universe）解受限 oracle DP，
輸出 per-cell：premium gross/net（taker 14 bps RT 主檔 / maker 7 bps / gross）、
trades、持有分佈、進/出場帶寬、jitter j∈{1,2,5} 保留率、月度歸因集中度、
circular-shift null p（net>0 且 trades≥50 的 cells）、premium gate 判定（§9-3）。

會計：1× 曝險、additive 單利、bps/day 主座標（n_days = bars/1440）。
42.5× 換算 = 線性 ×42.5（gross 與 cost 同乘，附註用）。

Universe：沿 reward_dist_replay_wf 慣例 —— D60 train+valid parquet 聯集、
best_target_flat=-1 列剔除（F2 縫/尾端 60 bars）、分鐘縫界 r=0。
（parquet 僅取 ts/close；D60 oracle 標籤欄不使用。）

執行（repo root）：
  uv run python tools/mcts_oracle/dh_grid_scan.py --folds F1 F2 F3 F4
  uv run python tools/mcts_oracle/dh_grid_scan.py --folds universe
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from tools.mcts_oracle.dh_constrained_dp import (  # noqa: E402
    solve_dh, replay_1x, jitter_replay, segments, band_runs,
)

SIGNALS_DIR = REPO_ROOT / "autoresearch/btcusdt_1min_mcts_oracle/oracle_signals"
OUT_DIR = REPO_ROOT / "autoresearch/btcusdt_1min_mcts_oracle/reports"
FOLDS_JSON = REPO_ROOT / "autoresearch/btcusdt_1min_mcts_oracle/wf_folds.json"

COST_PER_SIDE_TAKER = 0.0007   # 7 bps/leg → 14 bps RT
COST_PER_SIDE_MAKER = 0.00035  # 敏感度附註
BARS_PER_DAY = 1440
DELTAS = [1, 5, 15, 60, 240]
HS = [15, 60, 240, 1440, 4320, 10080]
JITTERS = [1, 2, 5]
N_SHIFT = 200
SHIFT_SEED = 20260812
MIN_TRADES = 50
GATE_BPS_DAY = 3.0
GATE_P = 0.05
GATE_CONC = 0.50


def load_universe(fold: str, signals_dir: Path = SIGNALS_DIR):
    frames = [pd.read_parquet(signals_dir / f"BTCUSDT_1min_D60_{s}.parquet",
                              columns=["ts", "close", "best_target_flat"])
              for s in ("train", "valid")]
    df = pd.concat(frames, ignore_index=True)
    df["ts"] = pd.to_datetime(df["ts"])
    df = df.sort_values("ts").reset_index(drop=True)
    assert not df["ts"].duplicated().any()
    m = df["best_target_flat"].to_numpy() >= 0
    if fold != "universe":
        spec = json.loads(FOLDS_JSON.read_text())["folds"][fold]
        m &= (df["ts"] >= spec["valid_start"]).to_numpy()
        m &= (df["ts"] < spec["valid_end_excl"]).to_numpy()
    u = df[m].reset_index(drop=True)
    close = u["close"].to_numpy(np.float64)
    r = np.empty(len(u))
    r[:-1] = close[1:] / close[:-1] - 1.0
    r[-1] = 0.0
    ts = pd.to_datetime(u["ts"])
    gap = ts.diff().dt.total_seconds().to_numpy()
    run_end = np.flatnonzero(gap[1:] > 60.0)
    r[run_end] = 0.0
    months = ts.dt.to_period("M").astype(str).to_numpy()
    print(f"[{fold}] {len(u)} bars  {u['ts'].iloc[0]} .. {u['ts'].iloc[-1]}  "
          f"gaps={len(run_end)}", flush=True)
    return r, months


def shift_null_p(targets: np.ndarray, r: np.ndarray, obs_net: float) -> float:
    """Circular-shift null：target 序列整體循環平移 vs r（保留組成+自相關）。"""
    rng = np.random.default_rng(SHIFT_SEED)
    t = np.asarray(targets, dtype=np.float64)
    n = len(t)
    prev = np.concatenate([[0.0], t[:-1]])
    cost_total = (np.abs(t - prev).sum() + abs(t[-1])) * COST_PER_SIDE_TAKER
    ge = 0
    for _ in range(N_SHIFT):
        k = int(rng.integers(1, n))
        ts_ = np.roll(t, k)
        net = float((ts_ * r).sum()) - cost_total
        if net >= obs_net:
            ge += 1
    return ge / N_SHIFT


def _q(a, q):
    return float(np.quantile(a, q)) if len(a) else float("nan")


def scan_cell(fold: str, delta: int, h: int, r: np.ndarray,
              months: np.ndarray) -> tuple[dict, np.ndarray]:
    t0 = time.time()
    res = solve_dh(r, delta, h, cost_per_side=COST_PER_SIDE_TAKER, exposure=1.0)
    targets = res["targets"]
    rep = replay_1x(targets, r, COST_PER_SIDE_TAKER)
    assert abs(rep["net"] - res["value"]) < 1e-8, "replay != DP value"
    rep_maker = replay_1x(targets, r, COST_PER_SIDE_MAKER)

    n = len(r)
    n_days = n / BARS_PER_DAY
    segs = segments(targets)
    hold = np.array([s[1] for s in segs if s[2] != 0.0])
    n_trades = len(hold)
    flat_share = float((targets == 0).mean())
    long_share = float((targets > 0).mean())

    # 月度歸因集中度（taker net step；末端平倉成本記入最後一月）
    step = rep["step"].copy()
    step[-1] -= abs(targets[-1]) * COST_PER_SIDE_TAKER
    msum = pd.Series(step).groupby(pd.Series(months)).sum()
    total = float(msum.sum())
    conc = float(msum.max() / total) if total > 0 else float("nan")

    bands = band_runs(res["rec"], res["H"], delta)
    ent, ext = np.array(bands["entry"]), np.array(bands["exit"])

    jit = {j: jitter_replay(targets, r, j, COST_PER_SIDE_TAKER) for j in JITTERS}

    net_bps_day = rep["net"] * 1e4 / n_days
    row = {
        "fold": fold, "delta": delta, "h": h,
        "n_bars": n, "K": res["K"], "H": res["H"],
        "gross_bps_day": rep["gross"] * 1e4 / n_days,
        "net_bps_day": net_bps_day,
        "net_maker_bps_day": rep_maker["net"] * 1e4 / n_days,
        "net_total_bps": rep["net"] * 1e4,
        "n_trades": n_trades,
        "total_legs": rep["total_legs"],
        "hold_med": _q(hold, 0.5), "hold_mean": float(hold.mean()) if n_trades else float("nan"),
        "hold_p90": _q(hold, 0.9), "hold_max": float(hold.max()) if n_trades else float("nan"),
        "flat_share": flat_share, "long_share": long_share,
        "short_share": 1.0 - flat_share - long_share,
        "entry_band_med": _q(ent, 0.5), "entry_band_p75": _q(ent, 0.75),
        "entry_band_max": float(ent.max()) if len(ent) else float("nan"),
        "exit_band_med": _q(ext, 0.5), "exit_band_p75": _q(ext, 0.75),
        "max_month_share": conc,
    }
    for j in JITTERS:
        row[f"jit{j}_net_bps_day"] = jit[j] * 1e4 / n_days
        row[f"jit{j}_retention"] = jit[j] / rep["net"] if rep["net"] > 0 else float("nan")

    p = float("nan")
    if rep["net"] > 0 and n_trades >= MIN_TRADES:
        p = shift_null_p(targets, r, rep["net"])
    row["shiftnull_p"] = p
    row["premium_gate"] = bool(
        rep["net"] > 0 and n_trades >= MIN_TRADES and not np.isnan(p)
        and p < GATE_P and net_bps_day >= GATE_BPS_DAY
        and not np.isnan(conc) and conc < GATE_CONC
    )
    row["solve_s"] = round(time.time() - t0, 1)
    print(f"  Δ{delta:>3} h{h:>5}: gross {row['gross_bps_day']:+8.2f} "
          f"net {net_bps_day:+8.2f} bps/day  trades {n_trades:>6}  "
          f"hold_med {row['hold_med']:>7.0f}  jit1 {row['jit1_retention'] if rep['net'] > 0 else float('nan'):.3f}  "
          f"p {p}  gate {'PASS' if row['premium_gate'] else '-'}  "
          f"({row['solve_s']}s)", flush=True)
    return row, targets.astype(np.int8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", nargs="+", default=["F1", "F2", "F3", "F4"])
    ap.add_argument("--deltas", type=int, nargs="+", default=DELTAS)
    ap.add_argument("--hs", type=int, nargs="+", default=HS)
    ap.add_argument("--out", default=str(OUT_DIR / "premium_dh_grid.tsv"))
    ap.add_argument("--signals-dir", default=str(SIGNALS_DIR))
    ap.add_argument("--dump-dir", default="", help="per-cell targets npz 目錄（CE 探針用）")
    args = ap.parse_args()

    out_path = Path(args.out)
    rows = []
    for fold in args.folds:
        r, months = load_universe(fold, Path(args.signals_dir))
        dump = {}
        for delta in args.deltas:
            hs = sorted({h for h in ([delta] + args.hs) if h >= delta})
            for h in hs:
                row, tgt = scan_cell(fold, delta, h, r, months)
                rows.append(row)
                dump[f"d{delta}_h{h}"] = tgt
        if args.dump_dir:
            dd = Path(args.dump_dir)
            dd.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(dd / f"dh_targets_{fold}.npz", **dump)
        # 邊跑邊寫（崩潰可續）；同 fold 舊列以本次覆蓋、他 fold 舊列保留
        df = pd.DataFrame(rows)
        if out_path.exists():
            old = pd.read_csv(out_path, sep="\t")
            keep = old[~old["fold"].isin(set(df["fold"]))]
            df = pd.concat([keep, df], ignore_index=True)
        df.to_csv(out_path, sep="\t", index=False, float_format="%.6g")
    print(f"\nwrote {out_path} ({len(rows)} new rows)")


if __name__ == "__main__":
    main()
