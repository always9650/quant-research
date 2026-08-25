#!/usr/bin/env python
"""Stage 6 §4 — G0'（Track A 真 gate／Track B 構造檢查）＋ G1'（容錯真 gate）裁決儀。

spec：autoresearch/btcusdt_1min_mcts_oracle/PROMPT_stage6_ta_demo.md（預註冊；
kill 判準執行前寫死，不因讀數回改）。

消費：
  - Track A：Datas/s6_ta_targets_{fold}_{split}[{_plo|_phi}].parquet
    （s6_ta_scanner --targets 物化；_plo/_phi 供 K3' 參數擾動）
  - Track B：Datas/s6_labels_{fold}_{split}_d{Δ}.parquet
    （s6_shape_labels 物化；masked=2 → 重放時 0）
  - reports/stage6_arms.json（Track A 臂名單）

Kill（預註冊）：
  G0'  K-A1：Track A pooled valid net ≤ 0 → 關閉。
       K-A2：valid 4 folds 中 net>0 者 <2 → 關閉。
       K-B0：Track B 濾後 pooled valid 段密度 ∉ [30, 800] 段/fold → 關閉。
  G1'  K1'：pooled valid net(shift 30min) ≤ 0 或 retention r_s30 < 0.5 → 關閉。
       K2'：pooled valid segjit 30min mean ≤ 0 → 關閉。
       K3'（Track A）：±20% 主參數變體 min pooled valid retention < 0.5
            或 net ≤ 0 → 關閉。
  多空分開報／fold-concentration（>80% 單 fold）＝ descriptive flag 非 kill。

輸出：reports/stage6_g0g1.tsv、stage6_g1_jitter.tsv、stage6_param_jitter.tsv、
      stage6_survivors.json；stdout 存活名單。

執行（repo root）：
  uv run python tools/mcts_oracle/s6_g01_replay.py
"""
from __future__ import annotations

import json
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
from tools.mcts_oracle.s5_costmult_labels import block_reduce, COST_RT  # noqa: E402

REPORTS = REPO_ROOT / "autoresearch" / "btcusdt_1min_mcts_oracle" / "reports"
FOLDS = ("F1", "F2", "F3", "F4")
SPLITS = ("train", "valid")
# wall-clock 網格（分鐘）→ grid 單位：d1/TA = bars；d15 = blocks（15min）
SHIFT_MIN = (5, 15, 30, 60)
SEGJIT_MIN = (15, 30, 60)
DROP_X = (0.10, 0.25, 0.50)
N_DRAWS = 50
KILL_SHIFT_MIN = 30
RET_THRESH = 0.5
DENSITY_BAND = (30.0, 800.0)


def seg_runs(t: np.ndarray):
    return [(s, l, v) for s, l, v in segments(t) if v != 0.0]


def rebuild(runs, delays_in, delays_out, n, keep=None) -> np.ndarray:
    t = np.zeros(n, dtype=np.float64)
    for i, (s, l, v) in enumerate(runs):
        if keep is not None and not keep[i]:
            continue
        s2 = s + int(delays_in[i])
        e2 = min(s + l + int(delays_out[i]), n)
        if s2 < e2:
            t[s2:e2] = v
    return t


def segjit_nets(t, r, j: int) -> np.ndarray:
    runs = seg_runs(t)
    n = len(t)
    nets = np.empty(N_DRAWS)
    for d in range(N_DRAWS):
        rng = np.random.default_rng([6, j, d])
        di = rng.integers(0, j + 1, size=len(runs))
        do = rng.integers(0, j + 1, size=len(runs))
        nets[d] = replay_1x(rebuild(runs, di, do, n), r,
                            COST_PER_SIDE_TAKER)["net"]
    return nets


def drop_nets(t, r, x: float) -> np.ndarray:
    runs = seg_runs(t)
    n = len(t)
    zeros = np.zeros(len(runs))
    nets = np.empty(N_DRAWS)
    for d in range(N_DRAWS):
        rng = np.random.default_rng([7, int(x * 100), d])
        keep = rng.random(len(runs)) >= x
        nets[d] = replay_1x(rebuild(runs, zeros, zeros, n, keep), r,
                            COST_PER_SIDE_TAKER)["net"]
    return nets


def side_net(t, r, side: int) -> float:
    return replay_1x(np.where(np.sign(t) == side, t, 0.0), r,
                     COST_PER_SIDE_TAKER)["net"]


def arm_metrics(arm, track, t, r, S, delta_min, B=None):
    """單 (arm × fold × split) 之 G0'+G1'(a)(b)(c) 全量測。"""
    rep = replay_1x(t, r, COST_PER_SIDE_TAKER)
    runs = seg_runs(t)
    if runs and B is not None:                       # Track B 構造 assert
        seg_gross = np.array([v * (S[s + l] - S[s]) for s, l, v in runs])
        assert seg_gross.min() >= B - 1e-9, \
            f"{arm} 濾後段 gross {seg_gross.min():.6f} < B={B}"
    g0 = dict(
        arm=arm, track=track, n_bars=len(t), n_seg=len(runs),
        coverage=round(float((t != 0).mean()), 4),
        seg_len_med=(float(np.median([l for _, l, _ in runs]))
                     if runs else np.nan),
        long_share=round(float(np.mean([v > 0 for _, _, v in runs])), 3)
        if runs else np.nan,
        gross_bps=round(rep["gross"] * 1e4, 1),
        net0_bps=round(rep["net"] * 1e4, 1),
        net_long_bps=round(side_net(t, r, 1) * 1e4, 1),
        net_short_bps=round(side_net(t, r, -1) * 1e4, 1),
        total_legs=int(rep["total_legs"]),
    )
    for wmin in SHIFT_MIN:
        j = wmin // delta_min
        g0[f"net_s{wmin}m_bps"] = (
            round(jitter_replay(t, r, j, COST_PER_SIDE_TAKER) * 1e4, 1)
            if j >= 1 else np.nan)
    jit = dict(arm=arm)
    for wmin in SEGJIT_MIN:
        j = wmin // delta_min
        if j < 1:
            jit[f"segjit_w{wmin}_mean_bps"] = np.nan
            jit[f"segjit_w{wmin}_p10_bps"] = np.nan
            continue
        nets = segjit_nets(t, r, j)
        jit[f"segjit_w{wmin}_mean_bps"] = round(float(nets.mean()) * 1e4, 1)
        jit[f"segjit_w{wmin}_p10_bps"] = round(
            float(np.percentile(nets, 10)) * 1e4, 1)
    for x in DROP_X:
        nets = drop_nets(t, r, x)
        jit[f"drop{int(x * 100)}_mean_bps"] = round(float(nets.mean()) * 1e4, 1)
    return g0, jit


def load_track_a(fold, split, suffix=""):
    path = REPO_ROOT / "Datas" / f"s6_ta_targets_{fold}_{split}{suffix}.parquet"
    return pd.read_parquet(path)


def main():
    t_start = time.time()
    arms_meta = json.loads((REPORTS / "stage6_arms.json").read_text())
    g0_rows, jit_rows, prm_rows = [], [], []

    for fold in FOLDS:
        for split in SPLITS:
            ts, r = load_universe_ts(fold, SIGNALS_DIR, split)
            S1 = np.concatenate([[0.0], np.cumsum(r)])

            # ── Track A（1min grid）────────────────────────────────────
            ta = load_track_a(fold, split)
            assert len(ta) == len(ts) and \
                (pd.to_datetime(ta["ts"]).to_numpy() == ts).all(), \
                "s6_ta_targets ts 與宇宙不對齊"
            ta_p = {p: load_track_a(fold, split, f"_p{p}")
                    for p in ("lo", "hi")}
            for a in arms_meta:
                arm = a["arm"]
                t = ta[arm].to_numpy(np.float64)
                g0, jit = arm_metrics(arm, "A", t, r, S1, 1)
                g0.update(fold=fold, split=split)
                jit.update(fold=fold, split=split)
                g0_rows.append(g0)
                jit_rows.append(jit)
                for p, dfp in ta_p.items():
                    netp = replay_1x(dfp[arm].to_numpy(np.float64), r,
                                     COST_PER_SIDE_TAKER)["net"]
                    prm_rows.append(dict(
                        arm=arm, fold=fold, split=split, perturb=p,
                        net_bps=round(netp * 1e4, 1)))

            # ── Track B（d1 + d15）─────────────────────────────────────
            for delta in (1, 15):
                ts_g, r_g = block_reduce(r, ts, delta)
                Sg = np.concatenate([[0.0], np.cumsum(r_g)])
                path = (REPO_ROOT / "Datas"
                        / f"s6_labels_{fold}_{split}_d{delta}.parquet")
                df = pd.read_parquet(path)
                assert len(df) == len(ts_g) and \
                    (pd.to_datetime(df["ts"]).to_numpy() == ts_g).all(), \
                    f"s6_labels d{delta} ts 不對齊"
                for col in [c for c in df.columns if c != "ts"]:
                    exit_name, w_s, n_s, tag = col.split("_")
                    n_mult = int(n_s[1:])
                    arm = f"B_{exit_name}_d{delta}W{w_s[1:]}_n{n_mult}_{tag}"
                    raw = df[col].to_numpy(np.int8)
                    t = np.where(raw == 2, 0, raw).astype(np.float64)
                    g0, jit = arm_metrics(arm, "B", t, r_g, Sg,
                                          delta, B=n_mult * COST_RT)
                    g0.update(fold=fold, split=split,
                              mask_frac=round(float((raw == 2).mean()), 4))
                    jit.update(fold=fold, split=split)
                    g0_rows.append(g0)
                    jit_rows.append(jit)
            print(f"[{fold}/{split}] done ({time.time() - t_start:.0f}s)",
                  flush=True)

    g0 = pd.DataFrame(g0_rows)
    jit = pd.DataFrame(jit_rows)
    prm = pd.DataFrame(prm_rows)
    REPORTS.mkdir(parents=True, exist_ok=True)
    g0.to_csv(REPORTS / "stage6_g0g1.tsv", sep="\t", index=False)
    jit.to_csv(REPORTS / "stage6_g1_jitter.tsv", sep="\t", index=False)
    prm.to_csv(REPORTS / "stage6_param_jitter.tsv", sep="\t", index=False)

    # ── 裁決（預註冊 kill）──────────────────────────────────────────────
    va = g0[g0["split"] == "valid"]
    jv = jit[jit["split"] == "valid"]
    kill_col = f"net_s{KILL_SHIFT_MIN}m_bps"
    seg_col = f"segjit_w{KILL_SHIFT_MIN}_mean_bps"
    survivors, verdicts = [], []
    for arm in sorted(g0["arm"].unique()):
        a_va = va[va["arm"] == arm]
        track = a_va["track"].iloc[0]
        pooled0 = a_va["net0_bps"].sum()
        pos_folds = int((a_va["net0_bps"] > 0).sum())
        pooled_s30 = a_va[kill_col].sum()
        seg30 = jv[jv["arm"] == arm][seg_col].sum()
        v = dict(arm=arm, track=track,
                 pooled_valid_net0=round(pooled0, 1),
                 pos_folds=pos_folds,
                 pooled_s30=round(pooled_s30, 1),
                 r_s30=round(pooled_s30 / pooled0, 3) if pooled0 > 0 else np.nan,
                 segjit30=round(seg30, 1))
        kills = []
        if track == "A":
            if pooled0 <= 0:
                kills.append("K-A1")
            if pos_folds < 2:
                kills.append("K-A2")
            pv = prm[(prm["arm"] == arm) & (prm["split"] == "valid")]
            for p in ("lo", "hi"):
                np_ = pv[pv["perturb"] == p]["net_bps"].sum()
                ret = np_ / pooled0 if pooled0 > 0 else np.nan
                v[f"prm_{p}_net"] = round(np_, 1)
                v[f"prm_{p}_ret"] = round(ret, 3) if np.isfinite(ret) else np.nan
                if not (np_ > 0 and np.isfinite(ret) and ret >= RET_THRESH):
                    kills.append(f"K3'({p})")
        else:
            density = a_va["n_seg"].mean()
            v["density"] = round(float(density), 1)
            if not (DENSITY_BAND[0] <= density <= DENSITY_BAND[1]):
                kills.append("K-B0")
        if not (pooled_s30 > 0 and pooled0 > 0
                and pooled_s30 / pooled0 >= RET_THRESH):
            kills.append("K1'")
        if seg30 <= 0:
            kills.append("K2'")
        # descriptive flags（非 kill）
        flags = []
        if pooled0 > 0 and (a_va["net0_bps"].max() / pooled0) > 0.8:
            flags.append("fold_conc>80%")
        ls = a_va[["net_long_bps", "net_short_bps"]].sum()
        if ls["net_long_bps"] < 0:
            flags.append("long_side<0")
        if ls["net_short_bps"] < 0:
            flags.append("short_side<0")
        v["kills"] = ";".join(kills) if kills else "-"
        v["flags"] = ";".join(flags) if flags else "-"
        v["status"] = "SURVIVE" if not kills else "KILL"
        verdicts.append(v)
        if not kills:
            survivors.append(arm)
        print(f"  {arm:<34} net0 {pooled0:+9.1f} folds+ {pos_folds} "
              f"s30 {pooled_s30:+9.1f} segjit30 {seg30:+9.1f} "
              f"→ {v['status']} [{v['kills']}] {v['flags']}")

    pd.DataFrame(verdicts).to_csv(REPORTS / "stage6_verdicts.tsv",
                                  sep="\t", index=False)
    (REPORTS / "stage6_survivors.json").write_text(
        json.dumps(survivors, indent=1))
    n_a = sum(1 for x in verdicts if x["track"] == "A")
    n_b = sum(1 for x in verdicts if x["track"] == "B")
    sa = sum(1 for x in verdicts if x["track"] == "A" and x["status"] == "SURVIVE")
    sb = sum(1 for x in verdicts if x["track"] == "B" and x["status"] == "SURVIVE")
    print(f"\nsurvivors: A {sa}/{n_a}, B {sb}/{n_b}")
    print(f"total {time.time() - t_start:.0f}s")


if __name__ == "__main__":
    main()
