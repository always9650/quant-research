#!/usr/bin/env python
"""Stage 6b §3–§4 — G0（構造 assert＋密度 gate）＋ G1（全深度 ±j 容錯）裁決儀。

spec：autoresearch/btcusdt_1min_mcts_oracle/PROMPT_stage6b.md（預註冊 27c660b；
kill 判準執行前寫死，不因讀數回改）。

消費：Datas/s6b_labels_{fold}_{split}_d{Δ}.parquet（3=active-0 → 重放 0）、
      Datas/s6b_exec_{fold}_{split}.parquet（可執行參考變體，報告層）。

Kill（預註冊）：
  G0  K-6b-D：pooled valid ±1 教材段密度（4-fold 平均段/fold；active-0 不計）
      ∉ [30, 1200] → 臂關閉。
  G1  K-6b-J{j}：pooled valid net(t±j) ≤ 0 於任一 j ∈ {1,2,3,4} → 臂關閉。
      規則臂（donch/zz/engulf 源）kill 只掛 +j（延遲側）；−j 入報告層
      （G3 通道 A 離線量尺）。demo 錨臂每深度取 ±j 最壞側 min 判定。
  構造 assert（違反=實作 bug 停工）：每 ±1 段 R ≥ B−1e-9、MAE ≤ κR+1e-12、
      len ≥ L_min=9；pooled valid net0 > 0。
  多空分開報／fold-concentration（>80%）＝ descriptive flag 非 kill。
  可執行參考變體（x_ 前綴）＝報告層，無 kill。

κ 擴充（預裁決）：G1 存活教材臂 < 20 → κ ∈ {40,50,60,70} 重物化重跑（stdout 提示）。

輸出：reports/stage6b_g0g1.tsv、stage6b_g1_shift.tsv、stage6b_verdicts.tsv、
      stage6b_survivors.json。

執行（repo root）：
  uv run python tools/mcts_oracle/s6b_g01_replay.py
"""
from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from tools.mcts_oracle.dh_constrained_dp import replay_1x  # noqa: E402
from tools.mcts_oracle.dh_grid_scan import SIGNALS_DIR, COST_PER_SIDE_TAKER  # noqa: E402
from tools.mcts_oracle.dh_ce_probe import load_universe_ts  # noqa: E402
from tools.mcts_oracle.s5_costmult_labels import block_reduce, COST_RT  # noqa: E402
from tools.mcts_oracle.s5_g2_mi_probe import runs_of  # noqa: E402
from tools.mcts_oracle.s6b_labels import DW, L_MIN  # noqa: E402

REPORTS = REPO_ROOT / "autoresearch" / "btcusdt_1min_mcts_oracle" / "reports"
FOLDS = ("F1", "F2", "F3", "F4")
SPLITS = ("train", "valid")
J_GRID = (1, 2, 3, 4)
WC_MIN = (15, 30, 60)                       # 報告層 wall-clock 延遲（非 kill）
DENSITY_BAND = (30.0, 1200.0)
SURVIVOR_MIN = 20                           # κ 擴充觸發門檻（2026-08-26 定案）
RULE_SRCS = ("donch", "zz", "engulf")
COL_RE = re.compile(r"^(\w+?)_(he|mfe)_n(\d)_c(\d+)$")


def shift(t: np.ndarray, j: int) -> np.ndarray:
    """+j = 延遲 j 格（前補 0）；−j = 提前 j 格（後補 0）。"""
    if j > 0:
        return np.concatenate([np.zeros(j), t[:-j]])
    if j < 0:
        return np.concatenate([t[-j:], np.zeros(-j)])
    return t


def construction_assert(arm, raw, S, B, kappa):
    """G0 構造 assert：好段三條件逐段重驗（獨立重算，L-S3-01 抽查全量版）。"""
    t = np.where(raw == 3, 0, raw).astype(float)
    for s, e, v in runs_of(t):
        vD = v * (S[s + 1:e + 1] - S[s])
        R = float(vD[-1])
        mae = max(0.0, -float(vD.min()))
        assert R >= B - 1e-9, f"{arm} seg[{s}:{e}] R {R:.6f} < B {B}"
        assert mae <= kappa * R + 1e-12, \
            f"{arm} seg[{s}:{e}] MAE {mae:.6f} > κR {kappa * R:.6f}"
        assert e - s >= L_MIN, f"{arm} seg[{s}:{e}] len {e - s} < {L_MIN}"


def arm_metrics(t, r, delta):
    rep = replay_1x(t, r, COST_PER_SIDE_TAKER)
    runs = runs_of(t)
    row = dict(
        n_seg=len(runs),
        coverage=round(float((t != 0).mean()), 4),
        seg_len_med=(float(np.median([e - s for s, e, _ in runs]))
                     if runs else np.nan),
        long_share=(round(float(np.mean([v > 0 for _, _, v in runs])), 3)
                    if runs else np.nan),
        gross_bps=round(rep["gross"] * 1e4, 1),
        net0_bps=round(rep["net"] * 1e4, 1),
        net_long_bps=round(replay_1x(np.where(t > 0, t, 0.0), r,
                                     COST_PER_SIDE_TAKER)["net"] * 1e4, 1),
        net_short_bps=round(replay_1x(np.where(t < 0, t, 0.0), r,
                                      COST_PER_SIDE_TAKER)["net"] * 1e4, 1),
        total_legs=int(rep["total_legs"]),
    )
    for j in J_GRID:
        row[f"net_p{j}_bps"] = round(
            replay_1x(shift(t, j), r, COST_PER_SIDE_TAKER)["net"] * 1e4, 1)
        row[f"net_m{j}_bps"] = round(
            replay_1x(shift(t, -j), r, COST_PER_SIDE_TAKER)["net"] * 1e4, 1)
    for wmin in WC_MIN:                      # wall-clock 換算欄雙報（延遲側）
        jw = wmin // delta
        row[f"net_wc{wmin}m_bps"] = (
            round(replay_1x(shift(t, jw), r,
                            COST_PER_SIDE_TAKER)["net"] * 1e4, 1)
            if jw >= 1 else np.nan)
    return row


def main():
    t_start = time.time()
    g0_rows = []
    for fold in FOLDS:
        for split in SPLITS:
            ts, r = load_universe_ts(fold, SIGNALS_DIR, split)
            for delta, (W, dw_name, _) in DW.items():
                ts_g, r_g = block_reduce(r, ts, delta)
                S = np.concatenate([[0.0], np.cumsum(r_g)])
                df = pd.read_parquet(
                    REPO_ROOT / "Datas"
                    / f"s6b_labels_{fold}_{split}_d{delta}.parquet")
                assert len(df) == len(ts_g) and \
                    (pd.to_datetime(df["ts"]).to_numpy() == ts_g).all(), \
                    f"s6b_labels d{delta} ts 不對齊"
                for col in [c for c in df.columns if c != "ts"]:
                    src, exit_name, n_s, ktag = COL_RE.match(col).groups()
                    n_mult, kappa = int(n_s), int(ktag) / 100.0
                    arm = f"s6b_{src}_{exit_name}_{dw_name}_n{n_mult}_c{ktag}"
                    raw = df[col].to_numpy(np.int8)
                    construction_assert(arm, raw, S, n_mult * COST_RT, kappa)
                    t = np.where(raw == 3, 0, raw).astype(np.float64)
                    row = arm_metrics(t, r_g, delta)
                    row.update(
                        arm=arm, fold=fold, split=split, track="teach",
                        src=src, n_act0_seg=len(runs_of(
                            np.where(raw == 3, 1.0, 0.0))),
                        act0_frac=round(float((raw == 3).mean()), 4))
                    g0_rows.append(row)
            # 可執行參考變體（1min grid、報告層）
            dfx = pd.read_parquet(
                REPO_ROOT / "Datas" / f"s6b_exec_{fold}_{split}.parquet")
            assert (pd.to_datetime(dfx["ts"]).to_numpy() == ts).all()
            for col in [c for c in dfx.columns if c != "ts"]:
                t = dfx[col].to_numpy(np.float64)
                row = arm_metrics(t, r, 1)
                row.update(arm=f"s6b_{col}", fold=fold, split=split,
                           track="exec", src=col.split("_")[1],
                           n_act0_seg=0, act0_frac=0.0)
                g0_rows.append(row)
            print(f"[{fold}/{split}] done ({time.time() - t_start:.0f}s)",
                  flush=True)

    g0 = pd.DataFrame(g0_rows)
    REPORTS.mkdir(parents=True, exist_ok=True)
    g0.to_csv(REPORTS / "stage6b_g0g1.tsv", sep="\t", index=False)

    # ── 裁決（教材臂；預註冊 kill）─────────────────────────────────────────
    va = g0[(g0["split"] == "valid") & (g0["track"] == "teach")]
    shift_rows, verdicts, survivors = [], [], []
    for arm in sorted(va["arm"].unique()):
        a = va[va["arm"] == arm]
        src = a["src"].iloc[0]
        is_rule = src in RULE_SRCS
        pooled0 = a["net0_bps"].sum()
        density = float(a["n_seg"].mean())
        act0_density = float(a["n_act0_seg"].mean())
        v = dict(arm=arm, src=src, pooled_valid_net0=round(pooled0, 1),
                 pos_folds=int((a["net0_bps"] > 0).sum()),
                 density=round(density, 1),
                 act0_density=round(act0_density, 1))
        assert pooled0 > 0, f"{arm} pooled valid net0 {pooled0} ≤ 0（構造矛盾）"
        kills = []
        if not (DENSITY_BAND[0] <= density <= DENSITY_BAND[1]):
            kills.append("K-6b-D")
        srow = dict(arm=arm, src=src, net0=round(pooled0, 1))
        for j in J_GRID:
            pj = a[f"net_p{j}_bps"].sum()
            mj = a[f"net_m{j}_bps"].sum()
            eff = min(pj, mj) if not is_rule else pj    # demo=±最壞側；規則=+j
            srow[f"net_p{j}"] = round(pj, 1)
            srow[f"net_m{j}"] = round(mj, 1)
            srow[f"r_p{j}"] = round(pj / pooled0, 3)
            srow[f"r_m{j}"] = round(mj / pooled0, 3)
            if eff <= 0:
                kills.append(f"K-6b-J{j}")
        for wmin in WC_MIN:
            srow[f"net_wc{wmin}m"] = round(a[f"net_wc{wmin}m_bps"].sum(), 1)
        flags = []
        if pooled0 > 0 and (a["net0_bps"].max() / pooled0) > 0.8:
            flags.append("fold_conc>80%")
        if a["net_long_bps"].sum() < 0:
            flags.append("long_side<0")
        if a["net_short_bps"].sum() < 0:
            flags.append("short_side<0")
        v["kills"] = ";".join(kills) if kills else "-"
        v["flags"] = ";".join(flags) if flags else "-"
        v["status"] = "SURVIVE" if not kills else "KILL"
        verdicts.append(v)
        shift_rows.append(srow)
        if not kills:
            survivors.append(arm)
        print(f"  {arm:<38} net0 {pooled0:+10.1f} dens {density:7.1f} "
              f"→ {v['status']} [{v['kills']}] {v['flags']}")

    pd.DataFrame(shift_rows).to_csv(REPORTS / "stage6b_g1_shift.tsv",
                                    sep="\t", index=False)
    pd.DataFrame(verdicts).to_csv(REPORTS / "stage6b_verdicts.tsv",
                                  sep="\t", index=False)
    (REPORTS / "stage6b_survivors.json").write_text(
        json.dumps(survivors, indent=1))
    n_rule = sum(1 for x in verdicts
                 if x["src"] in RULE_SRCS and x["status"] == "SURVIVE")
    print(f"\nsurvivors: {len(survivors)}/{len(verdicts)} "
          f"(rule-src {n_rule}, demo {len(survivors) - n_rule})")
    if len(survivors) < SURVIVOR_MIN:
        print(f"⚠ 存活 {len(survivors)} < {SURVIVOR_MIN} → 觸發 κ 擴充波 "
              f"{{40,50,60,70}}（spec §4）：s6b_labels --kappas 30 40 50 60 70 "
              f"後重跑本儀")
    print(f"total {time.time() - t_start:.0f}s")


if __name__ == "__main__":
    main()
