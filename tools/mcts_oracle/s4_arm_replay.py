#!/usr/bin/env python
"""Stage 4 §E — 裁決儀：checkpoint → fold {valid,train} 段 rollout → 1min replay_1x。

s2_arm_replay 的 Stage 4 變體，差異：
  - τ 遲滯執行器 sweep（預設 0.5/0.6/0.7 三檔；分析欄不作選模，P4）
  - --segment train 支援（L-S2-04 三件套 (c) train 段重放）
  - 提早破產終止一律**截斷覆蓋段會計**（修 Stage 2 Addendum 第 7 點低估）
  - 換倉間隔分佈欄（policy 是否真的學到慢頻帶——與 demo h 對照）
  - B2 已撤銷（Stage 3）：不帶 B2 欄，AL 為唯一經濟 baseline
  - append 至 reports/stage4_results.tsv

執行（repo root）：
  uv run python tools/mcts_oracle/s4_arm_replay.py \
    --fold F3 --label h240_best --model-path saved_models/s4_bc_F3_h240_s42/Best_....zip
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from tools.mcts_oracle.dh_constrained_dp import replay_1x  # noqa: E402
from tools.mcts_oracle.dh_grid_scan import (  # noqa: E402
    SIGNALS_DIR, COST_PER_SIDE_TAKER, BARS_PER_DAY)
from tools.mcts_oracle.dh_exec_probe import shift_null_p_exec  # noqa: E402
from tools.mcts_oracle.dh_ce_probe import load_universe_ts  # noqa: E402
from tools.mcts_oracle.s2_arm_replay import build_hp  # noqa: E402

OUT_TSV = REPO_ROOT / "autoresearch" / "btcusdt_1min_mcts_oracle" / "reports" / "stage4_results.tsv"

MIN_TRADES = 50
GATE_P = 0.05
GATE_CONC = 0.50


def judge_s4(fold: str, segment: str, dates, poss, label: str, executor: str,
             bar_min: int = 15) -> dict:
    """env-TF 倉位 → 1min target → replay_1x + gates；截斷覆蓋段會計。

    bar_min = env bar 長度（分鐘）；15 = Stage 4 原行為，1 = Stage 4 p3（1MIN env）。
    """
    ts_seg, r_seg = load_universe_ts(fold, SIGNALS_DIR, segment)
    ts_ns_all = pd.to_datetime(ts_seg).to_numpy().astype("datetime64[ns]").astype(np.int64)
    eff_from = (dates + np.timedelta64(bar_min, "m")).astype(np.int64)   # bar close 起生效

    # 截斷覆蓋段：提早破產終止 → 只會計 rollout 實際覆蓋的 1min bars
    cov = (ts_ns_all >= eff_from[0]) & (ts_ns_all < eff_from[-1] + bar_min * 60 * 10**9)
    ts_ns, r = ts_ns_all[cov], np.asarray(r_seg)[cov]
    ts_cov = pd.to_datetime(ts_seg).to_numpy()[cov]

    pos_sign = np.sign(poss)
    idx = np.searchsorted(eff_from, ts_ns, side="right") - 1
    t = np.where(idx >= 0, pos_sign[np.clip(idx, 0, None)], 0.0)

    n = len(r)
    n_days = n / BARS_PER_DAY
    rep = replay_1x(t, r, COST_PER_SIDE_TAKER)
    prev = np.concatenate([[0.0], t[:-1]])
    n_trades = int((np.abs(t - prev) > 0).sum())
    al_net = replay_1x(np.ones(n), r, COST_PER_SIDE_TAKER)["net"]

    # 換倉間隔（15min bar 單位；policy 慢頻帶自證欄）
    chg = np.flatnonzero(np.diff(pos_sign) != 0)
    gaps = np.diff(chg)
    gap_med = float(np.median(gaps)) if len(gaps) else float("nan")
    gap_mean = float(np.mean(gaps)) if len(gaps) else float("nan")

    # 月度集中度（正月份總和 share；沿 dh_exec_probe 語義）
    months = pd.Series(pd.to_datetime(ts_cov)).dt.to_period("M").astype(str)
    step = rep["step"].copy()
    step[-1] -= abs(t[-1]) * COST_PER_SIDE_TAKER
    msum = pd.Series(step).groupby(months).sum()
    total = float(msum.sum())
    conc = float(msum.max() / total) if total > 0 else float("nan")

    p = shift_null_p_exec(t, r, rep["net"]) \
        if rep["net"] > 0 and n_trades >= MIN_TRADES else float("nan")

    net_day = rep["net"] * 1e4 / n_days
    al_day = al_net * 1e4 / n_days
    econ_gate = bool(rep["net"] > 0 and n_trades >= MIN_TRADES and not np.isnan(p)
                     and p < GATE_P and not np.isnan(conc) and conc < GATE_CONC)
    fold_win = bool(econ_gate and net_day > al_day)   # B2 撤銷：AL 唯一經濟 baseline

    # 提早終止 = rollout 未覆蓋段尾（頭端 slide_window warmup 屬正常，不計）
    early_stop = bool(eff_from[-1] + bar_min * 60 * 10**9 < ts_ns_all[-1])
    return {
        "label": label, "fold": fold, "segment": segment, "executor": executor,
        "net_bps_day": net_day,
        "gross_bps_day": rep["gross"] * 1e4 / n_days,
        "always_long_bps_day": al_day,
        "n_trades": n_trades,
        "long_share": float((t > 0).mean()),
        "flat_share": float((t == 0).mean()),
        "chg_gap_med_bars": gap_med,
        "chg_gap_mean_bars": gap_mean,
        "steps_rolled": int(len(dates)),
        "early_stop": early_stop,
        "cover_days": round(n_days, 1),
        "max_month_share": conc,
        "shiftnull_p": p,
        "econ_gate": econ_gate,
        "fold_win": fold_win,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/btcusdt_15min_s4.yaml")
    ap.add_argument("--fold", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--segment", default="valid", choices=["valid", "train"])
    ap.add_argument("--taus", nargs="*", type=float, default=[0.5, 0.6, 0.7],
                    help="遲滯 τ sweep（分析欄）；空 = 只跑 argmax")
    ap.add_argument("--out", default=str(OUT_TSV))
    ap.add_argument("--bar-min", type=int, default=15, choices=[1, 15],
                    help="env bar 長度（分鐘）；15=Stage 4 原行為，1=Stage 4 p3（1MIN env）")
    ap.add_argument("--folds-json", default="",
                    help="fold split json 覆寫；空=wf_folds_15min.json（原行為）")
    args = ap.parse_args()

    from sb3_contrib import MaskablePPO
    hp, _ = build_hp(args.config, args.fold, folds_json=args.folds_json or None)
    os.makedirs(hp.log_dir, exist_ok=True)
    model = MaskablePPO.load(args.model_path, device="auto")

    t0 = time.time()
    rows = []
    dates, poss = rollout_seg(hp, args.segment, "argmax", model, 0.0)
    rows.append(judge_s4(args.fold, args.segment, dates, poss, args.label, "argmax",
                         bar_min=args.bar_min))
    for tau in args.taus:
        d2, p2 = rollout_seg(hp, args.segment, f"hyst{tau}", model, tau)
        rows.append(judge_s4(args.fold, args.segment, d2, p2, args.label, f"hyst{tau}",
                             bar_min=args.bar_min))

    out = Path(args.out)
    df_new = pd.DataFrame(rows)
    df_new.insert(0, "model_path", args.model_path)
    if out.exists():
        df_all = pd.concat([pd.read_csv(out, sep="\t"), df_new], ignore_index=True)
    else:
        df_all = df_new
    df_all.to_csv(out, sep="\t", index=False, float_format="%.6g")

    for r in rows:
        print(f"  {r['label']} [{r['segment']}/{r['executor']}]: net {r['net_bps_day']:+8.2f} "
              f"(AL {r['always_long_bps_day']:+7.2f}) trades {r['n_trades']} "
              f"gap_med {r['chg_gap_med_bars']} p {r['shiftnull_p']} "
              f"conc {r['max_month_share']:.2f} "
              f"{'EARLY_STOP ' if r['early_stop'] else ''}"
              f"gate {'PASS' if r['econ_gate'] else '-'} "
              f"{'** FOLD-WIN **' if r['fold_win'] else ''}", flush=True)
    print(f"wrote {out} ({time.time() - t0:.0f}s)")


def rollout_seg(hp, segment: str, mode_label: str, model, hyst_n: float = 0.0):
    """s2_arm_replay.rollout 的 segment 泛化版（valid / train 段皆可）。"""
    import torch
    from stable_baselines3.common.vec_env import DummyVecEnv
    from modules.load_data import DataLoader
    from modules.make_env import make_env
    from modules.hysteresis import desired_action, resolve_mask_fallback

    data = DataLoader(hp).prepare_all_data(hp.symbols)
    datas = data.valid_datas if segment == "valid" else data.train_datas
    assert datas, f"{segment} 資料為空"
    env = DummyVecEnv([make_env(
        datas=datas, mode=segment, hp=hp, trainer=None,
        config={"drop_column": []},
    )])
    dates, poss = [], []
    obs = env.reset()
    dones = np.array([False])
    pos_sign = 0
    with torch.no_grad():
        while not dones[0]:
            mask = np.asarray(env.env_method("action_masks")[0], dtype=bool)
            if hyst_n > 0:
                obs_t, _ = model.policy.obs_to_tensor(obs)
                dist = model.policy.get_distribution(obs_t)
                dist.apply_masking(torch.as_tensor(mask[None, :]))
                p = dist.distributions[0].probs.detach().cpu().numpy()[0]
                a = resolve_mask_fallback(desired_action(p, pos_sign, hyst_n), mask, pos_sign)
                action = np.array([[a]])
            else:
                action, _ = model.predict(obs, action_masks=mask, deterministic=True)
                action = np.asarray(action).reshape(1, -1)
            obs, _, dones, infos = env.step(action)
            info = infos[0]
            dates.append(info["Date"])
            poss.append(float(info["current_position"]))
            pos_sign = int(np.sign(poss[-1]))
    env.close()
    print(f"  [{segment}/{mode_label}] rollout {len(dates)} steps", flush=True)
    return np.array(dates, dtype="datetime64[ns]"), np.array(poss)


if __name__ == "__main__":
    main()
