#!/usr/bin/env python
"""MSP 遲滯門檻策略 rollout（reward_dist v2 追問實驗）。

策略（target-state 語義，機率 = masked 3-class）：
  FLAT 時：p_short > n → 開空；p_long > n → 開多；否則 FLAT
  空倉時：p_short >= n → 續持；p_short < n → 出場（出場當 bar 立即重查開倉條件，可反手）
  多倉時：對稱
  desired 被 mask 禁止時：當前 target 若合法則續持，否則 FLAT。

與 §4.2 (e′) 的差異：門檻作用於「進出場遲滯狀態機」而非「argmax 動作過閘」，
且 env 在迴圈內（position 維度回饋 → 機率隨持倉改變），非離線重放。

執行（worktree root）：
  uv run python tools/mcts_oracle/threshold_hysteresis_rollout.py \
    --config configs/btcusdt_1min_v3mtf_auxhead_target_state.yaml \
    --checkpoint saved_models/ts_c_aux/Training_1/BestTraining_1_Sharpe_Ratio_6.460_timesteps_2457600 \
    --strip-aux --thresholds 0.60,0.65,0.70,0.75,0.80 --out-dir <dir> \
    --cli --ppo.learning_rate 0.0003 --ppo.clip_range 0.10 --ppo.vf_coef 0.3 \
          --network.transformer_dim_feedforward 256 --network.transformer_dropout_rate 0.2
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
os.chdir(REPO_ROOT)

import numpy as np
import pandas as pd
import torch
import yaml

from tools.mcts_oracle.target_state_dump import build_model_for_dump

SHORT, FLAT, LONG = 0, 1, 2


def desired_action(p: np.ndarray, pos_sign: int, n: float) -> int:
    ps, pf, pl = float(p[0]), float(p[1]), float(p[2])
    if pos_sign < 0:
        if ps >= n:
            return SHORT
        return LONG if pl > n else FLAT
    if pos_sign > 0:
        if pl >= n:
            return LONG
        return SHORT if ps > n else FLAT
    return SHORT if ps > n else (LONG if pl > n else FLAT)


def run_one(env, inner, model, n: float, out_tsv: Path, max_bars: int | None):
    obs, _ = env.reset(seed=0)
    rows = []
    terminated = truncated = False
    pos_sign = 0
    t0 = time.time()
    with torch.no_grad():
        while not (terminated or truncated):
            mask = np.asarray(inner.action_masks(), dtype=bool)
            obs_b = obs[None, ...]
            obs_t, _ = model.policy.obs_to_tensor(obs_b)
            dist = model.policy.get_distribution(obs_t)
            raw_p = dist.distributions[0].probs.detach().cpu().numpy()[0]
            dist.apply_masking(torch.as_tensor(mask[None, :]))
            p = dist.distributions[0].probs.detach().cpu().numpy()[0]

            a = desired_action(p, pos_sign, n)
            if not mask[a]:                       # 結算窗等 mask fallback
                cur = LONG if pos_sign > 0 else (SHORT if pos_sign < 0 else FLAT)
                a = cur if mask[cur] else FLAT

            obs, reward, terminated, truncated, info = env.step(np.array([a]))
            pos_sign = int(np.sign(info["current_position"]))
            rows.append({
                "ts": info["Date"], "strategy_action": a,
                "action_type": info["action_type"],
                "position": info["current_position"],
                "total_assets": info["total_assets"],
                "p_short": p[0], "p_flat": p[1], "p_long": p[2],
                "praw_short": raw_p[0], "praw_flat": raw_p[1], "praw_long": raw_p[2],
                "reward": reward,
            })
            if max_bars and len(rows) >= max_bars:
                break
            if len(rows) % 50000 == 0:
                print(f"    [n={n:.2f}] {len(rows)} bars  pos={pos_sign} "
                      f"PV={info['total_assets']:.0f}  {len(rows)/(time.time()-t0):.0f} bars/s",
                      flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(out_tsv, sep="\t", index=False)
    trades = int((np.sign(out["position"]).diff().fillna(np.sign(out["position"])) != 0).sum())
    print(f"  [n={n:.2f}] bars={len(out)}  trades≈{trades}  "
          f"PV_end={out['total_assets'].iloc[-1]:.1f}  terminated={terminated}  "
          f"({time.time()-t0:.0f}s)", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--strip-aux", action="store_true")
    ap.add_argument("--thresholds", default="0.60,0.65,0.70,0.75,0.80")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--max-bars", type=int, default=0, help="probe 用；0=全 valid")
    ap.add_argument("--cli", nargs=argparse.REMAINDER, default=[])
    args = ap.parse_args()

    from modules.arg_parser import parse_args
    from modules.params import Hyperparameters
    from modules.load_data import DataLoader
    from modules.make_env import make_env

    sys.argv = ["thr", "--config", args.config] + list(args.cli)
    hp = Hyperparameters.from_args(parse_args())
    if args.strip_aux:
        hp.network.enable_aux_value_head = False

    data_loader = DataLoader(hp)
    data = data_loader.prepare_all_data(hp.symbols)
    with open("modules/Fit_Model.yaml") as f:
        fit_cfg = yaml.safe_load(f)
    config = next(item for item in fit_cfg["fit_model"] if item["Design_for"] == hp.fit_model)

    env_fn = make_env(datas=data.valid_datas, mode="eval", hp=hp, trainer=None,
                      config=config, npy_array=data.npy_valid, symbols=data.symbols)
    env = env_fn()
    inner = env
    while hasattr(inner, "env"):
        inner = inner.env

    model = build_model_for_dump(hp, env, args.checkpoint, args.strip_aux)
    model.policy.set_training_mode(False)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for n_str in args.thresholds.split(","):
        n = float(n_str)
        run_one(env, inner, model, n,
                out_dir / f"thr_rollout_n{n:.2f}.tsv",
                args.max_bars or None)


if __name__ == "__main__":
    main()
