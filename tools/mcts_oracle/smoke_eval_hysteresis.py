#!/usr/bin/env python
"""Smoke gate #2（reward_dist v3）：flag=0.6 eval 遲滯迴路 ↔ rollout 工具重放一致性。

同 checkpoint、同資料段（縮短 train_end_date 使 valid 小段）雙路徑各跑一次：
  A) MaskableEvalCallback._hysteresis_rollout（run.eval_hysteresis_n 生效的 eval 迴路；
     mode="valid" + valid_segment_ratio=1.0 → 確定性全段）
  B) threshold_hysteresis_rollout.run_one（離線工具；mode="eval" 全段）
逐 bar 比對 executed action 與 position 序列，全等才 PASS。

執行（worktree root）：
  uv run python tools/mcts_oracle/smoke_eval_hysteresis.py \
    --checkpoint saved_models/ts_a_s42/Training_1/BestTraining_1_Sortino_Ratio_0.000_timesteps_163840 \
    --n 0.60 --train-end 2018-01-01
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
os.chdir(REPO_ROOT)

import numpy as np
import pandas as pd

CHAMPION_CLI = [
    "--ppo.learning_rate", "0.0003", "--ppo.clip_range", "0.10",
    "--ppo.vf_coef", "0.3", "--network.transformer_dim_feedforward", "256",
    "--network.transformer_dropout_rate", "0.2", "--data.processor_version", "v2",
]


def build_hp(config: str, train_end: str):
    from modules.arg_parser import parse_args
    from modules.params import Hyperparameters
    sys.argv = (["smoke", "--config", config] + CHAMPION_CLI
                + ["--data.train_end_date", train_end,
                   "--data.valid_segment_ratio", "1.0"])
    return Hyperparameters.from_args(parse_args())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/btcusdt_1min_target_state.yaml")
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--n", type=float, default=0.60)
    ap.add_argument("--train-end", default="2018-01-01")
    args = ap.parse_args()

    import yaml
    from modules.load_data import DataLoader
    from modules.make_env import make_env
    from modules.callback import MaskableEvalCallback
    from stable_baselines3.common.vec_env import DummyVecEnv
    from sb3_contrib import MaskablePPO

    hp = build_hp(args.config, args.train_end)
    hp.run.eval_hysteresis_n = args.n

    data = DataLoader(hp).prepare_all_data(hp.symbols)
    with open("modules/Fit_Model.yaml") as f:
        fit_cfg = yaml.safe_load(f)
    config = next(item for item in fit_cfg["fit_model"]
                  if item["Design_for"] == hp.fit_model)
    model = MaskablePPO.load(args.checkpoint, device="cpu")
    model.policy.set_training_mode(False)

    # ── A) eval callback 遲滯迴路（mode="valid"、ratio=1.0 → 確定性全段）──────
    eval_env = DummyVecEnv([make_env(datas=data.valid_datas, mode="valid", hp=hp,
                                     trainer=None, config=config,
                                     npy_array=data.npy_valid, symbols=data.symbols)])
    cb = MaskableEvalCallback(eval_env=eval_env, train_env=None, hp=hp,
                              performance_metrics=None, n_eval_episodes=1)
    cb.model = model

    rows_a = []

    def capture(locals_, globals_):
        info = locals_["infos"][0]
        rows_a.append({"ts": info["Date"], "action_type": info["action_type"],
                       "position": info["current_position"]})

    cb._hysteresis_rollout(eval_env, args.n, capture)
    df_a = pd.DataFrame(rows_a)
    print(f"[A eval-loop] bars={len(df_a)}  trades≈"
          f"{int((np.sign(df_a['position']).diff().fillna(0) != 0).sum())}")

    # ── B) 離線 rollout 工具（mode="eval" 全段）──────────────────────────────
    from tools.mcts_oracle.threshold_hysteresis_rollout import run_one
    env_fn = make_env(datas=data.valid_datas, mode="eval", hp=hp, trainer=None,
                      config=config, npy_array=data.npy_valid, symbols=data.symbols)
    env_b = env_fn()
    inner = env_b
    while hasattr(inner, "env"):
        inner = inner.env
    out_tsv = Path("/tmp/smoke_hyst_tool.tsv")
    df_b = run_one(env_b, inner, model, args.n, out_tsv, None)
    df_b = df_b.rename(columns={"strategy_action": "sa"})

    # ── 比對 ──────────────────────────────────────────────────────────────────
    n_cmp = min(len(df_a), len(df_b))
    same_len = len(df_a) == len(df_b)
    ts_eq = (pd.to_datetime(df_a["ts"][:n_cmp]).to_numpy()
             == pd.to_datetime(df_b["ts"][:n_cmp]).to_numpy()).all()
    act_eq = (df_a["action_type"][:n_cmp].to_numpy()
              == df_b["action_type"][:n_cmp].to_numpy()).all()
    pos_eq = np.allclose(df_a["position"][:n_cmp].to_numpy(np.float64),
                         df_b["position"][:n_cmp].to_numpy(np.float64))
    print(f"[cmp] len A={len(df_a)} B={len(df_b)} same={same_len}  "
          f"ts_eq={ts_eq}  action_eq={act_eq}  pos_eq={pos_eq}")
    ok = same_len and ts_eq and act_eq and pos_eq
    print("SMOKE #2:", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
