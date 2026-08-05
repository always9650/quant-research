#!/usr/bin/env python
"""reward_dist v2：target-state checkpoint 推論 dump（mode="eval" 全 valid）。

規格：autoresearch/btcusdt_1min_mcts_oracle/PROMPT_reward_dist_v2_target_state.md §6。
工程要點（沿用 v1）：
  - mode="eval" 全 valid env（mode="valid" 走 1/12 隨機片段不可用）
  - `model.predict(deterministic=True, action_masks=...)`
  - masked + raw 3-class target 機率皆記錄（MaskableMultiCategoricalDistribution
    屬性為 `distributions` 複數）
  - PV < 0.2×initial 破產護欄提前終止照實記錄（其後 bars 由 replay 引擎補 FLAT）

輸出 TSV 欄位：
  ts, predict_action, action_type, position, total_assets,
  p_short, p_flat, p_long（masked）, praw_short, praw_flat, praw_long, reward

執行（repo root）：
  uv run python tools/mcts_oracle/target_state_dump.py \
    --config configs/btcusdt_1min_target_state.yaml \
    --checkpoint saved_models/... --out dump_a_s42.tsv \
    --cli --data.processor_version v2 --ppo.clip_range 0.10 ...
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
import torch
import yaml


def build_model_for_dump(hp, env, checkpoint: str, strip_aux: bool):
    """載入 checkpoint。strip_aux=True 時剝除 aux_value_head.* keys 後載入 plain
    MaskablePPO（aux head 不影響 policy 前向；v1 §2.3 同法）。"""
    from sb3_contrib import MaskablePPO
    if not strip_aux:
        return MaskablePPO.load(checkpoint, device="cpu")
    import zipfile, io
    from modules.train import _build_model
    # 以 hp 重建同構模型（enable_aux 需為 False → 純 MaskablePPO 架構）
    model = _build_model(hp, env, tensorboard_log=None, verbose=0)
    with zipfile.ZipFile(checkpoint) as zf:
        with zf.open("policy.pth") as fh:
            state = torch.load(io.BytesIO(fh.read()), map_location="cpu", weights_only=False)
    stripped = {k: v for k, v in state.items() if not k.startswith("aux_value_head")}
    missing, unexpected = model.policy.load_state_dict(stripped, strict=False)
    print(f"[load] stripped aux keys={len(state) - len(stripped)}  "
          f"missing={list(missing)}  unexpected={list(unexpected)}")
    assert not unexpected, f"unexpected keys: {unexpected}"
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--strip-aux", action="store_true",
                    help="aux checkpoint：剝 aux_value_head.* 後以 plain MaskablePPO 載入")
    ap.add_argument("--cli", nargs=argparse.REMAINDER, default=[],
                    help="其後全部參數原樣傳給 arg_parser（冠軍 CLI 補齊項）")
    args = ap.parse_args()

    from modules.arg_parser import parse_args
    from modules.params import Hyperparameters
    from modules.load_data import DataLoader
    from modules.make_env import make_env

    sys.argv = ["dump", "--config", args.config] + list(args.cli)
    hp = Hyperparameters.from_args(parse_args())
    if args.strip_aux:
        # dump 端不需要 aux loss 機件；關閉以建 plain MaskablePPO 同構骨架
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

    obs, _ = env.reset(seed=0)
    n_total = len(inner.current_data)
    print(f"[env] mode=eval valid bars={n_total}  obs={obs.shape}")

    rows = []
    terminated = truncated = False
    with torch.no_grad():
        while not (terminated or truncated):
            mask = np.asarray(inner.action_masks(), dtype=bool)
            obs_b = obs[None, ...]
            action, _ = model.predict(obs_b, deterministic=True, action_masks=mask)
            obs_t, _ = model.policy.obs_to_tensor(obs_b)
            dist = model.policy.get_distribution(obs_t)
            # MaskableMultiCategoricalDistribution 直接持有 .distributions（複數）
            raw_p = dist.distributions[0].probs.detach().cpu().numpy()[0]
            dist.apply_masking(torch.as_tensor(mask[None, :]))
            masked_p = dist.distributions[0].probs.detach().cpu().numpy()[0]

            a = int(np.asarray(action).ravel()[0])
            obs, reward, terminated, truncated, info = env.step(np.array([a]))
            rows.append({
                "ts": info["Date"],
                "predict_action": a,
                "action_type": info["action_type"],
                "position": info["current_position"],
                "total_assets": info["total_assets"],
                "p_short": masked_p[0], "p_flat": masked_p[1], "p_long": masked_p[2],
                "praw_short": raw_p[0], "praw_flat": raw_p[1], "praw_long": raw_p[2],
                "reward": reward,
            })
            if len(rows) % 50000 == 0:
                print(f"  {len(rows)}/{n_total} bars  pos={info['current_position']:.2f} "
                      f"PV={info['total_assets']:.0f}")

    out = pd.DataFrame(rows)
    out.to_csv(args.out, sep="\t", index=False)
    div = (out["predict_action"] != out["action_type"]).mean()
    print(f"[dump] {len(out)} bars → {args.out}")
    print(f"[dump] terminated={terminated}（破產護欄）truncated={truncated}  "
          f"divergence={div:.6f}  trades={(np.sign(out['position']).diff() != 0).sum()}")


if __name__ == "__main__":
    main()
