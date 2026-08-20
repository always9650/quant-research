#!/usr/bin/env python
"""Stage 2b §D-4 — demo 一致率三點量測（退火中/退火尾/終態）。

train 段 env argmax rollout 前 N bars，逐 bar target-state 與 demo_action 比對
（demo_action == -1 的 bar 排除），報 agreement 與獨立基線（邊際乘積）。
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np
import pandas as pd
import yaml

REPO_ROOT = Path(__file__).resolve()
while not (REPO_ROOT / "main.py").exists():
    REPO_ROOT = REPO_ROOT.parent
    if REPO_ROOT == REPO_ROOT.parent:
        REPO_ROOT = Path("~/Documents/RLHF_Quant")
        break
sys.path.insert(0, str(REPO_ROOT))

FOLDS_15M = REPO_ROOT / "autoresearch/btcusdt_1min_mcts_oracle/wf_folds_15min.json"


def build_hp(config_path, fold, folds_json=None):
    from modules.params import Hyperparameters
    hp = Hyperparameters()
    cfg = yaml.safe_load(Path(config_path).read_text())
    for section, kv in cfg.items():
        obj = getattr(hp, section)
        for k, v in kv.items():
            setattr(obj, k, v)
    folds_path = Path(folds_json) if folds_json else FOLDS_15M
    sp = json.loads(folds_path.read_text())["folds"][fold]
    hp.data.train_end_date = sp["train_end_date"]
    hp.data.train_valid_split_rate = sp["train_valid_split_rate"]
    hp.feedback.enable_pnl_shaping = False
    hp.network.enable_dqfd_demo = False
    hp.run.verbose = 0
    return hp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/btcusdt_15min_s2.yaml")
    ap.add_argument("--fold", required=True)
    ap.add_argument("--demo", required=True)
    ap.add_argument("--n-bars", type=int, default=2700)
    ap.add_argument("--models", nargs="+", required=True, help="label=path pairs")
    ap.add_argument("--out", required=True)
    ap.add_argument("--folds-json", default="",
                    help="fold split json 覆寫；空=wf_folds_15min.json（原行為）")
    args = ap.parse_args()

    import torch
    from stable_baselines3.common.vec_env import DummyVecEnv
    from sb3_contrib import MaskablePPO
    from modules.load_data import DataLoader
    from modules.make_env import make_env

    hp = build_hp(args.config, args.fold, folds_json=args.folds_json or None)
    data = DataLoader(hp).prepare_all_data(hp.symbols)
    demo = pd.read_parquet(args.demo).set_index("ts")["demo_action"]

    rows = []
    for spec in args.models:
        label, path = spec.split("=", 1)
        model = MaskablePPO.load(path, device="cpu")
        env = DummyVecEnv([make_env(
            datas=data.train_datas, mode="train", hp=hp, trainer=None,
            config={"drop_column": []},
        )])
        obs = env.reset()
        recs = []
        with torch.no_grad():
            for _ in range(args.n_bars):
                mask = np.asarray(env.env_method("action_masks")[0], dtype=bool)
                action, _ = model.predict(obs, action_masks=mask, deterministic=True)
                action = np.asarray(action).reshape(1, -1)
                obs, _, dones, infos = env.step(action)
                info = infos[0]
                recs.append((pd.Timestamp(info["Date"]), int(action[0][0])))
                if dones[0]:
                    break
        env.close()
        df = pd.DataFrame(recs, columns=["ts", "model_action"]).set_index("ts")
        df["demo_action"] = demo.reindex(df.index)
        d = df.dropna()
        d = d[d["demo_action"] >= 0]
        agree = float((d["model_action"] == d["demo_action"]).mean())
        pm = d["model_action"].value_counts(normalize=True)
        pdm = d["demo_action"].value_counts(normalize=True)
        indep = float(sum(pm.get(k, 0.0) * pdm.get(k, 0.0) for k in (0, 1, 2)))
        # 方向一致率（排除任一方 FLAT=1）
        dd = d[(d["model_action"] != 1) & (d["demo_action"] != 1)]
        dir_agree = float((dd["model_action"] == dd["demo_action"]).mean()) if len(dd) else float("nan")
        rows.append(dict(label=label, fold=args.fold, n_bars=len(df), n_cmp=len(d),
                         agreement=round(agree, 4), indep_baseline=round(indep, 4),
                         excess=round(agree - indep, 4),
                         dir_agreement=round(dir_agree, 4), n_dir=len(dd)))
        print(rows[-1], flush=True)

    out = pd.DataFrame(rows)
    header = not Path(args.out).exists()
    out.to_csv(args.out, sep="\t", index=False, mode="a", header=header)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
