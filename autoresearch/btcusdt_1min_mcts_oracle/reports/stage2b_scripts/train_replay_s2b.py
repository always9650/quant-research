"""Stage 2b — 6M run checkpoints 在 train 段的 1min replay_1x（三件套 (c)）。"""
import sys
sys.path.insert(0, ".")
sys.path.insert(0, "tools/mcts_oracle")
import numpy as np, pandas as pd, torch, time, argparse
from s2_arm_replay import build_hp
from dh_constrained_dp import replay_1x
from dh_grid_scan import SIGNALS_DIR, COST_PER_SIDE_TAKER, BARS_PER_DAY
from dh_ce_probe import load_universe_ts
from stable_baselines3.common.vec_env import DummyVecEnv
from modules.load_data import DataLoader
from modules.make_env import make_env
from sb3_contrib import MaskablePPO

ap = argparse.ArgumentParser()
ap.add_argument("--fold", required=True)
ap.add_argument("--models", nargs="+", required=True, help="label=path")
ap.add_argument("--out", required=True)
args = ap.parse_args()

hp, _ = build_hp("configs/btcusdt_15min_s2.yaml", args.fold)
data = DataLoader(hp).prepare_all_data(hp.symbols)
ts_tr, r_tr = load_universe_ts(args.fold, SIGNALS_DIR, "train")
ts_ns_all = pd.to_datetime(ts_tr).to_numpy().astype("datetime64[ns]").astype(np.int64)

rows = []
for spec in args.models:
    label, path = spec.split("=", 1)
    t0 = time.time()
    model = MaskablePPO.load(path, device="auto")
    env = DummyVecEnv([make_env(datas=data.train_datas, mode="train", hp=hp,
                                trainer=None, config={"drop_column": []})])
    obs = env.reset()
    dates, poss = [], []
    dones = np.array([False])
    with torch.no_grad():
        while not dones[0]:
            mask = np.asarray(env.env_method("action_masks")[0], dtype=bool)
            action, _ = model.predict(obs, action_masks=mask, deterministic=True)
            obs, _, dones, infos = env.step(np.asarray(action).reshape(1, -1))
            dates.append(infos[0]["Date"])
            poss.append(float(infos[0]["current_position"]))
    env.close()
    dates = np.array(dates, dtype="datetime64[ns]")
    poss = np.array(poss)
    eff_from = (dates + np.timedelta64(15, "m")).astype(np.int64)
    cov = (ts_ns_all >= eff_from[0]) & (ts_ns_all < eff_from[-1] + 15 * 60 * 10**9)
    ts_ns, r = ts_ns_all[cov], np.asarray(r_tr)[cov]
    idx = np.searchsorted(eff_from, ts_ns, side="right") - 1
    t = np.where(idx >= 0, np.sign(poss)[np.clip(idx, 0, None)], 0.0)
    rep = replay_1x(t, r, COST_PER_SIDE_TAKER)
    prev = np.concatenate([[0.0], t[:-1]])
    n_days = len(r) / BARS_PER_DAY
    rows.append({
        "label": label, "fold": args.fold, "steps_rolled": len(dates),
        "early_stop": len(dates) < 110000,
        "cover_days": round(n_days, 1),
        "net_bps_day": rep["net"] * 1e4 / n_days,
        "gross_bps_day": rep["gross"] * 1e4 / n_days,
        "n_trades": int((np.abs(t - prev) > 0).sum()),
        "long_share": float((t > 0).mean()), "flat_share": float((t == 0).mean()),
    })
    print(f"{label}: rolled {len(dates)} | net {rows[-1]['net_bps_day']:+.2f} "
          f"({time.time()-t0:.0f}s)", flush=True)

from pathlib import Path
header = not Path(args.out).exists()
pd.DataFrame(rows).to_csv(args.out, sep="\t", index=False, float_format="%.6g",
                          mode="a", header=header)
print("wrote", args.out)
