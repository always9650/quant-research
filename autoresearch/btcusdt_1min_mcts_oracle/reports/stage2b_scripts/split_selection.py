"""Stage 2b 三件套 (a) split-selection — 每顆 ckpt rollout 一次，
valid 前半/後半分別 replay_1x 記 net；選模看前半、判讀只看後半。"""
import sys
sys.path.insert(0, ".")
sys.path.insert(0, "tools/mcts_oracle")
import numpy as np, pandas as pd, torch, time, argparse, glob
from pathlib import Path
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
ap.add_argument("--run-dir", required=True, help="saved_models/<run>")
ap.add_argument("--out", required=True)
args = ap.parse_args()

hp, _ = build_hp("configs/btcusdt_15min_s2.yaml", args.fold)
data = DataLoader(hp).prepare_all_data(hp.symbols)
ts_va, r_va = load_universe_ts(args.fold, SIGNALS_DIR, "valid")
ts_ns_all = pd.to_datetime(ts_va).to_numpy().astype("datetime64[ns]").astype(np.int64)
r_va = np.asarray(r_va)
mid = len(r_va) // 2

models = []
for p in sorted(glob.glob(f"{args.run_dir}/checkpoints/rl_model_*_steps.zip")):
    s = int(Path(p).name.split("_")[2])
    models.append((f"@{s}", p))
for p in sorted(glob.glob(f"{args.run_dir}/Training_1/BestTraining_1_*")):
    s = p.rsplit("_", 1)[-1].replace(".zip", "")
    models.append((f"best@{s}", p))

rows = []
for label, path in models:
    t0 = time.time()
    model = MaskablePPO.load(path, device="auto")
    env = DummyVecEnv([make_env(datas=data.valid_datas, mode="valid", hp=hp,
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
    eff_from = (dates + np.timedelta64(15, "m")).astype(np.int64)
    idx = np.searchsorted(eff_from, ts_ns_all, side="right") - 1
    t = np.where(idx >= 0, np.sign(np.array(poss))[np.clip(idx, 0, None)], 0.0)

    def seg_net(t_seg, r_seg):
        rep = replay_1x(t_seg, r_seg, COST_PER_SIDE_TAKER)
        return rep["net"] * 1e4 / (len(r_seg) / BARS_PER_DAY)

    rows.append({
        "label": label, "fold": args.fold,
        "net_full": seg_net(t, r_va),
        "net_h1": seg_net(t[:mid], r_va[:mid]),
        "net_h2": seg_net(t[mid:], r_va[mid:]),
    })
    print(f"{label}: full {rows[-1]['net_full']:+.2f} h1 {rows[-1]['net_h1']:+.2f} "
          f"h2 {rows[-1]['net_h2']:+.2f} ({time.time()-t0:.0f}s)", flush=True)

df = pd.DataFrame(rows)
header = not Path(args.out).exists()
df.to_csv(args.out, sep="\t", index=False, float_format="%.6g", mode="a", header=header)
sel = df.loc[df["net_h1"].idxmax()]
print(f"SPLIT-SELECTION: pick {sel['label']} by h1 ({sel['net_h1']:+.2f}) "
      f"-> judged h2 = {sel['net_h2']:+.2f}")
print("wrote", args.out)
