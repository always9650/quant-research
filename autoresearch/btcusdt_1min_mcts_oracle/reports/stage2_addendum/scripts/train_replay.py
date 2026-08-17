"""A1/F3 checkpoints 在 train 段的 1min replay_1x（與 valid 同儀器）。"""
import sys
sys.path.insert(0, ".")
sys.path.insert(0, "tools/mcts_oracle")
import numpy as np, pandas as pd, torch, time
from s2_arm_replay import build_hp
from dh_constrained_dp import replay_1x
from dh_grid_scan import SIGNALS_DIR, COST_PER_SIDE_TAKER, BARS_PER_DAY
from dh_ce_probe import load_universe_ts
from stable_baselines3.common.vec_env import DummyVecEnv
from modules.load_data import DataLoader
from modules.make_env import make_env
from sb3_contrib import MaskablePPO

BASE = "saved_models/s2_g1_a1_F3_s42"
MODELS = [(f"{s/1e6:.2f}M", f"{BASE}/checkpoints/rl_model_{s}_steps.zip")
          for s in [327680, 655360, 983040, 1310720, 1474560, 1638400,
                    1966080, 2293760, 2621440, 2949120]]
MODELS += [("best2.21M", f"{BASE}/Training_1/BestTraining_1_total_assets_21099.230_timesteps_2211840"),
           ("final3.01M", f"{BASE}/Training_1/FinalTraining_1_timesteps_3014656.zip")]

hp, _ = build_hp("configs/btcusdt_15min_s2.yaml", "F3")
data = DataLoader(hp).prepare_all_data(hp.symbols)
ts_tr, r_tr = load_universe_ts("F3", SIGNALS_DIR, "train")
ts_ns_all = pd.to_datetime(ts_tr).to_numpy().astype("datetime64[ns]").astype(np.int64)

rows = []
for label, path in MODELS:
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
    # 覆蓋範圍：若提早破產終止，只在覆蓋段內判讀
    cov = (ts_ns_all >= eff_from[0]) & (ts_ns_all < eff_from[-1] + 15 * 60 * 10**9)
    ts_ns, r = ts_ns_all[cov], np.asarray(r_tr)[cov]
    idx = np.searchsorted(eff_from, ts_ns, side="right") - 1
    t = np.where(idx >= 0, np.sign(poss)[np.clip(idx, 0, None)], 0.0)
    rep = replay_1x(t, r, COST_PER_SIDE_TAKER)
    prev = np.concatenate([[0.0], t[:-1]])
    n_days = len(r) / BARS_PER_DAY
    rows.append({
        "label": label, "steps_rolled": len(dates),
        "early_stop": len(dates) < 116000,
        "cover_days": round(n_days, 1),
        "net_bps_day": rep["net"] * 1e4 / n_days,
        "gross_bps_day": rep["gross"] * 1e4 / n_days,
        "n_trades": int((np.abs(t - prev) > 0).sum()),
        "long_share": float((t > 0).mean()), "flat_share": float((t == 0).mean()),
    })
    print(f"{label}: rolled {len(dates)} | net {rows[-1]['net_bps_day']:+.2f} "
          f"({time.time()-t0:.0f}s)", flush=True)

out = "/private/tmp/claude-501/-Users-user-Documents-RLHF-Quant/da693c95-5a87-4566-888c-361042045498/scratchpad/train_replay_F3.tsv"
pd.DataFrame(rows).to_csv(out, sep="\t", index=False, float_format="%.6g")
print("wrote", out)
