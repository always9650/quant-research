"""A1/F3 checkpoints P&L 分解：多/空分邊 + 持倉 spell 早/中/末期歸因（train + valid）。"""
import sys
sys.path.insert(0, ".")
sys.path.insert(0, "tools/mcts_oracle")
import numpy as np, pandas as pd, torch, time
from s2_arm_replay import build_hp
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
UNI = {seg: load_universe_ts("F3", SIGNALS_DIR, seg) for seg in ("train", "valid")}


def rollout(model, mode):
    env = DummyVecEnv([make_env(datas=(data.train_datas if mode == "train" else data.valid_datas),
                                mode=mode, hp=hp, trainer=None, config={"drop_column": []})])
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
    return np.array(dates, dtype="datetime64[ns]"), np.array(poss)


def targets_1min(dates, poss, seg):
    ts, r = UNI[seg]
    ts_ns = pd.to_datetime(ts).to_numpy().astype("datetime64[ns]").astype(np.int64)
    eff = (dates + np.timedelta64(15, "m")).astype(np.int64)
    cov = (ts_ns >= eff[0]) & (ts_ns < eff[-1] + 15 * 60 * 10**9)
    ts_ns, r = ts_ns[cov], np.asarray(r)[cov]
    idx = np.searchsorted(eff, ts_ns, side="right") - 1
    t = np.where(idx >= 0, np.sign(poss)[np.clip(idx, 0, None)], 0.0)
    return t, r


def decompose(label, seg, t, r):
    n_days = len(r) / BARS_PER_DAY
    pnl = t * r
    gross = pnl.sum()
    prev = np.concatenate([[0.0], t[:-1]])
    legs = np.abs(t - prev)
    net = gross - legs.sum() * COST_PER_SIDE_TAKER - abs(t[-1]) * COST_PER_SIDE_TAKER
    row = {"label": label, "segment": seg, "days": round(n_days, 1),
           "net_bps_day": net * 1e4 / n_days, "gross_bps_day": gross * 1e4 / n_days,
           "gross_long_bps_day": pnl[t > 0].sum() * 1e4 / n_days,
           "gross_short_bps_day": pnl[t < 0].sum() * 1e4 / n_days}
    # spells：同號連續持倉段
    change = np.where(np.diff(np.concatenate([[0.0], t, [0.0]])) != 0)[0]
    spells = []
    for a, b in zip(change[:-1], change[1:]):
        if a < len(t) and t[a] != 0:
            spells.append((a, min(b, len(t)), t[a]))
    for side, tag in [(1, "long"), (-1, "short")]:
        ss = [(a, b) for a, b, s in spells if s == side]
        g = np.array([pnl[a:b].sum() for a, b in ss]) if ss else np.array([])
        nets = g - 2 * COST_PER_SIDE_TAKER
        row[f"n_{tag}"] = len(ss)
        row[f"win_{tag}_net"] = float((nets > 0).mean()) if len(ss) else np.nan
        row[f"med_hold_min_{tag}"] = float(np.median([b - a for a, b in ss])) if ss else np.nan
        row[f"avg_spell_gross_bps_{tag}"] = float(g.mean() * 1e4) if len(ss) else np.nan
    # 持倉期三分段（早/中/末），gross bps/day 貢獻
    ph = np.zeros(3)
    for a, b, s in spells:
        L = b - a
        c1, c2 = a + max(1, L // 3), a + max(2, 2 * L // 3)
        ph[0] += pnl[a:c1].sum(); ph[1] += pnl[c1:c2].sum(); ph[2] += pnl[c2:b].sum()
    for i, tag in enumerate(["early", "mid", "late"]):
        row[f"phase_{tag}_bps_day"] = ph[i] * 1e4 / n_days
    return row


rows = []
for lab, path in MODELS:
    t0 = time.time()
    model = MaskablePPO.load(path, device="auto")
    for seg in ("valid", "train"):
        d, p = rollout(model, seg)
        t, r = targets_1min(d, p, seg)
        rows.append(decompose(lab, seg, t, r))
        print(f"{lab}/{seg}: net {rows[-1]['net_bps_day']:+.1f} "
              f"L{rows[-1]['gross_long_bps_day']:+.1f}/S{rows[-1]['gross_short_bps_day']:+.1f} "
              f"({time.time()-t0:.0f}s)", flush=True)

out = "/private/tmp/claude-501/-Users-user-Documents-RLHF-Quant/da693c95-5a87-4566-888c-361042045498/scratchpad/decompose_F3.tsv"
pd.DataFrame(rows).to_csv(out, sep="\t", index=False, float_format="%.5g")
print("wrote", out)
