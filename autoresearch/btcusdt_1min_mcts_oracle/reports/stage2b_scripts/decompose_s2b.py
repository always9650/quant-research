"""Stage 2b — per-checkpoint P&L 分解（多/空分邊 + 持倉 spell 早/中/末期）。

方法同 stage2_addendum/scripts/decompose_replay.py（valid 段、1min 同儀器、
截斷覆蓋段會計），參數化 run 目錄後可枚舉全部週期 ckpt + best 存檔 + final。
"""
import sys
sys.path.insert(0, ".")
sys.path.insert(0, "tools/mcts_oracle")
import numpy as np, pandas as pd, torch, time, argparse, glob
from pathlib import Path
from s2_arm_replay import build_hp
from dh_grid_scan import SIGNALS_DIR, COST_PER_SIDE_TAKER, BARS_PER_DAY
from dh_ce_probe import load_universe_ts
from stable_baselines3.common.vec_env import DummyVecEnv
from modules.load_data import DataLoader
from modules.make_env import make_env
from sb3_contrib import MaskablePPO

ap = argparse.ArgumentParser()
ap.add_argument("--fold", required=True)
ap.add_argument("--run-dir", required=True)
ap.add_argument("--run-tag", required=True, help="輸出 label 前綴，如 6M / 3M")
ap.add_argument("--segment", default="valid", choices=["valid", "train"])
ap.add_argument("--out", required=True)
args = ap.parse_args()

hp, _ = build_hp("configs/btcusdt_15min_s2.yaml", args.fold)
data = DataLoader(hp).prepare_all_data(hp.symbols)
UNI = load_universe_ts(args.fold, SIGNALS_DIR, args.segment)

models = []
for p in sorted(glob.glob(f"{args.run_dir}/checkpoints/rl_model_*_steps.zip"),
                key=lambda x: int(Path(x).name.split("_")[2])):
    s = int(Path(p).name.split("_")[2])
    models.append((f"@{s}", p))
for p in sorted(glob.glob(f"{args.run_dir}/Training_1/BestTraining_1_*")):
    models.append((f"best@{p.rsplit('_', 1)[-1].replace('.zip', '')}", p))
for p in sorted(glob.glob(f"{args.run_dir}/Training_1/FinalTraining_1_*")):
    models.append((f"final@{p.rsplit('_', 1)[-1].replace('.zip', '')}", p))


def rollout(model):
    mode = args.segment
    datas = data.train_datas if mode == "train" else data.valid_datas
    env = DummyVecEnv([make_env(datas=datas, mode=mode, hp=hp, trainer=None,
                                config={"drop_column": []})])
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


def targets_1min(dates, poss):
    ts, r = UNI
    ts_ns = pd.to_datetime(ts).to_numpy().astype("datetime64[ns]").astype(np.int64)
    eff = (dates + np.timedelta64(15, "m")).astype(np.int64)
    cov = (ts_ns >= eff[0]) & (ts_ns < eff[-1] + 15 * 60 * 10**9)
    ts_ns, r = ts_ns[cov], np.asarray(r)[cov]
    idx = np.searchsorted(eff, ts_ns, side="right") - 1
    t = np.where(idx >= 0, np.sign(poss)[np.clip(idx, 0, None)], 0.0)
    return t, r


def decompose(label, t, r):
    n_days = len(r) / BARS_PER_DAY
    pnl = t * r
    gross = pnl.sum()
    prev = np.concatenate([[0.0], t[:-1]])
    legs = np.abs(t - prev)
    net = gross - legs.sum() * COST_PER_SIDE_TAKER - abs(t[-1]) * COST_PER_SIDE_TAKER
    row = {"label": label, "fold": args.fold, "segment": args.segment,
           "days": round(n_days, 1),
           "net_bps_day": net * 1e4 / n_days, "gross_bps_day": gross * 1e4 / n_days,
           "gross_long_bps_day": pnl[t > 0].sum() * 1e4 / n_days,
           "gross_short_bps_day": pnl[t < 0].sum() * 1e4 / n_days}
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
    ph = np.zeros(3)
    for a, b, s in spells:
        L = b - a
        c1, c2 = a + max(1, L // 3), a + max(2, 2 * L // 3)
        ph[0] += pnl[a:c1].sum(); ph[1] += pnl[c1:c2].sum(); ph[2] += pnl[c2:b].sum()
    for i, tag in enumerate(["early", "mid", "late"]):
        row[f"phase_{tag}_bps_day"] = ph[i] * 1e4 / n_days
    return row


rows = []
for lab, path in models:
    t0 = time.time()
    model = MaskablePPO.load(path, device="auto")
    d, p = rollout(model)
    t, r = targets_1min(d, p)
    rows.append(decompose(f"{args.run_tag}_{lab}", t, r))
    print(f"{args.run_tag}/{args.fold} {lab}: net {rows[-1]['net_bps_day']:+.1f} "
          f"L{rows[-1]['gross_long_bps_day']:+.1f}/S{rows[-1]['gross_short_bps_day']:+.1f} "
          f"E{rows[-1]['phase_early_bps_day']:+.1f}/M{rows[-1]['phase_mid_bps_day']:+.1f}"
          f"/L{rows[-1]['phase_late_bps_day']:+.1f} ({time.time()-t0:.0f}s)", flush=True)

df = pd.DataFrame(rows)
header = not Path(args.out).exists()
df.to_csv(args.out, sep="\t", index=False, float_format="%.5g", mode="a", header=header)
print("wrote", args.out)
