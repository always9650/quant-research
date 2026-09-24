#!/usr/bin/env python
"""well_bcretest1 P2 smoke — `run.random_episode_start` flag-gated 驗證。

(a) 預設關：以 s5 配方（F3）建 train env，reset(seed) 後跑 N 步固定動作序列，
    輸出 (obs, reward, trade_log, current_step) 的 SHA-256 摘要；在**舊程式碼**
    （base branch checkout）與新程式碼各跑一次，摘要必須逐 bit 相同。
(b) 開啟：10 次 reset 的起點分佈覆蓋 ≥ 5 個不同 50k 區間、全部 ∈
    [slide_window, N − min_episode_len]、obs buffer == data[t0−sw:t0]、
    trade_log Date 對齊 t0；valid env 起點不變。

執行（任一 checkout root）：
  uv run python tools/mcts_oracle/test_wbr1_random_start_smoke.py --part a
  uv run python tools/mcts_oracle/test_wbr1_random_start_smoke.py --part b

part a 的舊碼那一次要在 base branch 的 checkout 裡跑，但**本檔在舊 commit 不存在**，
必須先把它帶過去（兩種皆可）：

  git worktree add ../old-base <base-sha>
  cp tools/mcts_oracle/test_wbr1_random_start_smoke.py ../old-base/tools/mcts_oracle/
  # 或：git show <new-sha>:tools/mcts_oracle/test_wbr1_random_start_smoke.py > <old-root>/tools/...

新舊兩邊的摘要要用 `--expect` 讓腳本自己判，不要靠人眼比對 hex：

  # 舊碼：先取得基準摘要
  uv run python tools/mcts_oracle/test_wbr1_random_start_smoke.py --part a
  # 新碼：帶入舊碼印出的兩個摘要，不符即 exit 1
  uv run python tools/mcts_oracle/test_wbr1_random_start_smoke.py --part a \
      --expect-train <sha256> --expect-valid <sha256>
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

FOLDS_JSON = REPO_ROOT / "autoresearch/btcusdt_1min_mcts_oracle/wf_folds.json"
N_STEPS = 500


def build(extra_cli):
    from modules.arg_parser import parse_args
    from modules.params import Hyperparameters
    from modules.load_data import DataLoader
    from modules.make_env import make_env
    import yaml
    fold = json.loads(FOLDS_JSON.read_text())["folds"]["F3"]
    sys.argv = ["x", "--config", "configs/btcusdt_1min_s5.yaml",
                "--data.train_end_date", fold["train_end_date"],
                "--data.train_valid_split_rate", str(fold["train_valid_split_rate"]),
                "--run.project_name", "wbr1_smoke", "--run.seed", "42"] + extra_cli
    hp = Hyperparameters.from_args(parse_args())
    data = DataLoader(hp).prepare_all_data(hp.symbols)
    with open(REPO_ROOT / "modules/Fit_Model.yaml") as f:
        cfg = next(c for c in yaml.safe_load(f)["fit_model"] if c["Design_for"] == hp.fit_model)
    envs = {}
    for mode, datas, npy in (("train", data.train_datas, data.npy_train),
                             ("valid", data.valid_datas, data.npy_valid)):
        envs[mode] = make_env(datas=datas, mode=mode, hp=hp, trainer=None, config=cfg,
                              npy_array=npy, symbols=data.symbols)()
        envs[mode] = envs[mode].unwrapped
    return hp, envs


def rollout(env, seed):
    obs, _ = env.reset(seed=seed)
    rng = np.random.default_rng(7)
    h = hashlib.sha256()
    h.update(np.ascontiguousarray(obs).tobytes())
    rewards = []
    for _ in range(N_STEPS):
        mask = env.action_masks()
        legal = np.flatnonzero(np.asarray(mask).reshape(-1))
        a = np.array([int(rng.choice(legal))])
        obs, r, term, trunc, info = env.step(a)
        rewards.append(float(r))
        h.update(np.ascontiguousarray(obs).tobytes())
        if term or trunc:
            break
    h.update(np.asarray(rewards, dtype=np.float64).tobytes())
    h.update(json.dumps([{k: (str(v) if not isinstance(v, (int, float)) else v)
                          for k, v in row.items()} for row in env.trade_log],
                        sort_keys=True, default=str).encode())
    h.update(str(env.current_step).encode())
    return h.hexdigest(), env.current_step, float(np.sum(rewards))


def part_a(expect: dict[str, str | None]):
    _, envs = build([])
    mismatch = []
    for mode in ("train", "valid"):
        dig, step, rs = rollout(envs[mode], 42)
        exp = expect.get(mode)
        verdict = "" if exp is None else ("  ✓ == expect" if dig == exp else f"  ✗ != expect {exp}")
        print(f"[a] {mode}: sha256 {dig}  end_step {step}  sum_reward {rs:+.6e}{verdict}")
        if exp is not None and dig != exp:
            mismatch.append(mode)
    if mismatch:
        raise SystemExit(f"[a] FAIL：{', '.join(mismatch)} 摘要與 --expect 不符（預設關應逐 bit 不變）")
    if any(v is not None for v in expect.values()):
        print("[a] 所有帶 --expect 的摘要皆相符 ✓")


def part_b():
    hp, envs = build(["--run.random_episode_start", "true",
                      "--run.min_episode_len", "50000"])
    env = envs["train"]
    sw = hp.slide_window
    starts = []
    env.reset(seed=42)
    for i in range(10):
        obs, _ = env.reset()
        t0 = env.current_step
        n = len(env._data_array)
        assert sw <= t0 <= n - 50000, (t0, n)
        assert env._episode_start == t0
        fd = env._data_array.shape[1]
        assert np.array_equal(obs[:, :fd], env._data_array[t0 - sw:t0]), "obs buffer mismatch"
        assert (obs[:, fd:] == 0).all()
        # step 一次，trade_log Date == datetime[t0]
        env.step(np.array([1]))
        assert str(env.trade_log[0]["Date"]) == str(env.datetime.iloc[t0]), \
            (env.trade_log[0]["Date"], env.datetime.iloc[t0])
        starts.append(t0)
    bins = sorted(set(t // 50000 for t in starts))
    print(f"[b] N={n} starts={starts}\n    50k-bins={bins} (distinct {len(bins)})")
    assert len(bins) >= 5, "起點分佈覆蓋不足"
    # valid env 不受 flag 影響
    v = envs["valid"]
    v.reset(seed=42)
    assert v.current_step == sw and v._episode_start == sw
    print(f"[b] valid start fixed at {v.current_step} == slide_window ✓")
    # 同 seed 可重現
    env.reset(seed=42)
    s2 = []
    for _ in range(10):
        env.reset()
        s2.append(env.current_step)
    assert s2 == starts, "seed 不可重現"
    print("[b] seed reproducible ✓")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", default="a")
    ap.add_argument("--expect-train", default=None, help="part a：train rollout 的基準 sha256（不符即 exit 1）")
    ap.add_argument("--expect-valid", default=None, help="part a：valid rollout 的基準 sha256（不符即 exit 1）")
    args = ap.parse_args()
    if args.part == "a":
        part_a({"train": args.expect_train, "valid": args.expect_valid})
    else:
        part_b()
