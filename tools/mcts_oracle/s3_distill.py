#!/usr/bin/env python
"""Stage 3 Phase 1 — B2 行為蒸餾（純監督 BC，無 RL；PROMPT_stage3 §C）。

⚠ DISPOSITION（2026-08-18）：Phase 1 標籤自洽驗證揪出 Stage 1 lookahead bug，
  修正後 B2 四 folds 全負 → teacher 不存在，本工具**未曾正式執行**
  （保留為 flag-gated 基建；詳見 reports/stage3_distill_finetune.md）。

流程：
  1. config + fold 建 15min train env（Stage 2 同 obs：v5 cache + slide_window 20 +
     position state 2 維）。
  2. **teacher-forced rollout**：env 逐 step 以 B2 標籤（s3_make_b2_labels.py 產）強制
     執行 → position state 由標籤自身的前一 target 演化；收 (obs, label) 對
     （sentinel -1 的 bar 以 FLAT 步進、不入資料集）。
  3. BC 訓練：Stage 2 同架構 policy（modules.train._build_model 建構，保證與
     fine-tune / s2_arm_replay 逐層同構）、cross-entropy、Adam lr 3e-4；
     早停於 held-out 尾段（時間序最後 10%）agreement，patience 3。
  4. 產出：saved_models/s3_pi0_{fold}/pi0.zip（MaskablePPO zip，s2_arm_replay 可直讀）
     + 同 dir 訓練曲線 TSV + 驗收摘要（stdout + summary TSV）。

驗收（§C 預登記，本腳本只量測、裁決在 runner/報告層）：
  - π₀ 對 B2 標籤逐 bar 一致率 ≥ 90%（全 labeled 集，teacher-forced obs）
  - MSP 分佈存在 >0.6 質量（遲滯執行器相容性）
  - （argmax valid 重放 ≥ 0.8×B2 由 s2_arm_replay 另跑）

執行（repo root）：
  uv run python tools/mcts_oracle/s3_distill.py --fold F3
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

FOLDS_15M = REPO_ROOT / "autoresearch" / "btcusdt_1min_mcts_oracle" / "wf_folds_15min.json"

HELDOUT_FRAC = 0.10
BC_LR = 3e-4
BC_BATCH = 1024
BC_MAX_EPOCHS = 30
BC_PATIENCE = 3
BC_SEED = 42


def build_hp(config_path: str, fold: str):
    """s2_arm_replay.build_hp 同語義；蒸餾端關 shaping/demo/KL。"""
    import yaml
    from modules.params import Hyperparameters
    hp = Hyperparameters()
    cfg = yaml.safe_load(Path(config_path).read_text())
    for section, kv in cfg.items():
        obj = getattr(hp, section)
        for k, v in kv.items():
            setattr(obj, k, v)
    sp = json.loads(FOLDS_15M.read_text())["folds"][fold]
    hp.data.train_end_date = sp["train_end_date"]
    hp.data.train_valid_split_rate = sp["train_valid_split_rate"]
    hp.feedback.enable_pnl_shaping = False
    hp.network.enable_dqfd_demo = False
    if hasattr(hp.network, "enable_kl_anchor"):
        hp.network.enable_kl_anchor = False
    hp.run.verbose = 0
    hp.run.seed = BC_SEED
    return hp


def collect_teacher_forced(hp, labels_path: str):
    """B2 標籤 teacher-forced rollout → (obs[N,W,D] float32, y[N] int64, dates[N])。"""
    from stable_baselines3.common.vec_env import DummyVecEnv
    from modules.load_data import DataLoader
    from modules.make_env import make_env

    lab = pd.read_parquet(labels_path, columns=["ts", "target"])
    lab_ts = pd.to_datetime(lab["ts"]).to_numpy().astype("datetime64[ns]").astype(np.int64)
    lab_y = lab["target"].to_numpy(np.int64)

    def lookup(dt) -> int:
        key = np.int64(pd.Timestamp(dt).value)
        i = int(np.searchsorted(lab_ts, key))
        if i >= len(lab_ts) or lab_ts[i] != key:
            return -1
        return int(lab_y[i])

    data = DataLoader(hp).prepare_all_data(hp.symbols)
    assert data.train_datas, "train 資料為空"
    env = DummyVecEnv([make_env(
        datas=data.train_datas, mode="train", hp=hp, trainer=None,
        config={"drop_column": []},
    )])
    datetime_series = env.get_attr("datetime")[0]

    obs_list, y_list, dt_list = [], [], []
    obs = env.reset()
    dones = np.array([False])
    n_forced_flat = 0
    while not dones[0]:
        cur_step = int(env.get_attr("current_step")[0])
        a = lookup(datetime_series.iloc[cur_step])
        if a >= 0:
            obs_list.append(obs[0].copy())
            y_list.append(a)
            dt_list.append(datetime_series.iloc[cur_step])
            act = a
        else:
            act = 1  # FLAT 步進，不入資料集
            n_forced_flat += 1
        obs, _, dones, infos = env.step(np.array([[act]]))
    env.close()
    X = np.asarray(obs_list, dtype=np.float32)
    y = np.asarray(y_list, dtype=np.int64)
    print(f"  [collect] {len(y)} labeled steps（sentinel FLAT 步 {n_forced_flat}）"
          f" obs {X.shape}", flush=True)
    return X, y, np.array(dt_list, dtype="datetime64[ns]")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/btcusdt_15min_s2.yaml")
    ap.add_argument("--fold", required=True)
    ap.add_argument("--labels", default=None,
                    help="預設 Datas/s3_b2_labels_{fold}.parquet")
    ap.add_argument("--out-dir", default=None,
                    help="預設 saved_models/s3_pi0_{fold}")
    args = ap.parse_args()
    labels_path = args.labels or str(REPO_ROOT / "Datas" / f"s3_b2_labels_{args.fold}.parquet")
    out_dir = Path(args.out_dir or (REPO_ROOT / "saved_models" / f"s3_pi0_{args.fold}"))
    out_dir.mkdir(parents=True, exist_ok=True)

    import torch as th
    th.manual_seed(BC_SEED)
    np.random.seed(BC_SEED)

    hp = build_hp(args.config, args.fold)
    t0 = time.time()
    X, y, dts = collect_teacher_forced(hp, labels_path)

    # 時間序 90/10 切分（held-out = 尾段）
    n = len(y)
    n_tr = int(n * (1.0 - HELDOUT_FRAC))
    idx_tr, idx_ho = np.arange(n_tr), np.arange(n_tr, n)

    # ── policy：Stage 2 同架構（_build_model 建構後取 policy）─────────────────
    from stable_baselines3.common.vec_env import DummyVecEnv
    from modules.load_data import DataLoader
    from modules.make_env import make_env
    from modules.train import _build_model
    data = DataLoader(hp).prepare_all_data(hp.symbols)
    env = DummyVecEnv([make_env(
        datas=data.train_datas, mode="train", hp=hp, trainer=None,
        config={"drop_column": []},
    )])
    model = _build_model(hp, env, tensorboard_log=None, verbose=0)
    policy = model.policy
    device = model.device
    optimizer = th.optim.Adam(policy.parameters(), lr=BC_LR)

    X_t = th.as_tensor(X)          # CPU 常駐；batch 搬 device
    y_t = th.as_tensor(y)

    def agreement(idx: np.ndarray, batch: int = 4096) -> float:
        policy.set_training_mode(False)
        hits = 0
        with th.no_grad():
            for s in range(0, len(idx), batch):
                b = idx[s:s + batch]
                dist = policy.get_distribution(X_t[b].to(device))
                pred = dist.distribution.probs.argmax(dim=1).cpu().numpy()
                hits += int((pred == y[b]).sum())
        return hits / max(1, len(idx))

    rng = np.random.default_rng(BC_SEED)
    best_agree, best_state, best_epoch, bad = -1.0, None, -1, 0
    curve = []
    for epoch in range(BC_MAX_EPOCHS):
        policy.set_training_mode(True)
        perm = rng.permutation(idx_tr)
        losses = []
        for s in range(0, len(perm), BC_BATCH):
            b = perm[s:s + BC_BATCH]
            _, log_prob, _ = policy.evaluate_actions(
                X_t[b].to(device), y_t[b].to(device))
            loss = -log_prob.mean()
            optimizer.zero_grad()
            loss.backward()
            th.nn.utils.clip_grad_norm_(policy.parameters(), 0.5)
            optimizer.step()
            losses.append(float(loss.item()))
        ag_ho = agreement(idx_ho)
        curve.append({"epoch": epoch, "ce_loss": float(np.mean(losses)),
                      "heldout_agree": ag_ho})
        print(f"  [BC e{epoch:02d}] loss {np.mean(losses):.4f} "
              f"heldout agree {ag_ho:.4f}", flush=True)
        if ag_ho > best_agree:
            best_agree, best_epoch, bad = ag_ho, epoch, 0
            best_state = {k: v.detach().cpu().clone()
                          for k, v in policy.state_dict().items()}
        else:
            bad += 1
            if bad >= BC_PATIENCE:
                break

    policy.load_state_dict(best_state)
    policy.set_training_mode(False)

    # ── 驗收量測 ────────────────────────────────────────────────────────────
    ag_all = agreement(np.arange(n))
    # MSP 分佈（teacher-forced obs 上的 masked=全開 3-class max prob）
    msp = np.empty(n, dtype=np.float32)
    with th.no_grad():
        for s in range(0, n, 4096):
            e = min(n, s + 4096)
            dist = policy.get_distribution(X_t[s:e].to(device))
            msp[s:e] = dist.distribution.probs.max(dim=1).values.cpu().numpy()
    msp_q = np.quantile(msp, [0.05, 0.25, 0.5, 0.75, 0.95])
    frac_over_06 = float((msp > 0.6).mean())

    model.save(str(out_dir / "pi0"))
    pd.DataFrame(curve).to_csv(out_dir / "bc_curve.tsv", sep="\t", index=False)
    summary = {
        "fold": args.fold, "n_samples": n, "best_epoch": best_epoch,
        "heldout_agree": best_agree, "full_agree": ag_all,
        "msp_p05": msp_q[0], "msp_p25": msp_q[1], "msp_p50": msp_q[2],
        "msp_p75": msp_q[3], "msp_p95": msp_q[4],
        "msp_frac_over_0.6": frac_over_06,
        "label_share_S": float((y == 0).mean()),
        "label_share_F": float((y == 1).mean()),
        "label_share_L": float((y == 2).mean()),
        "wall_s": round(time.time() - t0, 1),
    }
    pd.DataFrame([summary]).to_csv(out_dir / "bc_summary.tsv", sep="\t", index=False)
    print(f"  [done] full agree {ag_all:.4f}（gate ≥0.90）"
          f" | MSP p50 {msp_q[2]:.3f} frac>0.6 {frac_over_06:.3f}"
          f" | → {out_dir}/pi0.zip ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
